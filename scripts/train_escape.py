"""PPO with short categorical options. Mini-batch update adapted from train_static_ppo."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class Network(nn.Module):
    """One shared scorer per option, conditioned on all alternatives."""
    def __init__(self, features):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(features,32), nn.Tanh(), nn.Linear(32,32), nn.Tanh())
        self.policy = nn.Sequential(nn.Linear(64,32), nn.Tanh(), nn.Linear(32,1))
        self.value = nn.Sequential(nn.Linear(32,32), nn.Tanh(), nn.Linear(32,1))

    def forward(self, x):
        emb = self.enc(x)
        pool = emb.mean(1)
        joint = torch.cat((emb, pool[:,None,:].expand_as(emb)), dim=2)
        return self.policy(joint).squeeze(-1), self.value(pool).squeeze(-1)


class WalkBatch:
    """Random pits, turns, brush and no-exit examples. Geometry stays behind the observation boundary."""
    def __init__(self,n,seed):
        self.collision_cost=.22
        self.n=n
        self.rng=np.random.RandomState(seed)
        self.i=np.arange(n)
        self.cmd=np.arange(4)[None,:]
        self.pos=np.zeros((n,2),int)
        self.d=np.array([[0,1],[-1,0],[0,-1],[1,0]])
        self.map=np.zeros((n,19,19),int)
        self.state=np.zeros((n,4,7),np.float32)
        self.t=np.zeros(n,int)
        self.kind=np.zeros(n,int)
        self.trail=np.zeros((n,19,19),np.float32)
        self.reset(self.i)

    def reset(self,ids):
        if not len(ids):
            return
        self.t[ids]=0
        self.pos[ids]=9
        self.trail[ids]=0
        self.state[ids]=0
        for i in ids:
            r=self.rng
            k=self.kind[i]=r.choice(5,p=[.38,.26,.21,.11,.04])
            g=self.map[i]
            a,b=r.randint(2,5,size=2)
            if k in (0,1,4):
                g[:]=2
                if k==1:
                    a=r.randint(0,2)
                g[9-a:10+a,9-b:10+b]=0
                if k!=4:
                    l=r.randint(-a,a+1)
                    g[max(9-a,8+l):min(10+a,11+l),9+b]=1
                    if k==0 and r.rand()<.35:
                        g[9-a+1:10,10]=3
            else:
                g[:]=0
                g[9-a:10+a,10]=3
                g[9-a,9-b:10]=3
                g[9+a,10-b:10]=3
                if k==3:
                    g[11-a:10+a,9-b]=3
            g[:]=np.rot90(g,r.randint(4)).copy()
        self.scan(ids)

    def scan(self,ids):
        # Proxy silhouettes, noisy and occasionally absent. Never give target direction or coordinates.
        if not len(ids):
            return
        p=self.pos[ids]
        h=self.map[ids,p[:,0],p[:,1]]
        visibility=np.ones((len(ids),4))
        for distance in (3,2,1):
            q=p[:,None,:]+distance*self.d
            delta=self.map[ids[:,None],q[:,:,0],q[:,:,1]]-h[:,None]
            visibility=np.where(delta>=2,[0,.04,.46,.64][distance],visibility)
        visibility+=self.rng.normal(0,.17,visibility.shape)
        blind=self.rng.rand(len(ids),4)<.16
        self.state[ids,:,0]=np.where(blind,.3,visibility.clip(0,1))
        self.state[ids,:,1]=1

    def obs(self):
        q=self.pos[:,None,:]+self.d
        self.state[:,:,5]=self.trail[self.i[:,None],q[:,:,0],q[:,:,1]]
        return torch.from_numpy(self.state.copy())

    def step(self,a):
        i=self.i
        x,z=self.pos.T.copy()
        h=self.map[i,x,z]
        self.trail[i,x,z]=1
        q=self.pos+self.d[a]
        dh=self.map[i,q[:,0],q[:,1]]-h
        moved=(dh<=1)&(self.rng.rand(self.n)>.07)
        self.pos[moved]=q[moved]
        xx,zz=self.pos.T
        hn=self.map[i,xx,zz]
        d=np.max(abs(self.pos-9),axis=1)
        self.t+=1
        good=np.where(self.kind<2,hn>=2,(d>=5)&(self.kind!=4))
        hurt=hn<h-1
        end=good|hurt|(self.t>=17)
        repeat=self.trail[i,xx,zz]
        reverse=self.state[i,a,4]
        reward=4.*good-4.*hurt+.6*(hn-h)-.055-self.collision_cost*~moved-.10*repeat-.05*reverse
        reward-=.45*((self.t>=17)&~good)
        self.state[:,:,1]*=.75
        self.state[:,:,2]*=.74
        self.state[i,a,2]=~moved
        self.state[:,:,3]=(self.cmd==a[:,None])
        self.state[:,:,4]=(self.cmd==(a[:,None]+2)%4)
        self.state[:,:,6]=((hn-h)>0)[:,None]
        self.scan(i[(~moved)&~end])
        self.reset(i[end])
        return torch.tensor(reward,dtype=torch.float32),torch.tensor(~end,dtype=torch.float32),good,hurt


def batch(task,n,seed):
    if task=='E1':
        return WalkBatch(n,seed)
    from scripts.escape_proxies import special
    return special(task,n,seed)


@torch.no_grad()
def validate(model,task):
    env=batch(task,192,71057)
    live=np.ones(192,bool)
    wins=cost=harm=0
    utility=0.
    for j in range(24):
        reward,alive,good,hurt=env.step(model(env.obs())[0].argmax(1).numpy())
        wins+=int((live&good).sum())
        utility+=float(reward.numpy()[live].sum())
        cost+=live.sum()
        harm+=int((live&hurt).sum())
        live&=alive.numpy().astype(bool)
    return dict(validation=192,wins=wins,losses=harm,mean_actions=float(cost/192),mean_return=utility/192)


def train(folder,task,seed,updates,collision_cost=.22):
    folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n,h=128,16
    env=batch(task,n,seed)
    if task=="E1":
        env.collision_cost=collision_cost
    net=Network(env.obs().shape[-1])
    opt=torch.optim.Adam(net.parameters(),lr=.002,eps=1e-5)
    started=time.monotonic()
    best=-1e6
    for u in range(1,updates+1):
        data=[]
        with torch.no_grad():
            for _ in range(h):
                x=env.obs()
                logits,val=net(x)
                policy=Categorical(logits=logits)
                action=policy.sample()
                reward,alive,_,_=env.step(action.numpy())
                data.append((x,action,policy.log_prob(action),val,reward,alive))
            x,a,lp,v,r,alive=map(torch.stack,zip(*data))
            boot=net(env.obs())[1]
            adv=torch.zeros_like(r)
            acc=0.
            for k in reversed(range(h)):
                acc=r[k]+.987*alive[k]*(boot+.95*acc)-v[k]
                adv[k]=acc
                boot=v[k]
            ret=(v+adv).flatten()
            adv=((adv-adv.mean())/(adv.std()+1e-8)).flatten()
            x,a,lp=x.flatten(0,1),a.flatten(),lp.flatten()
        for _ in range(4):
            for j in torch.randperm(n*h).split(256):
                logits,value=net(x[j])
                p=Categorical(logits=logits)
                ratio=(p.log_prob(a[j])-lp[j]).exp()
                loss=(-torch.minimum(adv[j]*ratio,adv[j]*ratio.clamp(.8,1.2)).mean()
                      +.35*(value-ret[j]).square().mean()-.009*p.entropy().mean())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),.6,error_if_nonfinite=True)
                opt.step()
        m=validate(net,task)
        score=m['wins']-3*m['losses']-.3*m['mean_actions']
        if task in ('E3','E4','E5'):
            score+=12*m['mean_return']
        row=dict(task=task,seed=seed,collision_cost=collision_cost,update=u,decisions=u*n*h,reward=r.mean().item(),
                 score=score,seconds=round(time.monotonic()-started,2),**m)
        print(json.dumps(row),flush=True)
        with (folder/'train.jsonl').open('a')as f:
            print(json.dumps(row),file=f)
        torch.save(dict(model=net.state_dict(),opt=opt.state_dict(),metrics=row,
                            torch_rng=torch.get_rng_state(),shape=list(x.shape[1:])),folder/f'{u}.pt')
        if score>best:
            best=score
            torch.jit.script(net).save(str(folder/'best.torchscript'))
            (folder/'best.json').write_text(json.dumps(row,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--task',default='E1',choices=['E1','E2','E3','E4','E5'])
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--updates',type=int,default=5)
    p.add_argument('--collision-cost',type=float,default=.22)
    a=p.parse_args()
    train(a.out,a.task,a.seed,a.updates,a.collision_cost)
