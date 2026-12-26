"""On-policy training abstractions. Only noisy, deployable cue estimates are given to the actor."""
import numpy as np
import torch


class Passage:
    """Short advances at bends, false openings, narrow exits, and daylight transitions."""
    def __init__(self,n,seed):
        self.n=n
        self.r=np.random.RandomState(seed)
        self.i=np.arange(n)
        self.f=np.zeros((n,4,8),np.float32)
        self.a=np.zeros(n,int)
        self.dist=np.zeros(n,int)
        self.t=np.zeros(n,int)
        self.reset(self.i)

    def reset(self,idx):
        self.t[idx]=0
        self.dist[idx]=self.r.randint(3,9,len(idx))
        self.a[idx]=self.r.randint(4,size=len(idx))
        self.f[idx]=0
        self.sense(idx)

    def sense(self,i):
        if not len(i):
            return
        r=self.r
        a=self.a[i]
        visible=self.dist[i]<r.randint(2,7,size=len(i))
        noise=r.rand(len(i),4)
        glint=noise>.93
        self.f[i,:,0]=(glint*.26+r.uniform(0,.02,noise.shape))
        self.f[i,:,1]=r.uniform(.01,.31,noise.shape)+glint*.32
        self.f[i,:,2]=r.uniform(.09,.38,noise.shape)+glint*.45
        hit=visible&(r.rand(len(i))>.17)
        self.f[i,a,0]=hit*r.uniform(.25,1,len(i))
        self.f[i,a,1]=r.uniform(.21,.75,len(i))+.2*hit
        self.f[i,a,2]=r.uniform(.14,.57,len(i))+.22*hit
        self.f[i,:,:3]=np.clip(self.f[i,:,:3]+r.randn(*self.f[i,:,:3].shape)*.06,0,1)

    def obs(self):
        return torch.from_numpy(self.f.copy())

    def step(self,a):
        i=self.i
        ok=(self.a==a)&(self.r.rand(len(i))>.08)
        self.dist-=ok
        self.t+=1
        good=self.dist<=0
        hurt=np.zeros_like(good)
        done=good|(self.t>=14)
        repeat=self.f[i,a,3]
        reward=.47*ok+3.3*good-.11-.15*~ok-.32*repeat-.5*(done&~good)
        self.f[:,:,3]*=.68
        self.f[i,a,3]=~ok
        self.f[:,:,4]*=.78
        self.f[i[ok],(a[ok]+2)%4,4]=1
        self.f[:,:,5:7]=0
        self.f[i,(a+2)%4,5]=1
        self.f[i,a,6]=1
        self.f[:,:,7]=ok[:,None]
        turn=(self.r.rand(len(i))<.24)&ok
        self.a[turn]=(self.a[turn]+self.r.choice([-1,1],turn.sum()))%4
        self.sense(i[ok])
        self.reset(i[done])
        return torch.FloatTensor(reward),torch.FloatTensor(~done),good,hurt


def special(task,n,seed):
    return Passage(n,seed) if task=='E2' else other(task,n,seed)


class Dig:
    """Costs model a high wall block, access under a lip, and tool-dependent effort."""
    def __init__(self,n,seed):
        self.r=np.random.RandomState(seed)
        self.n=n
        self.i=np.arange(n)
        self.f=np.zeros((n,4,7),np.float32)
        self.soil=np.zeros((n,4),bool)
        self.head=np.zeros((n,4),bool)
        self.tool=np.zeros(n,bool)
        self.t=np.zeros(n,int)
        self.reset(self.i)

    def reset(self,i):
        n=len(i)
        if not n:
            return
        r=self.r
        self.t[i]=0
        self.tool[i]=r.rand(n)<.45
        self.soil[i]=r.rand(n,4)<r.rand(n,1)
        self.head[i]=r.rand(n,4)>.36
        self.head[i,r.randint(4,size=n)]=True
        x=self.f[i]
        x[:]=0
        x[:,:,0]=self.soil[i]*.84+.07
        x[:,:,1]=self.head[i]*.73+.08
        x[:,:,2]=r.uniform(.06,.42,(n,4))
        x[:,:,:3]=np.clip(x[:,:,:3]+r.randn(n,4,3)*.14,0,1)
        x[:,:,5]=self.tool[i,None]
        x[:,:,6]=1
        self.f[i]=x

    def obs(self):
        return torch.from_numpy(self.f.copy())

    def step(self,a):
        i=self.i
        ok=self.head[i,a]&(self.r.rand(len(i))>.08)
        self.t+=1
        cost=np.where(self.soil[i,a],13,np.where(self.tool,28,155))
        hurt=np.zeros_like(ok)
        done=ok|(self.t>=3)
        r=2.3*ok-.008*cost-.24-.7*self.f[i,a,3]-.8*(~ok)
        self.f[i,a,3]=1.
        self.f[:,:,4]=0
        self.f[i,a,4]=1.
        self.reset(i[done])
        return torch.FloatTensor(r),torch.FloatTensor(~done),ok,hurt


def other(task,n,seed):
    if task=='E5':
        return Encounter(n,seed)
    if task=='E4':
        return Support(n,seed)
    if task=='E3':
        return Dig(n,seed)
    raise ValueError(task)
class Support:
    """Rise, cross, or abort under variable materials and headroom."""
    def __init__(self,n,seed):
        self.r=np.random.RandomState(seed)
        self.i=np.arange(n)
        self.need=np.zeros(n,int)
        self.stock=np.zeros(n,int)
        self.lid=np.zeros(n,bool)
        self.t=np.zeros(n,int)
        self.fail=np.zeros(n,int)
        self.reset(self.i)

    def reset(self,i):
        r=self.r
        self.need[i]=r.randint(0,4,len(i))
        self.stock[i]=r.randint(0,6,len(i))
        self.lid[i]=r.rand(len(i))<.13
        self.t[i]=self.fail[i]=0

    def obs(self):
        f=np.zeros((len(self.i),3,7),np.float32)
        f[:,:,0]=np.minimum(1,self.stock[:,None]/3)
        f[:,:,1]=np.clip((~self.lid[:,None])+.09*self.r.randn(len(f),1),0,1)
        f[:,:,2]=np.clip((self.need[:,None]==0)+.08*self.r.randn(len(f),1),0,1)
        f[:,:,3]=np.minimum(1,self.fail[:,None]/2)
        f[:,:,4:]=np.eye(3)
        return torch.from_numpy(f)

    def step(self,a):
        self.t+=1
        possible=(~self.lid)&(self.stock>=self.need)
        end=a==2
        good=(a==1)&(self.need==0)&~self.lid
        bad=(a==1)&(self.need>0)
        place=(a==0)&(self.stock>0)&~self.lid&(self.r.rand(len(a))>.11)
        hurt=bad&(self.r.rand(len(a))<.25)
        waste=place&(self.need==0)
        self.stock-=place
        self.need-=place&(self.need>0)
        self.fail=np.where(place,0,self.fail+1)
        r=3.*good-.1-.09*place-1.2*waste-2*bad-2*hurt-2*(end&possible)+.6*(end&~possible)-.36*((a==0)&~place)
        done=good|hurt|end|(self.t>=7)
        self.reset(self.i[done])
        return torch.FloatTensor(r),torch.FloatTensor(~done),good,hurt


class Encounter:
    """Retreat after damage. The attacker can switch direction and visible exits can be decoys."""
    def __init__(self,n,seed):
        self.r=np.random.RandomState(seed)
        self.i=np.arange(n)
        self.f=np.zeros((n,4,8),np.float32)
        self.gate=np.zeros(n,int)
        self.mob=np.zeros(n,int)
        self.hp=np.zeros(n,int)
        self.t=np.zeros(n,int)
        self.moves=np.zeros(n,int)
        self.reset(self.i)

    def reset(self,i):
        r=self.r
        self.gate[i]=r.randint(4,size=len(i))
        self.mob[i]=(self.gate[i]+r.choice(4,len(i),p=[.24,.16,.44,.16]))%4
        self.moves[i]=r.randint(2,5,len(i))
        self.hp[i]=r.randint(7,20,size=len(i))
        self.t[i]=0
        self.f[i]=0

    def obs(self):
        i,r=self.i,self.r
        f=self.f
        f[:,:,:3]=r.rand(len(i),4,3)*[.05,.21,.09]
        f[i,self.gate,0]=r.uniform(.16,.9,len(i))*(r.rand(len(i))>.16)
        f[i,self.gate,1]=r.uniform(.18,.58,len(i))
        f[i,self.mob,2]=r.uniform(.36,1,len(i))*(r.rand(len(i))>.33)
        f[:,:,3]=0
        f[i,(self.mob+2)%4,3]=(r.rand(len(i))<.55)
        f[:,:,6]=self.hp[:,None]/20
        f[:,:,7]=r.rand(len(i),1)
        return torch.from_numpy(f.copy())

    def step(self,a):
        i=self.i
        step=(a==self.gate)&(self.r.rand(len(i))>.08)
        hit=self.r.rand(len(i))<np.where(a==self.mob,.82,np.where(step,.085,.33))
        self.t+=1
        self.hp-=hit*2
        self.moves-=step
        self.f[:,:,4]*=.65
        self.f[i,a,4]=~step
        self.f[:,:,5]=0
        self.f[i,a,5]=1
        self.mob=np.where(self.r.rand(len(i))<.29,self.r.randint(4,size=len(i)),self.mob)
        death=self.hp<=0
        good=(self.moves==0)&~death
        done=good|death|(self.t>=9)
        reward=3.*good-7.*death-1.7*hit+.41*step-.08-.15*(~step)
        self.reset(i[done])
        return torch.FloatTensor(reward),torch.FloatTensor(~done),good,death
