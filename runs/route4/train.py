"""Small fully convolutional log classifier from manually marked bark and cut faces."""
import sys,json
from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]))
from mc_rl.trunk import trunk_net

def load(split, soil=False):
    imgs=np.load(D/(split+'.npy'))
    if soil and split=='train': imgs=np.concatenate([imgs,np.delete(np.load(D/'soil.npy'),[13,32],axis=0)])
    rect=D/('boxes.txt' if split=='train' else 'validation.txt')
    fg=np.zeros((len(imgs),144,144),np.float32)
    valid=np.ones_like(fg)
    for line in rect.read_text().splitlines():
        row=list(map(int,line.split()))
        i=row[0]
        for x,y,u,v in np.array(row[1:]).reshape(-1,4):
            fg[i,y:v+1,x:u+1]=1
            valid[i,max(0,y-4):v+5,max(0,x-4):u+5]=0
    valid[fg==1]=1
    return (torch.from_numpy(imgs).permute(0,3,1,2).to('cuda')/255.,
            torch.from_numpy(np.stack((fg,valid),axis=1)).cuda())

@torch.no_grad()
def assess(net,images,labels):
    net.eval()
    p=net(images).sigmoid()[:,0]
    prob,idx=p.flatten(1).max(1)
    gt=F.max_pool2d(labels[:,:1],9,1,4)[:,0]
    # Within four 144px annotation pixels of any marked trunk.
    hit=gt[torch.arange(len(p)),(idx//64*4+.5).mul(144/256).long(),(idx%64*4+.5).mul(144/256).long()]>0
    pos=gt.flatten(1).amax(1)>0
    report={'positive':int(pos.sum()),'negative':int((~pos).sum())}
    for th in [.5,.8,.9,.95,.98]:
        detected=prob>th
        report[str(th)]=dict(localized=int((detected&hit).sum()),wrong_target=int((detected&~hit&pos).sum()),false_alarm=int((detected&~pos).sum()))
    return report

if __name__=='__main__':
    torch.manual_seed(811)
    torch.set_num_threads(2)
    soil='--soil' in sys.argv
    count=1400 if soil else 900
    name='soil' if soil else 'initial'
    x,y=load('train',soil)
    test=load('val')
    model=trunk_net().to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,count,eta_min=.00015)
    for step in range(count):
        model.train()
        ids=torch.randint(0,len(x),(16,),device='cuda')
        theta=torch.zeros(16,2,3,device='cuda')
        theta[:,0,0]=theta[:,1,1]=torch.rand(16,device='cuda')*.45+.32
        theta[:,0,0]*=torch.randint(0,2,(16,),device='cuda')*2-1
        theta[:,:,2]=(torch.rand(16,2,device='cuda')*2-1)*(1-theta[:,1,1,None])
        grid=F.affine_grid(theta,(16,3,128,128),align_corners=False)
        rgb=F.grid_sample(x[ids],grid,align_corners=False,padding_mode='border')
        rgb=rgb*(.7+.65*torch.rand(16,1,1,1,device='cuda'))*(.93+.14*torch.rand(16,3,1,1,device='cuda'))
        label,weight=F.grid_sample(y[ids],grid[:,::4,::4],align_corners=False,mode='nearest').unbind(1)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out=model(rgb.contiguous(memory_format=torch.channels_last))[:,0]
            loss=F.binary_cross_entropy_with_logits(out,label,weight=weight*(1+3*label))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if (step+1)%150==0: print(step+1,float(loss),flush=True)
    rep=assess(model,*test)
    print(rep)
    torch.save(model.cpu().state_dict(),D/(name+'_retrained.pt'))
    (D/(name+'_retrained.json')).write_text(json.dumps(rep,indent=2))
