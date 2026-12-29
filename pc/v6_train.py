"""XIAO-side development student. Frozen operator-side crop, no direction or clock inputs."""
import torch,sqlite3,json
from torch import nn
import torch.nn.functional as F
import numpy as np
from pc.v6_reference import CLIPS,POSES,SPANS,OUT,DB
from pc.teacher import IDS
torch.set_num_threads(4)

def inputs():
    db=sqlite3.connect((DB/'recordings/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    data=[]
    for k in CLIPS:
        im=np.load(OUT/f'D{k}_input.npy')
        idx,n=db.execute('select id,n from clips where filename=?',(f'P01_S04_L_stream_{k:04d}.mp4',)).fetchone()
        assert n==len(im)
        target=np.full((n,14,2),np.nan,np.float32)
        seen=set()
        for i,side,score,xyz in db.execute('select idx,side,side_score,xyz21 from hand_predictions where clip=?',(idx,)):
            if i in seen:
                target[i]=np.nan
                continue
            seen.add(i)
            if side!='L' or score<.75:continue
            xy=np.array(json.loads(xyz))[list(IDS),:2]
            xy[:,0]=1-xy[:,0]
            target[i]=xy
        labels=np.full(n,-1)
        for pose,spans in SPANS[k].items():
            for a,b in spans:
                assert (labels[a:b+1]==-1).all() and b<n
                labels[a:b+1]=POSES.index(pose)
        data.append((im,target,labels,np.full(n,k)))
    db.close()
    return [torch.from_numpy(np.concatenate(group)) for group in zip(*data)]

def model():
    return nn.Sequential(nn.Conv2d(2,12,5,2,2,bias=False),nn.BatchNorm2d(12),nn.ReLU(),
        nn.Conv2d(12,24,3,2,1,bias=False),nn.BatchNorm2d(24),nn.ReLU(),
        nn.Conv2d(24,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
        nn.Conv2d(32,48,3,2,1,bias=False),nn.BatchNorm2d(48),nn.ReLU(),
        nn.Flatten(),nn.Linear(48*5*6,96),nn.ReLU(),nn.Linear(96,28+len(POSES)))

def run():
    x,y,labels,clips=inputs()
    x=x[:,None].float()/255.
    bg=torch.cat([F.avg_pool2d(block,7,1,3,count_include_pad=False) for block in x.split(64)])
    x=torch.cat([(x-.5)*2,((x-bg)*5).clamp(-1,1)],1)
    valid=torch.isfinite(y).all(-1)&(y>=0).all(-1)&(y<=1).all(-1)
    y=(y.nan_to_num(.5)-.5)*4
    for test in (*CLIPS,0):
        torch.manual_seed(2817)
        net=model()
        ix=torch.where(clips!=test)[0]
        assert test not in clips[ix].tolist()
        counts=torch.bincount(labels[ix].clamp_min(0),minlength=len(POSES))
        w=(counts.float().clamp_min(12).rsqrt()*9).clamp(.35,3)
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,20,eta_min=.0001)
        for epoch in range(20):
            net.train()
            for i in ix[torch.randperm(len(ix))].split(80):
                n=len(i); shifts=torch.randint(-4,5,(n,2))
                block=F.pad(x[i],(4,4,4,4),mode='replicate')
                xx=4-shifts[:,0,None,None]+torch.arange(88)[None,None,:]
                yy=4-shifts[:,1,None,None]+torch.arange(72)[None,:,None]
                aug=block[torch.arange(n)[:,None,None],:,yy,xx].permute(0,3,1,2)
                aug=aug*(.8+.4*torch.rand(n,1,1,1))
                aug[:,0]+=.28*torch.rand(n,1,1)-.14
                t=y[i]+4*shifts[:,None,:]/torch.tensor([112.,72.])
                out=net(aug)
                reg=F.smooth_l1_loss(out[:,:28].view(n,14,2),t,beta=.08,reduction='none').mean(-1)
                wt=(valid[i]&(t.abs()<2).all(-1)).float()
                wt[:,[3,6,9]]*=2
                ce=F.cross_entropy(out[:,28:],labels[i],weight=w,ignore_index=-1)
                loss=(reg*wt).sum()/wt.sum().clamp_min(1)+.085*ce
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pred=torch.cat([net(batch) for batch in x.split(96)])
        torch.save(net.state_dict(),OUT/f'vision_{test}.pt')
        np.savez(OUT/f'fold_{test}.npz',clip=clips.numpy(),poses=labels.numpy(),
             ref=(y/4+.5).numpy(),valid=valid.numpy(),xy=(pred[:,:28].view(-1,14,2)/4+.5).numpy(),
             scores=pred[:,28:].softmax(1).numpy())
        mask=((clips==test) if test else (clips>0))&(labels>=0)
        print(test,'n',int(mask.sum()),'agreement',float((pred[mask,28:].argmax(1)==labels[mask]).float().mean()),flush=True)
if __name__=='__main__':run()
