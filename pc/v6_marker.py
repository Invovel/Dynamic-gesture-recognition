"""Dedicated open-palm wakeup training. S04 previous clips provide auxiliary examples only."""
import torch,json,sqlite3
from torch import nn
from torch.nn import functional as F
import cv2 as cv
import numpy as np
from pc.v6_reference import DB,OUT,SPANS,CLIPS
torch.set_num_threads(4)
cv.setNumThreads(1)

def aux():
    path=OUT/'auxiliary.npz'
    if path.exists():
        with np.load(path) as z:return z['imgs'],z['y']
    d=sqlite3.connect((DB/'hold_study/hold.sqlite').as_uri()+'?mode=ro',uri=True)
    imgs=[];labels=[]
    for k in range(6,14):
        targets={}
        for a,b,p,direction in d.execute("select start_frame,end_frame,pose,axis from poses where clip=? and span_ms>=300",(f'D{k}',)):
            if p not in ('pair','triple','fist','open') or (p=='open' and direction!='上'):continue
            if p=='fist' and k not in [6,7,8,9]:continue
            for i in range(a+3,b-2,5):
                targets[i]={'open':1,'fist':2}.get(p,0)
        if not targets:continue
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        for i in range(max(targets)+1):
            assert cap.grab()
            if i not in targets:continue
            ok,img=cap.retrieve()
            assert ok
            img=cv.flip(cv.resize(cv.cvtColor(img,cv.COLOR_BGR2GRAY),(112,72),interpolation=cv.INTER_AREA),1)
            imgs.append(img[:,8:96].copy());labels.append(targets[i])
        cap.release()
    d.close()
    np.savez(path,imgs=imgs,y=labels)
    return np.array(imgs),np.array(labels)

def model():
    return nn.Sequential(nn.Conv2d(2,12,3,2,1,bias=False),nn.BatchNorm2d(12),nn.ReLU(),
                         nn.Conv2d(12,24,3,2,1,bias=False),nn.BatchNorm2d(24),nn.ReLU(),
                         nn.Conv2d(24,32,3,2,1,bias=False),nn.BatchNorm2d(32),nn.ReLU(),
                         nn.Flatten(),nn.Linear(960,32),nn.ReLU(),nn.Linear(32,3))

def extra():
    path=OUT/'extra.npz'
    if path.exists():
        with np.load(path) as z:return z['imgs'],z['y']
    # Separate closed fists from two fingers pointing down in the previous batch.
    reviewed={
        14:([(30,52),(193,213),(342,357),(486,499)],[(0,22),(174,183),(318,332),(469,477)],[(94,160),(274,302),(412,450),(541,595)]),
        15:([(0,22),(80,90),(166,175),(260,270),(345,354),(434,444)],[(64,70)],[(128,144),(225,241),(300,323),(388,409),(482,507)]),
        16:([(17,24),(56,72),(222,234),(338,347)],[(2,11),(34,47),(182,214),(245,256),(315,328),(358,369),(437,452),(470,483),(545,552)],[(119,173),(269,301),(383,421),(497,534)]),
        17:([(58,62),(343,348)],[(4,17),(40,54),(70,79),(324,335),(357,367),(563,581)],[(375,387),(417,421),(450,460),(485,497),(529,538),(592,599)])}
    imgs=[];labels=[]
    for k,groups in reviewed.items():
        keys={i:y for y,ranges in zip([1,2,0],groups) for a,b in ranges for i in range(a,b+1,2)}
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        for i in range(max(keys)+1):
            assert cap.grab()
            if i in keys:
                ok,im=cap.retrieve()
                assert ok
                imgs.append(cv.flip(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(112,72),interpolation=cv.INTER_AREA),1)[:,8:96].copy())
                labels.append(keys[i])
        cap.release()
    np.savez(path,imgs=imgs,y=labels)
    return np.array(imgs),np.array(labels)

def prepare(extended=False):
    ai,al=aux()
    if extended:
        bx,by=extra()
        ai=np.concatenate([ai,bx]);al=np.concatenate([al,by])
    imgs=[ai];ys=[al];clips=[np.zeros(len(ai),int)]
    for k in CLIPS:
        im=np.load(OUT/f'D{k}_input.npy')
        y=np.zeros(len(im),int)
        for p,c in [('open',1),('closed',2)]:
            for a,b in SPANS[k].get(p,()):
                y[max(0,a-2):a]=-1;y[b+1:b+3]=-1;y[a:b+1]=c
        imgs.append(im);ys.append(y);clips.append(np.full(len(im),k))
    x=F.avg_pool2d(torch.tensor(np.concatenate(imgs))[:,None].float()/255,2)
    bg=F.avg_pool2d(x,5,1,2,count_include_pad=False)
    x=torch.cat([(x-.5)*2,((x-bg)*5).clamp(-1,1)],1)
    return x,torch.tensor(np.concatenate(ys)),torch.tensor(np.concatenate(clips))

def train(extended=False):
    x,y,clip=prepare(extended)
    prefix='enhanced' if extended else 'marker'
    for test in (*CLIPS,0):
        torch.manual_seed(1901)
        net=model()
        ix=torch.where((y>=0)&((clip!=test) if test else (clip>=0)))[0]
        opt=torch.optim.AdamW(net.parameters(),lr=.003)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,22,eta_min=.0001)
        cw=torch.tensor([1.,1.,2.4])
        for epoch in range(22):
            for i in ix[torch.randperm(len(ix))].split(96):
                n=len(i);u=F.pad(x[i],(3,3,3,3),mode='replicate')
                xx=torch.randint(0,7,(n,1,1))+torch.arange(44)[None,None,:]
                yy=torch.randint(0,7,(n,1,1))+torch.arange(36)[None,:,None]
                inp=u[torch.arange(n)[:,None,None],:,yy,xx].permute(0,3,1,2)
                inp*=.75+.5*torch.rand(n,1,1,1)
                inp[:,0]+=.3*torch.rand(n,1,1)-.15
                scores=net(inp)
                loss=F.cross_entropy(scores,y[i],weight=cw)
                opt.zero_grad(set_to_none=True)
                loss.backward();opt.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            scores=torch.cat([net(z).softmax(1) for z in x.split(96)])
        mask=(clip==test)&(y>=0)
        print(test,len(ix),int(mask.sum()),float((scores[mask].argmax(1)==y[mask]).float().mean()),flush=True)
        np.savez(OUT/f'{prefix}_{test}.npz',scores=scores.numpy(),clip=clip.numpy(),y=y.numpy())
        torch.save(net.state_dict(),OUT/f'{prefix}_{test}.pt')
if __name__=='__main__':
    import sys
    train('--extended' in sys.argv)
