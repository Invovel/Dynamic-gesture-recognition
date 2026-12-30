"""Single-left, full-frame grayscale student. CPU training and int8 weight/activation export."""
import torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
import numpy as np
import json,sys
OUT=Path(__file__).resolve().parents[1]/'Database/edge_v1'
TRIAD='--triad' in sys.argv
V2='--local' in sys.argv or TRIAD
SRC=OUT
if V2:
    OUT=OUT/('triad' if TRIAD else 'local')
    OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(1729)
def model():
    layers=[]
    for a,b in [(1,8),(8,16),(16,24),(24,32)]:
        layers.extend([nn.Conv2d(a,b,3,2,1,bias=False),nn.BatchNorm2d(b),nn.ReLU()])
    return nn.Sequential(*layers,nn.Flatten(),nn.Linear(32*4*6,64),nn.ReLU(),nn.Linear(64,29))

def train(d,epochs):
    m=model()
    x=torch.tensor(d['images'][:,None],dtype=torch.float32).sub_(128).div_(128)
    y=torch.tensor(d['target'])
    w=torch.tensor(np.where(d['votes']==7,1.,.65),dtype=torch.float32)
    w*=torch.isfinite(y).all(2)
    w[:,[3,6,9]]*=2.0
    y=(y.nan_to_num(.5)-.5)*4
    fg=torch.tensor(d['flag'],dtype=torch.float32)
    ids=torch.from_numpy(np.where(d['split']=='train')[0])
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00015)
    print('train',len(ids),'positive',int(fg[ids].sum()),'parameters',sum(v.numel() for v in m.parameters()))
    for epoch in range(epochs):
        m.train()
        loss_log=[]
        for i in ids[torch.randperm(len(ids))].split(96):
            a=x[i]; b=y[i].clone(); weights=w[i]*fg[i,None]
            # Shift image and points together, mask keypoints that leave the view.
            n=len(i)
            shift=torch.randint(-3,4,(n,2))
            a=F.pad(a,(3,3,3,3),mode='replicate')
            iy=3-shift[:,1,None,None]+torch.arange(64)[None,:,None]
            ix=3-shift[:,0,None,None]+torch.arange(96)[None,None,:]
            a=a[torch.arange(n)[:,None,None],0,iy,ix][:,None]
            b+=4*shift[:,None,:]/torch.tensor([96.,64.])
            weights*=(b.abs()<2).all(-1)
            a=(a*(.82+.36*torch.rand(n,1,1,1))+.24*torch.rand(n,1,1,1)-.12).clamp(-1,1)
            pred=m(a)
            err=F.smooth_l1_loss(pred[:,:28].reshape(n,14,2),b,beta=.10,reduction='none').mean(2)
            pose=(weights*err).sum()/weights.sum().clamp_min(1)
            gate=F.binary_cross_entropy_with_logits(pred[:,28],fg[i])
            loss=pose+.04*gate
            if TRIAD:
                # Penalize errors in thumb-index-middle relation and fingertip-to-root vectors.
                a1=[3,3,6,6,9,3,11,13];a2=[6,9,9,4,7,4,10,12]
                residual=pred[:,:28].reshape(n,14,2)-b
                valid=torch.minimum(weights[:,a1],weights[:,a2])
                diff=residual[:,a1]-residual[:,a2]
                extra=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.065,reduction='none').mean(-1)
                loss=loss+.65*(valid*extra).sum()/valid.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            loss_log.append([pose.item(),gate.item()])
        sched.step()
        print(epoch+1,np.mean(loss_log,axis=0).round(5),flush=True)
        if (epoch+1)%5==0 or epoch+1==epochs:
            torch.save(m.state_dict(),OUT/'student.pt')
    return m.eval()

def layers(m):
    return [torch.nn.utils.fuse_conv_bn_eval(m[k],m[k+1]) for k in range(0,12,3)]+[m[13],m[15]]

@torch.no_grad()
def quantize(m,d):
    net=layers(m.eval())
    ids=np.where(d['split']=='train')[0][::9]
    data=torch.tensor(d['images'][:,None],dtype=torch.float32)-128
    x=data[ids]/128
    q=data
    store={}
    scale=1/128
    for i,layer in enumerate(net):
        conv=i<4
        if i==4:x=x.flatten(1);q=q.flatten(1)
        x=layer(x)
        if i!=5:x=x.relu()
        outscale=float(torch.quantile(x.flatten(),.99995)/127) if i!=5 else 1.
        weight=layer.weight
        ws=weight.flatten(1).abs().amax(1).clamp_min(1e-8)/127
        qw=(weight/ws.reshape(-1,*([1]*(weight.ndim-1)))).round().clamp(-127,127)
        qb=(layer.bias/(scale*ws)).round()
        factor=scale*ws/outscale
        store['w'+str(i)]=qw.numpy().astype('int8')
        store['b'+str(i)]=qb.numpy().astype('int32')
        store['s'+str(i)]=factor.numpy()
        q=torch.cat([F.conv2d(a,qw,qb,2,1) if conv else F.linear(a,qw,qb) for a in q.split(128)])
        q*=factor.reshape(1,-1,1,1) if conv else factor
        if i!=5:q=q.clamp(0,127).add(.5).floor()
        scale=outscale
    fp=torch.cat([m(a/128) for a in data.split(128)]).numpy()
    quant=q.numpy()
    return store,fp,quant

@torch.no_grad()
def export(m,d,rect=None):
    store,fp,quant=quantize(m,d)
    np.savez(OUT/'student_int8.npz',**store)
    if rect is not None:
        np.savez(OUT/'crop_predictions.npz',fp=fp,quant=quant)
        with np.load(SRC/'triad/predictions.npz') as pre:
            for k,out in [('quant',quant),('fp',fp)]:
                xy=out[:,:28].reshape(-1,14,2)
                xy[:]=((xy/4+.5)*rect[:,None,2:]+rect[:,None,:2]-.5)*4
                out[:,28]=np.minimum(out[:,28],pre[k][:,28])
        with np.load(SRC/'images.npz') as orig:d['target']=orig['target']
    np.savez(OUT/'predictions.npz',fp=fp,quant=quant)
    stats={'bytes':sum(v.nbytes for v in store.values()),'mac':sum(store['w'+str(i)].size*([48*32,24*16,12*8,6*4,1,1][i]) for i in range(6))}
    for key in ('train','test'):
        for j in [0,1,-1]:stats[key+str(j)]=int(np.sum((d['split']==key)&(d['flag']==j)))
    for group,subset in [('S03_fit' if V2 else 'S03',np.char.startswith(d['clip'],'C_L')),('S04',np.char.startswith(d['clip'],'D')),('right',d['clip']=='A11'),('both',d['clip']=='B0028')]:
        for name,p in [('fp',fp),('int8',quant)]:
            use=subset&(d['flag']!=-1)
            res=dict(n=int(use.sum()),accepted=int((p[use,28]>=0).sum()))
            if np.any(use&(d['flag']==1)):
                xy=(p[use,:28].reshape(-1,14,2)/4+.5)
                err=np.linalg.norm((xy-d['target'][use])*[800,450],axis=-1)/d['scale'][use,None]
                tip=err[:,[3,6,9]]
                res.update(median=float(np.nanmedian(err)),tip_p50=float(np.median(tip)),tip_p90=float(np.percentile(tip,90)),
                        pck20=float(np.mean(tip<=.2)),three20=float(np.mean((tip<=.2).all(1))))
            stats[group+'_'+name]=res
    print(json.dumps(stats,indent=2))
    (OUT/'vision.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':
    with np.load(SRC/'images.npz') as f:d=dict(f)
    if V2:
        # Local contrast removes the changing room brightness. No teacher crop at inference.
        z=torch.tensor(d['images'][:,None],dtype=torch.float32)
        bg=torch.cat([F.avg_pool2d(a,7,stride=1,padding=3,count_include_pad=False) for a in z.split(128)])
        d['images']=((z-(bg+.5).floor())*2+128).clamp(0,255).byte().numpy()[:,0]
        d['split'][np.char.startswith(d['clip'],'C_L')&(d['flag']==1)]='train'
    if '--export' in sys.argv:
        m=model();m.load_state_dict(torch.load(OUT/'student.pt',map_location='cpu',weights_only=True))
    else:m=train(d,30)
    export(m,d)
