"""Small ROI heads for the existing V3 locator. Keep S04 out of fitting and calibration."""
from pathlib import Path
import copy,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from pc import edge_train as net
from pc.edge_dense import predict
import cv2 as cv

DB=Path(__file__).resolve().parents[1]/'Database'
V4=DB/'edge_v4'
OUT=DB/'edge_v5'
POINTS={14:list(range(14)),10:[0,1,2,3,4,5,6,8,9,12],9:[0,1,3,4,5,6,8,9,12]}
MP=[0,2,3,4,5,6,8,9,10,12,13,16,17,20]

def data():
    with np.load(V4/'roi.npz') as f:d=dict(f)
    z=torch.tensor(d['images'][:,None],dtype=torch.float32)
    bg=torch.cat([F.avg_pool2d(a,7,1,3,count_include_pad=False) for a in z.split(128)])
    d['images']=((z-(bg+.5).floor())*2+128).clamp(0,255).byte().numpy()[:,0]
    return d

def fit(base,encoded,d,pts):
    # Equal seed, train split and capacity for all point sets.
    torch.manual_seed(263)
    m=copy.deepcopy(base)
    m[13]=nn.Linear(768,32)
    m[15]=nn.Linear(32,len(pts)*2+1)
    head=m[13:]
    opt=torch.optim.AdamW(head.parameters(),lr=.003)
    steps=42
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00012)
    ids=torch.tensor(np.flatnonzero(d['split']=='train'))
    assert not any(s.startswith('D') for s in d['clip'][ids.numpy()])
    truth=torch.tensor(d['target'][:,pts])
    mask=torch.isfinite(truth).all(-1)&(truth>=0).all(-1)&(truth<=1).all(-1)
    y=(truth.nan_to_num(.5)-.5)*4
    flag=torch.tensor(d['flag'],dtype=torch.float32)
    weights=mask.float()*flag[:,None]*torch.tensor(np.where(d['votes'][:,pts]==7,1.,.65),dtype=torch.float32)
    tips=[pts.index(j) for j in [3,6,9]]
    weights[:,tips]*=2
    with torch.no_grad():
        teacher=base[13:](encoded)
        soft=teacher[:,:28].reshape(-1,14,2)[:,pts]
    for ep in range(steps):
        for ix in ids[torch.randperm(len(ids))].split(128):
            z=head(encoded[ix])
            xy=z[:,:-1].reshape(len(ix),len(pts),2)
            w=weights[ix]
            def err(r):return F.smooth_l1_loss(r,torch.zeros_like(r),beta=.1,reduction='none').mean(-1)
            delta=xy-y[ix]
            loss=((.72*err(delta)+.28*err(xy-soft[ix]))*w).sum()/w.sum().clamp_min(1)
            a,b=tips,[tips[1],tips[2],tips[0]]
            valid=torch.minimum(w[:,a],w[:,b])
            rel=(valid*err(delta[:,a]-delta[:,b])).sum()/valid.sum().clamp_min(1)
            gate=F.binary_cross_entropy_with_logits(z[:,-1],flag[ix])
            loss=loss+.24*rel+.04*gate
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return m.eval()

def metrics(q,pts,d,store):
    with np.load(DB/'edge_v1/images.npz') as orig:
        xy=q[:,:-1].reshape(len(q),-1,2)/4+.5
        target=orig['target'][:,[3,6,9]]
    s=np.char.startswith(d['clip'],'D')&(d['flag']==1)
    tip=xy[:,[pts.index(j) for j in [3,6,9]]]
    err=np.linalg.norm((tip[s]-target[s])*[800,450],axis=-1)/d['scale'][s,None]
    good=(err<=.20).all(1)
    neg=(d['split']=='test')&(d['flag']==0)
    return dict(weights=sum(x.nbytes for x in store.values()),
        mac=sum(store[f'w{i}'].size*n for i,n in enumerate([1536,384,96,24,1,1])),
        reference=int(s.sum()),passed=int(good.sum()),gated_pass=int((good&(q[s,-1]>=0)).sum()),
        neg=int(neg.sum()),neg_accept=int((q[neg,-1]>=0).sum()),median=float(np.median(err)))

def fit_all():
    OUT.mkdir(exist_ok=True)
    d=data()
    base=net.model()
    base.load_state_dict(torch.load(V4/'student.pt',weights_only=True,map_location='cpu'))
    base.eval()
    with torch.no_grad():
        encoded=torch.cat([base[:13](z) for z in ((torch.tensor(d['images'][:,None]).float()-128)/128).split(128)])
    with np.load(DB/'edge_v1/triad/predictions.npz') as f:loc=f['quant'][:,-1]
    with np.load(V4/'student_int8.npz') as store,np.load(V4/'predictions.npz') as f:
        stats={'v4':metrics(f['quant'],POINTS[14],d,store)}
    for n,pts in POINTS.items():
        dst=OUT/f'p{n}'
        dst.mkdir(exist_ok=True)
        m=fit(base,encoded,d,pts)
        store,_,q=net.quantize(m,d)
        torch.save(m.state_dict(),dst/'student.pt')
        np.savez(dst/'student_int8.npz',**store)
        (dst/'layout.json').write_text(json.dumps(dict(mediapipe_ids=[MP[i] for i in pts],
            hidden=32,point_indices=pts,center_from=[pts.index(i) for i in [0,4,12]],
            output='xy pairs (divide by 4 and add 0.5 in ROI), then presence logit')),encoding='utf8')
        r=d['rect']
        xy=q[:,:-1].reshape(-1,n,2)
        xy[:]=((xy/4+.5)*r[:,None,2:]+r[:,None,:2]-.5)*4
        q[:,-1]=np.minimum(q[:,-1],loc)
        np.savez(dst/'predictions.npz',quant=q)
        stats[str(n)]=metrics(q,pts,d,store)
        print(n,stats[str(n)],flush=True)
    (OUT/'vision.json').write_text(json.dumps(stats,indent=2))

def infer(k):
    name=f'D{k:02d}'
    with np.load(DB/'hold_study'/(name+'.npz')) as f:
        q,ref=f['tracks']
        t=f['capture_ms']
    center=q[:,:28].reshape(-1,14,2)/4+.5
    start=np.clip((center.min(1)+center.max(1))/2-[.24,.30],0,[.52,.40])
    cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
    crops=[]
    for off in start:
        ok,img=cap.read()
        assert ok
        h,w=img.shape[:2]
        wh=np.array([w,h])
        x,y=np.rint(off*wh).astype(int)
        a,b=np.rint(np.array([.48,.60])*wh).astype(int)
        image=cv.cvtColor(img[y:y+b,w-x-a:w-x],cv.COLOR_BGR2GRAY)
        crops.append(cv.resize(image,(96,64),interpolation=cv.INTER_AREA)[:,::-1])
    cap.release()
    data={'t':t}
    for n,folder in [('v4',V4)]+[(str(n),OUT/f'p{n}') for n in POINTS]:
        raw=predict(np.stack(crops),folder)
        xy=raw[:,:-1].reshape(len(t),-1,2)
        xy[:]=(((xy/4+.5)*[a,b]+np.rint(start*wh)[:,None,:])/wh-.5)*4
        raw[:,-1]=np.minimum(raw[:,-1],q[:,-1])
        if n=='v4':
            assert np.allclose(raw,ref,atol=1.e-4),np.abs(raw-ref).max()
        data[n]=raw
    np.savez(OUT/(name+'.npz'),**data)
    print(name,len(t),flush=True)

if __name__=='__main__':
    fit_all()
    for k in [14,15,16,17,*range(6,14)]:infer(k)
