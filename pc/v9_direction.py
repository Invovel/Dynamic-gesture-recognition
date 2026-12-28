"""Temporal four-way motion classifier. Inference only needs NumPy and compact poses."""
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Database'/'v9'
MODEL=ROOT/'Models'/'v9'/'direction.npz'
LABELS=('right','left','raised','lowered','other')
# wrist, four MCPs, index and middle tips, ring and little tips
KEEP=[0,4,7,10,12,6,9,11,13]
SHREC=[0,6,10,14,18,9,13,17,21]


def image_points(p):
    return np.asarray(p)[...,KEEP,:2]*[640.,360.]


def describe(p):
    """p shape (...,3,9,2) in mirrored operator axes, equal spatial units for x and y."""
    norm=lambda x:np.linalg.norm(x,axis=-1)
    base=p[...,:5,:]
    center=base.mean(axis=-2)
    size=np.maximum(norm(base[...,0,:]-base[...,2,:]),norm(base[...,1,:]-base[...,4,:]))
    scale=np.maximum(np.median(size,axis=-1),1e-6)[...,None,None]
    tips=p[...,5:,:]
    index=tips[...,0,:]
    pair=tips[...,:2,:].mean(-2)
    outer=tips[...,2:,:].mean(-2)
    ext=norm(tips-base[...,1:,:])/scale
    # Retain the early and cumulative displacements, distinguishing translation from wrist flexion.
    parts=[]
    for track in (center,index,pair,pair-center,outer-center):
        delta=(track[...,1:,:]-track[...,:1,:])/scale
        parts.extend([delta[...,0,:],delta[...,1,:]])
    # Per-frame rescaling protects against foreshortening during a turn.
    relative=(pair-center)/np.maximum(size[...,None],1e-6)
    dp=parts[1]
    df=relative[...,-1,:]-relative[...,0,:]
    palm=norm(dp)
    finger=norm(df)
    dominant=np.where((palm>=.56*finger)[...,None],dp,df)
    def unit(vec):
        return vec/np.maximum(norm(vec)[...,None],.15)
    parts.extend([unit(dominant),unit(dp),unit(df)])
    m=base[...,1,:]-base[...,0,:]
    n=base[...,4,:]-base[...,0,:]
    face=(m[...,0]*n[...,1]-m[...,1]*n[...,0])/np.maximum(size**2,1e-8)
    surface=np.stack([face[...,0]*face[...,-1],np.ptp(face,axis=-1),
                      np.abs(face[...,0]),np.abs(face[...,-1]),
                      np.minimum(palm*2,1),np.minimum(finger*2,1)],axis=-1)
    strength=np.maximum(palm,finger)
    for i in range(10):
        parts[i]=parts[i]/np.maximum(strength[...,None],.25)
    parts.append(surface)
    change=ext[...,-1,:]-ext[...,0,:]
    parts.extend([change,ext[...,-1,:]])
    return np.clip(np.concatenate(parts,axis=-1),-5,5).astype(np.float32)


def triplet(x,public=False):
    # Offline segmented benchmarks. SHREC includes a return stroke.
    if len(x)<3:return None
    if public:
        x=x[:max(3,round(.8*len(x)))]
        center=x[:,:5].mean(1)
        extent=np.linalg.norm(center-center[0],axis=1)+.25*np.linalg.norm(x[:,5]-x[0,5],axis=1)
        end=max(2,int(np.argmax(extent)))
    else:end=len(x)-1
    return x[[0,end//2,end]]


def flip_features(x,axis):
    z=x.copy()
    z[...,axis:26:2]*=-1
    return z


class Model:
    def __init__(self,path=MODEL):
        with np.load(path,allow_pickle=False) as z:
            self.labels=tuple(z['labels'])
            if self.labels not in (LABELS,LABELS[:4]):raise ValueError('bad vocabulary')
            self.w,self.b,self.v,self.a=(z[k] for k in ('w','b','v','a'))
        self.nbytes=sum(x.nbytes for x in (self.w,self.b,self.v,self.a))

    def scores(self,x):
        # Symmetrize x/y signs separately to remove directional preference.
        x=np.asarray(x,dtype=np.float32)
        h=flip_features(x,0)
        v=flip_features(x,1)
        stacked=np.stack([x,h,v,flip_features(h,1)])
        logits=np.tanh(stacked@self.w+self.b)@self.v+self.a
        if len(self.labels)==4:
            logits=np.pad(logits,[(0,0)]*(logits.ndim-1)+[(0,1)],constant_values=-1e6)
        l=(logits[0]+logits[1][...,[1,0,2,3,4]]+logits[2][...,[0,1,3,2,4]]+
           logits[3][...,[1,0,3,2,4]])*.25
        e=np.exp(l-l.max(axis=-1,keepdims=True))
        return e/e.sum(axis=-1,keepdims=True)

    def decide(self,x,minimum=.60):
        score=self.scores(x)
        j=int(np.argmax(score))
        return (LABELS[j] if score[j]>=minimum else 'other'),float(score[j])
