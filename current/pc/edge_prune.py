"""Calibrate structured head pruning on S01-S03 only, then measure output drift."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from pc.edge_v5 import DB,V4,OUT,POINTS,MP,data,metrics
from pc.edge_dense import predict
import cv2 as cv

def hidden(images,weights):
    tensors={k:torch.tensor(v,dtype=torch.float32) for k,v in weights.items()}
    active=torch.zeros(64,dtype=torch.bool)
    for q in (torch.tensor(images[:,None],dtype=torch.float32)-128).split(128):
        for i in range(5):
            w,b,s=[tensors[k+str(i)] for k in 'wbs']
            q=F.conv2d(q,w,b,2,1)*s[None,:,None,None] if i<4 else F.linear(q.flatten(1),w,b)*s
            q=q.clamp(0,127).add(.5).floor()
        active|=(q>0).any(0)
    return np.flatnonzero(active.numpy())

def select(pts):
    return [2*j+h for j in pts for h in [0,1]]+[28]

def compact(weights,keep,pts):
    slim=weights.copy()
    for k in 'wbs':
        slim[k+'4']=weights[k+'4'][keep]
        slim[k+'5']=weights[k+'5'][select(pts)]
    slim['w5']=slim['w5'][:,keep]
    return slim

def remap(q,r,loc):
    xy=q[:,:-1].reshape(len(q),-1,2)
    xy[:]=((xy/4+.5)*r[:,None,2:]+r[:,None,:2]-.5)*4
    q[:,-1]=np.minimum(q[:,-1],loc)
    return q

def run():
    d=data()
    with np.load(V4/'student_int8.npz') as f:params=dict(f)
    keep=hidden(d['images'][d['split']=='train'],params)
    print('retained',keep,flush=True)
    stats={}
    with np.load(V4/'roi.npz') as f:ims=f['images']
    with np.load(DB/'edge_v1/triad/predictions.npz') as f:loc=f['quant'][:,-1]
    with np.load(V4/'predictions.npz') as f:reference=f['quant']
    for n,pts in POINTS.items():
        folder=OUT/f'slim{n}'
        folder.mkdir(exist_ok=True)
        weights=compact(params,keep,pts)
        np.savez(folder/'student_int8.npz',**weights)
        (folder/'layout.json').write_text(json.dumps(dict(mediapipe_ids=[MP[i] for i in pts],
                hidden=len(keep),retained=keep.tolist(),point_indices=pts,
                center_from=[pts.index(i) for i in [0,4,12]],output='ROI xy/4+0.5, then presence logit')))
        q=remap(predict(ims,folder),d['rect'],loc)
        np.savez(folder/'predictions.npz',quant=q)
        stats[n]=metrics(q,pts,d,weights)
        delta=abs(q-reference[:,select(pts)]).max(1)
        stats[n].update(frames=len(delta),changed=int((delta>1e-5).sum()),max_delta=float(delta.max()))
        print(n,stats[n],flush=True)
    # All three heads differ only by row selection, use the superset for dense replay.
    for k in range(6,18):
        tag=f'D{k:02d}'
        with np.load(DB/'hold_study'/(tag+'.npz')) as f:q,ref=f['tracks']
        xy=q[:,:28].reshape(-1,14,2)/4+.5
        start=np.clip((xy.min(1)+xy.max(1))/2-[.24,.30],0,[.52,.40])
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        crops=[];rect=[]
        for off in start:
            ok,img=cap.read()
            assert ok
            h,w=img.shape[:2]
            x,y=np.rint(off*[w,h]).astype(int)
            a,b=np.rint([w*.48,h*.60]).astype(int)
            rect.append([x/w,y/h,a/w,b/h])
            roi=cv.cvtColor(img[y:y+b,w-x-a:w-x],cv.COLOR_BGR2GRAY)
            crops.append(cv.resize(roi,(96,64),interpolation=cv.INTER_AREA)[:,::-1])
        cap.release()
        pred=remap(predict(np.stack(crops),OUT/'slim14'),np.array(rect),q[:,-1])
        np.savez(OUT/(tag+'_slim.npz'),quant=pred)
        for n,pts in POINTS.items():
            delta=abs(pred-ref)[:,select(pts)].max(1)
            stats[n]['frames']+=len(delta)
            stats[n]['changed']+=int((delta>1e-5).sum())
            stats[n]['max_delta']=max(stats[n]['max_delta'],float(delta.max()))
        print(tag,stats[10],flush=True)
    (OUT/'slim.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':run()
