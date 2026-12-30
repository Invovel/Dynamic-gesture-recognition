"""Reviewable frame consensus and motion candidates for the first two Gestures sessions."""
from pathlib import Path
from itertools import combinations
import csv, json, warnings, hashlib, os, subprocess
import numpy as np
from pc.teacher import IDS, BASE, ROOT
from pc.model_paths import MODELS

OUT=ROOT/'Database'/('stream_study' if os.environ.get('GESTURES_SERIES')=='S03_S04' else 'hand_study')
RAW=ROOT/'Database/recordings/raw'
FUSED=OUT/'fused'
ENGINES=('mediapipe','rtmpose','yolo')
E=np.array(IDS)
TIPS=[3,6,9]
CORE=[0,4,7,10,12,3,6,9]
NORM=np.array([800.,450.])
# The model labels below are for the mirrored batch inputs, not the raw frames.
# For this camera, subject left in S02 corresponds to model R in mirror pixels.
SIDES={'R':0,'L':1}

def key(name):
    if '_S02_' in name:return 'B'+name[-4:]
    return 'A'+name.split('_')[3]

def write(name,rows,fields=None):
    with (OUT/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def palm(p):
    return max(18.,np.linalg.norm(p[0]-p[9]),np.linalg.norm(p[5]-p[17]))

def match(mp,yo):
    # Only one YOLO detection can support each hand. Check anatomical bases.
    pairs=[]
    for i,a in enumerate(mp):
        p=np.array(a['pts'])[:,:2]
        for j,b in enumerate(yo):
            if b['score']<.35:continue
            q=np.array(b['pts'])[:,:2]
            cost=np.median(np.linalg.norm((p-q)[[0,5,9,13,17]],axis=1))/palm(p)
            if cost<.56:pairs.append((cost,i,j))
    used={}
    for _,i,j in sorted(pairs):
        if i not in used and j not in used.values(): used[i]=j
    return used

def consensus(p,r,y):
    # Euclidean agreement in pixels. Retain the nearest pair or all three.
    scale=palm(p)
    tol=max(6.,scale*.16)
    stack=np.stack([p[E,:2],r[E,:2],y[E,:2]])
    ok=np.all((stack>=0)&(stack<NORM),axis=2)
    ok[1]&=r[E,2]>=.18
    ok[2]&=y[E,2]>=.5
    pairs=[(0,1),(0,2),(1,2)]
    dist=np.array([np.where(ok[i]&ok[j],np.linalg.norm(stack[i]-stack[j],axis=1),np.inf) for i,j in pairs])
    best=dist.argmin(0)
    mask=np.where(dist.min(0)<=tol,np.array([3,5,6])[best],0)
    mask[dist.max(0)<=tol]=7
    use=(mask[None,:]&np.array([[1],[2],[4]]))>0
    xy=np.full((15,2),np.nan)
    xy[:14]=np.where(use[:,:,None],stack,0).sum(0)/np.maximum(1,use.sum(0))[:,None]
    xy[:14][mask==0]=np.nan
    xy[14]=xy[list(BASE)].mean(0)
    return xy,mask,dist,scale

def fuse(path):
    name=path.stem
    data=[json.loads((OUT/k/path.name).read_text()) for k in ENGINES]
    for k,d in zip(ENGINES,data):
        assert d['model']==MODELS[k]['sha256'] and d['mirror'] and d['size']==[800,450]
    frames=data[0]['frames']
    n=len(frames)
    pts=np.full((n,2,15,2),np.nan,np.float32)
    votes=np.zeros((n,2,14),np.uint8)
    mp_score=np.zeros((n,2),np.float32)
    scales=np.full((n,2),np.nan,np.float32)
    delta=np.full((n,2,3,14),np.nan,np.float32)
    seen=np.zeros((n,3),np.uint8)
    for i,(a,b,c) in enumerate(zip(*(d['frames'] for d in data),strict=True)):
        assert a[:2]==b[:2]==c[:2]
        mp,rt,yo=a[2],b[2],c[2]
        assert len(mp)==len(rt)
        seen[i]=[len(mp),len(rt),len(yo)]
        matches=match(mp,yo)
        for k,h in enumerate(mp):
            side=SIDES[h['side']]
            if h['score']<.70 or sum(g['side']==h['side'] for g in mp)!=1:continue
            p,r=np.array(h['pts']),np.array(rt[k]['pts'])
            y=np.array(yo[matches[k]]['pts']) if k in matches else np.full((21,3),np.nan)
            xy,mask,dist,scale=consensus(p,r,y)
            pts[i,side]=xy
            votes[i,side]=mask
            mp_score[i,side]=h['score']
            scales[i,side]=scale
            delta[i,side]=np.where(np.isfinite(dist),dist/scale,np.nan)
    raw_idx=np.array([a[0] for a in frames])
    ms=np.array([a[1] for a in frames])
    # Motion candidates are timed on MP4 playback; preserve separate host read timestamps.
    timing=json.loads((RAW/(name+'.timing.json')).read_text())
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','frame=best_effort_timestamp_time','-of','json',str(RAW/(name+'.mp4'))]))
    times=np.array([float(x['best_effort_timestamp_time']) for x in probe['frames']])
    assert len(times)==len(timing) and np.all(np.diff(times)>0)
    assert np.allclose(np.array(timing)[raw_idx],ms)
    video_ms=(times[raw_idx]-times[0])*1000
    good=np.isfinite(pts[:,:,CORE,:]).all(axis=(2,3))
    strict=good&(votes[:,:,TIPS]==7).all(axis=2)
    np.savez_compressed(FUSED/(name+'.npz'),xy=pts/NORM,source_mask=votes,mp_side_score=mp_score,
        scale_px=scales,errors=delta,detected=seen,frame=raw_idx,capture_ms=ms,video_ms=video_ms,
        usable=good,strict=strict)
    return name

def run():
    FUSED.mkdir(exist_ok=True,parents=True)
    for p in sorted((OUT/'mediapipe').glob('*.json')):
        if not all((OUT/k/p.name).exists() for k in ENGINES):continue
        if not (FUSED/(p.stem+'.npz')).exists():print(fuse(p),flush=True)

if __name__=='__main__':run()
