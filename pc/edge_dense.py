"""Reconstruct both integer passes for all S04 frames. No reference point enters inference."""
import torch
import cv2 as cv
import sqlite3,numpy as np
from pc.edge_v4 import OLD,OUT,ROOT
torch.set_num_threads(4)
cv.setNumThreads(1)
from pc.edge_predict import predict

def run_video(path,times):
    cap=cv.VideoCapture(str(path))
    outputs=[]
    for offset in range(0,len(times),120):
        frames=[]
        for _ in times[offset:offset+120]:
            ok,img=cap.read();assert ok
            frames.append(cv.cvtColor(img,cv.COLOR_BGR2GRAY))
        small=np.stack([cv.resize(z,(96,64),interpolation=cv.INTER_AREA)[:,::-1] for z in frames])
        q=predict(small,OLD/'triad')
        xy=q[:,:28].reshape(-1,14,2)/4+.5
        c=(xy.min(1)+xy.max(1))/2
        wh=np.array([frames[0].shape[1],frames[0].shape[0]])
        span=np.array([.48,.6]);size=np.rint(wh*span).astype(int);w,h=size
        top=np.rint(np.clip(c-span/2,0,1-span)*wh).astype(int)
        crops=np.stack([cv.resize(z[y:y+h,wh[0]-x-w:wh[0]-x],(96,64),interpolation=cv.INTER_AREA)[:,::-1] for z,(x,y) in zip(frames,top)])
        r=predict(crops,OUT)
        mapped=((r[:,:28].reshape(-1,14,2)/4+.5)*size+top[:,None,:])/wh
        r[:,:28]=((mapped-.5)*4).reshape(-1,28)
        r[:,28]=np.minimum(r[:,28],q[:,28])
        outputs.append(np.stack((q,r)))
    cap.release()
    both=np.concatenate(outputs,axis=1)
    return both

def run():
    d=sqlite3.connect((OLD.parent/'whitelist/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    raw=ROOT/'Database/recordings/raw'
    result={}
    for clip,name in d.execute("select clip,filename from clips where session='S04' order by clip"):
        times=np.array([x[0] for x in d.execute('select ms from frame_index where clip=? order by frame',(clip,))])
        both=run_video(raw/name,times)
        result[clip]=both;result[clip+'_t']=times
        for layer,base in enumerate([OLD/'triad',OUT]):
            with np.load(OLD/'images.npz') as f:sel=f['clip']==clip
            with np.load(base/'predictions.npz') as f:expected=f['quant'][sel]
            error=np.max(np.abs(both[layer,::3]-expected))
            print(clip,layer,error,flush=True)
            assert error<1e-4
    np.savez(OUT/'s04_dense.npz',**result)
if __name__=='__main__':run()
