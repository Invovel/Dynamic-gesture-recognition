"""Offline V5 bundle adapter. Accepts a local recording and its capture clock only."""
import argparse,json
from pathlib import Path
import torch
from pc.edge_predict import predict
import cv2 as cv
import numpy as np
from pc.v5_filter import signals,Filter
from pc.v5_stream import Stream

def run(video,root):
    torch.set_num_threads(4)
    cv.setNumThreads(1)
    times=json.loads(video.with_suffix('.timing.json').read_text(encoding='utf8'))
    bank=json.loads((root/'s10_bank.json').read_text(encoding='utf8'))
    stream=Stream(Filter(bank['records']),history=True)
    data=[];events=[]
    cap=cv.VideoCapture(str(video))
    try:
        for offset in range(0,len(times),64):
            batch=[]
            for _ in times[offset:offset+64]:
                ok,im=cap.read()
                if not ok:raise ValueError('Short video or invalid timing file')
                batch.append(cv.cvtColor(im,cv.COLOR_BGR2GRAY))
            h,w=batch[0].shape
            small=np.stack([cv.resize(im,(96,64),interpolation=cv.INTER_AREA)[:,::-1] for im in batch])
            loc=predict(small,root/'locator_v3')
            xy=loc[:,:28].reshape(-1,14,2)/4+.5
            center=(xy.max(1)+xy.min(1))/2
            span=np.array([.48,.60])
            top=np.rint(np.clip(center-span/2,0,1-span)*[w,h]).astype(int)
            a,b=np.rint(span*[w,h]).astype(int)
            crops=np.stack([cv.resize(im[y:y+b,w-x-a:w-x],(96,64),interpolation=cv.INTER_AREA)[:,::-1]
                            for im,(x,y) in zip(batch,top)])
            q=predict(crops,root/'slim10')
            assert q.shape==(len(batch),21)
            tips=q[:,:20].reshape(-1,10,2)
            tips[:]=(((tips/4+.5)*[a,b]+top[:,None,:])/[w,h]-.5)*4
            q[:,20]=np.minimum(q[:,20],loc[:,28])
            data.append(q)
            for idx,row in enumerate(signals(q,10),offset):
                label=stream.push(times[idx],row)
                if label:events.append((idx,label))
        if cap.grab():raise ValueError('Unindexed frames')
    finally:
        cap.release()
    return np.concatenate(data),events

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('recording',type=Path)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    q,events=run(args.recording,args.root)
    print(json.dumps(dict(frames=len(q),candidates=events)))
