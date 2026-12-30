"""Two-pass ROI student using frozen V3 predictions, never reference coordinates for cropping."""
import sys,json,sqlite3
from pathlib import Path
import torch
import cv2 as cv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'Database/edge_v1'
OUT=ROOT/'Database/edge_v4'
OUT.mkdir(exist_ok=True)
def prepare():
    cv.setNumThreads(1)
    with np.load(OLD/'images.npz') as f:d=dict(f)
    with np.load(OLD/'triad/predictions.npz') as f:raw=f['quant']
    xy=raw[:,:28].reshape(-1,14,2)/4+.5
    center=(xy.max(1)+xy.min(1))/2
    # Window spans 48% width and 60% height. A fixed window limits scale drift.
    span=np.array([.48,.60])
    start=np.clip(center-span/2,0,1-span)
    rect=np.empty((len(raw),4),np.float32)
    with sqlite3.connect((ROOT/'Database/whitelist/gestures.sqlite').as_uri()+'?mode=ro',uri=True) as con:
        files=dict(con.execute('select clip,filename from clips'))
    for clip in sorted(set(d['clip'])):
        cap=cv.VideoCapture(str(ROOT/'Database/recordings/raw'/files[clip]))
        idx=-1
        for k in np.where(d['clip']==clip)[0]:
            while idx<d['frame'][k]:
                assert cap.grab()
                idx+=1
            ok,img=cap.retrieve();assert ok
            h,w=img.shape[:2]
            u,v=np.rint(start[k]*[w,h]).astype(int)
            a,b=np.rint(span*[w,h]).astype(int)
            roi=img[v:v+b,w-u-a:w-u]
            assert roi.shape[:2]==(b,a)
            d['images'][k]=cv.resize(cv.cvtColor(roi,cv.COLOR_BGR2GRAY),(96,64),interpolation=cv.INTER_AREA)[:,::-1]
            rect[k]=[u/w,v/h,a/w,b/h]
        cap.release()
    d['split'][np.char.startswith(d['clip'],'C_L')&(d['flag']==1)]='train'
    d['target']=(d['target']-rect[:,None,:2])/rect[:,None,2:]
    np.savez(OUT/'roi.npz',**d,rect=rect)
def run():
    import torch
    import torch.nn.functional as F
    import pc.edge_train as net
    net.OUT=OUT;net.TRIAD=True;net.V2=True
    with np.load(OUT/'roi.npz') as f:d=dict(f)
    z=torch.tensor(d['images'][:,None],dtype=torch.float32)
    bg=torch.cat([F.avg_pool2d(a,7,1,3,count_include_pad=False) for a in z.split(128)])
    d['images']=((z-(bg+.5).floor())*2+128).clamp(0,255).byte().numpy()[:,0]
    if '--export' in sys.argv:
        m=net.model();m.load_state_dict(torch.load(OUT/'student.pt',weights_only=True))
    else:m=net.train(d,30)
    net.export(m,d,rect=d['rect'])
if __name__=='__main__':
    if not (OUT/'roi.npz').exists():prepare()
    run()
