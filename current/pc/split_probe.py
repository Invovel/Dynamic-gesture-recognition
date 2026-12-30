"""Compare the board resize with the teacher resize, on fixed local clips."""
import ctypes
from pathlib import Path
import csv
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def network():
    call=ctypes.CDLL(str(ROOT/'build/split_probe.dll')).probe
    call.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
    call.restype=None
    def one(img,stage):
        assert img.shape==(64,96) and img.dtype==np.uint8
        inp=np.ascontiguousarray(img)
        out=np.empty(29,np.float32)
        call(inp.ctypes.data,out.ctypes.data,stage)
        return out
    return one

def reduced(img,method):
    if method!='box':
        return cv2.resize(img,(96,64),interpolation=cv2.INTER_AREA)
    h,w=img.shape
    ys=np.arange(65)*h//64
    xs=np.arange(97)*w//96
    n=np.outer(np.diff(ys),np.diff(xs))
    integral=cv2.integral(img)[np.ix_(ys,xs)]
    return ((np.diff(np.diff(integral,axis=0),axis=1)+n//2)//n).astype(np.uint8)

def evaluate(gray,net,method):
    img=gray[:,::-1]
    h,w=img.shape
    p=net(reduced(img,method),1)
    xy=p[:28].reshape(14,2)
    origin=(xy.min(0)+xy.max(0))*.125+.5
    a,b=round(.48*w),round(.60*h)
    u,v=np.clip(np.floor((origin-[.24,.30])*[w,h]+.5).astype(int),0,[w-a,h-b])
    q=net(reduced(img[v:v+b,u:u+a],method),2)
    points=(q[:28].reshape(14,2)*.25+.5)*[a,b]+[u,v]
    valid=min(p[28],q[28])>=0 and np.all((points>=0)&(points<=[w,h]))
    return float(p[28]),float(q[28]),int(valid)

def main():
    net=network()
    path=ROOT/'Database/xiao_bench/resize.csv'
    path.parent.mkdir(exist_ok=True,parents=True)
    rows=[]
    for clip in (1,2,3,4,5,20):
        cap=cv2.VideoCapture(str(ROOT/'Database/recordings/raw'/f'P01_S04_L_stream_{clip:04d}.mp4'))
        ids=set(range(33,63))|set(range(127,157)) if clip==20 else set(range(0,598,6))
        for i in range(max(ids)+1):
            if not cap.grab():raise ValueError((clip,i))
            if i not in ids:continue
            img=cap.retrieve()[1]
            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
            qvga=cv2.cvtColor(cv2.resize(img,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            for method in ('box','area','full'):
                a,b,valid=evaluate(gray if method=='full' else qvga,net,method)
                rows.append(dict(clip=clip,frame=i,method=method,locator=a,roi=b,complete=valid))
        cap.release()
        print(clip,[(m,len(z),sum(r['locator']>=0 for r in z),sum(r['complete'] for r in z))
                    for m in ('box','area','full') if (z:=[r for r in rows if r['clip']==clip and r['method']==m])],flush=True)
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
