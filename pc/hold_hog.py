"""Extract inexpensive local edge histograms. Use V3 for localization, never the reference labels."""
from pc.hold_study import ROOT,OUT
import numpy as np
import cv2 as cv
cv.setNumThreads(1)
def hog(img):
    # 64 x 48 local view, 6 unsigned orientation bins, 8 x 8 cells.
    x=img[1:-1,2:]-img[1:-1,:-2]
    y=img[2:,1:-1]-img[:-2,1:-1]
    z=np.floor((np.arctan2(y,x)*6/np.pi+.5)%6).astype(int)%6
    k=(np.arange(48)[:,None]//8*8+np.arange(64)[None,:]//8)*6+z
    h=np.bincount(k.ravel(),weights=np.hypot(x,y).ravel(),minlength=288).reshape(-1,6)
    return np.rint(h*127/np.sqrt(250**2+(h*h).sum(1,keepdims=True))).astype(np.uint8).ravel()
def run():
    result={}
    for k in range(6,14):
        tag=f'D{k:02d}'
        with np.load(OUT/(tag+'.npz')) as f:raw=f['tracks'][0]
        xy=raw[:,:28].reshape(-1,14,2)*.25+.5
        span=np.array([.48,.60])
        start=np.clip((xy.max(1)+xy.min(1))/2-span/2,0,1-span)
        cap=cv.VideoCapture(str(ROOT/f'Database/recordings/raw/P01_S04_L_stream_{k:04d}.mp4'))
        data=[];crops=[]
        for off in start:
            ok,img=cap.read();assert ok
            h,w=img.shape[:2];a,b=np.rint(span*[w,h]).astype(int);u,v=np.rint(off*[w,h]).astype(int)
            crop=cv.resize(img[v:v+b,w-u-a:w-u],(66,50),interpolation=cv.INTER_AREA)[:,::-1]
            data.append(hog(cv.cvtColor(crop,cv.COLOR_BGR2GRAY).astype('float32')))
            crops.append(crop)
        cap.release()
        result[tag]=np.array(data)
        np.savez_compressed(ROOT/'build'/(tag+'_crops.npz'),images=np.array(crops))
        print(tag,len(data))
    np.savez(OUT/'histograms.npz',**result)
if __name__=='__main__':run()
