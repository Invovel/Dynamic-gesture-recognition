"""Collect camera observations from archived clips only. Labels never enter inference."""
import mediapipe
import cv2 as cv
import numpy as np
from time import perf_counter
from pc.v8_position import CameraSide
from pc.v6_reference import DB,CLIPS,OUT

def run():
    dest=DB/'v8'
    dest.mkdir(exist_ok=True)
    for k in CLIPS:
        t=np.load(OUT/f'D{k}_time.npy')
        cam=CameraSide('VIDEO',1)
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        points=np.full((len(t),21,3),np.nan,np.float32)
        side=np.zeros(len(t))
        elapsed=np.zeros(len(t))
        try:
            for i,ms in enumerate(t):
                ok,frame=cap.read()
                if not ok: raise ValueError((k,i))
                rgb=cv.cvtColor(cv.resize(frame,(640,360),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
                start=perf_counter()
                result=cam.read(rgb,round(ms))
                elapsed[i]=(perf_counter()-start)*1000
                if result:
                    obs=result[0]
                    points[i]=obs.image
                    points[i,:,0]=1-obs.image[:,0]
                    side[i]=obs.side_score*(1 if obs.side_hint=='Left' else -1)
        finally:
            cam.close()
            cap.release()
        np.savez(dest/f'D{k}.npz',points=points,side=side,ms=t,cost=elapsed)
        print(k,len(t),np.percentile(elapsed,[50,95,100]))

if __name__=='__main__':
    run()
