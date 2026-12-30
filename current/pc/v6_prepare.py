"""Prepare independent board-A images and clocks from the archived fixed workstation videos."""
from pc.v6_reference import CLIPS,OUT,DB
import cv2 as cv
import json,numpy as np
def prepare():
    OUT.mkdir(exist_ok=True)
    cv.setNumThreads(1)
    for k in CLIPS:
        file=DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'
        times=np.asarray(json.loads(file.with_suffix('.timing.json').read_text()))
        cap=cv.VideoCapture(str(file))
        frames=[]
        for _ in times:
            ok,im=cap.read()
            assert ok
            frames.append(cv.flip(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(112,72),interpolation=cv.INTER_AREA),1)[:,8:96].copy())
        assert not cap.grab() and (np.diff(times)>0).all()
        cap.release()
        np.save(OUT/f'D{k}_input.npy',np.stack(frames))
        np.save(OUT/f'D{k}_time.npy',times)
if __name__=='__main__':prepare()
