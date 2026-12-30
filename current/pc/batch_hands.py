"""Run hand estimators offline on a common frame grid. Coordinates in mirror pixels."""
import sys, os, json, time
from pathlib import Path
import numpy as np
import cv2 as cv
from pc.model_paths import model_path, MODELS

ROOT = Path(__file__).resolve().parents[1]
SERIES = os.environ.get('GESTURES_SERIES') == 'S03_S04'
OUT = ROOT/'Database'/('stream_study' if SERIES else 'hand_study')
RAW = ROOT/'Database/recordings/raw'
STEP = 3
cv.setNumThreads(1)

def run(kind, infer,subset=None,variant=''):
    folder = OUT/(kind+variant)
    folder.mkdir(parents=True,exist_ok=True)
    for path in sorted(RAW.glob('P01_S0[34]_*.mp4' if SERIES else 'P01_S0[12]_*.mp4'),reverse=True):
        if subset and path.stem not in subset:continue
        target = folder/(path.stem+'.json')
        if target.exists(): continue
        start=time.monotonic()
        times=json.loads(path.with_suffix('.timing.json').read_text())
        cap=cv.VideoCapture(str(path))
        rows=[]
        n=0
        try:
            while cap.grab():
                i=n
                n+=1
                if i%STEP: continue
                ok,img=cap.retrieve()
                if not ok: raise ValueError(path)
                h,w=img.shape[:2]
                img=cv.flip(cv.resize(img,(800,round(h*800/w)),interpolation=cv.INTER_AREA),1)
                rows.append([i,times[i],infer(img,path.stem,len(rows))])
        finally:
            cap.release()
        if n!=len(times): raise ValueError((path,n,len(times)))
        data=dict(name=path.name, model=MODELS[kind]['sha256'],grid=STEP,
                  size=[800,img.shape[0]],mirror=True,frames=rows)
        target.with_suffix('.tmp').write_text(json.dumps(data,separators=(',',':')),encoding='utf8')
        target.with_suffix('.tmp').replace(target)
        print(kind,path.name,len(rows),sum(bool(r[2]) for r in rows),round(time.monotonic()-start,1),flush=True)

def mediapipe():
    import mediapipe as mp
    vision=mp.tasks.vision
    opts=vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path('mediapipe'))),
        num_hands=2,running_mode=vision.RunningMode.IMAGE)
    with vision.HandLandmarker.create_from_options(opts) as model:
        def predict(img, name, idx):
            h,w=img.shape[:2]
            res=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv.cvtColor(img,cv.COLOR_BGR2RGB)))
            return [dict(side=s[0].category_name[0],score=round(s[0].score,4),
                         pts=[[round(p.x*w,2),round(p.y*h,2),round(p.z*w,3)] for p in hand])
                    for hand,s in zip(res.hand_landmarks,res.handedness)]
        run('mediapipe',predict)

if __name__=='__main__':
    mediapipe()
