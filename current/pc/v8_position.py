"""PC exploration. Separate observation from interpretation. No live I/O or commands."""
from dataclasses import dataclass
from time import perf_counter
if __name__=='__main__':
    import mediapipe  # Initialize the Windows teacher runtime before NumPy/OpenCV.
import numpy as np
from pc.model_paths import model_path


@dataclass
class Observation:
    side_hint: str
    side_score: float
    image: np.ndarray  # 21x3 normalized, original camera axes. z relative to wrist.
    world: np.ndarray  # 21x3 localized hand coordinates, not range to camera


class CameraSide:
    def __init__(self, mode='IMAGE', limit=2):
        import mediapipe as mp
        self.mp = mp
        self.mode = mode
        vision = mp.tasks.vision
        self.net = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path('mediapipe'))),
            num_hands=limit, running_mode=getattr(vision.RunningMode,mode),
            min_hand_detection_confidence=.6, min_hand_presence_confidence=.6))

    def read(self,rgb,ms):
        def xyz(p):
            return np.array([(a.x,a.y,a.z) for a in p],np.float32)
        frame = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
        result = self.net.detect(frame) if self.mode=='IMAGE' else self.net.detect_for_video(frame,ms)
        return [Observation(s[0].category_name,s[0].score,xyz(p),xyz(w))
                for s,p,w in zip(result.handedness,result.hand_landmarks,result.hand_world_landmarks,strict=True)]

    def close(self):
        self.net.close()


def interpret(hands, width, height):
    # Receiver-side measurements, not action labels. Keep the two-hand case separate.
    from pc.palm_reference import orientation
    if len(hands)!=1:
        return dict(state='multiple' if hands else 'missing')
    h=hands[0]
    p=h.image.astype(float)
    p[:,0]=1-p[:,0]
    p*=[width,height,width]
    center=p[[0,5,9,13,17],:2].mean(0)
    scale=max(np.linalg.norm(p[0,:2]-p[9,:2]),np.linalg.norm(p[5,:2]-p[17,:2]),1)
    pair=(p[[8,12],:2].mean(0)-center)/scale
    side=h.side_hint if h.side_score>=.75 else ''
    partial=bool(((h.image[:,:2]<0)|(h.image[:,:2]>1)).any())
    state='partial' if partial else side or 'unknown'
    face=orientation(p,side) if not partial else 'unknown'
    return dict(state=state,face=face,confidence=h.side_score,cx=center[0],cy=center[1],
                scale=scale,pair_x=pair[0],pair_y=pair[1],
                finger_dx=(p[8,0]-p[5,0])/scale,finger_dy=(p[8,1]-p[5,1])/scale,
                tip_span=np.linalg.norm(p[8,:2]-p[12,:2])/scale,
                outer=(np.linalg.norm(p[16]-p[13])+np.linalg.norm(p[20]-p[17]))/(2*scale),
                inner=(np.linalg.norm(p[8]-p[5])+np.linalg.norm(p[12]-p[9]))/(2*scale),
                thumb_gap=np.linalg.norm(p[4]-p[5])/scale)


def replay():
    import cv2 as cv
    from pc.v6_reference import CLIPS,DB,OUT,SPANS
    import csv
    cv.setNumThreads(1)
    dest=DB/'edge_v8_position'
    dest.mkdir(exist_ok=True)
    for k in CLIPS:
        modes={'IMAGE2':CameraSide(),'VIDEO1':CameraSide('VIDEO',1),'VIDEO2':CameraSide('VIDEO',2)}
        cap=cv.VideoCapture(str(DB/'recordings/raw'/f'P01_S04_L_stream_{k:04d}.mp4'))
        labels={i:l for l,spans in SPANS[k].items() for a,b in spans for i in range(a,b+1)}
        rows=[]
        try:
            for i,t in enumerate(np.load(OUT/f'D{k}_time.npy')):
                ok,frame=cap.read()
                if not ok: raise ValueError((k,i))
                rgb=cv.cvtColor(cv.resize(frame,(640,360),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
                order=list(modes)
                for mode in order[i%3:]+order[:i%3]:
                    start=perf_counter()
                    hands=modes[mode].read(rgb,round(t))
                    cost=(perf_counter()-start)*1000
                    rows.append(dict(clip=k,i=i,ms=t,mode=mode,cost=round(cost,3),
                                     label=labels.get(i,''),**interpret(hands,640,360)))
        finally:
            cap.release()
            for m in modes.values():m.close()
        with (dest/f'D{k}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        print(k,len(rows),flush=True)


if __name__=='__main__':
    replay()
