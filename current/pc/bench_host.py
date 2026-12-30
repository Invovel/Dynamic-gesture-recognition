"""Host half of the OV3660 benchmark. Only in-memory images and poses."""
from collections import deque
import time
import mediapipe
import cv2
import numpy as np

from pc.v8_position import CameraSide
from pc.v8_flow import features, profile
from pc.v9_whitelist import active_bank
from pc.v9_compare import Lane
from pc.v9_phase import timing_profiles
from pc.v9_early import EarlyModel
from pc.v9_turn import TurnModel, summarize, describe as turn_features
from pc.v9_turn_train import WEIGHTS
from pc.v9_direction import Model, MODEL, describe, image_points
from pc.v9_trajectory import Sample

def host_votes(track, models):
    direction,axis,early,turn=models
    p=np.array([r[0] for r in track])
    x=describe(image_points(p[[0,2,5]]))
    samples=[r[1] for r in track]
    trace=summarize(samples)
    rotation=255
    if trace:
        label=turn.predict(turn_features(trace,p))[0]
        rotation=['','cw','ccw'].index(label)
    from pc.v9_early import LABELS
    return [int(direction.scores(x).argmax()),int(axis.scores(x).argmax()),
            LABELS.index(early.predict(samples)['label']),rotation]

class Worker:
    def __init__(self,mode):
        self.mode=mode
        self.preview=None
        self.camera=CameraSide('VIDEO',1) if mode=='A' else None
        folder=active_bank(profile())
        self.models=Model(),Model(MODEL.with_name('axis.npz')),EarlyModel(),TurnModel.load(WEIGHTS)
        self.lane=Lane('assist',folder,sampling_seed=3156630170,bridge_turns=True,
                       timing_profiles=timing_profiles(folder.parent),
                       turn_model=self.models[-1],early_model=self.models[2])
        self.track=deque(maxlen=6)

    def process(self,r,data):
        ms=r['stamp']//1000
        info=dict(valid=0,bank=0,votes=0,verify=0,bad=0,nearest='',distance='',result='',model_vote='',bank_ms=0.,
                  decode_ms=0.,hand='',side_score=0.,points=0)
        if self.camera:
            img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if img is None or img.shape!=(240,320,3):
                info['bad']=1
                return info
            roi=img[30:210]
            gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
            r['gray']=gray.mean();r['edge']=np.abs(np.diff(gray.astype(float),axis=1)).mean()
            bigger=cv2.resize(roi,(640,360))
            self.preview=cv2.flip(bigger,1)
            rgb=cv2.cvtColor(bigger,cv2.COLOR_BGR2RGB)
            hands=self.camera.read(rgb,ms)
            if hands:
                info.update(hand=hands[0].side_hint,side_score=hands[0].side_score,points=21)
            event=self.lane.push(r['frame'],ms,hands,time.perf_counter())
            if event:
                info['verify']=int(event['packet']=='VERIFY')
                info['result']=event.get('decision','')
            p=self.lane.points
            if p is None:return info
        else:
            if self.mode in 'DE':
                info['decode_ms']=int.from_bytes(data[-4:],'little')/1000
                data=data[:-4]
            if len(data) not in (84,88) or data[0]!=1 or int.from_bytes(data[1:5],'little')!=r['frame']:
                raise ValueError('invalid point packet')
            pts=np.frombuffer(data[9:84],dtype=[('xy','<u2',2),('q','u1')])
            info['points']=int(pts['q'][:14].sum())
            if not pts['q'].all():
                self.track.clear()
                return info
            p=np.zeros((15,3))
            p[:,:2]=pts['xy']/65535.
            p[14]=p[[0,4,7,10,12]].mean(0)
            # No depth or handedness on this student. Score only, no virtual Left.
            if len(data)==84:
                self.track.append((p,Sample.observe(ms,p,features(p))))
                if len(self.track)==6:
                    info.update(votes=1,model_vote=str(host_votes(self.track,self.models)))
            elif data[84]!=255:
                info.update(votes=1,model_vote=str(list(data[84:])))
        info['valid']=1
        start=time.perf_counter()
        d=self.lane.bank.distances(features(p))
        if d:
            nearest=min(d,key=d.get)
            info.update(bank=1,nearest=nearest,distance=round(d[nearest],4))
        info['bank_ms']=(time.perf_counter()-start)*1000
        return info

    def close(self):
        if self.camera:self.camera.close()
