"""Causal preview control on XIAO and single-use review on the receiving board."""
import numpy as np
from pc.palm_trigger import decode, features, POSES, pack


def stop_packet(i,ms):
    # The control packet carries no measured landmarks. Type 3 always takes priority.
    return pack(i,ms,np.zeros((14,2)),np.zeros(len(POSES)),0,0,3)


def thumbnail(gray):
    return gray.reshape(36,2,44,2).sum((1,3),dtype=np.int16)//4


def motion(prev,cur):
    return 0. if prev is None else float(np.maximum(np.abs(cur-prev)-5,0).mean())


def combine(pose,coarse):
    # The auxiliary head specializes in the ambiguous right / palm-flip pair.
    out = pose.copy()
    total = pose[5]+pose[6]
    aux = coarse[5]+coarse[6]
    if total>=.5 and aux>=.5:
        out[5:7] = total*coarse[5:7]/aux
    return out


class Capture:
    def __init__(self, fixed=None):
        self.fixed = fixed
        self.seq = self.time = -1
        self.reset()

    def reset(self):
        self.rise = self.low = self.fists = 0
        self.still = 0
        self.released = False
        self.armed = self.locked = False
        self.peak = 0.
        self.first = self.departure = None

    def push(self,i,ms,op,cl,delta,present=True):
        if ms<=self.time or i<=self.seq:
            return ''
        gap = self.seq>=0 and (i!=self.seq+1 or ms-self.time>=120)
        self.seq,self.time = i,ms
        if not present or gap:
            self.reset()
            return 'stop'
        self.fists = self.fists+1 if cl>=.45 else 0
        self.still = self.still+1 if delta<.5 else 0
        if cl>=.85 or (cl>=.8 and delta<.5) or (self.fists>=2 and self.still>=2):
            new = not self.locked
            self.reset()
            self.locked = True
            return 'cancel' if new else ''
        self.rise = self.rise+1 if op>=.70 else 0
        if self.rise==3 and (not self.armed or self.released):
            self.first = i-2
            self.armed = True
            self.locked = False
            self.released = False
            self.peak = 0.
            self.low = 0
            return 'wake'
        if not self.armed or i-self.first<4:
            return ''
        if op>=(.35 if self.low<4 else .50):
            self.low = 0
            self.peak = 0.
            return ''
        if self.low==0:
            self.departure = i
            self.start_ms = ms
            self.energy = 0.
        self.low += 1
        self.energy += delta
        if self.low>=4:
            self.released = True
        self.peak = max(self.peak,delta)
        age = ms-self.start_ms
        if self.fixed is None:
            if self.low==6:
                self.slow = self.energy<4.5
            ready = self.low>=10 and age>=240 and (not self.slow or op>=.35)
            due = age>=380 or ready
        else:
            due = self.low>self.fixed
        if due:
            self.armed = False
            return 'verify' if self.peak>=.5 and op<.35 else 'stop'
        return ''


class Review:
    def __init__(self,bank):
        self.bank = bank
        self.seq = self.time = -1
        self.origin = None
        self.trace = {}

    def push(self,packet,now):
        i,t,xy,s,kind,op,cl = decode(packet)
        self.trace = {'age':now-t, 'reason':'stale'}
        if self.seq>=i or self.time>=t:
            return ''
        self.seq,self.time = i,t
        if kind==3 or cl>=.65:
            self.origin = None
            self.trace['reason'] = 'stop'
            return 'stop'
        if kind==1:
            self.origin = features(xy[None])[0] if op>=178/255 and 0<=now-t<120 else None
            self.trace['reason'] = 'wake' if self.origin is not None else 'bad_start'
            return 'wake' if self.origin is not None else ''
        self.trace['reason'] = 'no_start'
        if kind!=2 or self.origin is None:
            return ''
        origin,self.origin = self.origin,None
        if not 0<=now-t<=40:
            self.trace['reason'] = 'expired'
            return 'expired'
        x = features(xy[None])[0]
        label = POSES[s.argmax()]
        self.trace.update(label=label,score=float(s.max()),reason='excluded')
        if label in ('closed','tilt','transition','open') or label not in self.bank:
            return ''
        distances = {key:np.linalg.norm(x-prototype) for key,prototype in self.bank.items()}
        nearest = min(distances,key=distances.get)
        change = float(np.linalg.norm(x-origin))
        self.trace.update(nearest=nearest,dist=float(distances[label]),best=float(distances[nearest]),
                          change=change,reason='far')
        if distances[label]>2.0 or distances[label]>min(distances.values())+1.:
            return ''
        if change<.5 or s.max()<.45:
            self.trace['reason'] = 'little' if change<.5 else 'weak'
            return ''
        self.trace['reason'] = 'pass'
        return label
