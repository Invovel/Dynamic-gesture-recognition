"""Split PC prototype. A emits selected poses only. B never sees unsent frames."""
import json,struct,math,zlib
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from pc.teacher import IDS,BASE

ROOT=Path(__file__).resolve().parents[1]
PROFILE=Path(__file__).with_name('v8_profile.json')
# 24-byte little endian header, normalized xyz (Q14). Control frames are header-only.
HEADER=struct.Struct('<BBIIQhhH')
START,FIRST,VERIFY,EXTRA,STOP,CANCEL=range(1,7)
# Control packets never carry a shortlist. Zero is the legacy unspecified STOP.
REASONS=('lost','frame_gap','missing_landmarks','base_clipped','scale_small',
         'zone_exit','travel_limit','clip_timeout','clipped_locked','clipped_fallback',
         'verify_timeout','conflict','disconnected','left_unconfirmed','hand_changed',
         'ambiguous_hand')
SCALE=16384
GOAL,MAX_WAIT=40,60


def profile(path=PROFILE):
    c=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if c['version']!=1 or not 0<c['min_verify_ms']<c['max_verify_ms']:
        raise ValueError('invalid profile')
    x,y,u,v=c['zone']
    if not (0<=x<u<=1 and 0<=y<v<=1 and c['max_travel_palms']>0):
        raise ValueError('invalid region')
    for key in ['link_ms','host_ms','expected_period_ms','extra_budget_ms']:
        if not math.isfinite(c[key]) or c[key]<0:raise ValueError(key)
    if c['mode'] not in ('signal','sample') or not 1<=len(c['gestures'])<=16:
        raise ValueError('mode or gesture count')
    for label,rule in c['gestures'].items():
        if not rule['bounds'] or any(key not in c['weights'] or lo>hi for key,(lo,hi) in rule['bounds'].items()):
            raise ValueError(label)
        for key,(lo,hi) in rule.get('exclude_start',{}).items():
            if key not in c['weights'] or lo>hi:raise ValueError('exclude_start')
    return c


def calibration(c):
    params=[c['zone'],c['max_travel_palms'],'640x360-mirror-Q14-v1',sorted(c['gestures']),c['gestures'],c['mode']]
    return zlib.crc32(json.dumps(params,sort_keys=True).encode())%32767+1


def pack(kind,session,i,ms,side,points,calib=1,mask=0,version=8):
    data=HEADER.pack(version,kind,session,i,round(ms*1000),round(side*SCALE),calib,mask)
    if kind in (STOP,CANCEL):return data
    p=np.asarray(points)
    if p.shape!=(15,3) or not np.isfinite(p).all() or np.max(abs(p))>1.99:raise ValueError('coordinates')
    return data+np.rint(p*SCALE).astype('<i2').tobytes()


def unpack(data,expected=None,protocol=8):
    if len(data)<24:raise ValueError("truncated")
    version,kind,session,i,us,side,calib,mask=HEADER.unpack_from(data)
    control=kind in (CANCEL,STOP)
    if version!=protocol or (expected is not None and calib!=expected) or kind not in range(1,7) or len(data)!=(24 if control else 114):
        raise ValueError('invalid pose packet')
    if kind==STOP and mask>=len(REASONS):raise ValueError('invalid stop reason')
    p=None if control else np.frombuffer(data,dtype='<i2',offset=24).reshape(15,3)/SCALE
    # V9 already checked 10 of 14 measured points on A, before quantization.
    if p is not None and (abs(p[list(BASE)].mean(0)-p[14]).max()>1.1/SCALE or
                          (protocol!=9 and np.any((p[:,:2]<0)|(p[:,:2]>1)))):
        raise ValueError('invalid palm or clipping')
    return kind,session,i,us/1000,side/SCALE,p


def select(points,monitor=False,partial=False):
    p=points[list(IDS)].astype(float)
    if not np.isfinite(p if partial else points).all():return None
    if not partial and np.any((p[:,:2]<0)|(p[:,:2]>1)):
        # A may wait for clipped fingertips, but never transmit extrapolated points.
        if not monitor or np.any((p[list(BASE),:2]<0)|(p[list(BASE),:2]>1)):return None
    return np.vstack([p,p[list(BASE)].mean(0)])


def features(p):
    q=p*[640,360,640]
    norm=np.linalg.norm
    scale=max(norm(q[0,:2]-q[7,:2]),norm(q[4,:2]-q[12,:2]),1.)
    roots=q[[4,7,10,12]]
    lengths=norm(q[[6,9,11,13]]-roots,axis=1)
    ext=lengths/np.maximum(norm(roots-q[0],axis=1),1.)
    normal=np.cross(q[4]-q[0],q[12]-q[0])
    face=-normal[2]/max(norm(normal),1.)
    x,y=(q[[6,9],:2].mean(0)-q[14,:2])/scale
    return dict(x=x,y=y,face=face,ratio=lengths[2:].sum()/max(lengths[:2].sum(),1.),
                index=ext[0],middle=ext[1],thumb=norm(q[3]-q[4])/max(norm(q[0]-q[4]),1.),
                spread=norm(q[6]-q[13])/scale,minimum=min(ext),maximum=max(ext),
                cx=p[14,0],cy=p[14,1],scale=scale)


def inside(f,c,start=None):
    x,y,u,v=c['zone']
    if not x<=f['cx']<=u or not y<=f['cy']<=v or f['scale']<16:return False
    if start is None:return True
    return math.hypot((f['cx']-start['cx'])*640,(f['cy']-start['cy'])*360)<=c['max_travel_palms']*start['scale']


def opened(f):
    return f['minimum']>.68 and f['y']<-.6 and f['spread']>1.45 and f['face']>.4 and f['thumb']>.65


def fist(f):
    return f['maximum']<.62 and f['thumb']<.62 and f['face']>.5 and f['spread']<1.


def change(f,g):
    return math.sqrt(sum((f[k]-g[k])**2 for k in ('x','y','face','index','middle','ratio','spread')))


class Camera:
    """Local monitoring only, one START followed by two observations, then optional EXTRA."""
    protocol=8
    is_open=staticmethod(opened)
    in_range=staticmethod(inside)

    def still_open(self,f):
        return self.is_open(f)

    def __init__(self,c):
        self.c=c
        self.last=-1
        self.session=0
        self.clear()

    def clear(self):
        self.state='idle'
        self.rise=self.falls=0
        self.anchor=self.previous=None
        self.partial=None

    def request(self,more):
        self.state='fallback' if more else 'locked'

    def encode(self,kind,data):
        return data

    def choices(self,f):
        return shortlist(f,self.c)

    def begin(self,ms,p,f):
        pass

    def can_start(self):
        return self.state in ('idle','locked','first','fallback')

    def push(self,i,ms,side,p,missing='missing_landmarks'):
        if ms<=self.last:return
        gap=self.last>=0 and ms-self.last>=120
        self.last=ms
        def send(kind,reason='lost'):
            choices=()
            if self.c['mode']=='signal' and kind in (FIRST,VERIFY,EXTRA):
                choices=self.choices(f)
            mask=sum(1<<j for j,l in enumerate(sorted(self.c['gestures'])) if l in choices)
            if kind==STOP:mask=REASONS.index(reason)
            data=pack(kind,self.session,i,ms,side,p,calibration(self.c),mask,self.protocol)
            return self.encode(kind,data)
        f=features(p) if p is not None else None
        if gap or f is None or not self.in_range(f,self.c,self.anchor):
            if gap:reason='frame_gap'
            elif f is None:reason=missing
            elif f['scale']<16:reason='scale_small'
            elif not inside(f,self.c):reason='zone_exit'
            else:reason='travel_limit'
            active=self.state!='idle'
            self.clear()
            return send(STOP,reason) if active else None
        if self.protocol!=9 and np.any((p[:,:2]<0)|(p[:,:2]>1)):
            if self.partial is None:self.partial=ms
            self.rise=0
            if self.state in ('open','first') and ms-self.partial<180:return
            active=self.state!='idle'
            reason='clip_timeout' if self.state in ('open','first') else 'clipped_'+self.state
            self.clear()
            return send(STOP,reason) if active else None
        self.partial=None
        if fist(f):
            active=self.state!='idle'
            self.clear()
            return send(CANCEL) if active else None
        palm=(self.still_open(f) if self.rise>=3 else self.is_open(f)) and side>=.75
        self.rise=self.rise+1 if palm else 0
        self.falls=0 if palm else self.falls+1
        if self.rise==3 and self.can_start():
            self.session+=1
            self.anchor=f
            self.state='open'
            self.previous=f
            self.begin(ms,p,f)
            return send(START)
        return self.sample(ms,p,f,palm,send)

    def sample(self,ms,p,f,palm,send):
        relaxed=f['face']>.55 and f['ratio']>.78 and f['y']<-.75 and f['minimum']>.6
        if self.state=='open' and self.falls>=2 and not relaxed and change(f,self.anchor)>.4:
            self.first=ms
            self.state='first'
            self.previous=self.depart=f
            return send(FIRST)
        if self.state=='first':
            age=ms-self.first
            step=change(f,self.previous)
            self.previous=f
            if palm:return
            settled=step<.48 and change(f,self.anchor)>.75 and not relaxed
            if self.c['mode']=='signal':
                # Wait for a distinctive local pose. Avoid using a flex or preparation as F2.
                settled=settled and bool(candidates(f,self.c))
                if age>=self.c['max_verify_ms'] and not settled:
                    self.state='locked'
                    return send(STOP,'verify_timeout')
            if age>=self.c['max_verify_ms'] or (age>=self.c['min_verify_ms'] and settled and
                    (change(f,self.depart)>.65 or age>=260)):
                self.state='locked'
                return send(VERIFY)
        if self.state=='fallback':
            self.state='locked'
            return send(EXTRA)


def timing(completed,ack):
    if completed is None or ack is None:return 'unverified'
    if ack<completed:return 'early'
    if ack-completed<=GOAL:return 'ideal'
    if ack-completed<=MAX_WAIT:return 'limit'
    return 'expired'


def candidates(f,c):
    return [name for name,rule in c['gestures'].items() if rule.get('enabled',True)
            and all(lo<=f[key]<=hi for key,(lo,hi) in rule['bounds'].items())]


def shortlist(f,c,exclude=()):
    def penalty(rule):
        return sum(c['weights'][k]*max(lo-f[k],0,f[k]-hi)**2
                   for k,(lo,hi) in rule['bounds'].items())
    ranks={name:penalty(rule) for name,rule in c['gestures'].items() if rule.get('enabled',True) and name not in exclude}
    return sorted(ranks,key=ranks.get)[:3]


def hints(data,c):
    if data[1] in (STOP,CANCEL):return ()
    mask=HEADER.unpack_from(data)[-1]
    if mask>>len(c['gestures']):raise ValueError('bad shortlist')
    return tuple(l for j,l in enumerate(sorted(c['gestures'])) if mask&(1<<j))


@dataclass
class Result:
    status:str
    labels:tuple=()
    prediction:str=''
    binding:str=''
    proposal:str=''
    reason:str=''
    motion:str=''
    flip:str=''
    axis:str=''
    confidence:float=0.

    @property
    def decision(self):
        return self.prediction or self.proposal


class Receiver:
    """The caller must cancel on transport loss. This dry run never injects keys."""
    adaptive_sampling=False
    is_open=staticmethod(opened)
    in_range=staticmethod(inside)
    def __init__(self,c,bank):
        self.c=c
        self.bank=bank
        self.session=self.seq=self.stamp=-1
        self.state='idle'
        self.deadline=None

    def halt(self,why):
        self.state='idle'
        return Result(why)

    def decode(self,data):
        return unpack(data,calibration(self.c))

    def push(self,data,now,completed=None):
        try:
            kind,s,i,stamp,side,p=self.decode(data)
            hints(data,self.c)
        except ValueError:
            return self.halt('invalid')
        if i<=self.seq or stamp<=self.stamp or now<stamp:return Result('stale')
        if s<self.session:return Result('stale')
        self.seq,self.stamp=i,stamp
        if kind in (STOP,CANCEL):
            if s!=self.session:return Result('orphan')
            return self.halt('cancel' if kind==CANCEL else REASONS[HEADER.unpack_from(data)[-1]])
        f=features(p)
        c=self.c
        if kind==START:
            if s<=self.session:return Result('stale')
            self.session=s
            if side<.75 or not self.in_range(f,c) or not self.is_open(f) or now-stamp>MAX_WAIT:
                return self.halt('bad_start')
            self.anchor=f
            self.origin=p
            self.state='armed'
            self.deadline=None
            self.bank.prefetch(f)
            return Result('armed')
        if s!=self.session or self.state=='idle':return Result('orphan')
        if not self.in_range(f,c,self.anchor) or fist(f):return self.halt('outside')
        if now-stamp>MAX_WAIT:return self.halt("expired")
        offered=hints(data,c)
        if kind==FIRST and self.state=='armed':
            self.state='proposed'
            self.first=f
            self.depart=p
            self.first_ms=stamp
            self.prior=self.bank.distances(f)
            self.offered=offered
            return Result('first',tuple(sorted(offered or self.prior,key=lambda l:self.prior.get(l,9))[:3]))
        if kind==VERIFY and self.state=='proposed':
            if stamp-self.first_ms<c['min_verify_ms']-.001:return self.halt('premature')
            self.deadline=stamp+MAX_WAIT
            self.candidates=candidates(f,c)
            if not self.adaptive_sampling and stamp-self.first_ms>c['max_verify_ms']+120:return self.halt('old')
        elif kind==EXTRA and self.state=='ambiguous':
            if self.adaptive_sampling:
                if stamp>self.deadline:return self.halt('expired')
                self.deadline=stamp+MAX_WAIT
            self.candidates=[l for l in candidates(f,c) if l in self.candidates]
        else:
            return self.halt('order')
        if c['mode']=='signal':
            self.candidates=[l for l in self.candidates if l in offered]
        if c['mode']=='signal':
            # Reject a return from an extended whole-palm tilt, even if F2 looks vertical.
            def allowed(l):
                exclude=c['gestures'][l].get('exclude_start',{})
                return not exclude or not all(lo<=self.first[key]<=hi for key,(lo,hi) in exclude.items())
            self.candidates=[l for l in self.candidates if allowed(l)]
        if completed is not None:self.deadline=min(self.deadline,completed+MAX_WAIT)
        if now+c['host_ms']>self.deadline:return self.halt('expired')
        return self.review(kind,f,p,now,stamp)

    def request_extra(self,ranked,scores,now,stamp):
        if max(stamp+self.c['expected_period_ms'],now+self.c['link_ms'])+self.c['extra_budget_ms']>self.deadline:
            return self.halt('no_budget')
        self.state='ambiguous'
        self.previous=scores
        return Result('fallback',tuple(ranked))

    def review(self,kind,f,p,now,stamp):
        c=self.c
        if not self.candidates:return self.halt('unknown')
        scores=self.bank.distances(f)
        if c['use_templates']:
            self.candidates=[l for l in self.candidates if l in scores or not c['require_template']]
            if not self.candidates:return self.halt('unseen')
        def score(l):
            return scores.get(l,1.5)+.1*self.prior.get(l,1.5)+.05*(l not in self.offered)
        ranked=sorted(self.candidates,key=score)
        if len(ranked)>=2:
            if kind==VERIFY:
                return self.request_extra(ranked,scores,now,stamp)
            merged={l:score(l)+self.previous.get(l,1.5) for l in ranked}
            ranked.sort(key=merged.get)
            if merged[ranked[1]]-merged[ranked[0]]<.15:return self.halt('conflict')
        best=ranked[0]
        if best in scores and scores[best]>c['gestures'][best].get('radius',1.5):
            return self.halt('distance')
        self.state='idle'
        return Result('candidate' if best in scores else 'geometry',tuple(ranked),best,c['gestures'][best].get('command') or '')
