"""Live V9 burst transport. Only selected, timestamped poses cross the link."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from pc.v8_flow import (HEADER, FIRST, VERIFY, EXTRA, STOP, CANCEL, Result, calibration,
                        features, fist, hints, unpack)
from pc.v9_direction import describe, image_points
from pc.v9_motion import MotionCamera, MotionReceiver
from pc.v9_trajectory import Evidence


UNIT = 114 + Evidence.wire.size
TAG = b'K3'


class LiveLink:
    """One ordered PC receiver per stream. Do not block capture on VERIFY."""

    def __init__(self,receive):
        self.receive=receive
        self.worker=ThreadPoolExecutor(max_workers=1)
        self.pending=[]
        self.verify_sent=None

    def enqueue(self,camera,data,*args):
        if not data:
            return
        # Snapshot frame fields used by the logger. Only bytes cross to B.
        snapshot=copy(camera)
        sent=perf_counter()
        gap=None
        if data[1]==EXTRA and self.verify_sent is not None:
            gap=round((sent-self.verify_sent)*1000,2)
        self.verify_sent=sent if data[1]==VERIFY else None
        job=self.worker.submit(self.receive,snapshot,data,*args)
        self.pending.append((job,gap))

    def send(self,camera,data,*args):
        self.enqueue(camera,data,*args)
        if camera.state=='fallback':
            return []
        return self.drain()

    def drain(self):
        pending,self.pending=self.pending,[]
        rows=[]
        for job,gap in pending:
            row=job.result()
            if gap is not None:
                row['reserve_send_gap_ms']=gap
            rows.append(row)
        return rows

    def close(self):
        self.worker.shutdown()
        return self.drain()


@dataclass
class Shot:
    frame: int
    ms: float
    pose: np.ndarray
    motion: Evidence
    offered: tuple


def pack_three(group):
    # The most recent packet stays first for routing by kind, frame and session.
    a,b,c=group
    return c+TAG+a+b


def read_three(data,c):
    if len(data)!=3*UNIT+len(TAG) or data[UNIT:UNIT+len(TAG)]!=TAG:
        raise ValueError('bad burst length or tag')
    shots=[]
    session=None
    for offset in (UNIT+len(TAG),2*UNIT+len(TAG),0):
        unit=data[offset:offset+UNIT]
        kind,s,i,ms,side,p=unpack(unit[:114],calibration(c),protocol=9)
        if (kind!=data[1] or kind not in (FIRST,VERIFY) or side<.75 or fist(features(p))
                or (shots and (s!=session or i<=shots[-1].frame or ms<=shots[-1].ms))):
            raise ValueError('invalid burst order or pose')
        session=s
        shots.append(Shot(i,ms,p,Evidence.read(unit[114:]),hints(unit,c)))
    return shots


class BurstCamera(MotionCamera):
    """Run the original per-frame tracking, but select two action triplets."""

    def begin(self,ms,p,f):
        super().begin(ms,p,f)
        self.group=[]
        self.sent_first=False
        self.ready=False
        self.last_sample=ms

    def request(self,more):
        # No round-trip is needed. Permission to *use* the reserve belongs to B.
        pass

    def sample(self,ms,p,f,palm,send):
        if self.state=='fallback':
            # The very next fresh observation, independent of the link or B.
            return super().sample(ms,p,f,palm,send)
        if self.state not in ('open','first'):
            return
        dt=ms-self.last_sample
        self.last_sample=ms
        data=super().sample(ms,p,f,palm,send)
        if data and data[1] in (STOP,CANCEL):
            return data
        if self.state=='open':
            return
        if data and data[1]==VERIFY:
            self.ready=True
            self.state='first'

        # At 30 Hz prefer offsets 0/2/4 and 6/8/10 from the detected onset.
        # Keep the second window separated even if closure looks decisive.
        step=2*self.c['expected_period_ms']
        slot=(3 if self.sent_first else 0)+len(self.group)
        if ms-self.first+dt/2 < step*slot:
            return
        kind=VERIFY if self.sent_first else FIRST
        shot=data if data and data[1]==kind else send(kind)
        self.group.append(shot)
        if len(self.group)<3:
            return
        if self.sent_first and not self.ready:
            # Keep the beginning of the second window and wait for a
            # distinctive end pose instead of committing a static closure.
            self.group.pop()
            return
        bundle=pack_three(self.group)
        self.group=[]
        if kind==FIRST:
            self.sent_first=True
        else:
            self.state='fallback'
        return bundle


class BurstReceiver(MotionReceiver):
    def __init__(self,c,bank):
        super().__init__(c,bank)
        self.shots=[]
        self.prefix_group=[]
        self.review_group=[]
        self.reserve_session=None

    def decode(self,data):
        if len(data)>=2 and data[1] in (FIRST,VERIFY):
            self.shots=read_three(data,self.c)
            if self.shots[0].frame<=self.seq or self.shots[0].ms<=self.stamp:
                raise ValueError('overlapping bursts')
            data=data[:UNIT]
        return super().decode(data)

    def push(self,data,now,completed=None):
        self.shots=[]
        if len(data)>=HEADER.size and data[1] in (FIRST,VERIFY):
            _,_,session,frame,us,*_=HEADER.unpack_from(data)
            if session<self.session or frame<=self.seq or us/1000<=self.stamp:
                return Result('stale')
        if len(data)>=2 and data[1]==EXTRA and self.state!='ambiguous':
            # Ignore unrequested reserves without decoding the pose, running
            # inference, changing the previous decision or writing a command.
            if len(data)==UNIT and HEADER.unpack_from(data)[2]==self.reserve_session:
                self.reserve_session=None
                return Result('unused')
            return Result('orphan')
        result=super().push(data,now,completed)
        if result.status=='armed':
            self.prefix_group=[]
            self.review_group=[]
            self.reserve_session=None
        elif result.status=='first':
            self.prefix_group=self.shots
            self.first_ms=self.shots[0].ms
            self.offered=tuple(dict.fromkeys(l for s in self.shots for l in s.offered))
            parts=[l for s in self.shots for l in s.motion.components(self.bias) if l in s.offered]
            self.prefix=tuple(dict.fromkeys(parts))
            poses=np.stack([s.pose for s in self.shots])
            axis,_=self.axis.decide(describe(image_points(poses)))
            predicted=[axis] if axis in self.prefix else []
            self.first_labels=result.labels=tuple(dict.fromkeys(
                [*predicted,*self.prefix,*result.labels,*self.offered]))
        elif len(data)>=2 and data[1]==VERIFY and self.shots:
            if HEADER.unpack_from(data)[2]==self.session and result.status!='stale':
                self.reserve_session=self.session
        elif len(data)>=2 and data[1] in (STOP,CANCEL,EXTRA):
            self.reserve_session=None
        return result

    def review(self,kind,f,p,now,stamp):
        if kind==VERIFY:
            self.review_group=self.shots
        else:
            self.shots=[Shot(self.seq,stamp,p,self.evidence,())]
        result=super().review(kind,f,p,now,stamp)
        if kind==EXTRA and result.status=='candidate':
            # The inherited distance comparison has already rejected ties.
            result.labels=(result.prediction,)
        return result

    def review_samples(self,kind,p,stamp):
        # Re-evaluate the same hypothesis with a later endpoint on demand.
        group=self.review_group
        if kind==EXTRA:
            group=[*group[:2],self.shots[0]]
        samples=self.prefix_group+self.review_group
        if kind==EXTRA:
            samples=samples+self.shots
        return (np.stack([s.pose for s in group]),
                np.stack([s.pose for s in samples]),[s.ms for s in samples])

    def request_extra(self,ranked,scores,now,stamp):
        remaining=tuple(dict.fromkeys(ranked))
        if len(remaining)<2:
            return self.halt('conflict')
        self.candidates=list(remaining)
        # The reserve is already scheduled. Judge its actual arrival and
        # completion against the original VERIFY deadline, never a guessed RTT.
        self.state='ambiguous'
        self.previous=scores
        return Result('fallback',remaining)
