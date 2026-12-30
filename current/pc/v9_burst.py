"""Live V9 burst transport. Only selected, timestamped poses cross the link."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from pc.v8_flow import (HEADER, START, FIRST, VERIFY, EXTRA, STOP, CANCEL, Result, calibration, candidates,
                        change, features, fist, hints, unpack)
from pc.v9_direction import describe, image_points
from pc.v9_motion import MotionCamera, MotionReceiver
from pc.v9_sampling import PhaseSampler
from pc.v9_reference import read_references, reference_match, reference_radii, trajectory_votes
from pc.v9_stroke import broad_left, lateral_stroke, pointed_down, raised_thumb, stroke_pose
from pc.v9_trajectory import (CIRCLE_TIPS, Evidence, Sample, finger_pose, four_fingers_down,
                              lift_with_area, palm_area, position_turn, projected_turn, review_fingers)


UNIT = 114 + Evidence.wire.size
TAG = b'K3'


def three_left(start,end):
    """Use the motion of both fingers, not the initial height of the palm."""
    shift=(end[[6,9],:2]-start[[6,9],:2])*[640,360]/features(start)['scale']
    return (end[14,0]<start[14,0] and np.all(shift[:,0]<=-.35)
            and -shift[:,0].mean()>abs(shift[:,1].mean()))


class LiveLink:
    """One ordered PC receiver per stream, with feedback for contested votes."""

    def __init__(self,receive):
        self.receive=receive
        self.worker=ThreadPoolExecutor(max_workers=1)
        self.pending=[]
        self.first_sent=None
        self.verify_sent=None

    def enqueue(self,camera,data,*args):
        if not data:
            return
        # Snapshot frame fields used by the logger. Only bytes cross to B.
        snapshot=copy(camera)
        sent=perf_counter()
        timing={}
        if data[1]==FIRST:
            self.first_sent=sent
        elif data[1]==VERIFY and self.first_sent is not None:
            timing['group_send_gap_ms']=round((sent-self.first_sent)*1000,2)
        else:
            self.first_sent=None
        if data[1]==EXTRA and self.verify_sent is not None:
            timing['reserve_send_gap_ms']=round((sent-self.verify_sent)*1000,2)
        self.verify_sent=sent if data[1]==VERIFY else None
        job=self.worker.submit(self.receive,snapshot,data,*args)
        self.pending.append((job,timing,camera,data[1]))

    def send(self,camera,data,*args):
        self.enqueue(camera,data,*args)
        return self.drain()

    def drain(self):
        pending,self.pending=self.pending,[]
        rows=[]
        for job,timing,camera,kind in pending:
            row=job.result()
            if kind==VERIFY:
                camera.request(row['receiver']=='fallback',row['receiver']=='unknown')
            row.update(timing)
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
    check_prefix=None

    position_review=True
    missing_since=None
    awaiting_evidence=False

    def push(self,i,ms,side,points,missing='missing_landmarks'):
        # A failed detector observation carries no coverage information.
        # Actual coordinates still go through the original 10/14 gate.
        active=self.state in ('open','first') or (self.state=='fallback' and self.awaiting_evidence)
        if active and ms>self.last and (points is None or side<.75):
            if self.missing_since is None:
                self.missing_since=ms
                self.lead=[]
            if ms-self.missing_since<self.c['max_verify_ms'] and ms-self.last<120:
                self.points=self.landmarks=self.in_box=None
                self.inside_count=0
                self.visibility_reason='tracking_pause'
                self.last=ms
                return
        if active and self.missing_since is not None:
            if ms-self.missing_since>=self.c['max_verify_ms']:
                points=None
                missing='missing_landmarks'
            else:
                self.recovered=ms
        self.missing_since=None
        previous=self.points
        packet=super().push(i,ms,side,points,missing)
        if packet and packet[1]==START and previous is not None:
            self.arriving=(previous[14,1]-self.origin[14,1])*360>.25*self.anchor['scale']
        return packet

    def begin(self,ms,p,f):
        super().begin(ms,p,f)
        self.sampler=(PhaseSampler(self.c,self.session)
                      if self.c.get('sampling_seed') is not None else None)
        self.group=[]
        self.sent_first=False
        self.ready=False
        self.last_sample=ms
        self.middle=[]
        self.awaiting_evidence=False
        self.progress=None
        self.first_progress=None
        self.position_anchor=None
        self.recent=[]
        self.stroke_start=None
        self.recovered=None
        self.lead=[]
        self.arriving=False
        self.fan_start=False
        self.sample_reason=''
        self.early_vote={}

    def request(self,more,rearm=False):
        self.awaiting_evidence=more
        if rearm:
            self.rise=0

    @staticmethod
    def travel(a,b):
        return max(np.linalg.norm(a.center-b.center)/b.f['scale'],
                   np.linalg.norm(a.center+a.tip-b.center-b.tip)/b.f['scale'])

    @classmethod
    def displacement(cls,a,b):
        return max(cls.travel(a,b),change(a.f,b.f))

    def position_settled(self,current,dt):
        # Compare with the last meaningful position, not the previous frame.
        # Slow continuous travel must accumulate even when each step is small.
        if self.position_anchor is None or self.travel(current,self.position_anchor)>=.25:
            self.position_anchor=current
        if current.fingers not in ('whole','four') or self.evidence.flip or self.evidence.curved():
            return False
        # Keep a short tracking pause in this segment, but never treat the
        # first point after recovery as proof that the hand stayed still.
        if self.recovered is not None and current.ms-self.recovered<self.c['min_verify_ms']:
            return False
        elapsed=current.ms-self.position_anchor.ms
        return elapsed+min(dt,self.c['expected_period_ms'])>=self.c['max_verify_ms']

    def endpoint_reason(self,idle):
        """Select a VERIFY window. This is not a vote or an execution path."""
        _,_,prior,prev=self.recent[-2]
        _,_,current,p=self.recent[-1]
        f=current.f
        fan=('four','whole')
        sweep=lateral_stroke(self.origin,prev,p)
        if not sweep and stroke_pose(p)=='three':
            sweep=lateral_stroke(self.stroke_start,prev,p)
        if sweep and not self.evidence.curved() and not four_fingers_down(self.origin,p):
            poses=(stroke_pose(prev),stroke_pose(p))
            if poses==('three','three'):
                return 'tip_sweep'
            # Retain the vertical leg of an arc at its lateral extremum.
            dx,dy=(p[[6,9],:2]-prev[[6,9],:2]).mean(0)*[640,360]
            if (all(v in fan for v in poses) and abs(f['ratio']-prior.f['ratio'])<.16
                    and abs(dy)<=max(abs(dx),.25*f['scale'])):
                return 'fan_sweep'
            return ''
        if not self.evidence.curved() and pointed_down(prev) and pointed_down(p):
            return 'tip_down'
        if raised_thumb(prev) and raised_thumb(p):
            return 'thumb_extension'
        if (not self.evidence.flip and current.fingers in fan and prior.fingers in fan
                and idle>=self.c['min_verify_ms'] and broad_left(self.origin,prev,p)):
            return 'fan_left'
        if (self.fan_start and current.fingers in fan
                and abs(f['cy']-prior.f['cy'])*360<.15*f['scale']
                and lift_with_area(self.evidence,self.samples[0].area,current.area)):
            return 'fan_lift'
        return ''

    def sample(self,ms,p,f,palm,send):
        if self.state=='fallback':
            if self.awaiting_evidence:
                if ms-self.verify_stamp>self.c['max_verify_ms']:
                    self.state='locked'
                    return send(STOP,'verify_timeout')
                delta=self.displacement(Sample.observe(ms,p,f),self.samples[-1])
                if delta<.25:
                    return
            return super().sample(ms,p,f,palm,send)
        if self.state not in ('open','first'):
            return
        dt=ms-self.last_sample
        self.last_sample=ms
        preparing=self.state=='open'
        if preparing and self.arriving:
            # The palm can still be entering from below during the three
            # START frames. Keep the session, but remove that incoming drift.
            prior=self.samples[-1]
            self.arriving=False
            if self.still_open(f) and prior.center[1]-p[14,1]*360>.25*f['scale']:
                self.samples.clear()
                self.samples.append(Sample.observe(ms,p,f))
                self.arriving=True
                return
        data=super().sample(ms,p,f,palm,send)
        if data and data[1] in (STOP,CANCEL):
            return data
        if self.state=='open':
            # Preserve genuine observations preceding a rapid change of pose.
            self.lead=[*self.lead[-1:],(ms,send(FIRST),f)]
            return
        current=self.samples[-1]
        if preparing:
            self.stroke_start=p.copy()
            self.fan_start=current.fingers in ('four','whole')
            if (self.sampler is None and len(self.lead)==2 and ms-self.lead[0][0]<=self.c['min_verify_ms']
                    and (self.lead[0][2]['ratio']-f['ratio']>=.25 or
                         (self.lead[0][2]['cy']-f['cy'])*360>=.25*f['scale'])):
                self.sent_first=True
                self.sample_reason='onset'
                return pack_three([self.lead[0][1],self.lead[1][1],data])
        if self.progress is None or self.displacement(current,self.progress)>=.25:
            # Log the first pre-existing progress event separately. Do not
            # restart any timeout or remove the original onset timestamp.
            if self.progress is not None and self.first_progress is None:
                self.first_progress=ms
            self.progress=current
        idle=ms-self.progress.ms
        # No hard cutoff while observations continue to change. A quiet
        # prefix must still reach B, even when A cannot name a direction.
        quiet_deadline=idle+min(dt,self.c['expected_period_ms'])>=self.c['max_verify_ms']
        settled=self.position_settled(current,dt)
        if data and data[1]==VERIFY:
            self.ready=True
            self.state='first'
        opening_fan=(not self.fan_start and current.fingers in ('four','whole')
                     and not self.evidence.flip)
        if self.evidence.curved() and (current.fingers in CIRCLE_TIPS or opening_fan):
            # A previous pose cannot finish the turn of a newly opened hand.
            self.ready=bool(data and data[1]==VERIFY)
        if self.sampler and not self.sent_first:
            pool=self.sampler.first_pool
            pool.append((ms,send(FIRST),current,p))
            if len(pool)<3:
                return
            self.sampler.prepare(self.preview_direction,current.fingers,self.evidence.curved())
            if ms-self.first<self.sampler.first_span:
                return
            self.sent_first=True
            self.sampler.sent_at=ms
            self.sample_reason='random_start'
            return pack_three(self.sampler.choose(pool))
        if self.sent_first:
            self.recent.append((ms,send(VERIFY),current,p))
            self.recent=self.recent[-self.samples.maxlen:]
            if self.sampler:
                self.sampler.refine(self.evidence.curved(),current.fingers)
            if (self.check_prefix and self.sampler and len(self.recent)>=3
                    and ms-self.first>=self.c['min_verify_ms']):
                packet=pack_three(self.sampler.choose(self.recent,review=True))
                if self.check_prefix(packet,ms):
                    self.sample_reason='early_review'
                    self.state='fallback'
                    self.verify_stamp=ms
                    return packet
            if self.sampler and (len(self.recent)<3 or not self.sampler.ready(ms,self.first,self.c['min_verify_ms'])):
                return
            if len(self.recent)>=3 and ms-self.first>=self.c['min_verify_ms']:
                self.sample_reason=self.endpoint_reason(idle)
                if self.sample_reason:
                    self.state='fallback'
                    self.verify_stamp=ms
                    if self.sampler:
                        return pack_three(self.sampler.choose(self.recent,review=True))
                    return pack_three([self.recent[0][1],self.recent[-2][1],self.recent[-1][1]])

        # At 30 Hz prefer offsets 0/2/4 and 6/8/10 from the detected onset.
        # Keep the second window separated even if closure looks decisive.
        step=2*self.c['expected_period_ms']
        slot=(3 if self.sent_first else 0)+len(self.group)
        kind=VERIFY if self.sent_first else FIRST
        due=self.sampler is not None or ms-self.first+dt/2 >= step*slot
        if self.sampler:
            self.group=[r[1] for r in self.recent[-3:-1]]
        if not self.sampler and self.group and not self.evidence.flip and (self.evidence.linear()=='raised'
                or lift_with_area(self.evidence,self.samples[0].area,self.samples[-1].area)):
            # Compare actual interior frames only. Prefer a visible lift and
            # change of projected area over a stationary or returning frame.
            area=self.samples[-1].area
            base=max(1.,self.samples[0].area)
            weight=-self.evidence.dy*(1+abs(area/base-1))
            self.middle.append((ms,weight,send(kind)))
            self.middle=self.middle[-self.samples.maxlen:]
        if not due:
            return
        shot=data if data and data[1]==kind else send(kind)
        self.group.append(shot)
        if len(self.group)<3:
            return
        tip_pose=current.fingers in CIRCLE_TIPS
        moving=self.displacement(current,self.samples[-2])>=.25
        # Do not mistake the opening/closing transition for a held direction.
        # Wait through active motion, including curved prefixes and fast swings.
        extending=(moving or (tip_pose and idle<self.c['min_verify_ms']))
        if tip_pose and self.evidence.curved():
            extending=not self.ready
        if tip_pose and self.sent_first and not self.evidence.flip:
            active=[]
            for a in reversed(self.samples):
                if a.fingers not in CIRCLE_TIPS:
                    break
                active.append(a.circle_points[1:] if current.fingers=='two' else a.circle_points)
            turn,_=projected_turn(active[::-1],current.f['scale'])
            if turn:
                self.preview_direction=turn
                self.ready=True
                extending=False
        left=[r for r in self.recent if r[2].fingers=='three' and three_left(self.stroke_start,r[3])]
        if current.fingers=='three' and three_left(self.stroke_start,p):
            # A fast sweep may lose the detector for a few observations.
            # Let B see the recovered fingers instead of the earlier lift.
            self.ready=True
            extending=moving or (len(left)<3 and idle<self.c['min_verify_ms'])
        elif left and current.fingers=='other' and self.evidence.dx<0:
            self.ready=True
            extending=moving or idle<self.c['min_verify_ms']
        if self.recovered is not None and len(left)<3:
            if (ms-self.recovered<self.c['min_verify_ms']
                    or (not left and current.fingers=='other' and three_left(self.stroke_start,p))):
                extending=True
        waiting=self.sent_first and not quiet_deadline and (not self.ready or extending)
        if waiting and not settled:
            self.group.pop()
            return
        if self.sampler:
            self.group=self.sampler.choose(self.recent,review=True)
        elif self.sent_first and len(self.recent)>3:
            # Slide the second group along the actual motion. Seek interior
            # evidence halfway through travel, rather than reusing a closure.
            pool=self.recent
            if len(left)>=3 and left[-1][0]==ms:
                pool=left
                self.group=[pool[0][1],pool[len(pool)//2][1],pool[-1][1]]
                self.middle=[]
            elif left and current.fingers=='other' and self.evidence.dx<0:
                pool=[r for r in pool if r[0]>=left[0][0]]
                if len(pool)>=3:
                    self.group=[pool[0][1],pool[len(pool)//2][1],pool[-1][1]]
                    self.middle=[]
            elif tip_pose:
                active=[r for r in pool if r[2].fingers in CIRCLE_TIPS]
                if len(active)>=3:
                    pool=active
            if len(pool)>3 and pool[-1][0]-pool[0][0]>2*step+dt:
                travel=np.cumsum([0.]+[self.displacement(a[2],b[2]) for a,b in zip(pool,pool[1:])])
                mid=1+int(np.argmin(abs(travel[1:-1]-travel[-1]/2)))
                self.group=[pool[0][1],pool[mid][1],pool[-1][1]]
                self.middle=[]
        interior=[item for item in self.middle if item[0]<ms]
        if interior:
            self.group[1]=max(interior,key=lambda item:item[1])[2]
        self.middle=[]
        bundle=pack_three(self.group)
        self.sample_reason='position_settled' if waiting and settled else 'adaptive'
        self.group=[]
        if kind==FIRST:
            self.sent_first=True
        else:
            self.verify_stamp=ms
            self.state='fallback'
        return bundle


class BurstReceiver(MotionReceiver):
    adaptive_sampling=True
    def __init__(self,c,bank):
        super().__init__(c,bank)
        self.shots=[]
        self.prefix_group=[]
        self.review_group=[]
        self.reserve_session=None
        self.references=read_references(bank) if c['use_templates'] else []
        self.radii=reference_radii(self.references)
        self.manual_match={}

    def decode(self,data):
        if len(data)>=2 and data[1] in (FIRST,VERIFY):
            self.shots=read_three(data,self.c)
            if self.shots[0].frame<=self.seq or self.shots[0].ms<=self.stamp:
                raise ValueError('overlapping bursts')
            data=data[:UNIT]
        return super().decode(data)

    def push(self,data,now,completed=None,*,turn_trace=None,turn_model=None):
        self.turn_trace=turn_trace
        self.turn_model=turn_model
        self.turn_info={}
        self.shots=[]
        self.manual_match={}
        self.path_votes=()
        self.path_review=''
        self.reviewed_pose=''
        self.model_frames=[]
        self.turn_frames=[]
        self.bridged_turn=False
        self.arc_reference=''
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
            self.origin_frame=self.seq
            self.path_pending=False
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
            # The camera and receiver independently reject a repeated pose.
            if BurstCamera.displacement(Sample.observe(stamp,p,f),self.endpoint)<.25:
                return self.halt('conflict')
        result=super().review(kind,f,p,now,stamp)
        if kind==VERIFY and result.decision and result.decision==self.turn_info.get('selected'):
            result.reason='turn_model'
        if (kind==VERIFY and result.status in ('unknown','unseen','preview')
                and not result.decision
                and not self.arc_reference and 'thumb' in self.first_labels
                and 'thumb' in self.c['gestures'] and self.c['gestures']['thumb'].get('enabled',True)
                and all(raised_thumb(s.pose) for s in self.review_group[-2:])):
            self.reviewed_pose='thumb'
            result.status='preview'
            result.labels=('thumb',)
            result.proposal='thumb'
            result.reason='thumb_extension'
        if self.references and self.reviewed_pose:
            group=self.prefix_group+self.review_group+(self.shots if kind==EXTRA else [])
            turn=(kind==VERIFY and result.reason=='surface_transition'
                  and self.reviewed_pose in ('four','whole','other'))
            self.manual_match=reference_match(np.stack([s.pose for s in group]),
                                              [s.ms for s in group],self.reviewed_pose,
                                              self.references,turn,self.radii)
            # Disambiguate an existing flip suggestion. Never override a
            # cancellation, a verified command or an unresolved conflict.
            if (turn and self.manual_match.get('label')=='right'
                    and self.c['gestures'].get('right',{}).get('enabled',True)):
                result.labels=('right',)
                result.proposal=result.motion='right'
                result.reason='calibrated_right'
        if self.c.get('assist') and self.c['use_templates'] and self.reviewed_pose:
            result=self.review_paths(kind,result,now,stamp)
        if kind==EXTRA and self.path_pending and result.status=='candidate':
            # The original conflict had no executable candidate.
            result=Result('preview',(result.prediction,),proposal=result.prediction,
                          motion=result.prediction,axis=result.axis,confidence=result.confidence,
                          reason='path_review')
        if kind==VERIFY and result.status=='fallback':
            self.endpoint=Sample.observe(stamp,p,f)
            self.deadline=stamp+self.c['max_verify_ms']
        if kind==EXTRA and result.decision and result.decision not in self.remaining:
            return self.halt('conflict')
        if kind==VERIFY and result.status!='fallback':
            self.reviewed=(result.decision,) if result.decision else ()
        if kind==EXTRA and result.status=='candidate':
            # The inherited distance comparison has already rejected ties.
            result.labels=(result.prediction,)
        return result

    def review_paths(self,kind,result,now,stamp):
        """Combine admitted paths with measured motion. Never upgrade the guard."""
        votes=trajectory_votes(self.reviewed_pose,self.manual_match,self.path_match)
        rules=self.c['gestures']
        self.path_votes=tuple(d for d in votes if d in rules and rules[d].get('enabled',True))
        if result.decision:
            if result.decision in self.path_votes:
                self.path_review='corroborated'
            elif self.path_votes:
                self.path_review='different_path'
            return result
        if result.status!='unknown':
            return result
        if self.arc_reference or self.evidence.flip or self.evidence.curved():
            self.path_review='turn_or_arc'
            return result
        # Only a direction present in the actual trajectory may be recovered.
        # A static endpoint or a network label on its own cannot imply motion.
        movement=self.evidence.components(self.bias)
        if kind==EXTRA:
            movement=tuple(d for d in movement if d in self.remaining)
        supported=[d for d in self.path_votes if d in movement]
        if not supported:
            self.path_review=('weak_motion' if not movement else
                              'path_mismatch' if self.path_votes else 'no_path_vote')
            return result
        model=self.review_axis
        if (model in movement and model not in supported and model in rules
                and rules[model].get('enabled',True)):
            supported.append(model)
        if len(supported)>1:
            self.path_review='path_conflict'
            if kind==VERIFY:
                self.path_pending=True
                extra=self.request_extra(supported,self.review_scores,now,stamp)
                extra.axis,extra.confidence=result.axis,result.confidence
                return extra
            return result
        direction=supported[0]
        if model!=direction and not (model=='other' and self.nearest==direction):
            self.path_review='model_disagrees'
            return result
        self.path_review='recovered'
        result.status='preview'
        result.labels=(direction,)
        result.proposal=result.motion=direction
        result.reason='path_review'
        return result

    def resolve_directions(self,kind,axis,scores,motion,parts,down,now,stamp):
        if kind==VERIFY:
            # Include geometric left/up ambiguity, even if the direction
            # network would already choose one of the two.
            if self.reviewed_pose=='three' and motion=='raised' and 'left' in parts:
                self.contested=('left','raised')
            if self.contested:
                self.reviewed=tuple(dict.fromkeys((*self.contested,*self.reviewed)))
                self.contested=self.reviewed
            if len(self.reviewed)>1 and not down and motion not in ('cw','ccw'):
                return self.request_extra(self.reviewed,scores,now,stamp)
        return super().resolve_directions(kind,axis,scores,motion,parts,down,now,stamp)

    def review_samples(self,kind,p,stamp):
        # Re-evaluate the same hypothesis with a later endpoint on demand.
        group=self.review_group
        if kind==EXTRA:
            group=[*group[:2],self.shots[0]]
        samples=self.prefix_group+self.review_group
        if kind==EXTRA:
            samples=samples+self.shots
        self.action_poses=np.stack([s.pose for s in group])
        # VERIFY establishes finger identity. EXTRA updates displacement
        # from the last observed endpoint, including a partial release.
        pair=[s.pose for s in samples[-2:]]
        self.sweep=lateral_stroke(self.origin,*pair)
        self.three_tips=all(stroke_pose(s.pose)=='three' for s in self.review_group[-2:])
        if self.three_tips:
            self.sweep=lateral_stroke(self.prefix_group[0].pose,*pair) or self.sweep
        self.lift=None
        if (not self.evidence.flip and not self.evidence.curved()
                and not four_fingers_down(self.origin,p)):
            base=palm_area(samples[0].pose)
            rising=[s for s in samples if not s.motion.flip and (s.motion.linear()=='raised'
                    or lift_with_area(s.motion,base,palm_area(s.pose)))]
            if rising:
                self.lift=min(rising,key=lambda s:s.motion.dy)
        # A late triplet can contain only the hold or return. Use the ascent
        # and the middle of the area change, from received frames alone.
        if kind==EXTRA:
            self.model_frames=[self.review_group[0].frame,self.review_group[-1].frame,self.seq]
            model=np.stack([self.review_group[0].pose,self.review_group[-1].pose,p])
        elif (self.review_pose(self.action_poses,p,features(p))=='three'
              and three_left(samples[0].pose,p) and not self.evidence.flip):
            # The late samples can all be on the return stroke. Use the
            # departure and the leftmost transmitted position for the model.
            peak=min(samples[2:],key=lambda s:s.pose[[6,9],0].mean())
            middle=min((s for s in samples[1:] if s.ms<peak.ms),
                       key=lambda s:abs(s.ms-(samples[0].ms+peak.ms)/2))
            self.model_frames=[samples[0].frame,middle.frame,peak.frame]
            model=np.stack([samples[0].pose,middle.pose,peak.pose])
        elif self.lift and self.lift.frame>samples[0].frame and self.evidence.dy<0:
            peak=self.lift
            end=palm_area(peak.pose)
            middle=[s for s in samples if s.frame<peak.frame]
            mid=min(middle,key=lambda s:abs(s.motion.dy-peak.motion.dy/2)
                    +abs(palm_area(s.pose)-(base+end)/2)/max(base,end,1.))
            self.model_frames=[self.origin_frame,mid.frame,peak.frame]
            model=np.stack([self.origin,mid.pose,peak.pose])
        else:
            self.model_frames=[s.frame for s in group]
            model=self.action_poses
        return (model,
                np.stack([s.pose for s in samples]),[s.ms for s in samples])

    def review_pose(self,poses,p,f):
        pose=review_fingers(self.action_poses)
        if self.three_tips and (self.sweep or pointed_down(p)):
            return 'three'
        if pose=='other':
            if (all(finger_pose(q,features(q)) in ('three','other') for q in self.action_poses)
                    and any(finger_pose(q,features(q))=='three' for q in self.action_poses)
                    and all(three_left(self.prefix_group[0].pose,q) for q in self.action_poses)):
                return 'three'
            early=review_fingers([s.pose for s in self.prefix_group])
            if early in CIRCLE_TIPS:
                return early
        return pose

    def review_motion(self,kind,motion,down):
        learned=getattr(self,'turn_model',None) is not None
        # Geometry uses the mirrored display convention. In the trained lanes
        # only the labelled head should supply a user-facing rotation direction.
        if learned and motion in ('cw','ccw'):
            motion=''
        if kind==VERIFY:
            samples=self.prefix_group+self.review_group
            trace=getattr(self,'turn_trace',None)
            if trace is not None:
                from pc.v9_turn import describe
                self.turn_vector=describe(trace,[s.pose for s in samples])
                self.turn_info=dict(pose=trace.pose,count=trace.count,start=trace.start_ms,
                                    end=trace.end_ms,frames=[s.frame for s in samples])
                if self.turn_model is not None:
                    vote,score,cw=self.turn_model.predict(self.turn_vector)
                    self.turn_info.update(vote=vote,score=score,cw=cw)
                    if vote and not down and not self.evidence.flip:
                        self.turn_info['selected']=vote
                        self.reviewed_pose=trace.pose
                        self.turn_frames=self.turn_info['frames']
                        return vote
            seen=[finger_pose(s.pose,features(s.pose)) for s in samples]
            if (not learned and self.c.get('bridge_turns') and not down and not self.evidence.flip
                    and seen[-1] in CIRCLE_TIPS):
                for i,pose in enumerate(seen[:len(self.prefix_group)]):
                    if pose not in CIRCLE_TIPS:
                        continue
                    common=pose if pose==seen[-1] else 'two'
                    trail=samples[i:]
                    tips=[s.pose[list(CIRCLE_TIPS[common]),:2]*[640,360] for s in trail]
                    turn,idx=projected_turn(tips,features(trail[0].pose)['scale'])
                    if turn:
                        self.reviewed_pose=common
                        self.turn_frames=[trail[k].frame for k in idx]
                        self.bridged_turn=True
                        return turn
            if self.reviewed_pose in ('four','whole') and seen.count('four')+seen.count('whole')>=4:
                # A visible trajectory only. Never add this to candidates or
                # return it as an executable or preview gesture.
                tips=[s.pose[[6,9],:2]*[640,360] for s in samples]
                self.arc_reference,idx=projected_turn(tips,features(samples[0].pose)['scale'])
                if self.arc_reference:
                    self.turn_frames=[samples[i].frame for i in idx]
            if not learned and self.reviewed_pose in CIRCLE_TIPS and not down and not self.evidence.flip:
                trail=[]
                for shot,pose in zip(reversed(samples),reversed(seen)):
                    if pose not in CIRCLE_TIPS:
                        break
                    trail.append(shot)
                trail.reverse()
                tips=[s.pose[list(CIRCLE_TIPS[self.reviewed_pose]),:2]*[640,360] for s in trail]
                turn,idx=projected_turn(tips,features(samples[0].pose)['scale'])
                if turn:
                    self.turn_frames=[trail[i].frame for i in idx]
                    return turn
        if (not learned and kind==VERIFY and not down and self.reviewed_pose in CIRCLE_TIPS
                and self.evidence.curved() and not self.evidence.flip):
            samples=self.prefix_group+self.review_group
            moving=[]
            for s in reversed(samples):
                if finger_pose(s.pose,features(s.pose)) not in CIRCLE_TIPS:
                    break
                moving.append(s)
            moving.reverse()
            if len(moving)>=4:
                tips=[s.pose[list(CIRCLE_TIPS[self.reviewed_pose]),:2]*[640,360] for s in moving]
                self.turn_frames=[moving[i].frame for i in np.rint(np.linspace(0,len(moving)-1,4)).astype(int)]
                turn=position_turn(tips,self.evidence)
                if turn:
                    return turn
        if (self.sweep and not down and not self.evidence.curved()
                and self.reviewed_pose in ('three','four','whole') and not self.arc_reference
                and (not self.evidence.flip or self.reviewed_pose=='three')
                and motion in ('',self.sweep)):
            return self.sweep
        if (not motion and not down and not self.evidence.flip and not self.arc_reference
                and self.reviewed_pose in ('whole','four')
                and broad_left(self.origin,*self.action_poses[-2:])):
            return 'left'
        if (self.reviewed_pose=='three' and not down and not self.evidence.flip
                and motion not in ('cw','ccw')
                and three_left(self.prefix_group[0].pose,self.action_poses[-1])):
            return 'left'
        if motion or down or kind==EXTRA:
            return motion
        if 'left' in self.prefix and not self.evidence.flip:
            # A compact wrist stroke can return before VERIFY. Preserve the
            # transmitted left-pointing hand shape as a suggestion.
            if any('left' in candidates(features(s.pose),self.c)
                   for s in self.prefix_group+self.review_group):
                return 'left'
        if self.lift and self.evidence.dy<0 and 'raised' in self.first_labels:
            return 'raised'
        if (self.path_match.get('accepted') and self.path_match.get('label')=='双指向左'
                and 'left' in self.prefix and self.evidence.dx<0 and not self.evidence.flip):
            return 'left'
        return ''

    def request_extra(self,ranked,scores,now,stamp):
        remaining=tuple(dict.fromkeys(ranked))
        if len(remaining)<2:
            return self.halt('conflict')
        self.candidates=list(remaining)
        self.reviewed=self.remaining=remaining
        self.state='ambiguous'
        self.previous=scores
        return Result('fallback',remaining)
