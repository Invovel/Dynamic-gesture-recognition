"""Sparse V9 preview. A measures continuous movement, B sees only wire packets."""
from collections import deque

import numpy as np
from pc.teacher import IDS

from pc.v8_flow import (Camera, Receiver, Result, profile, calibration, unpack, FIRST,
                        VERIFY, EXTRA, STOP, CANCEL, REASONS, pack, candidates, change, select, shortlist)
from pc.v9_direction import OUT, MODEL, Model, describe, image_points, LABELS
from pc.v9_trajectory import (CIRCLE_TIPS, Sample, Evidence, direction, finger_pose, spread_hand,
                              active_tips, position_turn,
                              four_fingers_down, lift_with_area, measure, surface, starting_bias)
from pc.v9_paths import directional_paths, match_path


def downward(start, end):
    return (start['y']<-.75 and end['y']>.6 and end['y']-start['y']>1.5
            and -.2<end['x']<1.15 and end['ratio']<.8 and end['middle']>1)


def start_hand(f):
    return surface(f)!='back' and spread_hand(f)


LANDMARKS = len(IDS)
MIN_INSIDE = 10


def inside_mask(points,zone):
    """Use just the fourteen measured points. Never count the derived center."""
    if points.shape!=(LANDMARKS,3):
        raise ValueError('Expected the 14 measured V9 points')
    x,y,u,v=zone
    return ((points[:,0]>=x)&(points[:,0]<=u)&
            (points[:,1]>=y)&(points[:,1]<=v))


def pose_options(labels, f, e):
    # The V8 back prototype describes surface only. On a flip a rightward
    # finger pose must also have distinctly folded outer fingers.
    excluded = {'back'}
    if e.flip:
        excluded.add('raised')
        if f['ratio']>.55:
            excluded.add('right')
    return [label for label in labels if label not in excluded]


class MotionCamera(Camera):
    protocol = 9
    position_review = False
    is_open = staticmethod(start_hand)
    still_open = staticmethod(spread_hand)
    inside_count = 0
    points = None
    landmarks = None
    in_box = None
    visibility_reason = ''
    preview_direction = ''

    def in_range(self,f,c,start=None):
        return self.inside_count>=MIN_INSIDE

    def choices(self,f):
        # The mask is a set, not a top-1 classifier. Include motion even when
        # a turned hand looks like an unrelated static pose.
        poses=shortlist(f,self.c,exclude=('back',))
        motion=self.evidence.components(self.bias)
        start_hint='left' if self.bias>0 else 'right' if self.bias<0 else ''
        labels=(*motion,self.preview_direction,start_hint,*poses)
        return [l for l in dict.fromkeys(labels)
                if l in self.c['gestures'] and self.c['gestures'][l].get('enabled',True)]

    def can_start(self):
        return self.state in ('idle','locked')

    def push(self,i,ms,side,points,missing='missing_landmarks'):
        if ms<=self.last:
            return
        if self.state=='locked':
            self.preview_direction=''
        self.points=None
        self.landmarks=None
        self.in_box=None
        self.inside_count=0
        if points is not None and side<.75:
            points=None
            missing='left_unconfirmed'
        self.visibility_reason=missing or 'missing_landmarks'
        if points is None:
            return super().push(i,ms,side,None,self.visibility_reason)
        if points.shape!=(21,3):
            raise ValueError('Expected the original 21 camera landmarks')
        self.landmarks=points[list(IDS)]
        if not inside_mask(self.landmarks,(0,0,1,1)).any():
            return super().push(i,ms,side,None,self.visibility_reason)
        self.in_box=inside_mask(self.landmarks,self.c['zone'])
        self.inside_count=int(self.in_box.sum())
        self.points=select(points,partial=True)
        if self.inside_count<MIN_INSIDE:
            self.last=ms
            self.visibility_reason='coverage_cancel'
            active=self.state in ('open','first','fallback')
            self.clear()
            self.preview_direction=''
            if active:
                return pack(CANCEL,self.session,i,ms,side,None,calibration(self.c),version=9)
            return
        if self.points is None:
            return super().push(i,ms,side,None,'missing_landmarks')
        self.visibility_reason=''
        packet=super().push(i,ms,side,self.points,missing)
        if packet and packet[1]==CANCEL:
            self.preview_direction=''
        return packet

    def begin(self, ms, p, f):
        self.preview_direction=''
        self.origin = p.copy()
        self.bias=starting_bias(self.origin)
        self.samples = deque([Sample.observe(ms,p,f)], maxlen=64)
        self.initial_sign = int(np.sign(f['face'])) if abs(f['face'])>.4 else 0

    def encode(self, kind, data):
        if kind in (FIRST,VERIFY,EXTRA):
            return data + self.evidence.pack()
        return data

    def sample(self, ms, p, f, palm, send):
        if self.state not in ('open','first','fallback'):
            return
        self.samples.append(Sample.observe(ms,p,f))
        down = four_fingers_down(self.origin,p)
        if self.state == 'open':
            while len(self.samples)>2 and ms-self.samples[0].ms > 280:
                self.samples.popleft()
            self.evidence = measure(self.samples,self.initial_sign)
            posture = self.falls>=2 and change(f,self.anchor)>.4
            if down:
                self.evidence.flip_sign=0
            self.preview_direction='lowered' if down else self.evidence.early(self.bias)
            if not (posture or self.preview_direction or self.evidence.flip
                    or self.evidence.curved()):
                return
            self.first = ms
            self.previous = self.depart = f
            self.state = 'first'
            return send(FIRST)

        self.evidence = e = measure(self.samples,self.initial_sign)
        if down:
            e.flip_sign=0
        if self.state == 'fallback':
            self.state = 'locked'
            return send(EXTRA)
        age = ms-self.first
        step = change(f,self.previous)
        self.previous = f
        if not self.position_review and age > self.c['max_verify_ms']:
            self.state = 'locked'
            return send(STOP,'conflict' if e.flip and abs(e.post_x)>.45 else 'verify_timeout')
        # Intermediate frames stay local. Only the chosen keyframe transmits
        # the updated candidate mask. The FIRST clock never restarts.
        self.preview_direction='lowered' if down else e.early(self.bias) or self.preview_direction
        if age < self.c['min_verify_ms']:
            return
        if down:
            self.state='locked'
            return send(VERIFY)
        # A turn is tentative. Wait for a transverse stroke or a stable end
        # surface, without restarting FIRST or borrowing the EXTRA budget.
        poses = pose_options(candidates(f,self.c),f,e)
        fingers=self.samples[-1].fingers
        motion=e.motion(self.bias,fingers)
        if not motion and lift_with_area(e,self.samples[0].area,self.samples[-1].area):
            motion='raised'
        if fingers in CIRCLE_TIPS and e.curved():
            self.preview_direction='cw' if e.sweep>0 else 'ccw'
            if motion in ('cw','ccw') or (self.position_review and position_turn(active_tips(self.samples,fingers),e)):
                self.state='locked'
                return send(VERIFY)
            return
        if not motion and 'left' in poses and f['x']<self.anchor['x'] and self.bias>0:
            self.preview_direction='left'
        if (self.c.get('assist') and downward(self.depart,f) and not motion
                and 'lowered' in shortlist(f,self.c,exclude=('back',))):
            self.state = 'locked'
            return send(VERIFY)
        settled = (poses and not palm and step<.48 and change(f,self.anchor)>.75
                   and (change(f,self.depart)>.65 or age>=260))
        # Wait while the hand is still moving laterally, particularly just
        # after a turn. Reject an out-and-back tilt as a standalone flip.
        previous = self.samples[-min(3,len(self.samples))]
        lateral,vertical = (self.samples[-1].center-previous.center)/f['scale']
        quiet = (abs(lateral)<.08 or lateral*e.dx<0) and abs(vertical)<.15
        flip_ready = (e.flip and quiet and age>=min(330,self.c['max_verify_ms']-self.c['expected_period_ms'])
                      and surface(f) == ('back' if e.flip_sign<0 else 'palm'))
        if 'raised' in poses and (age<180 or abs(e.dx)>.45 or abs(e.dy)<.15 or
                                  (e.path>1 and abs(e.dy)<.25)):
            settled = False
        # A rising palm with folding fingers is also the lead-in to a
        # downstroke. Keep the preview while the two signals disagree.
        open_lift=(fingers in ('whole','four') and not e.flip
                   and self.depart['minimum']>.68)
        if motion=='raised' and not settled and e.stroke_y>-.55 and e.tip_y>-.80 and not open_lift:
            if f['ratio']<self.depart['ratio'] or (p[11,1]>p[10,1] and p[13,1]>p[12,1]):
                return
        if motion or settled or flip_ready or (quiet and e.short_left(self.bias)):
            self.state = 'locked'
            return send(VERIFY)


class MotionReceiver(Receiver):
    is_open = staticmethod(start_hand)

    @staticmethod
    def in_range(f,c,start=None):
        # A already counted the 14 measured points before quantization.
        return True

    def __init__(self, c, bank):
        super().__init__(c, bank)
        self.filter = Model()
        self.axis = Model(MODEL.with_name('axis.npz'))
        self.evidence = None
        self.predicted = ''
        self.prefix = ()
        self.first_labels = ()
        self.contested = ()
        self.nearest = ''
        self.template_distance = None
        self.reviewed = ()
        self.path_match={}
        if c['use_templates']:
            for family in ('双指','整掌'):
                directional_paths(family)

    def decode(self, data):
        if len(data)<2:
            raise ValueError('truncated')
        if data[1] in (FIRST,VERIFY,EXTRA):
            self.evidence = Evidence.read(data[114:])
            data = data[:114]
        else:
            self.evidence = None
        return unpack(data, calibration(self.c), protocol=9)

    def push(self, data, now, completed=None):
        self.reviewed_pose=''
        result = super().push(data,now,completed)
        if result.status=='armed':
            self.start_ms=self.stamp
            self.path_match={}
            self.bias=starting_bias(self.origin)
            self.prefix=self.first_labels=self.contested=()
            self.nearest=''
            self.template_distance=None
            self.reviewed=()
        if result.status=='armed' or result.decision or result.status=='cancel':
            self.predicted=''
        if result.status == 'first':
            e = self.evidence
            early = 'lowered' if four_fingers_down(self.origin,self.depart) else e.early(self.bias)
            self.predicted = early
            result.motion = early
            result.flip = e.flip
            self.prefix=tuple(l for l in e.components(self.bias) if l in self.offered)
            labels = [*self.prefix,early,e.flip,*result.labels,*self.offered]
            if finger_pose(self.depart,self.first) in CIRCLE_TIPS:
                labels.extend(('cw','ccw'))
            self.first_labels=result.labels=tuple(dict.fromkeys(l for l in labels if l and l!='back'))
        elif result.status in REASONS and len(data)>1 and data[1]==STOP:
            # A departing left hand may be reported as "left_unconfirmed"
            # when the mouse hand stays visible. Preserve the same prediction.
            result.motion=self.predicted
        return result

    def resolve_directions(self,kind,axis,scores,motion,parts,down,now,stamp):
        """Resolve left vs down/right from transmitted data only."""
        poses=self.candidates
        if kind==VERIFY:
            enabled=self.c['gestures'].get('left',{}).get('enabled',True)
            drifting_left='left' in self.first_labels and self.evidence.dx<0
            left=enabled and ('left' in self.prefix or 'left' in parts or 'left' in poses
                              or (drifting_left and 'right' in poses))
            alternatives=[l for l in ('lowered','right') if l==motion or l in poses]
            if (motion=='left' and 'lowered' in parts and self.nearest=='lowered'
                    and 'lowered' not in alternatives):
                alternatives.append('lowered')
            if left and alternatives and motion in ('','lowered','right','left'):
                self.contested=('left',*alternatives)
        if not self.contested:
            return None
        self.reviewed=self.contested
        if kind==VERIFY and self.adaptive_sampling:
            return self.request_extra(self.contested,scores,now,stamp)
        # The conditional direction network cannot prove a stroke happened.
        # A matching final pose alone cannot reverse a leftward prefix.
        evidence=set(parts)
        if motion:
            evidence.add(motion)
        if down:
            evidence.add('lowered')
        if 'left' in self.prefix and self.evidence.dx<0:
            evidence.add('left')
        if 'right' in self.contested and 'left' in self.prefix and motion!='right':
            evidence.discard('right')
        if motion=='left' and not down and 'lowered' not in poses:
            evidence.discard('lowered')
        if (axis in self.contested and axis in evidence
                and (self.nearest not in self.contested or self.nearest==axis)):
            self.state='idle'
            if axis in poses and self.nearest==axis:
                return Result('candidate',(axis,),axis,self.c['gestures'][axis].get('command') or '')
            # Without a matching pose the model may suggest, never authorize.
            reason='four_fingers_down' if down and axis=='lowered' else 'model_suggestion'
            return Result('preview',(axis,),proposal=axis,reason=reason)
        if kind==VERIFY:
            self.candidates=list(self.contested)
            return self.request_extra(self.contested,scores,now,stamp)
        return self.halt('conflict')

    def review_samples(self,kind,p,stamp):
        poses=np.stack([self.origin,self.depart,p])
        return poses,poses,[self.start_ms,self.first_ms,stamp]

    def review_pose(self,poses,p,f):
        return finger_pose(p,f)

    def review_motion(self,kind,motion,down):
        return motion

    def review(self, kind, f, p, now, stamp):
        if not self.adaptive_sampling and kind==VERIFY and stamp-self.first_ms > self.c['max_verify_ms']+.001:
            return self.halt('old')
        e = self.evidence
        poses,path_poses,path_ms=self.review_samples(kind,p,stamp)
        x = describe(image_points(poses))
        fingers=self.reviewed_pose=self.review_pose(poses,p,f)
        if self.c['use_templates']:
            self.path_match=match_path(path_poses,path_ms,fingers)
        axis, score = self.axis.decide(x)
        self.review_axis=axis
        prob = 1-float(self.filter.scores(x)[4])
        down = four_fingers_down(self.origin,p)
        motion = 'lowered' if down else e.motion(self.bias,fingers)
        if not motion and e.short_left(self.bias):
            motion='left'
        motion=self.review_motion(kind,motion,down)
        # A static surface can never be a decision. Preserve the original pose
        # bank for finger gestures, independently of translation and rotation.
        self.candidates = pose_options(self.candidates,f,e)
        parts=e.components(self.bias)
        scores=self.bank.distances(f) if self.c['use_templates'] else {}
        self.review_scores=scores
        rules=self.c['gestures']
        matches={l:d for l,d in scores.items() if l in LABELS[:4] and l in rules
                 and rules[l].get('enabled',True) and d<=rules[l].get('radius',1.5)}
        self.nearest=min(matches,key=matches.get,default='')
        self.template_distance=matches.get(self.nearest)
        # A four-finger bend is its own pose. The old two-finger down bounds
        # require tucked outer fingers and cannot validate an open fan.
        if (down and axis==self.nearest=='lowered' and min(scores,key=scores.get)=='lowered'
                and 'lowered' not in self.candidates and (kind==VERIFY or 'lowered' in self.contested)):
            self.candidates.append('lowered')
        self.reviewed=tuple(dict.fromkeys(l for l in (motion,*self.candidates) if l))
        if motion in LABELS[:4] and (motion not in rules or not rules[motion].get('enabled',True)):
            return self.halt('disabled')
        result=self.resolve_directions(kind,axis,scores,motion,parts,down,now,stamp)
        if kind==EXTRA and not self.contested:
            # Resolve only the original remaining candidates.
            motion = ''
        if result is not None:
            motion=result.decision
        elif (motion=='lowered' and not down and e.flip and axis!='lowered'
              and direction(e.post_x,e.post_y,.55)!='lowered'
              and e.stroke_y<.76 and e.tip_y<.80):
            # A turn can move the center down without a downward stroke.
            result=self.halt('conflict')
        elif motion:
            if motion in self.candidates:
                self.candidates = [motion]
                result = super().review(kind,f,p,now,stamp)
                if motion=='left' and result.status in ('unseen','distance'):
                    result = Result('preview',(motion,),proposal=motion,reason='trajectory_only')
            else:
                self.state = 'idle'
                reason='four_fingers_down' if down else 'trajectory_only'
                if motion=='left' and self.nearest==motion and min(scores,key=scores.get)==motion:
                    reason='near_template'
                result = Result('preview',(motion,),proposal=motion,reason=reason)
        elif self.candidates or kind==EXTRA:
            offered = tuple(self.candidates)
            result = super().review(kind,f,p,now,stamp)
            if result.status=='unseen' and axis in offered and score>=.85:
                result = Result('preview',offered,proposal=axis,reason='unseen')
        elif (self.c.get('assist') and self.c['use_templates'] and downward(self.first,f)
              and 'lowered' in shortlist(f,self.c,exclude=('back',))):
            # A borderline end pose can only produce a preview. Require
            # direction evidence and the nearest stored pose to agree.
            bound = min(.8,self.c['gestures']['lowered'].get('radius',1.5))
            if scores.get('lowered',9)<=bound and min(scores,key=scores.get)=='lowered':
                self.state='idle'
                result=Result('preview',('lowered',),proposal='lowered',reason='near_template')
            else:
                result=self.halt('distance' if 'lowered' in scores else 'unseen')
        elif e.flip and surface(f)==('back' if e.flip_sign<0 else 'palm'):
            self.state = 'idle'
            result = Result('preview',(e.flip,),proposal=e.flip,reason='surface_transition')
        else:
            result = self.halt('conflict' if e.flip else 'unknown')
        if result.status=='candidate' and result.prediction in LABELS[:4]:
            label=result.prediction
            if axis!=label or self.nearest!=label:
                result=Result('preview',result.labels,proposal=label,reason='review_disagrees')
        result.motion = motion or (result.decision if result.decision in LABELS[:4] else '')
        if not result.decision and result.motion in LABELS[:4]:
            self.predicted=result.motion
        result.flip = e.flip
        result.axis = f'{axis} {score:.2f}  move {prob:.2f}'
        result.confidence = score
        return result


def replay():
    import csv
    from pc.v7_replay import targets
    from pc.v8_bank import Bank,DEST
    c = profile()
    audit = []
    for k in range(18,22):
        cam = MotionCamera(c)
        rx = MotionReceiver(c,Bank(c,DEST/f'without_D{k}'))
        used = set()
        with np.load(DEST/f'D{k}.npz') as z:
            for i,(ms,side,raw) in enumerate(zip(z['ms'],z['side'],z['points'])):
                data = cam.push(i,ms,side,raw if np.isfinite(raw).all() else None)
                if not data:
                    continue
                result = rx.push(data,ms+15)
                if data[1]==VERIFY:
                    cam.request(result.status=='fallback')
                if not result.decision:
                    continue
                ref = next(((a,l) for a,b,l in targets(k) if a-4<=i<=b+2 and a not in used),None)
                label = ref[1] if ref else 'none'
                # Historic back windows describe appearance, not independent intent.
                match = result.decision==label or (label=='back' and result.decision=='palm_to_back')
                if match:
                    used.add(ref[0])
                audit.append([k,cam.session,i,label,result.decision,result.reason or result.status,match])
    with (OUT/'motion_preview.csv').open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.writer(h)
        w.writerow(['clip','session','frame','reference_window','preview','reason','appearance_match'])
        w.writerows(audit)
    print('appearance matches',sum(a[-1] for a in audit),'outputs',len(audit))


if __name__=='__main__':
    replay()
