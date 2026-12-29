"""A-side geometry in mirrored screen pixels. Only the fixed-size summary crosses the link."""
import math
import struct
from dataclasses import astuple, dataclass

import numpy as np


FINGER_NAMES={'two':'两指','three':'三指','four':'四指','whole':'全掌',
              'index':'食指','middle':'中指','thumb':'拇指','other':'其他','unknown':'—'}
CIRCLE_TIPS={'two':(6,9),'three':(3,6,9)}


def spread_hand(f):
    return f['minimum']>.68 and f['spread']>1.45 and f['thumb']>.65


def palm_area(p):
    """Projected wrist to index/little MCP triangle, in image pixels."""
    a,b=(p[[4,12],:2]-p[0,:2])*[640,360]
    return abs(a[0]*b[1]-a[1]*b[0])/2


def lift_with_area(e,base,area):
    """A short rise needs both vertical travel and visible area change."""
    return (not e.flip and not e.curved() and direction(e.dx,e.dy,.40)=='raised'
            and -e.dy>=.66*e.path and abs(area-base)>.14*base)


def finger_pose(p,f):
    """Label measured extension without changing the existing motion features."""
    if p is None:
        return 'unknown'
    q=p*[640,360,640]
    roots=q[[10,12]]
    outer=np.linalg.norm(q[[11,13]]-roots,axis=1)/np.maximum(np.linalg.norm(roots-q[0],axis=1),1.)
    index,middle,thumb=f['index']>.65,f['middle']>.65,f['thumb']>.65
    if index and middle:
        if np.all(outer>.68):
            return 'whole' if thumb else 'four'
        if np.all(outer<=.68):
            # A thumb extended alongside the index may be close to its MCP.
            # Check both thumb bones and which side of the hand the tip is on.
            proximal,distal=q[2]-q[1],q[3]-q[2]
            if proximal@distal>0 and (q[3]-q[4])@(q[4]-q[12])>0:
                thumb=True
            return 'three' if thumb else 'two'
    elif not np.any(outer>.68):
        if index:return 'index'
        if middle:return 'middle'
        if thumb:return 'thumb'
    return 'other'


def review_fingers(poses):
    from pc.v8_flow import features
    labels=[finger_pose(p,features(p)) for p in poses]
    # A transient thumb occlusion should not relabel a whole three-frame stroke.
    for pose in CIRCLE_TIPS:
        if labels.count(pose)>len(labels)//2:
            return pose
    return labels[-1]


def gesture_id(pose,decision):
    """Keep the original direction for scoring and commands, group display IDs."""
    if decision in ('left','right','raised','lowered','cw','ccw'):
        group='four' if pose=='whole' else pose
        return f'{group}_{decision}'
    return decision


def surface(f):
    if f is None:
        return 'unknown'
    return 'palm' if f['face'] > .35 else 'back' if f['face'] < -.35 else 'side'


def shape(f):
    if f is None:
        return 'unknown'
    if f['minimum'] > .68:
        return 'whole'
    if f['index'] > .65 and f['middle'] > .65:
        return 'pair'
    if f['index'] > .65:
        return 'index'
    if f['middle'] > .65:
        return 'middle'
    return 'thumb' if f['thumb'] > .65 else 'closed'


def direction(x, y, minimum):
    if abs(x) >= max(minimum, 1.55 * abs(y)):
        return 'right' if x > 0 else 'left'
    if abs(y) >= max(minimum, 1.55 * abs(x)):
        return 'lowered' if y > 0 else 'raised'
    return ''


def starting_bias(p):
    """Signed offset of the active fingers from the wrist/outer MCP axis."""
    q=p[:,:2]*[640,360]
    axis=q[[10,12]].mean(axis=0)-q[0]
    normal=np.array([-axis[1],axis[0]])
    if normal[0]<0:
        normal=-normal
    tips=q[[6,9]].mean(axis=0)-q[0]
    # A signed sine keeps the reference independent of image position and zoom.
    return float(np.clip(normal@tips/max(np.linalg.norm(axis)*np.linalg.norm(tips),1.),-1,1))


def lateral_direction(x,y,minimum,bias):
    # Allow the left and vertical sectors to overlap. B arbitrates the overlap.
    slope=1.55-(1.55-1/1.55)*max(0.,bias) if x<0 else 1.55
    if abs(x)>=max(minimum,slope*abs(y)):
        return 'left' if x<0 else 'right'
    return ''


def four_fingers_down(origin, current):
    """Pitch of the four fingers, independent of whole-hand translation."""
    def fingers(p):
        return (p[[6,9,11,13],:2]-p[[4,7,10,12],:2])*[640,360]
    start,end=fingers(origin),fingers(current)
    if not (np.all(end[:,1]>0) and np.all(end[:,1]>start[:,1])):
        return False
    # An initially upright fan now points down. A horizontal pointing
    # gesture can also leave all fingertips slightly below their knuckles.
    # Opposite lateral movements of two fingers must not cancel each other
    # and make a sideways fan look like a downward bend.
    return bool(start[:,1].mean()<0 and end[:,1].mean()>np.abs(end[:,0]).mean())


@dataclass
class Evidence:
    # Distances in palm lengths, angles in radians. Positive is clockwise (+y down).
    dx: float = 0
    dy: float = 0
    path: float = 0
    post_x: float = 0
    post_y: float = 0
    tip_x: float = 0
    tip_y: float = 0
    stroke_x: float = 0
    stroke_y: float = 0
    wrist: float = 0
    sweep: float = 0
    radius: float = 0
    arc: float = 0
    jitter: float = 0
    closure: float = 0
    flip_sign: int = 0
    stable: int = 0

    wire = struct.Struct('<15fbB')

    def pack(self):
        return self.wire.pack(*astuple(self))

    @classmethod
    def read(cls, data):
        if len(data) != cls.wire.size:
            raise ValueError('bad motion length')
        values = cls.wire.unpack(data)
        if (not all(math.isfinite(v) and abs(v) < 1000 for v in values)
                or values[-2] not in (-1, 0, 1) or values[-1] > 1
                or min(values[2], *values[11:15]) < 0):
            raise ValueError('bad motion fields')
        return cls(*values)

    @property
    def flip(self):
        return {-1:'palm_to_back', 0:'', 1:'back_to_palm'}[self.flip_sign]

    def early(self,bias=0.):
        return (lateral_direction(self.dx,self.dy,.25,bias) or direction(self.dx,self.dy,.25)
                or lateral_direction(self.tip_x,self.tip_y,.35,bias) or direction(self.tip_x,self.tip_y,.35)
                or ('left' if self.short_left(bias) else ''))

    def short_left(self,bias):
        # Fill the gap between the horizontal and vertical sectors for a
        # compact stroke. A curved prefix or a turn alone is not a stroke.
        return (bias>0 and self.dx<=-.25 and abs(self.dy)<1.55*abs(self.dx)
                and math.hypot(self.dx,self.dy)>=.76*self.path
                and not self.curved() and (not self.flip or self.post_x<0))

    def components(self,bias=0.):
        """Non-exclusive prefix evidence. Never sufficient to execute an action."""
        options=[]
        # Reuse the relative short-stroke compensation at the prediction stage.
        left=.25*(1-(1-.40/.57)*max(0.,bias))
        if self.dx<=-left or self.tip_x<=-.35:
            options.append('left')
        if self.dx>=.25 or self.tip_x>=.35:
            options.append('right')
        if self.dy>=.25 or self.tip_y>=.35:
            options.append('lowered')
        if self.dy<=-.25 or self.tip_y<=-.35:
            options.append('raised')
        return tuple(options)

    def curved(self):
        return abs(self.sweep)>.65 and self.jitter<=.09 and self.arc>.45

    def linear(self):
        # Motion in screen coordinates is independent of the palm normal.
        if self.curved():
            return ''
        vertical=direction(self.dx,self.dy,.55)
        if vertical=='raised' and not self.flip and -self.dy>=.66*self.path:
            return 'raised'
        return direction(self.dx,self.dy,max(.55,.76*self.path))

    def motion(self,bias=0.,fingers=None):
        if (fingers in CIRCLE_TIPS and abs(self.sweep) >= 2.25 and self.arc >= .8 and .2 <= self.radius <= 2
                and self.jitter <= .09 and not self.flip):
            return 'cw' if self.sweep > 0 else 'ccw'
        # Ignore the image displacement caused by turning the hand over itself.
        # A stroke on the new surface can point against the initial approach.
        if self.curved():
            return ''  # curved prefix, wait for more evidence
        stroke = (lateral_direction(self.stroke_x,self.stroke_y,.76,bias)
                  or direction(self.stroke_x, self.stroke_y, .76))
        if stroke:
            return stroke
        post = lateral_direction(self.post_x, self.post_y, .73,bias)
        if self.flip and post in ('left','right'):
            return post
        vertical = self.linear()
        if vertical in ('raised','lowered'):
            return vertical
        if (not self.flip and self.dx<=-.57 and -self.dx>=.66*self.path
                and direction(self.dx,self.dy,.57)=='left'):
            return 'left'
        # Use the existing short-turn and full-stroke distances as endpoints.
        # A leftward follow-through is also evidence when a turn lengthens the path.
        left=max(0.,bias)
        if self.dx<0 and left and abs(self.wrist)<1.25:
            threshold=.57-(.57-.40)*left
            if lateral_direction(self.dx,self.dy,threshold,bias)=='left':
                if (self.flip and self.post_x<0) or (not self.flip and abs(self.dx)>=.66*self.path):
                    return 'left'
        # A coordinated flip can have substantial motion before the new
        # surface is fully visible. Require continued travel along that axis.
        if abs(self.wrist)<1.25 and abs(self.dx) >= .66*self.path and abs(self.dx) > abs(self.tip_x)*.6:
            threshold=.40 if self.flip else .57
            if self.dx>0:
                threshold+=(.76-threshold)*max(0.,bias)
            horizontal = lateral_direction(self.dx,self.dy,threshold,bias)
            if horizontal in ('left','right') and (not self.flip or
                    (self.dx*self.post_x>0 and abs(self.post_x)>.25 and (abs(self.dy)<.16 or self.flip_sign>0))):
                return horizontal
        if math.hypot(self.dx, self.dy) < .45 and abs(self.wrist) < .55:
            return (lateral_direction(self.tip_x,self.tip_y,.80,bias)
                    or direction(self.tip_x, self.tip_y, .80))
        return ''


def measure_arc(track, e, minimum=7):
    """Fit the moving arc, excluding a stationary lead-in or jump to the perimeter."""
    if len(track) < minimum:
        return
    step = np.linalg.norm(np.diff(track, axis=0), axis=1)
    moving = np.flatnonzero(step > .015)
    if len(moving) < minimum-1:
        return
    first = moving[0]
    if step[first] > 2.8 * np.median(step[moving]):
        first += 1
    q = track[first:moving[-1]+2]
    if len(q) < minimum:
        return
    # Subtract the centroid for conditioning, and reject nearly straight samples.
    q = q - q.mean(axis=0)
    a = np.column_stack([2*q, np.ones(len(q))])
    fit, _, rank, _ = np.linalg.lstsq(a, (q*q).sum(axis=1), rcond=None)
    if rank < 3:
        return
    v = q - fit[:2]
    r = np.linalg.norm(v, axis=1)
    radius = float(r.mean())
    if not .1 <= radius <= 3:
        return
    turns = np.diff(np.unwrap(np.arctan2(v[:,1], v[:,0])))
    sweep = float(turns.sum())
    if np.max(abs(turns)) > 1.15 or abs(sweep) < .85 * abs(turns).sum():
        return
    e.sweep = sweep
    e.radius = radius
    e.jitter = float(r.std()/radius)
    e.arc = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    e.closure = float(np.linalg.norm(q[0]-q[-1])/radius)


def projected_turn(tips,size):
    """Allow an oblique circle to project to an ellipse. Use real tip positions."""
    if len(tips)<4:
        return '',[]
    tips=np.asarray(tips)/size
    center=tips.mean(1)
    span=np.ptp(center,axis=0)
    if min(span)<.4 or max(span)>4:
        return '',[]
    # Equal travel, not equal frame spacing. Check the winding of each
    # participating fingertip independently, including a three-finger thumb.
    path=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(center,axis=0),axis=1)])
    indices=np.argmin(abs(path[:,None]-np.linspace(0,path[-1],4)),axis=0)
    if np.any(np.diff(indices)<=0):
        return '',[]
    vectors=np.diff(tips[indices],axis=0)
    if np.any((vectors*vectors.mean(axis=1,keepdims=True)).sum(axis=2)<=0):
        return '',[]
    a,b=vectors[:-1],vectors[1:]
    bends=np.arctan2(a[...,0]*b[...,1]-a[...,1]*b[...,0],(a*b).sum(axis=2))
    sign=np.sign(bends[0,0])
    if not np.all(bends*sign>0) or np.any(abs(bends.sum(0))<2.25):
        return '',[]
    # Reject a narrow out-and-back with a single sharp change of direction.
    unit=(center-(center.max(0)+center.min(0))/2)/span
    delta=np.diff(np.unwrap(np.arctan2(unit[:,1],unit[:,0])))
    if delta.sum()*sign<max(np.pi,.85*abs(delta).sum()):
        return '',[]
    return ('cw' if sign>0 else 'ccw'),indices.tolist()


def position_turn(tips,e):
    """Three successive displacements from four existing fingertip positions."""
    if len(tips)<4 or e.flip or not e.curved() or not .2<=e.radius<=2:
        return ''
    idx=np.rint(np.linspace(0,len(tips)-1,4)).astype(int)
    moves=np.diff(np.asarray(tips)[idx],axis=0)
    # Every participating fingertip has to travel with the group. A stop,
    # straight stroke or reversal cannot supply two turns with the same sign.
    if np.any((moves*moves.mean(axis=1,keepdims=True)).sum(axis=2)<=0):
        return ''
    a,b=moves[:-1],moves[1:]
    turn=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    if not np.all(turn*e.sweep>0):
        return ''
    return 'cw' if e.sweep>0 else 'ccw'


def active_tips(samples,pose):
    """Read the latest uninterrupted set of moving fingertips."""
    suffix=[]
    for s in reversed(samples):
        if s.fingers not in CIRCLE_TIPS:
            if s.fingers=='other' and suffix and suffix[-1] is not None:
                suffix.append(None)
                continue
            break
        suffix.append(s.circle_points)
    return [q[1:] if pose=='two' else q for q in reversed(suffix) if q is not None]


@dataclass
class Sample:
    ms: float
    center: np.ndarray
    tip: np.ndarray
    wrist: float
    f: dict
    span_x: float
    fingers: str
    circle_points: np.ndarray
    upright_open: bool
    area: float

    @classmethod
    def observe(cls, ms, p, f):
        q = p[:,:2] * [640,360]
        axis = q[7] - q[0]
        tip = q[6] if shape(f) == 'index' else q[9] if shape(f) == 'middle' else (q[6]+q[9])/2
        fingers=finger_pose(p,f)
        return cls(ms, q[14], tip-q[14], math.atan2(axis[1],axis[0]), f, q[4,0]-q[12,0],
                   fingers,q[list(CIRCLE_TIPS['three'])],
                   bool(-axis[1]>abs(axis[0]) and spread_hand(f)),palm_area(p))


def finger_arc(samples,size,e):
    """Fit the moving fingertips independently of the face seen at START."""
    pose=samples[-1].fingers
    if pose not in CIRCLE_TIPS:
        return
    # The thumb can cross the index base during the arc. Keep the index
    # and middle history intact during a two/three-finger transition.
    if sum(s.fingers=='three' for s in list(samples)[-3:])>=2:
        pose='three'
    tips=np.array(active_tips(samples,pose))/size
    if len(tips)<4:
        return
    # A circling index next to a stationary middle finger can trace a
    # perfect mean circle. Check the signed turn of each participating tip.
    centroid=tips.mean(axis=1)
    arc=Evidence()
    measure_arc(centroid,arc,minimum=4)
    if not arc.sweep:
        return
    for track in tips.transpose(1,0,2):
        individual=Evidence()
        measure_arc(track,individual,minimum=4)
        if individual.sweep*arc.sweep<=0:
            return
    e.sweep,e.radius,e.arc,e.jitter,e.closure=arc.sweep,arc.radius,arc.arc,arc.jitter,arc.closure


def measure(samples, initial_sign=None):
    start, end = samples[0], samples[-1]
    size = start.f['scale']
    track = (np.array([s.center for s in samples])-start.center)/size
    path = np.linalg.norm(np.diff(track, axis=0), axis=1).sum()
    wrist = np.unwrap([s.wrist for s in samples])
    e = Evidence(*track[-1], path, wrist=wrist[-1]-wrist[0])
    # A spread hand may start on either surface or edge-on.
    sign, count, segment = initial_sign or 0, 0, 0
    span=start.span_x
    eligible=start.upright_open
    for i,s in enumerate(samples):
        face = s.f['face']
        if not sign and abs(face)>.4:
            sign = 1 if face>0 else -1
            span=s.span_x
        if sign*face>.4 and span*s.span_x>0:
            # Last clear original surface, not the compulsory START pose.
            # Edge-on intermediates and the final pose need not be spread.
            foreshortened=(i and s.fingers=='other' and s.f['thumb']>.65
                           and s.f['spread']>1.45 and s.area<samples[i-1].area)
            if not foreshortened:
                eligible=s.upright_open
        # A front/back turn reverses the lateral knuckle order. A vertical
        # bend can reverse the normal alone and must not count as a flip.
        if sign*face < -.4 and span*s.span_x<0:
            count += 1
            if count == 2:
                sign = -sign
                span = s.span_x
                e.flip_sign = sign if eligible else 0
                eligible=s.upright_open
                segment = i-1
                e.post_x, e.post_y = track[-1]-track[segment]
                count = 0
        else:
            count = 0
    faces = [s.f['face'] for s in samples]
    e.stable = int(max(faces)-min(faces) < .42 and abs(faces[-1]) > .4)
    # Measure rigid translation independently of forming a pointing pose.
    # Folding fingers, moving towards the lens and wrist flexion commonly
    # precede a downward stroke and are unreliable vertical evidence.
    for i, sample in enumerate(samples):
        if end.ms-sample.ms < 90:
            break
        a,b = sample.f,end.f
        if (i>=segment and shape(a)==shape(b) and shape(b) in ('index','pair','middle')
                and not (e.tip_x or e.tip_y)):
            e.tip_x, e.tip_y = (end.tip-sample.tip)/size
        if (abs(a['scale']/b['scale']-1)<.14
                and abs(a['spread']-b['spread'])<.28 and abs(a['ratio']-b['ratio'])<.16
                and abs(a['index']-b['index'])<.2 and abs(a['middle']-b['middle'])<.2):
            delta = track[-1]-track[i]
            length = np.linalg.norm(np.diff(track[i:], axis=0), axis=1).sum()
            if (np.linalg.norm(end.tip-sample.tip) < .24*size and
                    np.linalg.norm(delta) >= .85*length):
                e.stroke_x, e.stroke_y = delta
            break
    if end.fingers in CIRCLE_TIPS:
        finger_arc(samples,size,e)
    elif e.stable:
        # Only fingertip paths can become circle decisions.
        measure_arc(track,e)
    return e
