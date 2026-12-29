"""Screen-relative stroke features shared by live sampling and wire review."""
import numpy as np

from pc.v8_flow import features
from pc.v9_trajectory import finger_pose

SIZE=np.array([640.,360.])


def stroke_pose(p):
    """Compare folded outer fingers with the extended pair under foreshortening."""
    f=features(p)
    pose=finger_pose(p,f)
    if pose=='other' and min(f['index'],f['middle'],f['thumb'])>.65:
        bones=(p[[6,9,11,13],:2]-p[[4,7,10,12],:2])*SIZE
        lengths=np.linalg.norm(bones,axis=1)
        if f['ratio']<.55 and np.all(lengths[2:]<.68*lengths[:2]):
            return 'three'
    return pose


def pointed_down(p):
    f=features(p)
    return f['y']>.78 and f['y']>abs(f['x']) and stroke_pose(p)=='three'


def raised_thumb(p):
    """Measure the thumb's own two segments instead of its distance to the index."""
    f=features(p)
    if f['maximum']>=.62 or f['face']>=-.12:
        return False
    q=p*[640,360,640]
    return (q[3,1]<q[4,1] and (q[2]-q[1])@(q[3]-q[2])>0
            and np.linalg.norm(q[3]-q[1])>.6*f['scale'])


def lateral_stroke(start,previous,end):
    """Require two actual endpoint observations supporting the same sweep."""
    size=features(start)['scale']
    for sign,name in ((1,'right'),(-1,'left')):
        # A short left stroke has more vertical tolerance than a right stroke.
        slope=1.55 if sign>0 else 1/1.55
        for p in (previous,end):
            direction=(p[[6,9],:2]-p[14,:2])*SIZE
            delta=(p[[6,9],:2]-start[[6,9],:2])*SIZE/size
            if (np.min(sign*direction[:,0])<=0 or
                sign*direction[:,0].mean()<slope*abs(direction[:,1].mean()) or
                np.min(sign*delta[:,0])<.55 or
                sign*delta[:,0].mean()<slope*abs(delta[:,1].mean())):
                break
        else:
            return name
    return ''


def broad_left(start,previous,end):
    """An upright fan can travel left without the fingers pointing horizontally."""
    size=features(start)['scale']
    for p in (previous,end):
        travel=(p[[6,9,14],:2]-start[[6,9,14],:2])*SIZE/size
        if (not np.all(-travel[:,0]>=np.maximum(.76,1.55*abs(travel[:,1])))
                or (p[[6,9],0].mean()-p[14,0])*640>-.35*size):
            return False
    return True
