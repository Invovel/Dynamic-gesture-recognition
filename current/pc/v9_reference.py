"""Read the human references associated with a particular V9 pose bank."""
import json
from pathlib import Path

import numpy as np

from pc.v9_trajectory import palm_area
from pc.whitelist import describe, distances, MIN_MARGIN, path_radius
from pc.v9_whitelist import DIRECTIONS, FAMILIES


def read_references(bank):
    folder=getattr(bank,'folder',None)
    if not isinstance(folder,(str,Path)):
        return []
    path=Path(folder)/'human.json'
    return json.loads(path.read_text(encoding='utf8')) if path.is_file() else []


def pose_trace(poses,times):
    """Shape path, wrist direction and projected area, in mirrored image axes."""
    xy=np.full((len(poses),2,15,2),np.nan)
    xy[:,0]=poses[:,:,:2]
    desc,error=describe(xy,times,size=(640,360),long=True)
    p=xy[:,0]*[640,360]
    axes=np.stack([p[:,7],p[:,[6,9]].mean(1)],axis=1)-p[:,0,None]
    tilt=axes[:,:,0]/np.maximum(1,np.linalg.norm(axes,axis=2))
    area=np.array([palm_area(q) for q in poses])
    return dict(path=desc['path'] if desc else None,quality=error,
                tilt=tilt.max(0).round(5).tolist(),
                area=np.round([area[0],area.min(),area.max(),area[-1]],1).tolist())


def nearest_turn(tilt,refs):
    """Compare the peak wrist and finger angles to labeled right strokes and flips."""
    groups={}
    for ref in refs:
        if ref['pose']!='whole' or ref['label'] not in ('right','palm_to_back','back_to_palm'):
            continue
        name='right' if ref['label']=='right' else 'flip'
        dist=float(np.linalg.norm(np.subtract(tilt,ref['tilt'])))
        groups[name]=min((dist,ref['id']),groups.get(name,(float('inf'),'')))
    if len(groups)!=2:
        return {}
    (label,(best,uid)),(_, (second,_))=sorted(groups.items(),key=lambda item:item[1])
    if second==0 or 1-best/second<MIN_MARGIN:
        return {}
    return dict(label=label,reference=uid,distance=round(best,4),method='turn')


def reference_radii(refs):
    """Apply the archived path metric separately to each human pose and direction."""
    groups={}
    for r in refs:
        if r.get('path') and r['label'] in DIRECTIONS.values():
            groups.setdefault((r['pose'],r['label']),[]).append(r)
    limits={}
    for key,rows in groups.items():
        paths=[r['path'] for r in rows]
        nearest=[]
        for row,ds in zip(rows,distances(paths,paths)):
            other=[d for d,r in zip(ds,rows) if r['source']!=row['source']]
            if other:
                nearest.append(min(other))
        limits[key]=path_radius(nearest)
    return limits


def reference_match(poses,times,pose,refs,turn=False,radii=None):
    if not refs:
        return {}
    trace=pose_trace(poses,times)
    if turn:
        return nearest_turn(trace['tilt'],refs)
    # Preserve the closest reference for inspection even if it cannot vote.
    group='whole' if pose=='four' else pose
    pool=[r for r in refs if r['pose']==group and r['path']]
    if not pool or not trace['path']:
        return {}
    ds=distances([trace['path']],[r['path'] for r in pool])[0]
    i=int(ds.argmin())
    label=pool[i]['label']
    match=dict(label=label,reference=pool[i]['id'],distance=round(float(ds[i]),4),method='path')
    if radii is not None and (group,label) in radii:
        radius=radii[group,label]
        other=[d for d,r in zip(ds,pool) if r['label']!=label]
        runner_up=min(other,default=0.)
        margin=1-ds[i]/runner_up if runner_up>0 else 0.
        match.update(radius=round(radius,4),margin=round(float(margin),4),
                     accepted=bool(ds[i]<=radius and margin>=MIN_MARGIN))
    return match


def trajectory_votes(pose,manual,archive):
    """Motion references can support a preview, never an executable command."""
    family=FAMILIES.get(pose)
    if not family:
        return ()
    votes=[]
    if (manual.get('method')=='path' and manual.get('accepted')
            and manual.get('label') in DIRECTIONS.values()):
        votes.append(manual['label'])
    if archive.get('accepted'):
        for suffix,direction in DIRECTIONS.items():
            if archive.get('label')==family+'向'+suffix and direction not in votes:
                votes.append(direction)
    return tuple(votes)
