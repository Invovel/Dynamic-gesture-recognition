"""Learn empirical keyframe phases from labelled recordings. No classifier weights."""
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from pc.v8_flow import ROOT, IDS

GRID=np.linspace(0.,1.,101)
SLOTS=6


def phases(times,xy):
    """When does this action traverse each sixth of its measured path?"""
    t=np.asarray(times,float)
    if len(t)<SLOTS or np.any(np.diff(t)<=0) or not np.isfinite(xy).all():
        return None
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    if length[-1]<=0:
        return None
    knots=np.interp((np.arange(SLOTS)+.5)/SLOTS,length/length[-1],(t-t[0])/(t[-1]-t[0]))
    return knots,float(t[-1]-t[0])


def density(knots):
    """Gaussian kernels on normalized time, equal weight per demonstration."""
    a=np.asarray(knots,float)
    width=np.maximum(a.std(axis=0)*len(a)**(-.2),GRID[1])
    kernels=np.exp(-.5*((GRID-a[:,:,None])/width[:,None])**2)
    curves=(kernels/kernels.sum(axis=2,keepdims=True)).mean(axis=0)
    return curves


def train(bundle,exclude=None):
    def read(path):
        return json.loads(path.read_text(encoding='utf8'))
    rows=read(bundle/'bank'/'human.json')
    for folder in (bundle,bundle/'backup'/read(bundle/'backup'/'active.json')['version']
                   if (bundle/'backup'/'active.json').is_file() else None):
        if folder and (folder/'circle.json').is_file():
            rows.extend(read(folder/'circle.json'))
    by_source=defaultdict(list)
    for row in rows:
        if row['role'] in ('positive','circle') and row['source']!=exclude:
            by_source[row['source']].append(row)
    bank=defaultdict(list)
    for source,refs in by_source.items():
        file=ROOT/'Database'/'v9'/'comparison'/source/(source+'.npz')
        if not file.is_file():
            file=ROOT/'build'/'v9_single'/(source+'.npz')
        with np.load(file) as z:
            times,points,side=z['ms'],z['points'][:,0],z['side'][:,0]
        # Overlaps within the same annotated action contribute a single vote.
        intervals=[]
        for r in sorted(refs,key=lambda x:x['start']):
            label='circle' if r['role']=='circle' else r['label']
            if intervals and intervals[-1][0]==label and intervals[-1][2]>=r['start']:
                intervals[-1][2]=max(intervals[-1][2],r['end'])
            else:
                intervals.append([label,r['start'],r['end']])
        for label,start,end in intervals:
            clip=slice(start,end+1)
            tips=points[clip][:,list(IDS),:2]*[640,360]
            valid=(side[clip]>=.75)&np.isfinite(tips).all(axis=(1,2))
            if label=='circle':
                xy=tips[:,[6,9]].mean(axis=1)
            else:
                xy=tips[:,[0,3,6,9,11,13]].reshape(len(tips),-1)
            result=phases(times[clip][valid],xy[valid])
            if result is not None:
                phase,duration=result
                bank[label].append((phase,duration,[source,start,end]))
    model={}
    for label,group in bank.items():
        knots,durations,spans=zip(*group)
        curve=density(knots)
        model[label]=dict(density=curve.tolist(),duration=float(np.median(durations)),
                          modes=curve.argmax(axis=1).tolist(),spans=spans)
    if not model:
        raise ValueError('No labelled motion for timing profiles')
    return model


@lru_cache(maxsize=4)
def timing_profiles(bundle,exclude=None):
    return train(Path(bundle),exclude)


def draw_phases(curves,rng):
    """Condition each draw on a high-density region and strict time order."""
    curves=np.asarray(curves,float)
    peak=curves.max(axis=1,keepdims=True)
    weights=np.where(curves>=peak/2,curves,0.)
    # Dynamic programming sums the admissible suffix mass. This avoids sorting
    # independent draws, which would move samples into the wrong phase.
    for i in range(SLOTS-2,-1,-1):
        tail=np.cumsum(weights[i+1,::-1])[::-1]
        weights[i]*=np.r_[tail[1:],0.]
    if not weights[0].sum():
        raise ValueError('No ordered high-density timing support')
    chosen=[]
    start=0
    for w in weights:
        k=rng.choices(range(start,len(w)),weights=w[start:],k=1)[0]
        chosen.append(k)
        start=k+1
    return GRID[chosen]
