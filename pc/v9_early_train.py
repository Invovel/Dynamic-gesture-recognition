"""Fit prefix votes and a separate, read-only human reference index."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from pc.v8_flow import profile, select, features
from pc.v9_early import LABELS, FOLDER, prefix_features
from pc.v9_motion import inside_mask, MIN_INSIDE
from pc.v9_trajectory import Sample
from pc.v9_turn_train import DEST, OUT, RECORDING, SOURCE, active_bundle, read


def intervals(bundle):
    for g in read(bundle/'intervals.json'):
        if g['source']==SOURCE and g['role']=='positive' and g['label'] in LABELS:
            yield SOURCE,g['start'],g['end'],g['label'],g['id'],g['pose']
    log = (OUT/(RECORDING+'.jsonl')).read_text(encoding='utf8')
    starts = {r['session']:r['frame'] for r in map(json.loads,log.splitlines())
              if r.get('mode')=='assist' and r['packet']=='START'}
    with (DEST/'targets.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            n = int(row['round'])
            yield RECORDING,starts[n],int(row['frame']),row['target'],f'turn-review-{n}','three'


def observations(path):
    zone = profile()['zone']
    result = []
    with np.load(path) as z:
        for ms,points,side in zip(z['ms'],z['points'][:,0],z['side'][:,0],strict=True):
            if side<.75 or not np.isfinite(points).all():
                result.append(None)
                continue
            raw = points.copy()
            raw[:,0] = 1-raw[:,0]
            p = select(raw,partial=True)
            if inside_mask(p[:14],zone).sum()<MIN_INSIDE:
                result.append(None)
                continue
            result.append(Sample.observe(ms,p,features(p)))
    return result


def train(folder, seed=42):
    bundle = active_bundle()
    cache = {}
    x,y,items,omitted = [],[],[],[]
    for source,start,end,label,uid,pose in intervals(bundle):
        if source not in cache:
            cache[source] = observations(OUT/source/(source+'.npz'))
        group = [s for s in cache[source][start:end+1] if s is not None]
        if len(group)<6:
            omitted.append(uid)
            continue
        # One record per annotated action. Prefixes never count as trials.
        items.append(dict(id=uid,source=source,start=start,end=end,label=label,pose=pose,
                          features=prefix_features(group).tolist()))
        for stop in range(6,len(group)+1):
            v = prefix_features(group[:stop])
            x.append(v)
            y.append(LABELS.index(label))
            if label in ('cw','ccw'):
                mirror = v.copy()
                for i in (0,2,4):
                    mirror[i] *= -1
                    mirror[i+6],mirror[i+12] = -v[i+12],-v[i+6]
                mirror[21:24] *= -1
                mirror[[27,28]] *= -1
                x.append(mirror)
                y.append(LABELS.index('cw' if label=='ccw' else 'ccw'))
    if set(y)!=set(range(len(LABELS))):
        raise ValueError('Missing action class')
    cv2.setRNGSeed(seed)
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(10)
    model.setMinSampleCount(2)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER,100,0))
    if not model.train(np.asarray(x,np.float32),cv2.ml.ROW_SAMPLE,np.asarray(y,np.int32)):
        raise RuntimeError('Prefix training failed')
    folder.mkdir(parents=True,exist_ok=True)
    model.save(str(folder/'prefix.xml'))
    index = dict(seed=seed,bank=bundle.name,examples=len(x),omitted=omitted,items=items,
                 scale=np.maximum(np.std(x,axis=0),1e-6).tolist())
    (folder/'references.json').write_text(json.dumps(index,ensure_ascii=False),encoding='utf8')
    print('actions',len(items),'prefixes incl. mirrored turns',len(x),'omitted',omitted)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--folder',type=Path,default=FOLDER)
    train(p.parse_args().folder)
