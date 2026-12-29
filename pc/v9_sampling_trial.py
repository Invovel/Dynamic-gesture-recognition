"""Reproducible timing ablation on a completed session. Does not activate any bank."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from pc.v9_compare import replay,active_bundle
from pc.v9_import_140349 import grade, read
from pc.v9_phase import timing_profiles
from pc.v9_stroke_audit import validate


def trial(job):
    clip,bundle,seed,bridge=job
    profiles=timing_profiles(bundle,clip.stem) if seed is not None else None
    _,rows=replay(clip,bundle/'bank',['assist'],sampling_seed=seed,bridge_turns=bridge,
                  timing_profiles=profiles)
    validate(rows)
    first={x['session']:x['ms'] for x in rows if x['packet']=='FIRST'}
    gaps=[r['ms']-first[r['session']] for r in rows if r['packet']=='VERIFY']
    turns=[(r['frame'],r['gesture_id'])for r in rows if r['decision'] in ('cw','ccw')]
    starts=[r['frame'] for r in rows if r['packet']=='START']
    result=dict(seed=seed,bridge=bridge,starts=len(starts),verified=len(gaps),
                outputs=sum(bool(r['decision']) for r in rows),
                unknown=sum(r['receiver']=='unknown' for r in rows),
                simulated=sum(r['guard']=='pass' for r in rows),
                median_ms=float(np.median(gaps)) if gaps else None,
                p90_ms=round(float(np.percentile(gaps,90)),1) if gaps else None,
                cw=sum(x.endswith('_cw') for _,x in turns),ccw=sum(x.endswith('_ccw') for _,x in turns))
    intervals=[g for g in read(bundle/'intervals.json') if g['source']==clip.stem]
    if intervals:
        g=grade(intervals,rows)
        result.update(grouped=g['grouped'],wrong=g['wrong'],passed=g['passed'],negative=g['negative_alerts'])
    return result,starts,turns,[(r['frame'],r['packet'],r['sample_frames'],r['timing_family'],
                                r['timing_phases'],r['gesture_id'],r['guard'])
                               for r in rows if r['packet'] in ('FIRST','VERIFY','EXTRA')]


def run(clip,n,workers):
    bundle=active_bundle()
    dest=clip.parent/'timing-trials'
    dest.mkdir(exist_ok=True)
    profiles=timing_profiles(bundle,clip.stem)
    (dest/'profiles.json').write_text(json.dumps(profiles,ensure_ascii=False),encoding='utf8')
    jobs=[(clip,bundle,seed,bridge) for seed in [None,*range(n)] for bridge in (False,True)]
    with ProcessPoolExecutor(workers) as pool:
        results=list(pool.map(trial,jobs))
    starts=results[0][1]
    table=[]
    details=[]
    for info,_,turns,packets in results:
        # Map by original time interval, never by the changing trial session ID.
        info['turns']=' '.join(f"#{np.searchsorted(starts,t,side='right')}@{t}={d}" for t,d in turns)
        table.append(info)
        details.append(dict(seed=info['seed'],bridge=info['bridge'],packets=packets))
    with (dest/'trials.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (dest/'draws.json').write_text(json.dumps(details),encoding='utf8')
    print(dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('clips',type=Path,nargs='+')
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--workers',type=int,default=3)
    opts=p.parse_args()
    for path in opts.clips:
        run(path,opts.seeds,opts.workers)
