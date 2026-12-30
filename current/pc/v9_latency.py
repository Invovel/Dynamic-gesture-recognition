"""Paired V9 point replay. No camera, network, keyboard or mouse access."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pc.v9_compare import Lane, Observation
from pc.v9_early import EarlyModel, FOLDER
from pc.v9_turn_train import (OUT, SOURCE, RECORDING, WEIGHTS, TurnModel, timing_profiles,
                              active_bundle, validate, grade, read, write_table)

LATEST = '20261230_002532_081355'
SEEDS = {LATEST:22964957, RECORDING:3368698584, SOURCE:3368698584, '20261229_200832_937726':22964957}


def replay(source, seed, fast, timed, *, early_model=None):
    bundle = active_bundle()
    if fast and early_model is None:
        early_model = EarlyModel()
    lane = Lane('assist',bundle/'bank',live=timed,bridge_turns=True,sampling_seed=seed,
                timing_profiles=timing_profiles(bundle),turn_model=TurnModel.load(WEIGHTS),
                early_model=early_model if fast else None)
    events = []
    try:
        with np.load(OUT/source/(source+'.npz')) as z:
            stream=zip(z['ms'],z['side'],z['points'],z['costs'],strict=True)
            for i,(t,sides,raw,cost) in enumerate(stream):
                hands=[Observation('Left' if s>0 else 'Right',abs(s),p,None)
                       for s,p in zip(sides,raw) if s]
                if timed:
                    events.extend(lane.push(i,int(t),hands,perf_counter()-cost/1000))
                else:
                    row=lane.push(i,int(t),hands)
                    if row:
                        events.append(row)
    finally:
        if lane.link:
            events.extend(lane.link.close())
    validate(events)
    return events


def summary(values):
    return dict(n=len(values), **({k:round(float(fn(values)),2) for k,fn in
                [('median',np.median),('mean',np.mean),('p90',lambda a:np.percentile(a,90))]}
                if values else {}))


def metrics(events):
    offered = [e for e in events if e['packet']=='VERIFY']
    decisions = [e for e in events if e['decision']]
    return dict(verify=summary([e['response_ms'] for e in offered]),
                decisions=summary([e['response_ms'] for e in decisions]),
                rotations=summary([e['response_ms'] for e in decisions if e['decision'] in ('cw','ccw')]),
                early=sum(e['sample_reason']=='early_review' for e in offered),
                expired=sum(e['guard']=='expired' for e in events),
                unknown=sum(e['receiver']=='unknown' for e in events))


def compare(base, fast):
    # Early rearming can change session numbers. Freeze baseline time windows
    # and count duplicate outputs, missing answers and altered poses separately.
    starts=[e['frame'] for e in base if e['packet']=='START']+[float('inf')]
    rows=[]
    for i,(a,b) in enumerate(zip(starts,starts[1:])):
        before,after=([e for e in lane if a<=e['frame']<b and e['decision']] for lane in (base,fast))
        matched=len(before)==len(after)==1 and before[0]['gesture_id']==after[0]['gesture_id']
        # Anchor both measurements on the same baseline observation, including
        # when the faster lane rearms earlier. Never drop missing onset cases.
        origin=before[0]['first_progress_ms'] if before else None
        def elapsed(e):
            if origin is None or not e:
                return None
            row=e[0]
            return round(row['ms']+row['response_ms']-row['verify_ms']-origin,2)
        rows.append(dict(window=i+1,start=a,base=' '.join(e['gesture_id'] for e in before),
                         fast=' '.join(e['gesture_id'] for e in after),matched=matched,
                         progress=origin,base_motion=elapsed(before),fast_motion=elapsed(after),
                         baseline_ms=before[0]['response_ms'] if before else None,
                         early_ms=after[0]['response_ms'] if after else None))
    return rows


def run(source, seed, dest, timed):
    dest=dest/source/str(seed)/('worker' if timed else 'fixed')
    dest.mkdir(parents=True,exist_ok=True)
    base, fast = (replay(source,seed,on,timed) for on in (False, True))
    data = dict(source=source,seed=seed,timed=timed,base=metrics(base),fast=metrics(fast))
    if source==SOURCE:
        groups=read(active_bundle()/'intervals.json')
        for key,events in [('base',base),('fast',fast)]:
            score=grade(groups,events)
            data[key]['grouped']=score['grouped']
            data[key]['wrong']=score['wrong']
            data[key]['negative_alerts']=score['negative_alerts']
    pairs=compare(base,fast)
    write_table(dest/'paired.csv',pairs)
    for key,events,col in [('base',base,'baseline_ms'),('fast',fast,'early_ms')]:
        data[key]['paired']=summary([p[col] for p in pairs if p['matched']])
        data[key]['from_progress']=summary([p[key+'_motion'] for p in pairs
                                            if p['matched'] and p['progress'] is not None])
        (dest/(key+'.json')).write_text(json.dumps(events,default=int,ensure_ascii=False),encoding='utf8')
    (dest/'metrics.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(data,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sources',nargs='*',default=list(SEEDS))
    p.add_argument('--seed',type=int)
    p.add_argument('--worker',action='store_true')
    p.add_argument('--dest',type=Path,default=FOLDER/'latency')
    args=p.parse_args()
    for src in args.sources:
        run(src,args.seed if args.seed is not None else SEEDS[src],args.dest,args.worker)
