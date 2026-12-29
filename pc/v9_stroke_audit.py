"""Replay 14:03:49 with and without source references. Never activates a bank."""
import csv
from collections import Counter

import numpy as np

from pc.v9_compare import Lane, Observation
from pc.v9_import_140349 import (CACHE, SESSION, SOURCE, ROLES, active_bundle, grade,
                                 read, replay, save, score, gesture_id)
from pc.v9_reference import reference_match


def trace_audit(src,bank,groups):
    """Score transmitted poses against other intervals only, after the final guard."""
    lane=Lane('assist',bank)
    events=[]
    refs=read(bank/'human.json')
    positives=[g for g in groups if g['role']=='positive']
    with np.load(src) as z:
        stream=zip(z['ms'],z['points'],z['side'],strict=True)
        for i,(ms,points,sides) in enumerate(stream):
            hands=[Observation('Left' if s>0 else 'Right',abs(s),p,None)
                   for p,s in zip(points,sides) if s]
            e=lane.push(i,ms,hands)
            if not e:
                continue
            e=dict(clip=src.stem,**e)
            events.append(e)
            if not e['decision']:
                continue
            group=next((g for g in positives if g['start']<=i<=g['end']),None)
            if not group:
                continue
            shots=lane.rx.prefix_group+lane.rx.review_group
            if e['packet']=='EXTRA':
                shots=shots+lane.rx.shots
            pool=[r for r in refs if r['source']!=SOURCE or
                  r['end']<min(group['start'],shots[0].frame) or r['start']>group['end']]
            match=reference_match(np.stack([s.pose for s in shots]),[s.ms for s in shots],
                                  e['finger_pose'],pool)
            e['other_interval']=match
    return i+1,events


def validate(events):
    first={}
    verified={}
    passed=set()
    for e in events:
        session=e['session']
        packet=e['packet']
        frames=e['sample_frames']
        if packet in ('FIRST','VERIFY'):
            if len(set(frames))!=3 or sorted(frames)!=frames or frames[-1]!=e['frame']:
                raise ValueError(('bad triplet',session,frames))
            if packet=='FIRST':
                first[session]=frames
            else:
                if first[session][-1]>=frames[0]:
                    raise ValueError(('overlap',session,frames))
                verified[session]=e
        if e['guard']=='pass':
            if session not in verified or session in passed or packet not in ('VERIFY','EXTRA'):
                raise ValueError(('invalid pass',session))
            if packet=='EXTRA' and (verified[session]['receiver']!='fallback'
                                    or verified[session]['frame']>=e['frame']):
                raise ValueError(('invalid reserve',session))
            passed.add(session)


def analyze(groups,events):
    extra=[]
    result=grade(groups,events)
    mismatches=[]
    for e in events:
        if not e['decision']:
            continue
        active=[g for g in groups if g['start']<=e['frame']<=g['end']]
        target=next((g for g in active if g['role']=='positive'),None)
        if target is None:
            extra.append([e['frame'],e['gesture_id'],e['guard'],[g['role'] for g in active]])
        elif e['gesture_id']!=gesture_id(target['pose'],target['label']):
            mismatches.append([e['frame'],e['gesture_id']])
    result.update(outside=extra,incorrect_events=mismatches,
                  selectors=Counter(e.get('sample_reason','') for e in events if e['packet']=='VERIFY'))
    return result


def write_table(path,groups,before,after,excluded):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        table=csv.writer(file)
        table.writerow(['原标注次数及逐段帧范围','用途','手型','目标','原结果','现结果','排除本次白名单',
                        '现输出及防护','发送帧与采样原因','方向模型 / 静态模板 / 人工参考 / 结果原因',
                        '排除自身区间的最近轨迹（仅分析）'])
        for g in groups:
            detail=score(g,after)
            rows=[e for e in after if g['start']<=e['frame']<=g['end']]
            table.writerow([
                ' | '.join(f"#{r['session']} [{r['start']},{r['end']}]" for r in g['ranges']),
                ROLES[g['role']],g['pose'],g['label'],score(g,before)['outcome'],detail['outcome'],
                score(g,excluded)['outcome'],detail['outputs'],
                ' | '.join(f"{e['packet']} {e['sample_frames']} {e['sample_reason']}" for e in rows),
                ' | '.join(f"{e['frame']} {e['axis']} / {e['nearest']} / {e['manual_label']} / {e['reason']}"
                           for e in rows if e['packet'] in ('VERIFY','EXTRA')),
                ' | '.join(f"{m['label']} {m['reference']}" for e in rows if (m:=e.get('other_interval')))])


def main():
    bundle=active_bundle()
    groups=read(bundle/'intervals.json')
    bank=bundle/'bank'
    excluded=bundle/'folds'/SOURCE/'bank'
    if any(r['source']==SOURCE for r in read(excluded/'human.json')):
        raise ValueError('Same recording in excluded bank')
    out=SESSION/'stroke-review'
    out.mkdir(exist_ok=True)
    src=SESSION/(SOURCE+'.npz')
    before=read(bundle/'合并后回放.json')
    n,after=trace_audit(src,bank,groups)
    _,held=replay(src,excluded,['assist'])
    validate(after)
    validate(held)
    result=dict(bundle=bundle.name,frames=n,before=analyze(groups,before),
                after=analyze(groups,after),excluded=analyze(groups,held))
    previous=read(bundle/'summary.json')['old_recordings']
    refs=read(bank/'human.json')
    old={}
    for clip,stats in previous.items():
        _,ev=replay(CACHE/(clip+'.npz'),bank,['assist'])
        validate(ev)
        outcomes=Counter(score(g,ev)['outcome'] for g in refs if g['source']==clip)
        old[clip]=dict(total=stats['total'],before=stats['hits'][1],
                       after=outcomes['命中'],wrong=outcomes['误判'])
    result['old']=old
    save(out/'summary.json',result)
    save(out/'events.json',after)
    write_table(out/'逐段对照.csv',groups,before,after,held)
    for name in ('before','after','excluded'):
        print(name,{k:result[name][k] for k in ('total','hit','grouped','wrong','absent','passed')})
    print('old',{k:sum(x[k] for x in old.values()) for k in ('total','before','after','wrong')})
    print(out)


if __name__=='__main__':
    main()
