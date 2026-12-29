"""Ingest the 14:03:49 review. Human ranges stay immutable, inference sees only the bank."""
import argparse
import csv
import json
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from pc.v8_flow import profile, select
from pc.v9_calibrate import ACTIONS, POSES, save, score
from pc.v9_compare import CACHE, OUT, replay
from pc.v9_reference import pose_trace
from pc.v9_trajectory import gesture_id
from pc.v9_whitelist import ACTIVE, CALIBRATION, active_bundle, rows

SOURCE='20261229_140349_412109'
SESSION=OUT/SOURCE
ROLES=dict(positive='人工白名单',training='只训练',boundary='边界分析',
           circle='全掌旋转参考',mixed='混合辅助',negative='无有效动作')
LABELS={**ACTIONS,'拇指':'thumb'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def purpose(session,label,pose):
    if session in (8,64):
        return 'boundary'
    if session==31:
        return 'training'
    if label in ('cw','ccw') and pose=='whole':
        return 'circle'
    return {'none':'negative','other':'mixed'}.get(label,'positive')


def intervals(items):
    """Union only overlapping ranges of the same class, without dropping endpoints."""
    groups=[]
    last={}
    for r in sorted(items,key=lambda x:(x['start'],x['end'])):
        key=(r['role'],r['label'],r['pose'],r['pre'])
        g=last.get(key)
        if g is None or r['start']>g['end']:
            g=dict(source=SOURCE,start=r['start'],end=r['end'],role=r['role'],
                   label=r['label'],pose=r['pose'],pre=r['pre'],ranges=[],id=r['id'])
            last[key]=g
            groups.append(g)
        g['end']=max(g['end'],r['end'])
        g['ranges'].append(dict(id=r['id'],session=r['session'],start=r['start'],end=r['end']))
        if len(g['ranges'])>1:
            g['id']=f"R140349-merged-{g['start']:04d}-{g['end']:04d}"
    return groups


def ingest(path):
    data=(SESSION/'review/queue.js').read_text(encoding='utf8')
    queue=json.loads(data.split('=',1)[1].strip().rstrip(';'))
    pending={x['id']:x for x in queue}
    db=sqlite3.connect(SESSION.with_suffix('.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        frames=db.execute('SELECT frame,capture_ms,ms,hand,confidence,points FROM frames ORDER BY frame').fetchall()
        live=[json.loads(x[0]) for x in db.execute("SELECT payload FROM events WHERE mode='assist' ORDER BY seq")]
    finally:
        db.close()
    times=np.array([x[1] for x in frames])
    with np.load(SESSION/(SOURCE+'.npz')) as z:
        pts,side,stamps=z['points'][:,0],z['side'][:,0],z['ms']
        if len(pts)!=len(frames) or not np.array_equal(z['capture_ms'],times):
            raise ValueError('NPZ timestamps differ from capture')
        for i,(frame,_,ms,hand,conf,p) in enumerate(frames):
            sign=1 if hand=='Left' else -1
            if (i!=frame or stamps[i]!=ms or side[i]!=sign*(conf or 0)
                    or (p is not None and pts[i].astype('<f4').tobytes()!=p)
                    or (p is None and not np.isnan(pts[i]).all())):
                raise ValueError(f'Frame mismatch {i}')
    pts[:,:,0]=1-pts[:,:,0]
    items=[]
    for r in rows(path):
        uid=r['片段']
        if uid not in pending:
            raise ValueError(f'Duplicate or unknown ID {uid}')
        x=pending.pop(uid)
        a,b=int(r['起始帧']),int(r['结束帧'])
        if (r['原片']!=x['source'] or x['source']!=SOURCE+'.mp4' or not x['lo']<=a<=b<=x['hi']
                or not np.allclose(times[[a,b]],[float(r['开始毫秒']),float(r['结束帧毫秒'])],atol=.0001,rtol=0)):
            raise ValueError(uid)
        label=LABELS[r['实际动作']]
        pose='thumb' if label=='thumb' else POSES[r['指型']]
        if label in ('left','right','raised','lowered') and not pose:
            raise ValueError(f'Unspecified finger group {uid}')
        items.append(dict(id=uid,session=x['session'],start=a,end=b,pre=r['动作前竖直摊掌'],
                          action=r['实际动作'],fingers=r['指型'],label=label,pose=pose,
                          role=purpose(x['session'],label,pose),adjusted=(a,b)!=(x['a'],x['b'])))
    if pending or len(items)!=116:
        raise ValueError('Incomplete 140349 review')
    grouped=intervals(items)
    for g in grouped:
        a,b=g['start'],g['end']
        g['times']=times[[a,b]].tolist()
        samples=[]
        for i in range(a,b+1):
            if side[i]>=.75:
                p=select(pts[i],partial=True)
                if p is not None:
                    samples.append((times[i],p))
        g['valid']=len(samples)
        if samples:
            t,p=zip(*samples)
            g.update(pose_trace(np.stack(p),t))
        if g['role']=='positive' and not g.get('path'):
            raise ValueError(f"No usable trace {g['id']}")
    return items,grouped,live,times


def grade(groups,events):
    positives=[g for g in groups if g['role']=='positive']
    def stats(pool):
        results=[score(g,events) for g in pool]
        return dict(total=len(pool),hit=sum(x['outcome']=='命中' for x in results),
                    wrong=sum(x['outcome']=='误判' for x in results),
                    absent=sum(x['outcome']=='无输出' for x in results),
                    grouped=sum(x['grouped'] for x in results),passed=sum(x['passed'] for x in results))
    for i,g in enumerate(positives):
        if any(g['start']<=h['end'] and h['start']<=g['end'] for h in positives[:i]):
            raise ValueError('Conflicting positive ranges')
    by_class={gesture_id(k[0],k[1]):stats([g for g in positives if (g['pose'],g['label'])==k])
              for k in sorted({(g['pose'],g['label']) for g in positives})}
    negative=[g for g in groups if g['role']=='negative']
    return dict(**stats(positives),by_class=by_class,
                negative_alerts=sum(bool(score(g,events)['outputs']) for g in negative),
                all_passed=[e['frame'] for e in events if e['guard']=='pass'])


def write_audit(folder,items,groups,events,times):
    def table(name,records):
        with (folder/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
    mapping={r['id']:g for g in groups for r in g['ranges']}
    audit=[]
    for r in sorted(items,key=lambda x:x['session']):
        g=mapping[r['id']]
        a,b=r['start'],r['end']
        row={'原会话':r['session'],'片段':r['id'],'动作':r['action'],'指型':r['fingers'],'用途':ROLES[r['role']],
             '人工起帧':a,'人工止帧':b,'起始毫秒':round(times[a],4),'结束毫秒':round(times[b],4),
             '合并编号':g['id'],'合并起帧':g['start'],'合并止帧':g['end']}
        for name,ev in events.items():
            row[name]=score(r,ev)['outputs'] or '无输出'
        ev=events['合并后回放']
        row['旋转参考帧']=' '.join(f"{e['frame']} {e['arc_reference']}" for e in ev
                                   if a<=e['frame']<=b and e.get('arc_reference'))
        # Only link late outputs whose FIRST was inside this interval. A
        # subsequent annotated action is never credited to the preceding one.
        starts={e['session'] for e in ev if e['packet']=='FIRST' and a<=e['frame']<=b}
        limit=min((x['start'] for x in groups if x['start']>b),default=len(times))
        row['区间后同轮输出（不计分）']=' '.join(f"{e['frame']} {e['gesture_id']} +{times[e['frame']]-times[b]:.1f} ms"
            for e in ev if e['session'] in starts and b<e['frame']<limit and e['decision'])
        audit.append(row)
    table('原始区间核对.csv',audit)
    summary=[]
    for g in groups:
        row={'编号':g['id'],'来源会话':'、'.join(str(x['session']) for x in g['ranges']),
             '执行起帧':g['start'],'执行止帧':g['end'],'有效左手帧':g['valid'],'用途':ROLES[g['role']],
             '动作':next(k for k,v in LABELS.items() if v==g['label']),'指型':g['pose']}
        for name,ev in events.items():
            x=score(g,ev)
            row[name]=x['outcome'] if g['role']=='positive' else '不计分'
            row[name+'输出']=x['outputs']
        summary.append(row)
    table('去重复测.csv',summary)


def evaluate(folder,previous,items,groups,live,times):
    old=read(previous/'bank/human.json')
    additions=[g for g in groups if g['role']=='positive']
    if any(r['source']==SOURCE for r in old):
        raise ValueError('This recording is already in the bank')
    merged=old+additions
    if len({r['id'] for r in merged})!=len(merged):
        raise ValueError('Duplicate reference ID')
    for name in ('windows.json','spans.json','replaced.json'):
        shutil.copy2(previous/name,folder/name)
    shutil.copytree(previous/'bank',folder/'bank')
    save(folder/'bank/human.json',merged)
    shutil.copytree(previous/'folds',folder/'folds')
    for fold in (folder/'folds').iterdir():
        if fold.is_dir():
            save(fold/'bank/human.json',[r for r in merged if r['source']!=fold.name])
    held=folder/'folds'/SOURCE/'bank'
    shutil.copytree(previous/'bank',held)
    if any(r['source']==SOURCE for r in read(held/'human.json')):
        raise ValueError('Recording leaked into holdout bank')
    for role in ROLES:
        if role!='positive':
            save(folder/(role+'.json'),[g for g in groups if g['role']==role])
    save(folder/'intervals.json',groups)
    save(folder/'labels.json',items)
    summary=dict(parent=previous.name,labels=len(items),adjusted=sum(x['adjusted'] for x in items),
                 roles=Counter(g['role'] for g in groups),previous=len(old),merged=len(merged))
    events={'原版现场':live}
    for name,bank in [('合并前回放',held),('合并后回放',folder/'bank')]:
        n,ev=replay(SESSION/(SOURCE+'.npz'),bank,['assist'])
        if n!=len(times):
            raise ValueError('Missing capture frames')
        events[name]=ev
        save(folder/(name+'.json'),ev)
    write_audit(folder,items,groups,events,times)
    results={name:grade(groups,ev) for name,ev in events.items()}
    summary['scores']=results
    def decisions(ev):
        return [(x['frame'],x['decision'],x['finger_pose'],x['guard']) for x in ev if x['decision']]
    if decisions(events['合并前回放'])!=decisions(read(SESSION/'adaptive-replay.json')):
        raise ValueError('Could not reproduce the pre-merge replay')
    before,after=events['合并前回放'],events['合并后回放']
    summary['new_matches']=sum(e['manual_ref'] in {r['id'] for r in additions} for e in after)
    summary['decision_changes']=decisions(before)!=decisions(after)
    summary['old_recordings']={}
    regressions=[]
    def check(src,targets,prior,current):
        for r in targets:
            a,b=score(r,prior),score(r,current)
            if ((a['outcome']=='命中' and b['outcome']!='命中') or
                    (a['grouped'] and not b['grouped']) or (a['passed'] and not b['passed']) or
                    (a['outcome']!='误判' and b['outcome']=='误判')):
                regressions.append(r['id'])
        if [(r['frame'],r['uplink']) for r in prior if r['guard']=='pass']!=[
                (r['frame'],r['uplink']) for r in current if r['guard']=='pass']:
            regressions.append(src+' guard changed')
    check(SOURCE,additions,before,after)
    if results['合并后回放']['negative_alerts']>results['合并前回放']['negative_alerts']:
        regressions.append('negative alerts')
    # Confirm the previous batch, including non-positive source recordings.
    for fold in sorted((previous/'folds').iterdir()):
        src=fold.name
        if not fold.is_dir():
            continue
        path=CACHE/(src+'.npz')
        _,prior=replay(path,previous/'bank',['assist'])
        _,current=replay(path,folder/'bank',['assist'])
        targets=[r for r in old if r['source']==src]
        check(src,targets,prior,current)
        summary['old_recordings'][src]=dict(total=len(targets),changed=decisions(prior)!=decisions(current),
                hits=[sum(score(r,ev)['outcome']=='命中' for r in targets) for ev in (prior,current)])
    summary['regressions']=regressions
    save(folder/'summary.json',summary)
    print('merged',len(merged),'new matches',summary['new_matches'],'regressions',regressions,flush=True)
    if regressions or not summary['new_matches']:
        raise ValueError('Review needed before activation')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('csv',type=Path)
    ap.add_argument('--activate',action='store_true')
    args=ap.parse_args()
    previous=active_bundle()
    if not previous or any(r['source']==SOURCE for r in read(previous/'bank/human.json')):
        raise ValueError('Expected the existing bank without 140349')
    folder=Path(tempfile.mkdtemp(prefix='review-140349-',dir=CALIBRATION))
    print(folder,flush=True)
    local=folder/'V9-140349-人工标注.csv'
    shutil.copy2(args.csv,local)
    batch=ingest(local)
    backup=folder/'backup'
    shutil.copytree(previous,backup/previous.name)
    shutil.copy2(ACTIVE,backup/'active.json')
    for source in previous.rglob('*'):
        if source.is_file() and source.read_bytes()!=(backup/previous.name/source.relative_to(previous)).read_bytes():
            raise ValueError('Backup mismatch')
    evaluate(folder,previous,*batch)
    if args.activate:
        if active_bundle()!=previous or local.read_bytes()!=args.csv.read_bytes():
            raise ValueError('Bank or input changed since import')
        tmp=folder/'activate.tmp'
        save(tmp,dict(version=folder.name))
        tmp.replace(ACTIVE)
        print('active',active_bundle())


if __name__=='__main__':
    main()
