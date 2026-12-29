"""Import the reviewed 102436 batch, archive the baseline and replay without HID."""
import argparse
import csv
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from pc.v6_reference import SPANS
from pc.v8_bank import export
from pc.v8_flow import profile, select
from pc.v9_compare import CACHE, legacy_windows, replay
from pc.v9_reference import pose_trace
from pc.v9_trajectory import gesture_id
from pc.v9_whitelist import ACTIVE, CALIBRATION, DEST, active_bundle, rows

QUEUE=DEST.parent/'annotation-102436'/'queue.js'
TRAINING=set("""D20-0042-0056 D16-0258-0267 D16-0371-0380 D16-0486-0495
D21-0183-0186 D19-0353-0358 B0015-0061-0074 B0019-0033-0050
B0019-0054-0125 B0019-0263-0279""".split())
ACTIONS={'向左':'left','向右':'right','向上':'raised','向下':'lowered',
         '手背转掌心':'back_to_palm','掌心转手背':'palm_to_back','中指':'middle',
         '无有效动作':'none','其他':'other','顺时针':'cw','逆时针':'ccw'}
POSES={'两指':'two','三指':'three','四指':'four','全掌':'whole','其他':'other','':''}
ROLES=dict(positive='人工白名单',training='训练和余量',mixed='混合辅助',
           circle='全掌旋转参考',negative='无有效动作',other='其他')
STREAMS=(14,15,16,18,19,20,21)


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')


def role(uid,label,pose):
    if uid in TRAINING:
        return 'training'
    if uid=='D16-0105-0114':
        return 'mixed'
    if pose=='whole' and label in ('cw','ccw'):
        return 'circle'
    return {'none':'negative','other':'other'}.get(label,'positive')


def read_batch(path):
    items=json.loads(QUEUE.read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    pending={item['id']:item for item in items}
    batch=[]
    for row in rows(path):
        uid=row['片段']
        item=pending.pop(uid)
        a,b=int(row['起始帧']),int(row['结束帧'])
        if row['原片']!=item['source'] or not item['lo']<=a<=b<=item['hi']:
            raise ValueError(uid)
        label=ACTIONS[row['实际动作']]
        pose='middle' if label=='middle' else POSES[row['指型']]
        batch.append(dict(id=uid,source=Path(item['source']).stem,start=a,end=b,
                          label=label,pose=pose,pre=row['动作前竖直摊掌'],
                          times=[float(row['开始毫秒']),float(row['结束帧毫秒'])],
                          role=role(uid,label,pose),tag=item['tag']))
    if pending or not TRAINING.issubset({r['id'] for r in batch}):
        raise ValueError(f'Incomplete 102436 batch {pending.keys()}')
    for source in sorted({r['source'] for r in batch}):
        with np.load(CACHE/(source+'.npz')) as z:
            pts,side,ms=z['points'][:,0],z['side'][:,0],z['ms']
        for r in batch:
            if r['source']!=source:
                continue
            a,b=r['start'],r['end']
            if not np.allclose(ms[[a,b]],r['times'],atol=.001,rtol=0):
                raise ValueError(r['id'])
            samples=[]
            for i in range(a,b+1):
                if not side[i]>=.75:
                    continue
                raw=pts[i].copy()
                raw[:,0]=1-raw[:,0]
                p=select(raw,partial=True)
                if p is not None:
                    samples.append((ms[i],p))
            r['valid']=len(samples)
            if samples:
                t,p=zip(*samples)
                r.update(pose_trace(np.stack(p),t))
            elif r['role']=='positive':
                raise ValueError('No left hand '+r['id'])
    return batch


def overlaps(r,a,b):
    return r['start']<=b and a<=r['end']


def reconcile(batch):
    spans={}
    windows={}
    replaced=[]
    for k in STREAMS:
        local=[r for r in batch if r['tag']==f'D{k}']
        windows[k]=sorted([(a,b,label) for a,b,label in legacy_windows(k)
                           if not any(overlaps(r,a,b) for r in local)]
                          +[(r['start'],r['end'],r['label']) for r in local if r['role']=='positive'])
        if k not in SPANS:
            continue
        spans[k]={}
        for name,intervals in SPANS[k].items():
            for a,b in intervals:
                hits=[r for r in local if overlaps(r,a,b)]
                if any(r['role']!='positive' for r in hits):
                    continue
                target=name
                if name=='back' and hits and all(r['label']=='right' for r in hits):
                    target='right'
                    replaced.append(hits[0]['id'])
                spans[k].setdefault(target,[]).append((a,b))
    if len(set(replaced))!=6:
        raise ValueError(f'Unexpected corrections {replaced}')
    return spans,windows,replaced


def build(folder,spans,refs,omit=None):
    k=int(omit[-4:]) if omit and '_S04_' in omit else None
    bank=export(profile(),k if k in SPANS else None,folder=folder/'bank',
                spans=spans,confirmed_left=True)
    save(bank/'human.json',[r for r in refs if r['source']!=omit and r['role']=='positive'])
    return bank


def score(r,events):
    hits=[e for e in events if r['start']<=e['frame']<=r['end'] and e['decision']]
    correct=[e for e in hits if e['decision']==r['label']]
    return dict(outcome='命中' if correct else '误判' if hits else '无输出',
                passed=any(e['guard']=='pass' for e in correct),
                grouped=any(e['gesture_id']==gesture_id(r['pose'],r['label']) for e in correct),
                reasons=' '.join(f"{e['frame']} {e['reason']}" for e in events
                                 if r['start']<=e['frame']<=r['end'] and e['receiver']!='unused'),
                outputs=' '.join(f"{e['frame']} {e['finger_pose']} {e['decision']} {e['guard']}" for e in hits))


def evaluate(folder,batch,previous,spans):
    modes=('旧库','新库','排除同原片')
    all_events={mode:[] for mode in modes}
    total=0
    for src in sorted({r['source'] for r in batch}):
        fold=build(folder/'folds'/src,spans,batch,src)
        for mode,bank in zip(modes,(previous,folder/'bank',fold)):
            n,events=replay(CACHE/(src+'.npz'),bank,['assist'])
            all_events[mode].extend(events)
            for r in batch:
                if r['source']==src:
                    r[mode]=score(r,events)
        total+=n
        print(src,n,flush=True)
    audit=[]
    positive=[r for r in batch if r['role']=='positive']
    report=dict(frames=total,sources=len({r['source'] for r in batch}),
                roles=Counter(r['role'] for r in batch))
    for r in batch:
        row={'片段':r['id'],'用途':ROLES[r['role']],'起始帧':r['start'],'结束帧':r['end'],
             '动作':next(k for k,v in ACTIONS.items() if v==r['label']),
             '指型':next((k for k,v in POSES.items() if v==r['pose']),'中指'),
             '左手有效帧':r['valid'],'总帧':r['end']-r['start']+1,
             '轨迹质量提示':r.get('quality','缺失')}
        for mode in modes:
            row[mode]=r[mode]['outcome'] if r['role']=='positive' else '不计分'
            row[mode+'输出']=r[mode]['outputs']
        row['新库指型与动作均命中']=('是' if r['新库']['grouped'] else '否') if r['role']=='positive' else ''
        row['新库事件']=r['新库']['reasons'] or '窗口内无数据包'
        audit.append(row)
    for mode,events in all_events.items():
        save(folder/(mode+'.json'),events)
        report[mode]=dict(Counter(r[mode]['outcome'] for r in positive),
                          grouped=sum(r[mode]['grouped'] for r in positive),
                          passed=sum(r[mode]['passed'] for r in positive),
                          false_alarms=sum(bool(r[mode]['outputs']) for r in batch if r['role']=='negative'),
                          by_label={label:dict(Counter(r[mode]['outcome'] for r in positive if r['label']==label))
                                    for label in sorted({r['label'] for r in positive})})
    with (folder/'逐段复测.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    save(folder/'scores.json',report)
    print(report)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('csv',type=Path)
    ap.add_argument('--activate',action='store_true')
    args=ap.parse_args()
    batch=read_batch(args.csv)
    spans,windows,replaced=reconcile(batch)
    CALIBRATION.mkdir(parents=True,exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='review-102436-',dir=CALIBRATION))
    print(folder,flush=True)
    previous=active_bundle()
    backup=folder/'backup'
    shutil.copytree(DEST,backup/'whitelist')
    save(backup/'original_spans.json',SPANS)
    save(backup/'original_windows.json',{k:legacy_windows(k) for k in STREAMS})
    if previous:
        shutil.copy2(ACTIVE,backup/'active.json')
        shutil.copytree(previous/'bank',backup/'bank')
    shutil.copy2(args.csv,folder/'V9-人工标注.csv')
    save(folder/'windows.json',windows)
    save(folder/'spans.json',spans)
    save(folder/'replaced.json',replaced)
    for role_name in ROLES:
        if role_name!='positive':
            save(folder/(role_name+'.json'),[r for r in batch if r['role']==role_name])
    build(folder,spans,batch)
    evaluate(folder,batch,backup/('bank' if previous else 'whitelist/bank'),spans)
    if args.activate:
        tmp=folder/'activate.tmp'
        save(tmp,dict(version=folder.name))
        tmp.replace(ACTIVE)


if __name__=='__main__':
    main()
