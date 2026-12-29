"""Same-frame V9 comparison. No keyboard or mouse output."""
import csv
import json
from collections import Counter
from time import perf_counter

import numpy as np

from pc.v8_bank import Bank, DEST, export
from pc.v8_flow import ROOT, START, FIRST, VERIFY, EXTRA, profile, features, unpack
from pc.v8_position import Observation
from pc.v9_input import LeftHand, UplinkPreview
from pc.v9_burst import BurstCamera, BurstReceiver, LiveLink
from pc.preview_events import activation, event_record

OUT = ROOT/'Database'/'v9'/'comparison'
CACHE = ROOT/'build'/'v9_single'
MODES = ('rules','original','timing','assist')
CLIPS = ('P01_S01_R_05_cw','P01_S01_R_06_ccw','P01_S03_N_empty_0001',
         *(f'P01_S02_L_free_{k:04d}' for k in (15,19,21,22)),
         *(f'P01_S04_L_stream_{k:04d}' for k in (14,15,16,18,19,20,21)))


def extract(name):
    """Rebuild single-hand observations with the original timestamps."""
    import mediapipe
    import cv2 as cv
    from pc.v8_position import CameraSide
    src=ROOT/'Database'/'recordings'/'raw'/(name+'.mp4')
    times=json.loads(src.with_suffix('.timing.json').read_text(encoding='utf-8-sig'))
    model=CameraSide('VIDEO',1)
    cap=cv.VideoCapture(str(src))
    points=np.full((len(times),1,21,3),np.nan,dtype=np.float32)
    side=np.zeros((len(times),1))
    costs=[]
    try:
        for i,t in enumerate(times):
            ok,img=cap.read()
            if not ok:raise ValueError((name,i))
            rgb=cv.cvtColor(cv.resize(img,(640,360),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)
            start=perf_counter()
            hands=model.read(rgb,round(t))
            costs.append((perf_counter()-start)*1000)
            for j,h in enumerate(hands):
                points[i,j]=h.image
                side[i,j]=h.side_score*(1 if h.side_hint=='Left' else -1)
        if cap.read()[0]:raise ValueError('Missing timestamps')
    finally:
        cap.release()
        model.close()
    CACHE.mkdir(parents=True,exist_ok=True)
    np.savez(CACHE/(name+'.npz'),ms=times,points=points,side=side,costs=costs)


class Lane:
    def __init__(self, mode, folder, *, live=False):
        self.mode=mode
        c=profile()
        c.update(use_templates=mode in ('original','assist'),assist=mode in ('assist','timing'))
        self.cam=BurstCamera(c)
        self.bank=Bank(c,folder)
        self.bank.prefetch(None)
        self.rx=BurstReceiver(c,self.bank)
        self.selector=LeftHand(c)
        self.guard=UplinkPreview()
        self.stages={}
        self.keyframes={}
        self.unused=None
        self.last=None
        self.count=self.supported=0
        self.reason='idle'
        self.predicted=''
        self.waiting=''
        self.link=LiveLink(self.receive) if live else None

    def push(self,i,ms,hands,started=None,*,defer=False):
        a=self.cam
        before=a.state
        p,side,missing,data=self.selector.push(a,hands,i,ms)
        self.points=p
        self.waiting=activation(a,p,side,missing)
        if a.state=='first':
            self.predicted=a.preview_direction
        if self.link:
            send=self.link.enqueue if defer else self.link.send
            return send(a,data,i,ms,side,p,before,started)
        if data:
            return self.receive(a,data,i,ms,side,p,before,started)

    def receive(self,a,data,i,ms,side,p,before,started):
        # Use the same fixed transport assumption on every offline run.
        now=ms+(15 if started is None else (perf_counter()-started)*1000)
        r=self.rx.push(data,now)
        finish=(now if started is None else ms+(perf_counter()-started)*1000)+a.c['host_ms']
        if r.decision and finish>self.rx.deadline:
            r=self.rx.halt('expired')
        row=event_record(i,ms,side,p,before,a,self.rx,data,r)
        row['guard'],row['uplink']=self.guard.check(a.session,data[1],r,finish,self.rx.deadline)
        row.update(mode=self.mode,distance='',verify_ms='',support=False)
        if r.status=='unused':
            self.unused=i
            return row
        if row['packet']=='START':
            self.unused=None
            self.stages.clear()
            self.keyframes.clear()
        if self.mode=='assist' and (data[1]==START or self.rx.shots):
            # The comparison panel draws only what crossed the wire.
            self.keyframes[row['packet']]=([(s.frame,s.pose) for s in self.rx.shots]
                                           or [(i,unpack(data[:114],protocol=9)[-1])])
        if row['packet']!='STOP' or before!='locked':
            self.stages[row['packet']]=row
        if data[1] in (VERIFY,EXTRA):
            row['verify_ms']=round(float(ms-a.first),1)
        self.reason=row['reason']
        if row['packet']=='STOP' and before=='first':
            self.predicted=a.preview_direction or self.rx.predicted
        else:
            self.predicted=self.rx.predicted
        if r.decision:
            self.count+=1
            row['support']=r.status=='candidate'
            self.supported+=int(row['support'])
            if row['support'] or r.reason=='near_template':
                row['distance']=round(self.bank.distances(features(p))[r.decision],3)
            self.last=row
        return row


def push_live(lanes,i,ms,hands,started):
    """Queue all streams before waiting for any receiver, assisted lane first."""
    for lane in reversed(lanes):
        lane.push(i,ms,hands,started,defer=True)
    # Baselines can enter VERIFY on a different frame from the assisted lane.
    # Keep capture free until every outstanding reserve has been queued.
    if any(lane.cam.state=='fallback' for lane in lanes):
        return None
    return [lane.link.drain() for lane in lanes]


def replay(path,folder,modes):
    lanes=[Lane(mode,folder) for mode in modes]
    rows=[]
    with np.load(path) as z:
        times,points,sides=z['ms'],z['points'],z['side']
    for i,(t,pts,scores) in enumerate(zip(times,points,sides,strict=True)):
        hands=[Observation('Left' if s>0 else 'Right',abs(s),p,None)
               for p,s in zip(pts,scores) if s]
        for lane in lanes:
            row=lane.push(i,t,hands)
            if row:
                rows.append(dict(clip=path.stem,**row))
    return len(times),rows


def windows(k):
    from pc.v7_replay import targets
    from pc.scroll_review import MAIN
    if k in MAIN:
        return [(a,b+2,'raised' if k==16 else 'lowered') for a,b,_ in MAIN[k]]
    return [(a-4,b+2,'palm_to_back' if l=='back' else l) for a,b,l in targets(k)]


def grade(k,rows):
    remaining=[r for r in rows if r['decision']]
    hits=verified=0
    missed=[]
    for a,b,label in windows(k):
        match=next((r for r in remaining if a<=r['frame']<=b and r['decision']==label),None)
        if match:
            hits+=1
            verified+=int(match['support'])
            remaining.remove(match)
        else:
            missed.append([a,b,label])
    return dict(hits=hits,total=len(windows(k)),verified=verified,missed=missed,
                extra=[[r['frame'],r['decision']] for r in remaining])


def main():
    from pc.v9_handoff_audit import controlled_probe
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--extract',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cfg=profile()
    bank=export(cfg)
    modes=MODES
    rows=[]
    report={}
    for name in CLIPS:
        path=CACHE/(name+'.npz')
        if args.extract or not path.exists():
            extract(name)
        k=int(path.stem[-4:]) if '_S04_' in path.stem else None
        fold=k if k in (18,19,20,21) else None
        folder=export(cfg,fold) if fold else bank
        n,events=replay(path,folder,modes)
        rows.extend(events)
        stats=dict(frames=n,excluded=fold)
        for mode in modes:
            chosen=[r for r in events if r['mode']==mode]
            stats[mode]=dict(decisions=[[r['frame'],r['decision'],r['reason']] for r in chosen if r['decision']],
                             states=Counter(r['receiver'] for r in chosen))
            if k in (14,15,16,18,19,20,21):
                stats[mode].update(grade(k,chosen))
        report[path.stem]=stats
        print(path.stem,n,[stats[m].get('hits',len(stats[m]['decisions'])) for m in modes],flush=True)
    with (OUT/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    probes=controlled_probe(dict(cfg,assist=True))
    (OUT/'synthetic.json').write_text(json.dumps(probes,indent=2),encoding='utf8')
    (OUT/'scores.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    for mode in modes:
        clips=[s[mode] for s in report.values() if 'hits' in s[mode]]
        print(mode, {k:sum(s[k] for s in clips) for k in ('hits','total','verified')},
              'extra',sum(len(s['extra']) for s in clips))


if __name__=='__main__':
    main()
