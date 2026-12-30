"""Same-frame V9 comparison. No keyboard or mouse output."""
import csv
import json
from copy import copy
from collections import Counter
from time import perf_counter

import numpy as np

from pc.v8_bank import Bank, DEST, export
from pc.v9_whitelist import active_bundle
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


def lane_profile(mode):
    c=profile()
    c.update(use_templates=mode in ('original','assist'),assist=mode in ('assist','timing'))
    return c


class Lane:
    def __init__(self, mode, folder, *, live=False, sampling_seed=None, bridge_turns=False,
                 timing_profiles=None, turn_model=None, collect_turns=False, early_model=None):
        self.mode=mode
        c=lane_profile(mode)
        if sampling_seed is not None:
            if not timing_profiles:
                raise ValueError('Random sampling needs fitted timing profiles')
            c.update(sampling_seed=sampling_seed,timing_profiles=timing_profiles)
        c['bridge_turns']=bridge_turns
        self.collect_turns=collect_turns
        self.turn_model=turn_model
        self.cam=BurstCamera(c)
        self.early_model=early_model
        if early_model is not None:
            if sampling_seed is None or turn_model is None:
                raise ValueError('Early review requires timing and rotation models')
            self.cam.check_prefix=self.check_prefix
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

    def check_prefix(self,packet,ms):
        """PC-only dry run. Never mutate the real receiver or call the guard."""
        from pc.v9_turn import summarize
        a=self.cam
        vote=a.early_vote=self.early_model.predict(a.samples)
        # Full can defer an early offer. Normal VERIFY and the guard stay unchanged.
        if vote.get('wait', False):
            return False
        trace=summarize(a.samples)
        if not trace and vote['share']<=.5 and vote['label']!=vote['nearest']:
            return False
        probe=copy(self.rx)
        result=probe.push(packet,ms,turn_trace=trace,turn_model=self.turn_model)
        if result.status not in ('preview','candidate') or not result.decision:
            return False
        if result.decision in ('cw','ccw'):
            return result.decision in (vote['label'],vote['nearest'])
        if (result.decision in ('left','right','raised','lowered')
                and a.samples[-1].fingers not in ('two','three')
                and any(s.fingers in ('two','three') for s in a.samples)):
            # During a turn a two/three finger arc can look like an open fan.
            # Defer only the early exit, retaining the complete normal review.
            return False
        return result.decision==vote['label']

    def push(self,i,ms,hands,started=None,*,defer=False):
        a=self.cam
        before=a.state
        p,side,missing,data=self.selector.push(a,hands,i,ms)
        if data and data[1]==VERIFY and (self.turn_model is not None or self.collect_turns):
            # PC-only summary, frozen before the worker takes a shallow snapshot.
            from pc.v9_turn import summarize
            a.turn_trace=summarize(a.samples)
        self.points=p
        self.waiting=activation(a,p,side,missing)
        if a.state=='first':
            self.predicted=a.preview_direction
        if self.link:
            send=self.link.enqueue if defer else self.link.send
            return send(a,data,i,ms,side,p,before,started)
        if data:
            row=self.receive(a,data,i,ms,side,p,before,started)
            if data[1]==VERIFY:
                a.request(row['receiver']=='fallback',row['receiver']=='unknown')
            return row

    def receive(self,a,data,i,ms,side,p,before,started):
        # Use the same fixed transport assumption on every offline run.
        now=ms+(15 if started is None else (perf_counter()-started)*1000)
        trace=getattr(a,'turn_trace',None) if data[1]==VERIFY else None
        r=self.rx.push(data,now,turn_trace=trace,turn_model=self.turn_model)
        finish=(now if started is None else ms+(perf_counter()-started)*1000)+a.c['host_ms']
        if r.decision and finish>self.rx.deadline:
            r=self.rx.halt('expired')
        row=event_record(i,ms,side,p,before,a,self.rx,data,r)
        if self.early_model is not None and data[1]==VERIFY:
            row['early_vote']=a.early_vote
        if self.rx.turn_info:
            row['turn_model']=self.rx.turn_info
            if self.collect_turns:
                row['turn_vector']=self.rx.turn_vector.tolist()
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
            row['response_ms']=round(float(finish-a.first),2)
            row['first_progress_ms']=float(a.first_progress) if a.first_progress is not None else None
            row['movement_ms']=round(float(finish-a.first_progress),2) if a.first_progress is not None else None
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
    # Each lane needs its own VERIFY outcome before choosing a fresh sample.
    return [lane.link.drain() for lane in lanes]


def replay(path,folder,modes,**options):
    lanes=[Lane(mode,folder,**options) for mode in modes]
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


def legacy_windows(k):
    from pc.v7_replay import targets
    from pc.scroll_review import MAIN
    if k in MAIN:
        return [(a,b+2,'raised' if k==16 else 'lowered') for a,b,_ in MAIN[k]]
    return [(a-4,b+2,'palm_to_back' if l=='back' else l) for a,b,l in targets(k)]


def windows(k):
    bundle=active_bundle()
    if bundle:
        data=json.loads((bundle/'windows.json').read_text(encoding='utf8'))
        if str(k) in data:
            return [tuple(row) for row in data[str(k)]]
    return legacy_windows(k)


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
    bundle=active_bundle()
    bank=bundle/'bank' if bundle else export(cfg)
    modes=MODES
    rows=[]
    report={}
    for name in CLIPS:
        path=CACHE/(name+'.npz')
        if args.extract or not path.exists():
            extract(name)
        k=int(path.stem[-4:]) if '_S04_' in path.stem else None
        fold=k if k in (18,19,20,21) else None
        if bundle:
            folder=bundle/'folds'/name/'bank'
            if not folder.is_dir():
                folder=bank
        else:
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
