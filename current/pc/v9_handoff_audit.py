"""Replay V9 with the handoff inputs. Preserve the original diagnostic reports."""
import csv
import json
import sys
from collections import Counter

if __name__ == '__main__' and '--extract' in sys.argv:
    import mediapipe  # initialize the teacher runtime before OpenCV on Windows
import numpy as np
from pc.v8_flow import ROOT, VERIFY, features, select, profile
from pc.v8_bank import DEST, Bank
from pc.v9_motion import MotionCamera, MotionReceiver, MIN_INSIDE
from pc.preview_events import event_record

OUT = ROOT/'Database'/'v9'/'handoff'
REPORT = OUT/'repaired'
OLD = ('A05','A06','B0015','B0019','B0021','B0022')
CLIPS = ('D18','D19','D20','D21') + OLD


def extract():
    import cv2 as cv
    from pc.v8_position import CameraSide
    with (ROOT/'Database/hand_study/clips.csv').open(encoding='utf-8-sig') as f:
        names = {row['id']:row['filename'] for row in csv.DictReader(f)}
    for key in OLD:
        path = ROOT/'Database/recordings/raw'/names[key]
        clocks = json.loads(path.with_suffix('.timing.json').read_text(encoding='utf-8-sig'))
        cap = cv.VideoCapture(str(path))
        model = CameraSide('VIDEO',1)
        points = np.full((len(clocks),21,3),np.nan,np.float32)
        side = np.zeros(len(clocks))
        try:
            for i,t in enumerate(clocks):
                ok,img = cap.read()
                if not ok:raise ValueError((path,i))
                frame = cv.resize(img,(640,360),interpolation=cv.INTER_AREA)
                hands = model.read(cv.cvtColor(frame,cv.COLOR_BGR2RGB),round(t))
                if hands:
                    h = hands[0]
                    points[i] = h.image
                    points[i,:,0] = 1-h.image[:,0]
                    side[i] = h.side_score * (1 if h.side_hint=='Left' else -1)
            if cap.read()[0]:raise ValueError('more frames than timestamps')
        finally:
            cap.release()
            model.close()
        np.savez(OUT/(key+'.npz'),points=points,ms=clocks,side=side)
        print('observed',key,len(clocks),flush=True)


def trace(key,c):
    a = MotionCamera(c)
    b = MotionReceiver(c,Bank(c,DEST/'bank'))
    rows=[]
    detected=eligible=0
    with np.load((DEST if key.startswith('D') else OUT)/(key+'.npz')) as z:
        data = zip(z['ms'],z['side'],z['points'],strict=True)
        count=len(z['ms'])
    for i,(t,s,raw) in enumerate(data):
        p=select(raw,partial=True)
        detected+=int(np.isfinite(raw).all())
        pre=a.state
        packet=a.push(i,t,s,raw if s>=.75 else None,
                      'left_unconfirmed' if s else 'missing_landmarks')
        if a.points is not None and a.inside_count>=MIN_INSIDE:
            eligible+=int(a.is_open(features(a.points)))
        if not packet:continue
        kind=packet[1]
        r=b.push(packet,t+15)
        if kind==VERIFY:a.request(r.status=='fallback')
        rows.append(dict(clip=key,visible=int(np.isfinite(raw).all()),
                         **event_record(i,t,s,p,pre,a,b,packet,r)))
    return rows,count,detected,eligible


def controlled_probe(c, *, center_strokes=False):
    # Keep the original D18 boundary cases. For the direction-only check,
    # translate the complete sequence without changing the motion or box.
    cases={}
    with np.load(DEST/'D18.npz') as z:
        cx=features(select(z['points'][300],partial=True))['cx']
        shift=(c['zone'][0]+c['zone'][2])/2-cx
        for pattern in ('left','right','still','cw','ccw'):
            a,b=MotionCamera(c),MotionReceiver(c,Bank(c,DEST/'bank'))
            stream=[]
            circular=pattern in ('cw','ccw')
            for i in range(40 if circular else 21):
                frame=267+i if i<3 else (269 if circular else 300)
                raw=z['points'][frame].copy()
                if center_strokes and not circular:
                    raw[:,0]+=shift
                if i>=3:
                    if circular:
                        angle=(1 if pattern=='cw' else -1)*2*np.pi*(i-3)/36
                        # Synthetic index + middle fingertip circle, fixed palm.
                        raw[[4,16,20]]=raw[[5,13,17]]
                        raw[[8,12],:2]+=np.array([np.sin(angle),-np.cos(angle)])*32/[640,360]
                    else:
                        raw[:,0]+={'left':-.14,'right':.14,'still':0}[pattern]*(min(i,8)-4)/4
                t=33*i
                data=a.push(i,t,z['side'][frame],raw)
                if data:
                    kind=data[1]
                    result=b.push(data,t+15)
                    if kind==VERIFY:a.request(result.status=='fallback')
                    stream.append(dict(frame=i,inside_count=a.inside_count,center=features(a.points)['cx'] if a.points is not None else None,status=result.status,
                                       packet=data[1],b=result.decision,v9=result.decision,flip=result.flip))
            cases[pattern]=stream
    return cases


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    if '--extract' in sys.argv:extract()
    c=profile()
    rows=[]
    summary={}
    for key in CLIPS:
        events,n,detected,eligible=trace(key,c)
        rows.extend(events)
        summary[key]=dict(frames=n,finite=detected,eligible_pose_frames=eligible,packets=Counter(r['packet'] for r in events),
            stops=Counter(r['stop_reason'] for r in events if r['stop_reason']),
            decisions=Counter(r['decision'] for r in events if r['decision']))
        print(key,summary[key])
    (REPORT/'synthetic.json').write_text(json.dumps(controlled_probe(c),indent=2),encoding='utf8')
    (REPORT/'synthetic_centered.json').write_text(json.dumps(controlled_probe(c,center_strokes=True),indent=2),encoding='utf8')
    with (REPORT/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (REPORT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':main()
