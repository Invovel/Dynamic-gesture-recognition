"""Local preview only, without image persistence or keyboard/mouse actions."""
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter
import mediapipe
import cv2 as cv
import numpy as np
from pc.v8_flow import (ROOT,profile,Camera,Receiver,select,features,VERIFY)
from pc.v8_bank import Bank,export
from pc.v8_position import CameraSide
from pc.teacher import CHAINS
from pc.preview_events import Display, activation, event_record, draw_v9_points
from pc.v9_trajectory import surface, shape, finger_pose

TITLE='V8 | Local preview | Esc to exit'


def render(frame,p,c,cam,lines,elapsed,side=0):
    img=cv.flip(frame,1)
    x,y,u,v=c['zone']
    cv.rectangle(img,(round(x*640),round(y*360)),(round(u*640),round(v*360)),(240,180,60),1)
    face='no landmarks'
    if p is not None:
        pts=np.round(p[:,:2]*[640,360]).astype(np.int32)
        for chain in CHAINS:
            cv.polylines(img,[pts[list(chain)]],False,(110,240,155),2,cv.LINE_AA)
        if cam.protocol==9:
            draw_v9_points(cv,img,cam)
        else:
            for j,pt in enumerate(pts):
                cv.circle(img,pt,4 if j in (3,6,9,14) else 2,(35,172,255),-1,cv.LINE_AA)
        f=features(p)
        track = 'clipped' if cam.partial is not None else 'tracking'
        pose=finger_pose(p,f) if cam.protocol==9 else shape(f)
        face=f"{track}  {'L' if side>0 else 'R'} {abs(side):.2f}   {surface(f)}   {pose}"
    if cam.protocol==9:
        face=f"in box {cam.inside_count}/14  "+face
    panel=cv.copyMakeBorder(img,0,158,0,0,cv.BORDER_CONSTANT,value=(34,27,20))
    for j,line in enumerate([f'A    {cam.state}   {face}    {elapsed:.1f} ms']+lines):
        cv.putText(panel,line[:75],(10,382+j*25),cv.FONT_HERSHEY_SIMPLEX,.48,
                   (110,240,155) if j==2 else (238,230,221),1,cv.LINE_AA)
    return panel


def run(source,headless=False,with_motion=False):
    if with_motion:
        from pc.v9_compare import lane_profile
        from pc.v9_burst import BurstCamera, BurstReceiver, LiveLink
        from pc.v9_whitelist import active_bank
        from pc.v9_input import LeftHand, ShortcutPreview, UplinkPreview
        c=lane_profile('assist')
        a = BurstCamera(c)
        bank=Bank(c,active_bank(c))
        bank.prefetch(None)
        b = BurstReceiver(c,bank)
        print('V9 assist |',bank.folder,'| human references',len(b.references),flush=True)
        hand = LeftHand(c)
        shortcuts = ShortcutPreview.load()
        guard = UplinkPreview()
    else:
        c=profile()
        a = Camera(c)
        b = Receiver(c,Bank(c,export(c)))
    version = 'V9' if with_motion else 'V8'
    title = TITLE.replace('V8',version)
    count=packets=0
    display=Display()
    idle=Counter()
    folder = ROOT/'Database'/version.lower()/'events'
    folder.mkdir(parents=True,exist_ok=True)
    log = folder/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.jsonl')
    print('Events',log,flush=True)
    times=None
    if not isinstance(source,int):
        timing=Path(source).with_suffix('.timing.json')
        if timing.exists():
            times=json.loads(timing.read_text(encoding='utf-8-sig'))
            if not times or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
                raise ValueError('Invalid recording timestamps')
    model=CameraSide('VIDEO',1)
    cap=cv.VideoCapture(source)
    events=None

    def receive(cam,data,i,ms,start,side,p,before,n_hands):
        kind=data[1]
        result=b.push(data,ms+(perf_counter()-start)*1000)
        if kind==VERIFY and not with_motion:
            cam.request(result.status=='fallback')
        finish=ms+(perf_counter()-start)*1000+c['host_ms']
        if result.decision and finish>b.deadline:
            result=b.halt('expired')
        row=event_record(i,ms,side,p,before,cam,b,data,result)
        if with_motion:
            row.update(mode='assist',bank_version=bank.folder.parent.name,reference_count=len(b.references))
            row['hands_detected']=n_hands
            row['guard'],row['uplink']=guard.check(cam.session,kind,result,finish,b.deadline)
            row['shortcut_state'],row['shortcut']=shortcuts.review(cam.session,kind,result) if row['uplink'] else ('unverified','')
        return row

    def record(rows):
        nonlocal packets
        for row in rows:
            packets+=1
            events.write(json.dumps(row)+'\n')
            events.flush()
            if row['receiver']!='unused':
                display.update(row,row['packet_bytes'])
                print(row['frame'],display.tx,display.status,display.session,flush=True)

    link=LiveLink(receive) if with_motion else None
    try:
        events=log.open("x",encoding="utf8")
        if not cap.isOpened():raise RuntimeError('Cannot open camera or clip')
        if not headless:
            cv.namedWindow(title,cv.WINDOW_NORMAL)
            cv.resizeWindow(title,960,777)
        origin=perf_counter()
        last=-1
        while True:
            ok,frame=cap.read()
            if not ok:
                if times is not None and count!=len(times):
                    raise ValueError('Frames and timestamps differ')
                break
            start=perf_counter()
            if times is not None:
                if count>=len(times):
                    raise ValueError('Missing timestamp')
                ms=times[count]
            else:
                ms=round((start-origin)*1000) if isinstance(source,int) else round(cap.get(cv.CAP_PROP_POS_MSEC))
            ms=max(ms,last+1)
            last=ms
            frame=cv.resize(frame,(640,360),interpolation=cv.INTER_AREA)
            found=model.read(cv.cvtColor(frame,cv.COLOR_BGR2RGB),round(ms))
            before=a.state
            if with_motion:
                p,side,missing,data=hand.push(a,found,count,ms)
            else:
                p,side=None,0
                if found:
                    h=found[0]
                    h.image[:,0]=1-h.image[:,0]
                    p=select(h.image,monitor=True)
                    side=h.side_score*(1 if h.side_hint=='Left' else -1)
                missing='base_clipped' if found and np.isfinite(h.image).all() else 'missing_landmarks'
                data=a.push(count,ms,side,p,missing)
            waiting=activation(a,p,side,missing)
            if waiting:
                idle[waiting]+=1
            if link:
                record(link.send(a,data,count,ms,start,side,p,before,len(found)))
            elif data:
                record([receive(a,data,count,ms,start,side,p,before,len(found))])
            count+=1
            if not headless:
                local=a.preview_direction if with_motion and a.state=='first' else ''
                if with_motion and waiting=='confirming':
                    waiting=f'confirming {a.rise}/3'
                panel=render(frame,p,c,a,display.lines(waiting,local),(perf_counter()-start)*1000,side)
                cv.imshow(title,panel)
                if cv.waitKey(1)&255 in (27,ord('q')) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:break
    finally:
        if link:
            record(link.close())
        b.halt('disconnected')
        cap.release()
        if events is not None:
            with events:
                total=dict(packet='END',frames=count,sessions=a.session,idle_frames=idle,
                           phase=a.state,receiver=b.state)
                events.write(json.dumps(total)+'\n')
        model.close()
        if not headless:cv.destroyAllWindows()
    print(f'{count} frames, {packets} packets. No commands sent.')
    if not count:raise RuntimeError('No frames received')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--clip')
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--motion',action='store_true',help='V9 packet-based motion preview')
    args=parser.parse_args()
    run(args.clip or args.camera,args.headless,args.motion)
