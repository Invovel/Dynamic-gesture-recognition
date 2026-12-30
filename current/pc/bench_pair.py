"""Same-frame control, input images stay in local RAM. No mouse/keyboard."""
import argparse
import csv
import time
from collections import Counter
import numpy as np
import cv2
import serial
from serial.tools import list_ports

from pc.bench_usb import OUT, read_frame
from pc.bench_host import Worker
from pc.v8_flow import ROOT

def collect(port,seconds):
    frames=[]
    port.reset_input_buffer()
    port.write(b'A')
    start=None
    try:
        while True:
            row,data=read_frame(port,'A')
            t=time.perf_counter()
            if start is None:start=t
            img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if img is None or img.shape!=(240,320,3):continue
            crop=img[30:210]
            view=cv2.resize(cv2.flip(crop,1),(640,360))
            cv2.rectangle(view,(32,54),(435,359),(70,255,200),2)
            cv2.putText(view,f'Left hand  {max(0,seconds+3-t+start):.0f}s',(18,40),0,.94,(80,245,183),2)
            cv2.imshow('OV3660 | Same-frame check',view)
            if cv2.waitKey(1)==27:raise KeyboardInterrupt
            if t-start>=3:frames.append((row['frame'],row['stamp']//1000,crop.copy()))
            if t-start>=seconds+3:break
    finally:
        port.write(b'!')
        cv2.destroyAllWindows()
        time.sleep(.6)
    print('Capture finished',len(frames),flush=True)
    return frames

def readexact(port,n):
    a=port.read(n)
    if len(a)!=n:raise RuntimeError(f'expected {n} got {len(a)}')
    return a

def upload(port,crop):
    data=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY).tobytes()
    assert len(data)==57600
    port.write(b'F')
    for offset in range(0,len(data),3200):
        port.write(data[offset:offset+3200])
        if readexact(port,1)!=b'K':raise RuntimeError('USB ack')
    return readexact(port,96)

def replay(port,frames,path):
    p,b=Worker('P'),Worker('B')
    port.reset_input_buffer()
    port.write(b'R')
    if port.read_until(b'READY9',1024)[-6:]!=b'READY9':raise RuntimeError('replay handshake')
    results=[]
    try:
        for i,(seq,ms,crop) in enumerate(frames):
            raw=upload(port,crop)
            row=dict(frame=i,stamp=ms*1000)
            t=time.perf_counter()
            host=p.process(row,raw[:84])
            pc_ms=(time.perf_counter()-t)*1000
            board=b.process(row,raw[:88])
            results.append(dict(source=seq,vision_ms=int.from_bytes(raw[88:92],'little')/1000,
                model_ms=int.from_bytes(raw[92:96],'little')/1000,pc_ms=pc_ms,
                bank_ms=board['bank_ms'],points=board['points'],bank=board['bank'],
                nearest=board['nearest'],distance=board['distance'],host=host['model_vote'],
                device=board['model_vote']))
            if i%20==19:print('replay',path.stem,i+1,flush=True)
    finally:
        port.write(b'!')
        if results:save(path,results)
    print(path.stem,Counter(r['points'] for r in results),
          'votes',sum(bool(r['device']) for r in results),
          'differences',sum(r['host']!=r['device'] for r in results),flush=True)

def save(path,rows):
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def compare(port,frames,folder):
    for flip in [False,True]:
        group='mirror' if flip else 'native'
        seq=[(i,t,cv2.flip(p,1) if flip else p) for i,t,p in frames]
        # Fixed time sections, independent of detector labels.
        for j,frac in enumerate((.15,.58)):
            k=int(len(seq)*frac)
            replay(port,seq[k:k+30],folder/f'{group}-{j}.csv')
        worker=Worker('A')
        model=worker.camera
        rows=[]
        try:
            for i,ms,crop in seq:
                rgb=cv2.cvtColor(cv2.resize(crop,(640,360)),cv2.COLOR_BGR2RGB)
                hands=model.read(rgb,ms)
                # Preserve the same operator coordinates through V9 LeftHand.mirrored.
                if flip and hands:
                    hands[0].image[:,0]=1-hands[0].image[:,0]
                event=worker.lane.push(i,ms,hands)
                rows.append(dict(frame=i,ms=ms,hand=hands[0].side_hint if hands else '',
                                 score=hands[0].side_score if hands else 0,
                                 inside=worker.lane.cam.inside_count,
                                 packet=event['packet'] if event else '',
                                 decision=event.get('decision','') if event else ''))
        finally:model.close()
        save(folder/(group+'.csv'),rows)
        print(group,Counter(r['hand'] for r in rows),'left75',
              sum(r['hand']=='Left' and r['score']>=.75 for r in rows),flush=True)

def reference():
    path=ROOT/'Database/recordings/raw/P01_S04_L_stream_0020.mp4'
    cap=cv2.VideoCapture(str(path))
    rows=[]
    try:
        for i in range(220):
            ok,frame=cap.read()
            if not ok:raise RuntimeError('Incomplete D20 reference')
            rows.append((i,round(cap.get(cv2.CAP_PROP_POS_MSEC)),
                         cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA)))
    finally:cap.release()
    return rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='COM4')
    ap.add_argument('--seconds',type=int,default=18)
    ap.add_argument('--check',action='store_true')
    ap.add_argument('--reference',action='store_true')
    a=ap.parse_args()
    if not 8<=a.seconds<=60 or not any(p.device==a.port and (p.vid,p.pid)==(0x303a,0x1001) for p in list_ports.comports()):
        ap.error('check time and USB device')
    folder=OUT/time.strftime('%Y%m%d_%H%M%S'+('-D20' if a.reference else '-pair'))
    folder.mkdir(parents=True)
    print(folder,flush=True)
    s=serial.Serial(port=None,baudrate=115200,timeout=2,write_timeout=2)
    s.port=a.port;s.dtr=False;s.rts=False
    with s:
        if a.check:
            replay(s,[(i,i*40,np.full((180,320,3),128,np.uint8)) for i in range(3)],folder/'check.csv')
        elif a.reference:
            compare(s,reference(),folder)
        else:
            compare(s,collect(s,a.seconds),folder)
