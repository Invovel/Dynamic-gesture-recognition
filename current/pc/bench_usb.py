"""Local USB-only benchmark. Never dispatch input, never save camera pixels."""
import argparse
import csv
import json
from pathlib import Path
import struct
import time
import statistics


HEADER=struct.Struct('<4s11I')
OUT=Path(__file__).resolve().parents[1]/'Database'/'xiao_bench'

def read_frame(port,mode,*,split=False):
    buf=bytearray()
    end=time.monotonic()+5
    while not buf.endswith(b'GS9!'):
        buf.extend(port.read(1))
        if time.monotonic()>end:
            raise RuntimeError(f"No frame header: {bytes(buf[-180:])!r}")
    fields=HEADER.unpack(b'GS9!'+port.read(HEADER.size-4))
    _,m,pid,seq,stamp,got,vision,model,tx,size,gray,edge=fields
    if (mode is not None and m!=ord(mode)) or size>102400:
        raise RuntimeError(fields)
    data=port.read(size) if size else b''
    if len(data)!=size:raise RuntimeError('short USB read')
    row=dict(pid=hex(pid),frame=seq,stamp=stamp,got=got,vision_ms=vision/1000,
             tx_ms=tx/1000,size=size,gray=gray/3600,edge=edge/3600)
    if split:
        row.update(rotation=model&65535,nonmirror=(model>>16)&1,background=(model>>20)&15,mode=m)
        if model&0x20000:
            row.update(ae_level=-(model>>24),alternate=(model>>18)&1,bright_pct=(gray>>20)/36,dark_pct=(edge>>20)/36,
                       gray=(gray&0xfffff)/3600,edge=(edge&0xfffff)/3600)
    else:row['model_ms']=model/1000
    return row,data

def summarize(rows):
    def q(k,p):
        a=sorted(r[k] for r in rows)
        return round(a[int((len(a)-1)*p)],3)
    def fps(key,scale):
        return round((len(rows)-1)*scale/(rows[-1][key]-rows[0][key]),2)
    dt=[(r['stamp']-l['stamp'])/1000 for l,r in zip(rows,rows[1:])]
    return dict(pid=rows[0]['pid'],n=len(rows),device_hz=fps('stamp',1e6),
                host_hz=fps('end_ms',1000),gap95_ms=round(sorted(dt)[int(.95*(len(dt)-1))],2),
                over50ms=sum(d>50 for d in dt),lost=rows[-1]['frame']-rows[0]['frame']+1-len(rows),
                med={k:q(k,.5) for k in ('vision_ms','model_ms','tx_ms','host_ms','size','gray','edge')},
                p95={k:q(k,.95) for k in ('vision_ms','model_ms','tx_ms','host_ms')},
                counts={k:sum(int(r.get(k,0)) for r in rows) for k in ('valid','bank','votes','verify','bad')})

def run(port,mode,seconds,folder,preview=False):
    worker=None
    if mode in 'APBDE':
        from pc.bench_host import Worker
        worker=Worker(mode)
    if preview:
        import cv2
        import numpy as np
        caption={'A':'JPEG to PC','P':'Points to PC','B':'Board inference',
                 'D':'JPEG to points','E':'JPEG + board inference','C':'Gray','J':'JPEG'}[mode]
        last_draw=0
    port.reset_input_buffer()
    print('START',mode,flush=True)
    port.write(mode.encode('ascii'))
    rows=[]
    try:
        start=None
        while True:
            row,data=read_frame(port,mode)
            t=time.perf_counter()
            if start is None:
                print('Camera PID',row['pid'],flush=True)
                start=t
            if worker:row.update(worker.process(row,data))
            if preview and t-last_draw>.09:
                last_draw=t
                canvas=np.zeros((395,640,3),np.uint8)
                canvas[:]=(35,24,15)
                if mode=='A' and worker.preview is not None:
                    canvas[:360]=worker.preview
                    cv2.rectangle(canvas,(32,54),(435,359),(80,245,183),2)
                else:
                    cv2.putText(canvas,'Keep moving your left hand',(35,143),0,1,(241,239,215),2)
                    cv2.putText(canvas,'Points: '+str(row.get('points',0)),(35,208),0,.85,(80,245,183),2)
                cv2.putText(canvas,f"{caption}    {max(0,seconds+2-t+start):.0f}s   {row.get('hand','')}",(15,386),0,.72,(90,240,180),2)
                cv2.imshow('OV3660 | USB benchmark',canvas)
                if cv2.waitKey(1)==27:raise KeyboardInterrupt
            end=time.perf_counter()
            row.update(host_ms=(end-t)*1000,end_ms=(end-start)*1000)
            if t-start>=2:rows.append(row)
            if t-start>=seconds+2:break
    finally:
        port.write(b'!')
        if worker:worker.close()
        time.sleep(.65)
    if len(rows)<2:raise RuntimeError('too few frames')
    path=folder/(mode+'.csv')
    with path.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
    report=summarize(rows)
    path.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(mode,report,flush=True)

if __name__=='__main__':
    import serial
    from serial.tools import list_ports
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='COM4')
    ap.add_argument('--modes',default='JCAPB')
    ap.add_argument('--seconds',type=int,default=15)
    ap.add_argument('--preview',action='store_true')
    args=ap.parse_args()
    if not 1<=args.seconds<=75 or set(args.modes)-set('CJAPBDE') or len(set(args.modes))!=len(args.modes):
        ap.error('Invalid duration or mode')
    if not any(p.device==args.port and (p.vid,p.pid)==(0x303a,0x1001) for p in list_ports.comports()):
        ap.error('Expected ESP USB Serial/JTAG')
    folder=OUT/time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True)
    print(folder,flush=True)
    s=serial.Serial(port=None,baudrate=115200,timeout=1,write_timeout=1)
    s.port=args.port;s.dtr=False;s.rts=False
    with s:
        for mode in args.modes:run(s,mode,args.seconds,folder,args.preview)
