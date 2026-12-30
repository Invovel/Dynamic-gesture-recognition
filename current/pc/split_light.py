"""Paired OV3660 metering run on COM4. No disk images, no host inference."""
import argparse
import csv
import time
import statistics
from pc.bench_usb import OUT, read_frame
from pc.split_live import unpack

def compare(port,path):
    rows=[]
    port.reset_input_buffer()
    port.write(b'V')
    try:
        with path.open('x',newline='',encoding='ascii') as f:
            for i,level in enumerate((0,-1,0,-1)):
                port.write(str(-level).encode())
                start=None
                deadline=time.monotonic()+12
                while time.monotonic()<deadline:
                    row,data=read_frame(port,'V',split=True)
                    if row['pid']!='0x3660':raise ValueError('Expected OV3660')
                    if row['ae_level']!=level:continue
                    if start is None:start=row['stamp']
                    elapsed=(row['stamp']-start)/1e6
                    if elapsed<2:continue
                    unpack(row,data,'V')
                    row.update(period=i,pid=int(row['pid'],16))
                    if not rows:
                        writer=csv.DictWriter(f,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row);rows.append(row)
                    if elapsed>=6:break
                else:raise TimeoutError('exposure transition timeout')
                f.flush()
                group=[r for r in rows if r['period']==i]
                print(i,level,len(group),{k:round(statistics.median(r[k] for r in group),3)
                      for k in ['gray','bright_pct','dark_pct','luma05','luma95','edge']},flush=True)
    finally:
        port.write(b'!')
    if any(r['match']!=1 for r in rows):raise ValueError('image transform mismatch')

if __name__=='__main__':
    import serial
    from serial.tools import list_ports
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='COM4')
    args=ap.parse_args()
    if not any(p.device==args.port and (p.vid,p.pid)==(0x303a,0x1001) for p in list_ports.comports()):
        ap.error('expected ESP Serial/JTAG')
    s=serial.Serial(port=None,baudrate=115200,timeout=2,write_timeout=1)
    s.port=args.port;s.dtr=False;s.rts=False
    path=OUT/time.strftime('%Y%m%d_%H%M%S-light.csv')
    print(path,flush=True)
    with s:compare(s,path)
