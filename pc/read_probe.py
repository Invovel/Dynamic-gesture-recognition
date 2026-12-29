"""Read metrics from the XIAO camera_probe firmware. No flash, no commands or video storage."""
import argparse,csv,time,statistics,json
from pathlib import Path
def parse(line):
    if not line.startswith('PROBE,'):return None
    try:
        i,t,mean,black,white,edge,cost,hand=map(int,line.strip().split(',')[1:])
    except ValueError:return None
    if not (0<=mean<=255 and min(black,white)>=0 and black+white<=57600 and 0<=edge<=255 and cost>0 and hand in (0,1)):return None
    return dict(frame=i,time_us=t,gray=mean,dark_pct=round(100*black/57600,3),bright_pct=round(100*white/57600,3),
                gradient=edge,model_ms=cost/1000,palm_valid=hand)
def report(rows):
    if len(rows)<2:raise ValueError('没有足够的有效读数')
    med=statistics.median
    out={k:med(r[k] for r in rows) for k in ['gray','dark_pct','bright_pct','gradient','model_ms']}
    out['model_ms_p95']=sorted(r['model_ms'] for r in rows)[int((len(rows)-1)*.95)]
    elapsed=rows[-1]['time_us']-rows[0]['time_us']
    if elapsed<=0:raise ValueError('采样时间异常')
    out['observed_hz']=round((len(rows)-1)*1e6/elapsed,2)
    out['samples']=len(rows)
    out['palm_present_frames']=sum(x['palm_valid'] for x in rows)
    return out
def main():
    import serial
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='COM4');ap.add_argument('--seconds',type=int,default=20)
    args=ap.parse_args()
    port=serial.Serial(port=None,baudrate=115200,timeout=.35);port.port=args.port;port.dtr=False;port.rts=False
    rows=[]
    try:
        port.open();t0=time.monotonic()
        while time.monotonic()-t0<args.seconds+3:
            line=port.readline(150).decode('ascii',errors='replace').strip()
            if line.startswith(('CAMERA_ERROR','FORMAT_ERROR','FRAME_TIMEOUT')):print(line)
            r=parse(line)
            if r and time.monotonic()-t0>=3:
                rows.append(r)
                if len(rows)%10==1:print('灰度',r['gray'],'暗区%',r['dark_pct'],'亮区%',r['bright_pct'],'推理 ms',r['model_ms'])
    finally:port.close()
    if len(rows)<2:raise SystemExit('未收到 PROBE 指标。请核对板上程序和串口，本工具不会更改固件。')
    folder=Path(__file__).resolve().parents[1]/'Database/edge_v4/camera'
    folder.mkdir(exist_ok=True)
    path=folder/(time.strftime('%Y%m%d_%H%M%S')+'.csv')
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=report(rows)
    path.with_suffix('.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(path,summary)
if __name__=='__main__':main()
