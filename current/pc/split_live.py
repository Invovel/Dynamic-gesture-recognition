"""USB split test. Coordinates alone feed recognition. Never persist images."""
import argparse
import ast
from collections import deque
import csv
from functools import lru_cache
import struct
import time

from pc.bench_host import Worker
from pc.bench_usb import OUT, read_frame
from pc.v8_flow import profile
from pc.v9_motion import inside_mask
from pc.teacher import CHAINS
from pc.split_probe import reduced,network

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TITLE='OV3660  |  14 + 1  |  USB  |  Esc'
ZONE=profile()['zone']
DETAIL=struct.Struct('<ff4H')
MODES={'V':'原始灰度 + 模型输入','L':'模型输入 + 点位','P':'仅传点位'}
LABELS=('right','left','raised','lowered','back','thumb','middle','other')
NAMES=('右','左','上','下','手背','拇指','中指','其他')
DIRECTIONS=('右','左','上','下','其他')
MINT=(88,232,195)
AMBER=(255,192,98)
WHITE=(233,240,248)
GRAY=(163,185,205)

def unpack(row,data,mode):
    if row['rotation']!=180 or row.get('nonmirror')!=1:
        raise ValueError('Expected non-mirrored 180-degree split firmware')
    if len(data)<84 or data[0]!=1 or int.from_bytes(data[1:5],'little')!=row['frame']:
        raise ValueError('invalid landmark packet')
    p=np.frombuffer(data[9:84],dtype=[('xy','<u2',2),('q','u1')])
    points=p['xy']/65535.
    mask=p['q']>0
    inside=inside_mask(np.column_stack((points[:14],np.zeros(14))),ZONE)&mask[:14]
    row.update(inside=int(inside.sum()),palm=int(mask[14]),coarse='',local='',x='',y='',
               width='',height='',match='',luma05='',luma95='')
    raw=overview=patch=None
    if mode!='P':
        a,b,x,y,w,h=DETAIL.unpack_from(data,84)
        if (not np.isfinite([a,b]).all() or x+w>320 or y+h>180 or
                bool(w)!=(a>=0 or row.get('alternate',0)==1)):
            raise ValueError('invalid ROI trace')
        row.update(coarse=a,local=b if w else '',x=x,y=y,width=w,height=h)
        offset=84+DETAIL.size
        overview=np.frombuffer(data,np.uint8,6144,offset).reshape(64,96)
        offset+=6144
        if w:
            patch=np.frombuffer(data,np.uint8,6144,offset).reshape(64,96)
            offset+=6144
        if mode=='V':
            sensor=np.frombuffer(data,np.uint8,76800,offset).reshape(240,320)
            raw=sensor[::-1,::-1]
            offset+=76800
            crop=raw[30:210]
            match=np.array_equal(overview,reduced(crop,'box'))
            if w:match=match and np.array_equal(patch,reduced(crop[y:y+h,x:x+w],'box'))
            row.update(match=int(match),luma05=int(np.percentile(crop,5)),luma95=int(np.percentile(crop,95)))
        if len(data)!=offset:raise ValueError('wrong image payload size')
    elif len(data)!=84:raise ValueError('wrong P size')
    return points,mask,raw,overview,patch

@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)

def panel(row,images,mode,fps,left):
    p,mask,raw,overview,patch=images
    canvas=Image.new('RGB',(1090,705),(12,21,32))
    d=ImageDraw.Draw(canvas)
    def label(x,y,s,size=17,color=WHITE,bold=False):
        d.text((x,y),s,font=font(size,bold),fill=color)
    def image(a,x,y,w,h):
        if a is not None:
            canvas.paste(Image.fromarray(a).resize((w,h),Image.Resampling.NEAREST),(x,y))
        else:
            d.rectangle((x,y,x+w-1,y+h-1),fill=(26,40,55))
    label(20,12,'OV3660    /    14 + 1     '+MODES[mode],23,MINT,True)
    label(710,15,f"#{row['frame']}     {fps:.1f} FPS     剩余 {left:.0f} 秒",18)
    label(20,57,'非镜像操作区   ·   绿色为参考框   /   橙色为模型裁剪',17,GRAY)
    image(raw[30:210] if raw is not None else overview,20,89,640,360)
    def xy(x,y):return (20+round(x*639),89+round(y*359))
    d.rectangle((*xy(*ZONE[:2]),*xy(*ZONE[2:])),outline=MINT,width=2)
    if row['width']:
        x,y,w,h=(row[k] for k in ('x','y','width','height'))
        d.rectangle((*xy(x/320,y/180),*xy((x+w)/320,(y+h)/180)),outline=AMBER,width=2)
    for chain in CHAINS:
        for a,b in zip(chain,chain[1:]):
            if mask[a] and mask[b]:d.line([xy(*p[a]),xy(*p[b])],fill=(65,183,255),width=3)
    for i in np.flatnonzero(mask):
        x,y=xy(*p[i]);r=6 if i==14 else 4
        d.ellipse((x-r,y-r,x+r,y+r),fill=AMBER if i==14 else MINT,outline=(15,40,60))
    if mode=='P' and not mask.any():label(205,240,'当前没有可用点位',23,GRAY)
    label(687,57,'全画幅   320 × 240   ·   旋转 180°   ·   非镜像',16,GRAY)
    image(raw,688,88,368,276)
    if raw is None:label(756,208,'此档不传原图',19,GRAY)
    label(687,383,'全图输入  96 × 64',16,MINT)
    label(883,383,'局部输入  96 × 64',16,AMBER)
    image(overview,688,412,180,120)
    image(patch,883,412,180,120)
    if overview is None:label(732,460,'只传点位',16,GRAY)
    if patch is None:label(925,460,'未运行' if mode!='P' else '只传点位',16,GRAY)
    def value(k):
        return '—' if row[k]=='' else f'{row[k]:+.2f}'
    if mode=='P':stage='完整点位' if row['valid'] else '点位不全'
    elif row.get('alternate'):stage='补选标点通过' if row['valid'] else '补选未通过'
    elif row['coarse']<0:stage='全图定位未通过'
    elif row['local']<0:stage='局部标点未通过'
    else:stage='完整点位' if row['valid'] else '有点超出画面'
    label(20,469,stage,22,MINT if row['valid'] else AMBER,True)
    label(267,475,f"实点 {row['points']}/14    框内 {row['inside']}/14    掌心 {row['palm']}")
    label(20,516,f"全图分数  {value('coarse')}       局部分数  {value('local')}       板端耗时  {row['vision_ms']:.1f} ms")
    label(20,568,'电脑识别',18,MINT,True)
    label(140,568,'方向候选   '+(DIRECTIONS[row['direction']] if row['direction']>=0 else '—'))
    label(345,568,'白名单最近项   '+(NAMES[row['template']] if row['template']>=0 else '—'))
    label(635,568,f"连续完整点位  {row['window']}/6    电脑耗时  {row['pc_ms']:.1f} ms")
    label(20,610,PROMPTS[row.get('cue',0)],21,AMBER,True)
    label(20,656,f"自动曝光 {row.get('ae_level',0):+d}     亮部 ≥250  {row.get('bright_pct',0):.1f}%     暗部 ≤5  {row.get('dark_pct',0):.1f}%      仅诊断，候选不执行    ·    Esc 退出    ·    仅存数字",16,GRAY)
    return cv.cvtColor(np.asarray(canvas),cv.COLOR_RGB2BGR)

PROMPTS=(
    '准备：请对准相机，保持脸部可见，双手离开画面。',
    '校准背景：脸部留在画面里，双手不要入镜。',
    '空手检查：请继续保持双手离开，稍后再伸左手。',
    '左手摊开，在绿框内停留，观察标点是否在手上。',
    '左手在框内左右摆动，每次停下来再摊开。',
    '左手在框内上下摆动，每次停下来再摊开。',
    '只传点位：请保持左手在原处，摊开后缓慢左右摆动。',
    '手离开画面，脸部保持可见，检查误触发。',
    '仅诊断：全画幅与操作区均已旋转 180°，无左右镜像。')

def step(elapsed):
    for end,cue,mode in [(5,2,'V'),(17,3,'V'),(29,4,'V'),(41,5,'L'),(57,6,'P'),(63,7,'L')]:
        if elapsed<end:return cue,mode,end-elapsed
    return 7,'L',0

def measure(port,worker,mode,seconds,folder,show,guided=False,background_probe=False):
    # Unfiltered first-pass score is an offline-equivalent counterfactual
    # on this exact 96x64 input. Never pass its result to the recognizer.
    compare=network() if guided and (OUT.parents[1]/'build/split_probe.dll').exists() else None
    sent=False;cal=None;frozen=None;requested=mode
    port.reset_input_buffer()
    worker.track.clear()
    port.write(mode.encode('ascii'))
    rows=[];times=deque(maxlen=15);start=None;stop=False
    try:
        with (folder/('guided.csv' if guided else mode+'.csv')).open('x',encoding='ascii',newline='') as f:
            while True:
                row,data=read_frame(port,None if guided else mode,split=True)
                t=time.perf_counter()
                if row['pid']!='0x3660':raise ValueError('Unexpected camera')
                if start is None:start=t
                left=max(0.,seconds-(t-start))
                cue=8
                if guided:
                    mode=chr(row['mode'])
                    if mode not in MODES:raise ValueError('bad stream mode')
                    if not background_probe:
                        if t-start<10:
                            cue=0;left=10-(t-start)
                        else:
                            cue,wanted,left=step(t-start-10)
                            if requested!=wanted:
                                port.write(wanted.encode());requested=wanted
                    elif row['background']==0:
                        cue=0;left=max(.1,10-(t-start))
                        if t-start>=10 and not sent:
                            port.write(b'C');sent=True
                    elif row['background']==1:
                        if cal is None:cal=t
                        cue=1;left=max(.1,5-(t-cal))
                    else:
                        if frozen is None:frozen=t
                        cue,wanted,left=step(t-frozen)
                        if requested!=wanted:
                            port.write(wanted.encode());requested=wanted
                    if t-start>95:raise TimeoutError('guided test did not finish')
                images=unpack(row,data,mode)
                row.update(cue=cue,baseline='',cx='',cy='')
                if compare and images[3] is not None:
                    row['baseline']=float(compare(images[3],1)[28])
                if row['palm']:
                    row.update(cx=round(images[0][14,0],4),cy=round(images[0][14,1],4))
                if rows and (row['frame']!=rows[-1]['frame']+1 or rows[-1]['cue']!=cue):worker.track.clear()
                begin=time.perf_counter()
                result=worker.process(row,data[:84])
                row['pc_ms']=(time.perf_counter()-begin)*1000
                vote=ast.literal_eval(result['model_vote']) if result['votes'] else [-1]*4
                row.update(points=result['points'],valid=result['valid'],window=len(worker.track),
                           direction=vote[0],axis=vote[1],prefix=vote[2],turn=vote[3],
                           template=LABELS.index(result['nearest']) if result['nearest'] else -1,
                           distance=result['distance'],bank_ms=result['bank_ms'],received_ms=(t-start)*1000)
                row['pid']=int(row['pid'],16)
                if not rows:
                    writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader()
                    print('Streaming',mode,'PID',hex(row['pid']),flush=True)
                writer.writerow(row);f.flush();rows.append(row)
                times.append(t)
                if show:
                    fps=(len(times)-1)/max(t-times[0],1e-6)
                    cv.imshow(TITLE,panel(row,images,mode,fps,left))
                    if cv.waitKey(1)==27 or cv.getWindowProperty(TITLE,cv.WND_PROP_VISIBLE)<1:
                        stop=True;break
                if left<=0:break
    finally:
        port.write(b'!')
        time.sleep(.65)
    for cue in sorted(set(r['cue'] for r in rows)):
        for m in sorted(set(r['mode'] for r in rows if r['cue']==cue)):
            part=[r for r in rows if r['mode']==m and r['cue']==cue]
            print(cue,chr(m),stats(part),flush=True)
    return stop

def stats(rows):
    duration=rows[-1]['received_ms']-rows[0]['received_ms']
    return dict(n=len(rows),fps=round((len(rows)-1)*1000/max(duration,1),2),
                locator=sum(r['coarse']>=0 for r in rows) if rows[0]['coarse']!='' else None,
                refinement=sum(r['local']!='' and r['local']>=0 for r in rows) if rows[0]['coarse']!='' else None,
                alternate=sum(r.get('alternate',0) for r in rows) if rows[0]['coarse']!='' else None,
                valid=sum(r['valid'] for r in rows),ten=sum(r['inside']>=10 for r in rows),
                windows=sum(r['direction']>=0 for r in rows),
                mismatched=sum(r['match']==0 for r in rows),
                vision50=round(float(np.median([r['vision_ms'] for r in rows])),3))

def main():
    import serial
    from serial.tools import list_ports
    ap=argparse.ArgumentParser()
    ap.add_argument('--port',default='COM4')
    ap.add_argument('--phases',default='V30,L25,P15')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--guided',action='store_true')
    ap.add_argument('--background-probe',action='store_true',
                    help='Experimental background fallback, prone to empty-scene false positives')
    args=ap.parse_args()
    if args.background_probe and not args.guided:ap.error('Use --guided with --background-probe')
    phases=[(s[0],int(s[1:])) for s in args.phases.split(',')]
    if len(set(m for m,_ in phases))!=len(phases) or any(m not in MODES or not 1<=n<=150 for m,n in phases):
        ap.error('Expected unique V,L,P phases of 1 to 150 seconds each')
    if not any(p.device==args.port and (p.vid,p.pid)==(0x303a,0x1001) for p in list_ports.comports()):
        ap.error('Expected ESP USB Serial/JTAG')
    worker=Worker('P')
    folder=OUT/time.strftime('%Y%m%d_%H%M%S-split')
    folder.mkdir(parents=True)
    print(folder,flush=True)
    s=serial.Serial(port=None,baudrate=115200,timeout=2,write_timeout=1)
    s.port=args.port;s.dtr=False;s.rts=False
    try:
        if not args.headless:
            cv.namedWindow(TITLE,cv.WINDOW_NORMAL)
            cv.resizeWindow(TITLE,1090,705)
        with s:
            if args.guided:
                measure(s,worker,'V',95,folder,not args.headless,True,args.background_probe)
            else:
                for mode,seconds in phases:
                    if measure(s,worker,mode,seconds,folder,not args.headless):break
    finally:
        worker.close()
        if not args.headless:cv.destroyAllWindows()

if __name__=='__main__':main()
