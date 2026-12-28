"""Motion hypotheses for S04 clips. Coordinates enter in raw image pixels."""
from typing import NamedTuple
import numpy as np

class Event(NamedTuple):
    first: int
    stop: int
    motion: str
    thumb: str

def length(v):
    return np.linalg.norm(v,axis=-1)

def features(hand):
    # Reflect x for the operator view. The origin cancels in all deltas.
    p=hand*[-1.,1.]
    center=p[[0,5,9,13,17]].mean(0)
    scale=max(16.,length(p[0]-p[9]),length(p[5]-p[17]))
    pair=(p[[8,12]].mean(0)-center)/scale
    ext=length(p[[8,12,16,20]]-p[[5,9,13,17]])/scale
    a,b=(p[5]-p[0])/scale,(p[5]-p[17])/scale
    return np.array([*center,scale,*pair,length(p[4]-p[5])/scale,
                     length(p[4]-p[8])/scale,ext.mean(),a[0]*b[1]-a[1]*b[0],
                     ext[2:].mean(),length(p[8]-p[12])/scale])

def motion(a,b,ra,rb):
    scale=(a[2]+b[2])/2
    palm=(b[:2]-a[:2])/scale
    pair=b[3:5]-a[3:5]
    if ra is not None and rb is not None:
        right=(rb[:2]-ra[:2])/((ra[2]+rb[2])/2)
        if min(-palm[0],right[0])>.12 and min(b[7],rb[7])>.48:
            return '双手向外摊开'
        if min(a[7]-b[7],ra[7]-rb[7])>.16:
            return '双手收拳候选'
    def axis(d):
        return ('向左' if d[0]<0 else '向右') if abs(d[0])>=abs(d[1]) else ('向上' if d[1]<0 else '向下')
    dp,df=abs(palm).max(),abs(pair).max()
    if dp>.15 and dp>=.56*df:
        return '整掌'+axis(palm)
    if abs(a[8]-b[8])>.45 and min(a[8],b[8])<.15 and max(a[8],b[8])>-.15:
        return '掌面翻转'
    if abs(a[9]-b[9])>.26 and abs(a[7]-b[7])>.18:
        return '收指' if a[7]>b[7] else '伸指'
    if df>.24 and df>dp:
        return '双指'+axis(pair)
    if abs(a[6]-b[6])>.22 and min(a[6],b[6])<.4:
        return '拇食接近' if a[6]>b[6] else '拇食分开'
    if abs(b[10]-a[10])>.21:
        return '食中并拢' if a[10]>b[10] else '食中分开'
    return None

def events(samples):
    """Split on a change of motion, even with no pause. No target count."""
    times=np.array([t for t,_ in samples],dtype=float)
    raw=[{k:features(v) for k,v in hands.items()} for _,hands in samples]
    smooth=[]
    for i,h in enumerate(raw):
        ids=[j for j in range(max(0,i-1),min(i+2,len(raw))) if abs(times[j]-times[i])<85]
        smooth.append({k:np.median([raw[j][k] for j in ids if k in raw[j]],axis=0) for k in h})
    runs=[]
    anchor=0
    for i,h in enumerate(smooth):
        while anchor<i and times[i]-times[anchor]>150:
            anchor+=1
        if 'L' not in h:
            anchor=i+1
            continue
        if times[i]-times[anchor]<65:continue
        old=smooth[anchor]
        label=motion(old['L'],h['L'],old.get('R'),h.get('R'))
        if not label:continue
        if runs and runs[-1][2]==label and times[i]-times[runs[-1][1]]<=115 and anchor<=runs[-1][1]+1:
            runs[-1][1]=i
            runs[-1][3]+=1
        else:
            runs.append([anchor,i,label,1])
    kept=[]
    for a,b,label,n in runs:
        if n<2:continue
        x,y=smooth[a]['L'],smooth[b]['L']
        dx=(y[:2]-x[:2])/((x[2]+y[2])/2)
        df=y[3:5]-x[3:5]
        if label.startswith('整掌') and abs(dx).max()<.36:continue
        if label.startswith('双指') and abs(df).max()<.43:continue
        if label=='掌面翻转' and x[8]*y[8]>=0:continue
        if kept and kept[-1][2]==label and a<=kept[-1][1] and 'L' in smooth[a]:
            kept[-1][1]=b+1
            continue
        kept.append([a,b+1,label])
    for prev,cur in zip(kept,kept[1:]):
        if prev[1]>cur[0]:
            boundary=max(prev[0]+1,min(cur[1]-1,(prev[1]+cur[0])//2))
            prev[1]=cur[0]=boundary
    for a,b,label in kept:
        thumb=np.median([s['L'][5] for s in smooth[a:min(a+3,b)] if 'L' in s])
        state='外展候选' if thumb>.73 else '收拢候选' if thumb<.47 else '待核'
        yield Event(a,b,label,state)

REVERSE={'整掌向左':'整掌向右','整掌向上':'整掌向下','双指向左':'双指向右',
         '双指向上':'双指向下','收指':'伸指','拇食接近':'拇食分开','食中并拢':'食中分开'}
REVERSE.update({v:k for k,v in REVERSE.items()})

def export_timeline(db,folder):
    import csv,json
    from pathlib import Path
    clips={}
    with (folder/'continuous.csv').open('w',newline='',encoding='utf-8-sig') as f:
        out=csv.writer(f)
        out.writerow(['filename','ordinal','start_ms','end_ms','gap_ms','motion','thumb','note'])
        for name,clip in db.execute("""SELECT filename,id FROM clips JOIN motion_runs ON id=clip
                                    WHERE mode='stream' ORDER BY filename"""):
            entries=clips[name]=[]
            for n,start,end,label,thumb in db.execute("""SELECT ordinal,start_ms,end_ms,motion,thumb
                 FROM stream_events JOIN motion_ranges USING(clip,ordinal) WHERE clip=? ORDER BY ordinal""",(clip,)):
                prev=entries[-1] if entries else None
                gap=start-prev[2] if prev else None
                note=''
                if prev and REVERSE.get(prev[4])==label and gap<900 and not prev[6]:
                    note='反向，可能是回位'
                row=[n,start,end,gap,label,thumb,note]
                entries.append(row)
                out.writerow([name,*row])
    template=Path(__file__).with_name('continuous.html').read_text(encoding='utf8')
    body=json.dumps(clips,ensure_ascii=False).replace('<',r'\u003c')
    (folder/'连续动作复核.html').write_text(template.replace('/*DATA*/null',body),encoding='utf8')
    print('S04 timeline:',folder/'连续动作复核.html',flush=True)
