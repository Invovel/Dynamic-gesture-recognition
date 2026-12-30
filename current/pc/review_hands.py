"""Summarize reviewed clips, derive candidate phases and match independent repetitions."""
import csv,json,warnings
from collections import Counter
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from pc.distill import OUT,FUSED,NORM,TIPS,RAW,write,key,run

def dist(x,y):return np.linalg.norm(x-y,axis=-1)
def describe(xy,scale):
    p=xy*NORM
    s=scale
    tips=p[:,TIPS]
    c=p[:,14]
    diff=(tips[:,1:].mean(1)-c)/s[:,None]
    orient=(p[:,4]-p[:,0])/s[:,None]
    edge=(p[:,4]-p[:,12])/s[:,None]
    span=orient[:,0]*edge[:,1]-orient[:,1]*edge[:,0]
    ti,tm,im=[dist(tips[:,a],tips[:,b])/s for a,b in [(0,1),(0,2),(1,2)]]
    ext=np.stack([dist(p[:,i],p[:,j])/s for i,j in [(3,1),(6,4),(9,7),(11,10),(13,12)]],1)
    # Distance to the non-thumb palm silhouette; proximity alone cannot prove occlusion.
    thumb=dist(p[:,3],p[:,4])/s
    base=(p[:,3]-c)/s[:,None]
    exposure=np.where(~np.isfinite(thumb+base[:,0]),'未知',
        np.where((thumb>.57)&(np.linalg.norm(base,axis=1)>.73),'外展候选',
        np.where((thumb<.42)|(np.linalg.norm(base,axis=1)<.54),'贴掌或遮挡','不确定')))
    desc=np.column_stack((ti,tm,im,thumb,ext,diff,base,span))
    return c,diff,span,ext,desc,exposure

def ranges(signal,prom):
    # Bridge <=2 missing observations for locating boundaries only.
    valid=np.flatnonzero(np.isfinite(signal))
    for part in np.split(valid,np.flatnonzero(np.diff(valid)>3)+1):
        if len(part)<4:continue
        a,b=part[0],part[-1]
        smooth=gaussian_filter1d(np.interp(np.arange(a,b+1),part,signal[part]),1)
        peaks=np.r_[0,find_peaks(smooth,prominence=prom*.7,distance=3)[0],
                    find_peaks(-smooth,prominence=prom*.7,distance=3)[0],b-a]
        peaks.sort()
        for left,right in zip(peaks,peaks[1:]):
            delta=smooth[right]-smooth[left]
            if abs(delta)<prom:continue
            # Trim long plateaus around the transition.
            frac=(smooth[left:right+1]-smooth[left])/delta
            i=left+max(0,np.argmax(frac>.08)-1)
            j=right-max(0,np.argmax(frac[::-1]<.92)-1)
            if j-i>=2:yield a+i,a+j+1,np.sign(delta)

def trajectory(group,tag,c,diff,span,ext,desc,other,scale):
    if group=='双手摊开':
        return dist(c,other[0]),80,'靠拢','摊开'
    if group in ('双手握拳','双手对照'):
        return (ext[:,1:3]+other[3][:,1:3]).mean(1)/2,.32,'双手收指','双手伸指'
    if group=='掌移':
        return (c[:,1],70,'向上','向下') if tag in ('A03','A04') else (c[:,0],60,'向左','向右')
    if group=='旋转':
        return span,.48,'掌面转手背候选','手背转掌面候选'
    if group=='混合':
        return diff[:,0],.6,'指尖向左摆','指尖向右摆'
    if group=='纵深':
        return scale,28,'掌像缩小','掌像放大'
    if group=='双指摆动':
        if tag in ('B0002','B0003','B0006','B0020'):
            return diff[:,0],.58,'双指向左摆','双指向右摆'
        if tag=='B0025':return desc[:,2],.21,'食中并拢','食中分开'
        return diff[:,1],.56,'双指上抬','双指下压'
    if group in ('指间','右手对照'):
        i=2 if tag=='A11' else 0
        return (desc[:,i],.23,'食中并拢','食中分开') if i else (desc[:,i],.23,'指尖接近','指尖分开')
    if group=='拇指':
        if tag=='A12':return desc[:,12],.30,'拇指上抬','拇指下收'
        return ext[:,1:3].mean(1),.32,'收指留拇指候选','恢复张开'
    if group=='单指':return ext[:,1],.28,'食指收回','食指伸展'
    return ext[:,1:3].mean(1),.30,'屈指','伸指'

def main():
    run()
    with (OUT/'review.csv').open(encoding='utf-8-sig') as f:
        reviews={r['id']:r for r in csv.DictReader(f)}
    clips=[];phases=[];features=[];vectors=[];index={}
    for file in sorted(FUSED.glob('*.npz')):
        tag=key(file.stem)
        meta=reviews[tag]
        group=meta['group']
        z=dict(np.load(file))
        pts=z['xy']
        n=len(pts)
        seen=z['detected']
        good=z['usable']
        strict=z['strict']
        # A clip is bimanual when two hands persist. For individual hands, use the majority label.
        two=(seen[:,0]==2).mean()>.35
        side=int(np.argmax((z['mp_side_score']>0).sum(0)))
        role='双手' if two else ['左手','右手'][side]
        active=good.all(1) if two else good[:,side]
        high=strict.all(1) if two else strict[:,side]
        hands=[describe(pts[:,s],z['scale_px'][:,s]) for s in (0,1)]
        for s in ([0,1] if two else [side]):
            c,diff,span,ext,desc,exposure=hands[s]
            for i in range(n):
                row=dict(id=tag,frame=z['frame'][i],video_ms=round(z['video_ms'][i]),
                    hand='LR'[s],usable=int(good[i,s]),strict=int(strict[i,s]),thumb=exposure[i])
                for label,value in zip(('TI','TM','IM','thumb_index_base','thumb_length','index_length',
                  'middle_length','ring_length','little_length','pair_dx','pair_dy','thumb_dx','thumb_dy','palm_turn'),desc[i]):
                    row[label]=round(float(value),4) if np.isfinite(value) else ''
                features.append(row)
        if two:side=0
        c,diff,span,ext,desc,exposure=hands[side]
        sig,prom,neg,pos=trajectory(group,tag,c,diff,span,ext,desc,hands[1],z['scale_px'][:,side])
        ms=z['video_ms']
        local=[]
        for a,b,sign in ranges(sig,prom):
            direction=pos if sign>0 else neg
            m=slice(a,b)
            frac=active[m].mean()
            coverage=np.isfinite(sig[m]).mean()
            if tag in ('B0011','B0028') and sign<0:
                score=[np.nanmean(e[a:a+2,1:])-np.nanmean(e[b-2:b,1:]) for _,_,_,e,_,_ in hands]
                direction='同时握拳候选' if min(score)>.25 else '双手收指待核'
            if group=='双手对照': direction='非目标双手变化'
            if group=='旋转' and not (np.nanmin(span[m])<-.10 and np.nanmax(span[m])>.10):
                direction='掌面转角变化'
            if group=='掌移':
                displacement=np.nanmedian(c[b-2:b],0)-np.nanmedian(c[a:a+2],0)
                axis=1 if tag in ('A03','A04') else 0
                if not np.isfinite(displacement).all() or abs(displacement[axis])<1.25*abs(displacement[1-axis]):
                    direction='斜移待核'
            status='复核'
            if meta['decision']=='对照':status='对照'
            elif (frac>=.65 and coverage>=.75 and active[m].sum()>=3 and
                  '待核' not in direction and (meta['decision']=='候选' or
                   (tag in ('A03','A04') and high[m].mean()>=.8))):status='可用候选'
            if two and direction in ('靠拢','双手伸指'): status='回位'
            thumb=Counter(exposure[m]).most_common(1)[0][0]
            ix=len(local)+1
            part=dict(segment=f'{tag}-{ix:02d}',id=tag,hand=role,group=group,phase=direction,
                start_ms=round(ms[a]),end_ms=round(ms[b]) if b<n else 15000,
                thumb=thumb,usable=round(frac,3),strict_frames=int(high[m].sum()),status=status,
                similar='',distance='')
            local.append(part)
            # Five ordered bins preserve approach, transition and end state.
            v=desc[m][:,[0,1,2,3,5,6,9,10,11,12,13]]
            grid=np.linspace(0,len(v)-1,5)
            series=[]
            for x in v.T:
                sel=np.flatnonzero(np.isfinite(x))
                series.extend(np.interp(grid,sel,x[sel]) if len(sel)>1 else [np.nan]*5)
            vectors.append(np.array(series))
        phases+=local
        err=np.nanmedian(z['errors'],axis=(0,1,3))
        counts=Counter(p['phase'] for p in local)
        info=dict(id=tag,filename=file.stem+'.mp4',hand=role,group=group,chain=meta['chain'],
            thumb_review=meta['thumb'],sampled=n,mp=int((seen[:,0]>0).sum()),rt=int((seen[:,1]>0).sum()),
            yolo=int((seen[:,2]>0).sum()),both_detected=int((seen[:,0]==2).sum()),
            usable=int(active.sum()),strict=int(high.sum()),mp_rt=round(err[0],3),
            mp_yolo=round(err[1],3),rt_yolo=round(err[2],3),review=meta['decision'],
            phases=' / '.join(f'{k}×{v}' for k,v in counts.items()) or '未分出稳定相位')
        clips.append(info)
        index[tag]=info
    for i,p in enumerate(phases):
        if p['status']!='可用候选' or p['hand']!='左手':continue
        near=[]
        for j,q in enumerate(phases):
            if (p['id']==q['id'] or q['status']!='可用候选' or p['hand']!=q['hand']
                or p['group']!=q['group'] or p['phase']!=q['phase']):continue
            if {index[p['id']]['thumb_review'],index[q['id']]['thumb_review']}=={'外露','收拢'}:continue
            delta=vectors[i]-vectors[j]
            if np.isfinite(delta).mean()<.8:continue
            near.append((np.sqrt(np.nanmean(delta**2)),q['segment']))
        if near:
            d,other=min(near)
            if d<.25:
                p['similar']=other
                p['distance']=round(float(d),4)
    clips.sort(key=lambda c:c['id'])
    write('clips.csv',clips)
    write('phases.csv',phases)
    write('finger_features.csv',features)
    print(len(clips),'clips',len(features),'observations',len(phases),'phases')
    print(Counter(p['status'] for p in phases),sum(bool(p['similar']) for p in phases))
    return clips,phases

if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        main()
