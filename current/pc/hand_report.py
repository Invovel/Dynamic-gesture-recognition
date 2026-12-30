"""Export an offline skeleton-only review page and a masked 14+1 dataset."""
import json,csv,warnings
from collections import Counter
import numpy as np
from pc.distill import FUSED,OUT,RAW,key,write,NORM
from pc.review_hands import main

def package(clips,phases):
    assert len(clips)==47 and len({c['id'] for c in clips})==47
    lookup={c['id']:c for c in clips}
    data={}
    export=[]
    stats=[]
    for c in clips:
        tag=c['id']
        name=c['filename']
        with np.load(FUSED/(name[:-4]+'.npz')) as z:
            xy=z['xy']
            mode=c['hand']
            idx={'左手':[0],'右手':[1],'双手':[0,1]}[mode]
            valid=z['usable'][:,idx].all(1)
            strict=z['strict'][:,idx].all(1)
            assert valid.sum()==c['usable'] and strict.sum()==c['strict']
            coord=np.rint(np.nan_to_num(xy*NORM,nan=-1)).astype(int)
            coord[~np.isfinite(xy).all(-1)]=-1
            data[tag]=dict(t=np.rint(z['video_ms']).astype(int).tolist(),p=coord.tolist(),
                          v=z['source_mask'].tolist(),q=(strict.astype(int)+valid.astype(int)).tolist())
            for i in np.flatnonzero(valid):
                export.append((tag,z['frame'][i],z['video_ms'][i],strict[i],xy[i],z['source_mask'][i]))
            for k in idx:
                mask=z['source_mask'][:,k]
                for j,part in enumerate(['腕','拇指根','拇指关节','拇指尖','食指根','食指关节','食指尖','中指根','中指关节','中指尖','无名指根','无名指尖','小指根','小指尖']):
                    stats.append(dict(id=tag,hand='LR'[k],point=j,part=part,sampled=len(mask),
                        three=int((mask[:,j]==7).sum()),mp_rt=int((mask[:,j]==3).sum()),
                        mp_yolo=int((mask[:,j]==5).sum()),rt_yolo=int((mask[:,j]==6).sum()),
                        missing=int((mask[:,j]==0).sum())))
    write('landmark_quality.csv',stats)
    tag,idx,t,strict,xy,v=map(np.asarray,zip(*export))
    orig=xy.copy()
    orig[:,:,:,0]=1-orig[:,:,:,0]
    np.savez_compressed(OUT/'consensus_14plus1.npz',clip=tag,frame=idx,video_ms=t,
        strict=strict,xy_original=orig.astype('float32'),xy_mirror=xy.astype('float32'),
        valid=np.isfinite(xy).all(-1),source_mask=v)
    accepted=[p for p in phases if p['status']=='可用候选']
    # Preserve separate columns to avoid treating return movements as labeled commands.
    write('similar_pairs.csv',[p for p in accepted if p['similar']],fields=list(phases[0]))
    totals=dict(frames=sum(c['sampled'] for c in clips),usable=len(tag),strict=int(strict.sum()),
        phases=len(phases),accepted=len(accepted),similar=sum(bool(p['similar']) for p in phases))
    print(totals)
    for r in ['左手','右手','双手']:
        selected=[c for c in clips if c['hand']==r]
        print(r,len(selected),[sum(c[f] for c in selected) for f in ['sampled','usable','strict']])
    print(Counter(p['phase'] for p in accepted))
    with (OUT/'thumb_review.csv').open(encoding='utf-8-sig') as f:
        samples={r['segment']:r for r in csv.DictReader(f)}
    selected=[]
    for p in phases:
        r=samples.get(p['segment'])
        if r:
            assert all(str(p[k])==r[k] for k in ('phase','start_ms','end_ms'))
            p['visual_thumb']=r['visual_thumb']
            p['transition']=r['transition']
            p['priority']=int(r['priority'])
            if p['priority']:
                keep=(tag==p['id'])&(np.rint(t)>=p['start_ms'])&(np.rint(t)<p['end_ms'])
                selected.append(dict(segment=p['segment'],id=p['id'],phase=p['phase'],
                    start_ms=p['start_ms'],end_ms=p['end_ms'],visual_thumb=r['q50'],
                    usable_frames=int(keep.sum()),strict_frames=int(strict[keep].sum()),
                    first_row=int(np.flatnonzero(keep)[0]),stop_row=int(np.flatnonzero(keep)[-1])+1))
    write('direction_shortlist.csv',selected)
    content=json.dumps(dict(clips=clips,phases=phases,data=data,totals=totals),ensure_ascii=False,
                       separators=(',',':'),allow_nan=False,default=float)
    page=(__import__('pathlib').Path(__file__).with_name('hand_review.html')).read_text(encoding='utf-8')
    (OUT/'手势复核.html').write_text(page.replace('/*DATA*/null',content),encoding='utf-8')

if __name__=='__main__':
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        package(*main())
