"""Counterfactual flip test. Neither the frame label nor the baseline vote changes."""
import json
import numpy as np
from pc.distill import OUT,FUSED,match,consensus,key,SIDES,CORE,TIPS,write,palm

def audit():
    report=[]
    for path in sorted((OUT/'yolo_flip').glob('*.json')):
        m,r,y,flip=[json.loads((OUT/k/path.name).read_text())['frames'] for k in ('mediapipe','rtmpose','yolo','yolo_flip')]
        with np.load(FUSED/(path.stem+'.npz')) as z:
            both=(z['detected'][:,0]==2).mean()>.35
            main=int((z['mp_side_score']>0).sum(0).argmax())
            baseline=z['strict'].copy()
            votes=z['source_mask'].copy()
            alt=z['xy'].copy()
        mirror=np.zeros_like(baseline)
        changed=np.zeros_like(baseline)
        for i,(a,b,c,d) in enumerate(zip(m,r,y,flip,strict=True)):
            assert a[:2]==b[:2]==c[:2]==d[:2]
            mp,rt,yo=a[2],b[2],d[2]
            sel=match(mp,yo)
            for k,h in enumerate(mp):
                if k not in sel or h['score']<.7 or sum(q['side']==h['side'] for q in mp)!=1:continue
                side=SIDES[h['side']]
                p=np.array(h['pts'])
                xy,mask,_,size=consensus(p,np.array(rt[k]['pts']),np.array(yo[sel[k]]['pts']))
                if np.isfinite(xy[CORE]).all() and (mask[TIPS]==7).all():
                    mirror[i,side]=True
                    # Require the new proposal to stay close to all three original fingertip proposals.
                    old=alt[i,side]*[800,450]
                    if (not baseline[i,side] and np.isfinite(old[CORE]).all()
                        and np.max(np.linalg.norm(old[TIPS]-xy[TIPS],axis=1))<.10*size):
                        changed[i,side]=True
                        alt[i,side]=xy/[800,450]
                        votes[i,side]=mask
        folder=OUT/'flip_candidates'
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/(path.stem+'.npz'),xy_mirror=alt,source_mask=votes,
            flip_used=changed,original_strict=baseline,flip_strict=mirror)
        def count(x):return int((x.all(1) if both else x[:,main]).sum())
        report.append(dict(id=key(path.stem),sampled=len(m),strict=count(baseline),
            flip_alone=count(mirror),both_views=count(mirror&baseline),
            backup=count(baseline|changed)-count(baseline)))
    write('flip_check.csv',report)
    print(report)

if __name__=='__main__':audit()
