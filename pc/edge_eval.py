"""Compare the same pre-segmented single-left hypotheses with/without local review."""
import csv,json,sqlite3
from collections import Counter
from pathlib import Path
import numpy as np
from pc.edge_review import OUT,WH,save_csv,quant,vector,describe,ENABLED,review
def rule(v):
    dx,dy,x,y,e=v[:5].astype(int)
    active=[e if e>8 else 0,x if x>max(10,abs(y),abs(dx)*.60) else 0,
            -x if -x>max(10,abs(y),abs(dx)*.60) else 0,-e if e< -8 else 0,
            -dy if -dy>max(10,abs(dx),abs(y)*.60) else 0]
    return ENABLED[int(np.argmax(active))] if max(active) else ''
def evaluate():
    model=json.loads((OUT/'review.json').read_text(encoding='utf8'))
    with np.load(OUT/'images.npz') as f:d={k:f[k] for k in ('clip','flag','target','scale','ms','frame')}
    with (OUT/'replay.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    stats={};tracks=[];actions=[]
    for name in ['local','triad']:
        with np.load(OUT/name/'predictions.npz') as f:q=f['quant']
        p=q[:,:28].reshape(-1,14,2)/4+.5
        use=np.char.startswith(d['clip'],'D')&(d['flag']==1)
        err=np.linalg.norm((p[use]-d['target'][use])*[800,450],axis=-1)/d['scale'][use,None]
        stats[name]={'median':dict(zip(['thumb','index','middle'],np.median(err[:,[3,6,9]],axis=0).round(4).tolist()))}
        for a,b,key in [(3,6,'TI'),(3,9,'TM'),(6,9,'IM')]:
            def length(x):return np.linalg.norm((x[use,a]-x[use,b])*[800,450],axis=-1)/d['scale'][use]
            stats[name][key+'_median_abs_err']=round(float(np.median(abs(length(p)-length(d['target'])))),4)
        for cid in sorted(set(d['clip'][use])):
            m=use&(d['clip']==cid)
            tip=err[d['clip'][use]==cid][:,[3,6,9]]
            tracks.append(dict(model=name,clip=cid,n=int(m.sum()),tip20=round((tip<=.2).mean(),4),all3=round((tip<=.2).all(1).mean(),4)))
        for x in rows:
            role=x['role']
            if role!='L' or x['v1']=='反向待核':continue
            m=(d['clip']==x['clip'])&(d['ms']>=int(x['start_ms'])-80)&(d['ms']<int(x['end_ms'])+80)
            xy=np.full((int(m.sum()),2,15,2),np.nan);xy[:,0,:14]=p[m];xy[q[m,-1]<0]=np.nan
            desc,why=describe(xy,d['ms'][m])
            base=reviewed=''
            if desc:
                v=quant(vector(desc['path']))
                base=rule(v)
                suggested=review(v,model['prototypes'],6)
                if base==suggested:reviewed=base
            actions.append(dict(model=name,event=x['event'],original=x['original'],base=base,reviewed=reviewed,missing=why))
        for field in ['base','reviewed']:
            items=[r for r in actions if r['model']==name]
            stats[name][field]=dict(Counter('abstain' if not x[field] else 'agree' if x[field]==x['original'] else 'conflict' for x in items))
    save_csv('test_clips.csv',tracks);save_csv('ablation.csv',actions)
    db=sqlite3.connect((WH/'gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    # Keep user annotations outside generated outputs, including on rebuild.
    target=OUT/'intent_review.csv'
    if not target.exists():
        with target.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['片段','录像','估计开始ms','估计结束ms','观察描述','真实动作或自定编号','执行意图_是或否','类型_主动或回位或取消或保持','修正开始ms','修正结束ms','备注'])
            for s,c,a,b,h in db.execute('select segment,filename,start_ms,end_ms,description from windows join clips using(clip) order by segment'):
                w.writerow([s,c,a,b,h,'','','','','',''])
    db.close()
    print(stats)
    (OUT/'comparison.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
if __name__=='__main__':evaluate()
