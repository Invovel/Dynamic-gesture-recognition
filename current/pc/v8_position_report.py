"""Summarize PC observation performance. No guessed command labels."""
import csv
from collections import Counter
import numpy as np
from pc.v6_reference import CLIPS,SPANS,DB

DIR=DB/'edge_v8_position'


def summarize():
    groups={}
    for k in CLIPS:
        with (DIR/f'D{k}.csv').open(encoding='utf8') as f:
            for r in csv.DictReader(f):
                groups.setdefault(r['mode'],{}).setdefault(k,[]).append(r)
    results=[]
    segments=[]
    for mode,clips in groups.items():
        rows=[r for seq in clips.values() for r in seq]
        labelled=[r for r in rows if r['label']]
        assert len(rows)==2400
        assert all(int(r['i'])==i for seq in clips.values() for i,r in enumerate(seq))
        times=[float(r['cost']) for r in rows]
        valid=[r for r in labelled if r['state']=='Left']
        counts=Counter(r['state'] for r in labelled)
        stats=dict(mode=mode,frames=len(rows),labelled=len(labelled),
                   median_ms=round(float(np.median(times)),2),p95_ms=round(float(np.percentile(times,95)),2),
                   **{s:counts[s] for s in ('Left','Right','partial','unknown','missing','multiple')})
        print(stats)
        print('D20 578..595',Counter(r['state'] for r in clips[20][578:596]))
        for label in ('open','raised','lowered','right','back','tilt','closed','left'):
            subset=[r for r in labelled if r['label']==label]
            print(label,len(subset),Counter(r.get('face') if r['state']=='Left' else r['state'] for r in subset))
        results.append(stats)
        for k,seq in clips.items():
            for label in ('right','back','tilt','left','raised','lowered'):
                for a,b in SPANS[k].get(label,[]):
                    candidates=[(u,v) for u,v in SPANS[k]['open'] if v<a]
                    if not candidates: continue
                    u,v=candidates[-1]
                    if any(v<c<a for c,_ in SPANS[k].get('closed',[])): continue
                    ref=[r for r in seq[max(u,v-5):v+1] if r['state']=='Left']
                    event=[r for r in seq[a:b+1] if r['state']=='Left']
                    if not ref or not event:continue
                    def med(g,key):return float(np.median([float(r[key]) for r in g]))
                    data=dict(mode=mode,clip=k,a=a,b=b,label=label,n=len(event),
                              back=sum(r['face']=='back' for r in event),
                              dx=round((med(event,'cx')-med(ref,'cx'))/med(ref,'scale'),2),
                              dy=round((med(event,'cy')-med(ref,'cy'))/med(ref,'scale'),2))
                    for key in ('pair_x','pair_y','tip_span','outer','inner','thumb_gap'):
                        data[key]=round(med(event,key),2)
                    data['ratio']=round(float(np.median([float(r['outer'])/max(float(r['inner']),1e-6) for r in event])),3)
                    segments.append(data)
    probes=[]
    with (DB/'edge_v7/actions.csv').open(encoding='utf-8-sig') as f:
        for item in csv.DictReader(f):
            if item['label'] not in ('right','back') or not item['frame']:continue
            for mode,clips in groups.items():
                r=clips[int(item['clip'])][int(item['frame'])]
                ratio=round(float(r['outer'])/max(float(r['inner']),1e-6),3) if r['state']=='Left' else None
                probes.append(dict(mode=mode,clip=item['clip'],frame=item['frame'],label=item['label'],
                                   v7=item['emitted'],state=r['state'],face=r.get('face',''),ratio=ratio))
    for filename,data in [('summary',results),('segments',segments),('recheck',probes)]:
        with (DIR/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(key for row in data for key in row)))
            writer.writeheader()
            writer.writerows(data)


if __name__=='__main__':
    summarize()
