"""Replay with measured V3/V4 outputs. S04 boundaries and labels are development proxies."""
from pathlib import Path
from collections import Counter
import json,sqlite3,csv
import numpy as np
from pc.build_whitelist import load,references
from pc.edge_review import vector
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Database/edge_v4'
LABELS=['整掌向左','整掌向右','整掌向上','整掌向下','双指向左','双指向右','双指向上','双指向下','伸指','收指','翻掌','拇食接近','拇食分开']
def dictionary():
    rows=references(load()[0])[0]
    records=[]
    for r in rows:
        if r['label'] not in LABELS or r['role']!='L':continue
        v=vector(r['path'])[:11]
        records.append(dict(label=r['label'],source=r['sample'],v=v.round(5).tolist()))
    (OUT/'preview_templates.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf8')
    return np.array([x['v'] for x in records]),np.array([LABELS.index(x['label']) for x in records])
def feat(q):
    p=(q[:,:28].reshape(-1,14,2)*.25+.5)*[800,450]
    ok=(q[:,-1]>=0)&(p>=0).all((1,2))&(p<[800,450]).all((1,2))
    def dist(i,j):return np.linalg.norm(p[:,i]-p[:,j],axis=1)
    scale=np.maximum(dist(0,7),dist(4,12))
    ok &= scale>=18
    scale=np.maximum(scale,18)
    c=p[:,[0,4,7,10,12]].mean(1)
    pair=(p[:,[6,9]].mean(1)-c)/scale[:,None]
    a,b=p[:,4]-p[:,0],p[:,4]-p[:,12]
    turn=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/scale**2
    vals=np.column_stack([c,pair,(dist(6,4)+dist(9,7))/2/scale,(dist(11,10)+dist(13,12))/2/scale,
                          dist(3,6)/scale,dist(3,9)/scale,dist(6,9)/scale,dist(3,4)/scale,turn])
    vals[~ok]=np.nan
    return vals,scale
def predict(f,s,i,j,bank,bonus=.24):
    if j<=i or not np.isfinite(f[[i,j]]).all():return ''
    v=f[j]-f[i];v[:2]/=max(18,(s[i]+s[j])/2)
    dx,dy,x,y,e,o,ti,tm,im,tb,t=v
    scores=np.array([-dx,dx,-dy,dy,-x,x,-y,y,.65*e+.65*o,-.65*e-.65*o,abs(t)*.75,-ti*.70,ti*.70])
    if f[i,10]*f[j,10]>0:scores[10]*=.16
    if min(f[i,6],f[j,6])>.45:scores[11:]*=.12
    if scores.max()<.105:return ''
    pts,labels=bank
    w=np.array([1,1,1,1,.85,.85,.35,.35,.3,.25,.75])
    u=v*w;ref=pts*w
    sims=(ref@u)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(u)+1e-8)
    support=np.zeros(len(LABELS))
    np.maximum.at(support,labels,sims)
    # Positive evidence only. A rare valid stroke is allowed to preview without a near neighbour.
    return LABELS[int(np.argmax(scores*(1+bonus*support)))]
def save(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    bank=dictionary()
    db=sqlite3.connect((ROOT/'Database/whitelist/gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    with np.load(OUT/'s04_dense.npz') as z:raw=dict(z)
    result=[];summary={}
    for layer in range(2):
        cache={c:feat(raw[c][layer]) for c in raw if not c.endswith('_t')}
        rows=[]
        for ev,c,start,end,role,target,joint,group in db.execute("select event,clip,start_ms,end_ms,role,original,joint,segment from playback order by clip,start_ms"):
            t=raw[c+'_t'];f,s=cache[c]
            ix=np.flatnonzero((t.round()>=start)&(t.round()<end))
            assert len(ix)
            row=dict(model=layer+3,event=ev,group=group,role=role,target=target,n=len(ix),old_reverse=int(joint=='反向待核'))
            # Retrospective same-window comparison. A real scheduler cannot know the midpoint in advance.
            for k in ['raw','initial','middle','tail','clock133','clock200']:
                row[k]=''
                if role!='L':continue
                pos={'raw':2,'initial':2,'middle':(len(ix)-1)//2,'tail':len(ix)-1,'clock133':4,'clock200':6}[k]
                if pos>=len(ix) or pos<1:continue
                row[k]=predict(f,s,ix[0],ix[pos],bank,0 if k=='raw' else .24)
            rows.append(row)
        result.extend(rows)
        def grade(items,field):
            n=len(items);calls=sum(bool(a[field]) for a in items)
            hits=sum(a[field]==a['target'] for a in items)
            return dict(n=n,proposed=calls,agree=hits,conflict=calls-hits,abstain=n-calls)
        left=[a for a in rows if a['role']=='L']
        shared=[a for a in left if a['n']>=7]
        out={'single':{k:grade(left,k) for k in ['raw','initial','tail']},
             'paired':{k:grade(shared,k) for k in ['initial','middle','tail','clock133','clock200']}}
        for k in ('middle','tail','clock133','clock200'):
            for a in shared:
                a['confirm_'+k]=a[k] if a[k] and a[k]==a['initial'] else ''
            out['paired']['confirm_'+k]=grade(shared,'confirm_'+k)
        for a in rows:
            for k in ('middle','tail','clock133','clock200'):a.setdefault('confirm_'+k,'')
        summary['V'+str(layer+3)]=out
    save('stages.csv',result)
    (OUT/'stages.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary)
    # Never convert older descriptions of posture into new hold or cancel intent labels.
    labels=[]
    for seg,clip,start,end,desc in db.execute('select segment,clip,start_ms,end_ms,description from windows order by segment'):
        phases=[r for r in result if r['model']==4 and r['group']==seg]
        labels.append(dict(片段=seg,录像=clip,开始毫秒=start,结束毫秒=end,原观察描述=desc,
            复核重点='握拳后是否完全张开' if ('拳' in desc or '张掌' in desc) else '连续重复及换向',
            短相位数=len(phases),原反向标记=sum(r['old_reverse'] for r in phases),
            真实动作编号='',实际重复次数='',回位完成时间毫秒='',用户确认='',备注='历史批次未设计取消与保持'))
    if not (OUT/'historical_review.csv').exists():save('historical_review.csv',labels)
    db.close()
if __name__=='__main__':run()
