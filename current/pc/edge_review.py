"""Design validation of tiny, inspectable left-hand dictionaries. No commands."""
from pathlib import Path
import sqlite3,csv,json
from collections import Counter
import numpy as np
from pc.whitelist import OUT as WH,describe,match_descriptor,load_model
from pc.build_whitelist import load,references,fit,groupby,read_mp

OUT=WH.parent/'edge_v1'
ENABLED=load_model()['enabled']
KEYS=['palm_x','palm_y','pair_x','pair_y','extension','outer','TI','TM','IM','thumb_base','turn','start_thumb','start_IM','start_TI']
WEIGHTS=np.array([1,1,1,1,1,.8,.55,.55,.50,.35,.4,.35,.35,.22])
def vector(path):
    p=np.array(path)
    d=p[-1]-p[0]
    return np.array([*d[:4],(d[10]+d[11])/2,d[15],*d[4:8],d[12],p[0,7],p[0,6],p[0,4]])
def quant(v):
    return np.clip(np.floor(v*32+.5),-127,127).astype(np.int8)
def make(rows,n):
    data=[]
    for label,items in sorted(groupby(rows,'label').items()):
        if items[0]['role']!='L':continue
        for clip,subset in groupby(items,'clip').items():
            a=np.stack([r['v'] for r in subset]).astype(float)
            best=np.argmin((np.abs(a[:,None]-a[None,:])*WEIGHTS[:n]).sum((1,2)))
            r=subset[best]
            data.append(dict(label=label,code=ENABLED.index(label)+1 if label in ENABLED else 0,
                          source=r['sample'],v=r['v'].tolist()))
    return data
def review(v,protos,n):
    arr=np.array([r['v'][:n] for r in protos])
    cost=np.sum(np.abs(arr-v[:n])*WEIGHTS[:n],axis=1)
    rank=np.argsort(cost,kind='stable')
    winner=protos[rank[0]]
    code=winner['code']
    if not code:return ''
    dx,dy,x,y,e=v[:5].astype(int)
    if not [e>8,x>max(10,abs(y),abs(dx)*.60),-x>max(10,abs(y),abs(dx)*.60),e< -8,-dy>max(10,abs(dx),abs(y)*.60)][code-1]:return ''
    d=cost[rank[0]]
    if d>32*sum(WEIGHTS[:n])*.28:return ''
    other=next((cost[i] for i in rank if protos[i]['code']!=code),1e8)
    if d>=.90*other:return ''
    return winner['label']
def save_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def build():
    assert ENABLED==['伸指','双指向右','双指向左','收指','整掌向上']
    clips,files=load()
    pool,_=references(clips)
    pool=[r for r in pool if r['role']=='L']
    for r in pool:r['v']=quant(vector(r['path']))
    modes=[6,9,14]
    checks=[]
    for clip,held in groupby(pool,'clip').items():
        train=[r for r in pool if r['clip']!=clip]
        old=fit(train);old['enabled']=ENABLED
        for n in modes:
            for r in train:r['v']=quant(vector(r['path']))[:n]
            proto=make(train,n)
            assert all(not r['source'].startswith(clip+'-') for r in proto)
            for r in held:
                got=review(quant(vector(r['path'])),proto,n)
                checks.append(dict(mode=str(n),clip=clip,sample=r['sample'],actual=r['label'],guess=got))
        for r in held:
            res=match_descriptor(r,old)
            checks.append(dict(mode='v1',clip=clip,sample=r['sample'],actual=r['label'],guess=res.get('label') if res['accepted'] else ''))
    save_csv('clip_validation.csv',checks)
    stats={}
    for key,items in groupby(checks,'mode').items():
        stats[key]=dict(targets=sum(r['actual'] in ENABLED for r in items),total=len(items),
           hit=sum(r['actual']==r['guess'] for r in items),wrong=sum(bool(r['guess']) and r['guess']!=r['actual'] for r in items),
           reject=sum(not r['guess'] for r in items))
    print(stats,flush=True)
    n=max(modes,key=lambda k:stats[str(k)]['hit']-2*stats[str(k)]['wrong'])
    for r in pool:r['v']=quant(vector(r['path']))[:n]
    proto=make(pool,n)
    model=dict(labels=ENABLED,features=KEYS[:n],weights=WEIGHTS[:n].tolist(),scale=32,prototypes=proto)
    (OUT/'review.json').write_text(json.dumps(model,ensure_ascii=False,indent=1),encoding='utf8')
    db=sqlite3.connect((WH/'gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    for src in files:src['frames']=db.execute('select frames from clips where clip=?',(src['clip'],)).fetchone()[0]
    dense=read_mp(files)
    student={}
    if (OUT/'triad/predictions.npz').is_file():
        with np.load(OUT/'images.npz') as f:ids=f['clip'];time=f['ms']
        with np.load(OUT/'triad/predictions.npz') as f:q=f['quant']
        for tag in dense:
            ok=ids==tag
            xy=np.full((int(ok.sum()),2,15,2),np.nan)
            xy[:,0,:14]=q[ok,:28].reshape(-1,14,2)/4+.5
            xy[q[ok,-1]<0]=np.nan
            student[tag]=(xy,time[ok])
    pairs=[]
    for event,clip,a,b,role,old,reason,old_mp in db.execute('SELECT event,clip,start_ms,end_ms,role,original,decision,mp_decision FROM playback ORDER BY clip,start_ms'):
        z=clips[clip]
        item=dict(event=event,clip=clip,start_ms=a,end_ms=b,role=role,original=old,v1=reason,v1_mp=old_mp)
        for key,(p,t) in [('fused',(z['xy'],z['video_ms'])),('mp',dense[clip])]+([('tiny',student[clip])] if student else []):
            m=(t>=a-80)&(t<b+80)
            desc,err=describe(p[m],t[m],role)
            guess=review(quant(vector(desc['path'])),proto,n) if desc and role=='L' else ''
            action='反向待核' if reason=='反向待核' else '非单左' if role!='L' else '拒识' if not guess else '辅助支持' if guess==old else '分歧'
            item[key]=action;item[key+'_label']=guess
        pairs.append(item)
    save_csv('replay.csv',pairs)
    counts={k:dict(Counter(x[k] for x in pairs)) for k in ['fused','mp','v1','v1_mp','tiny'] if k in pairs[0]}
    for k1,k2 in [('fused','mp'),('v1','v1_mp'),('tiny','mp')]:
        if k1 in pairs[0]:counts[k1+'_joint']=sum(x[k1]==x[k2]=='辅助支持' for x in pairs)
    info=dict(validation=stats,selected=n,reps=len(proto),replay=counts)
    print(info)
    (OUT/'review_metrics.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    db.close()
if __name__=='__main__':build()
