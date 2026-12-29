"""Two-stage vertical motion experiment. Runtime uses only sampled frames.
Reference boundaries are used to schedule offline probes and score timing, never as class inputs.
Run with python -m pc.v5_filter after pc.edge_v5 and pc.edge_prune.
"""
import csv,json,sqlite3
from pathlib import Path
from itertools import combinations
import numpy as np

DB=Path(__file__).resolve().parents[1]/'Database'
OUT=DB/'edge_v5'
PTS={14:list(range(14)),10:[0,1,2,3,4,5,6,8,9,12],9:[0,1,3,4,5,6,8,9,12]}
LABELS=('up','down')
BASE=['pair_x','pair_y','index_bend','middle_bend','thumb_index','thumb_middle',
      'index_middle','thumb_open','palm_projection','thumb_y']
def fields(n):
    return BASE+(['thumb_bend'] if n>=10 else [])+(['outer_open','middle_base'] if n==14 else [])

def signals(q,n):
    """First three columns are absolute fingertip xy and scale. The rest are pose."""
    p=(q[:,:-1].reshape(len(q),n,2)/4+.5)*[800,450]
    ok=(q[:,-1]>=0)&(p>=0).all((1,2))&(p<[800,450]).all((1,2))
    z=dict(zip(PTS[n],p.transpose(1,0,2)))
    c=(z[0]+z[4]+z[12])/3
    pair=(z[6]+z[9])/2
    length=lambda v:np.linalg.norm(v,axis=1)
    s=np.maximum(length(z[4]-z[12]),length(z[0]-(z[4]+z[12])/2))
    ok&=s>=18
    s=np.maximum(s,18)
    dist=lambda a,b:length(z[a]-z[b])/s
    a,b=z[4]-z[0],z[12]-z[0]
    area=(a[:,0]*b[:,1]-a[:,1]*b[:,0])/s**2
    cols=[pair,s,(pair-c)/s[:,None],dist(5,6),dist(8,9),dist(3,6),dist(3,9),
          dist(6,9),dist(1,3),area,(z[3]-c)[:,1]/s]
    if n>=10:cols+=[dist(2,3)]
    if n==14:cols+=[(dist(11,10)+dist(13,12))/2,dist(7,9)]
    u=np.column_stack(cols)
    u[~ok]=np.nan
    return u

def valid_mean(x):
    good=x[np.isfinite(x).all(1)]
    return good.mean(0) if len(good) else None

def diff(a,b):
    return np.r_[(b[:2]-a[:2])/a[2],b[3:]-a[3:]]

def distill(cache,entries,n):
    templates=[]
    for clip,key,label,role,a,b,c in entries:
        data=cache[clip][0]
        origin=valid_mean(data[a:a+2])
        if origin is None:continue
        for stage,xx in [('start',data[a:a+2]),('mid',data[a+2:b]),('tail',data[b:c+1])]:
            mean=valid_mean(xx)
            if mean is None:continue
            vector=diff(origin,mean) if stage=='mid' else mean[3:]
            templates.append(dict(clip=clip,source=key,label=label,role=role,stage=stage,
                                   vector=vector.round(5).tolist()))
    return templates

class Filter:
    """An experimental scorer only. No keyboard or camera access."""
    def __init__(self,records,branches=False):
        self.bank={}
        for stage in ('start','mid','tail'):
            for label in LABELS:
                items=[r for r in records if r['label']==label and r['stage']==stage]
                base=[r['vector'] for r in items if r['role']=='proxy']
                if not base: raise ValueError((label,stage))
                extra=[r['vector'] for r in items if r['role']=='branch' and branches]
                self.bank[stage,label]=np.asarray(base),np.asarray(extra)
    def distances(self,v,stage):
        def score(matrix):
            delta=matrix-v
            if stage=='mid':
                delta[:,:2]*=1.35
            err=np.sqrt((delta*delta).sum(1))
            return np.sort(err)[:3].mean()
        out=[]
        for label in LABELS:
            base,extra=self.bank[stage,label]
            d=score(base)
            # A branch can only improve an already present direction template.
            if len(extra):d-=min(.22,.4*max(0.,d-score(extra)))
            out.append(d)
        return np.asarray(out)
    def preview(self,origin):
        if origin is None:return '',None
        cost=self.distances(origin[3:],'start')
        return LABELS[int(cost.argmin())],cost
    def verify(self,start,mid):
        # start and mid contain only requested observations, no reset/intent flag.
        origin=valid_mean(start)
        first,cost=self.preview(origin)
        if not first:return first,'','no_start'
        good=mid[np.isfinite(mid).all(1)]
        if not len(good):return first,'','no_mid'
        mean=good.mean(0)
        delta=diff(origin,mean)
        dx,dy=delta[:2]
        if abs(dy)<.33 or abs(dy)<abs(dx)*.9:return first,'','weak_motion'
        direction=int(dy>0)
        if np.any((good[:,1]-origin[1])*np.sign(dy)<-.12*origin[2]):
            return first,'','reversal'
        evidence=self.distances(delta,'mid')
        # Stage 1 is a prior, not a veto. No complete-path or arrival threshold.
        joint=.4*cost+.6*evidence
        if joint[direction]>joint[1-direction]+.15 or joint[direction]>1.85:
            return first,'','conflict'
        return first,LABELS[direction],'verified'

def read():
    def connect(path):
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True)
        db.row_factory=sqlite3.Row
        return db
    old=connect(DB/'hold_study/hold.sqlite')
    recent=connect(DB/'hold_study/scroll.sqlite')
    entries=[];probes=[]
    for r in old.execute("""SELECT * FROM motions WHERE old_motion in ('双指向上','双指向下')
                    and pose in ('pair','triple') and last-first>=5 order by clip,first"""):
        entries.append((r['clip'],r['clip']+'-'+str(r['event']),'up' if r['old_motion'].endswith('上') else 'down',
                        'proxy',r['first'],r['last'],r['last']))
    for r in recent.execute("select * from scroll_segments order by clip,departure"):
        clip,key,a,b,c=r['clip'],r['segment'],r['departure'],r['arrival'],r['tail_last']
        entries.append((clip,key,r['direction'],r['role'],a,b,c))
        if r['role']=='branch':continue
        probes.append((clip,key,'main',a,r['direction'],b))
        if r['prep']+5<a:probes.append((clip,key,'prep',r['prep'],'',a))
        if not r['incomplete_end']:probes.append((clip,key,'return',c,'',None))
        if c-b>10:probes.append((clip,key,'still',b+3,'',None))
    old.close();recent.close()
    return entries,probes

def load(model):
    cache={}
    n=int(model[1:])
    for k in range(6,18):
        clip=f'D{k:02d}'
        with np.load(OUT/(clip+'.npz')) as z:
            t=z['t']
            if model[0]=='s':
                with np.load(OUT/(clip+'_slim.npz')) as f:
                    q=f['quant'][:,[2*j+h for j in PTS[n] for h in [0,1]]+[28]]
            else:q=z[str(n)]
        cache[clip]=signals(q,n),t
    return cache

def schedules():
    # Fixed offset after the presumed onset. Sampling is never based on the true duration.
    for start in (2,3):
        for count in (1,2,3):
            candidates=list(combinations(range(start,6),count))
            for indices in candidates:
                yield start,indices

def evaluate(model,cache,probes,templates):
    rows=[]
    for branches in [False,True]:
        engine=Filter(templates,branches)
        for clip,key,kind,a,target,b in probes:
            frames,t=cache[clip]
            for start,ix in schedules():
                assert a+ix[-1]<len(t)
                first,final,reason=engine.verify(frames[a:a+start],frames[a+np.asarray(ix)])
                rows.append(dict(model=model,branch=int(branches),clip=clip,segment=key,kind=kind,
                          anchor=a,start=start,middle='-'.join(map(str,ix)),count=start+len(ix),
                          target=target,first=first,final=final,reason=reason,
                          ms1=round(t[a+start-1]-t[a],1),ms2=round(t[a+ix[-1]]-t[a],1),
                          before=int(a+ix[-1]<b) if kind=='main' else None))
    return rows

def summary(rows):
    groups={}
    for r in rows:
        for mode in (r['middle'],'random'):
            key=(r['model'],r['branch'],r['start'],r['count'],mode)
            groups.setdefault(key,[]).append(r)
    result=[]
    for (model,branch,start,count,mode),group in groups.items():
        main=[r for r in group if r['kind']=='main']
        times=[r['ms2'] for r in main]
        stats=dict(model=model,branch=branch,start=start,count=count,middle=mode,
              trials=len(main),stage1=sum(r['first']==r['target'] for r in main),
              hits=sum(r['final']==r['target'] for r in main),
              wrong=sum(bool(r['final']) and r['final']!=r['target'] for r in main),
              missing=sum(not r['final'] for r in main),
              early=int(sum(r['final']==r['target'] and r['ms2']<=70 for r in main)),
              before=sum(r['before'] for r in main),ms1=round(float(np.median([r['ms1'] for r in main])),1),
              ms2=round(float(np.median(times)),1),p95=round(float(np.percentile(times,95)),1))
        for kind in ['prep','return','still']:
            sub=[r for r in group if r['kind']==kind]
            stats[kind]=sum(bool(r['final']) for r in sub)
            stats[kind+'_n']=len(sub)
        result.append(stats)
    return result

def table(con,name,rows):
    cols=list(rows[0])
    def kind(c):
        val=next((r[c] for r in rows if r[c]!=None),None)
        return 'text' if isinstance(val,str) else 'integer' if isinstance(val,(int,np.integer)) else 'real'
    con.execute('create table '+name+'('+','.join('"'+k+'" '+kind(k) for k in cols)+')')
    con.executemany('insert into '+name+' values('+','.join('?' for _ in cols)+')',[tuple(r.values()) for r in rows])
    with open(OUT/(name+'.csv'),'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader();w.writerows(rows)

def run():
    entries,probes=read()
    records=[];trials=[];features=[]
    for model in ['s14','s10','s9','p14','p10','p9']:
        n=int(model[1:])
        cache=load(model)
        allrows=distill(cache,entries,n)
        train=[r for r in allrows if r['role']!='sample']
        assert all(r['clip'] not in ('D14','D15','D16') for r in train)
        payload=dict(model=model,pose=fields(n),mid=['dx','dy']+['delta_'+k for k in fields(n)],records=train)
        (OUT/(model+'_bank.json')).write_text(json.dumps(payload,separators=(',',':')),encoding='utf8')
        trials.extend(evaluate(model,cache,probes,train))
        for r in allrows:
            records.append(dict(model=model,**{**r,'vector':json.dumps(r['vector'])}))
        if model=='s10':
            for clip,(data,t) in cache.items():
                for i,v in enumerate(data):
                    row=dict(clip=clip,frame=i,capture_ms=round(float(t[i]),2))
                    row.update(zip(['tip_x','tip_y','scale']+fields(n),[round(float(x),5) if np.isfinite(x) else None for x in v]))
                    features.append(row)
    con=sqlite3.connect(':memory:')
    table(con,'phase_vectors',records)
    table(con,'frames',features)
    table(con,'replay',trials)
    table(con,'sampling',summary(trials))
    table(con,'segments',[dict(zip(['clip','source','label','role','departure','arrival','last'],row)) for row in entries])
    con.execute("create view whitelist as select * from phase_vectors where role in ('proxy','branch')")
    con.execute('create unique index fk on frames(clip,frame)')
    con.commit()
    dest=sqlite3.connect(OUT/'filter.sqlite')
    con.backup(dest);dest.close();con.close()
    print(len(entries),len(features),len(records),len(trials))
if __name__=='__main__':run()
