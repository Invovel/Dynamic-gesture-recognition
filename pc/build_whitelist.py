"""Build the S01-S04 auxiliary gesture model and traceable SQLite catalog."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,json,sqlite3,os
import numpy as np
from pc.whitelist import (ROOT,OUT,CHANNELS,WEIGHT,describe,geometry,distances,match_descriptor,MIN_MARGIN)
from pc.review_hands import ranges
from pc.stream import REVERSE

H=ROOT/'Database/hand_study'
S=ROOT/'Database/stream_study'
MAP={'向'+d:'整掌向'+d for d in '左右上下'}
MAP.update({'双指向左摆':'双指向左','双指向右摆':'双指向右','双指上抬':'双指向上','双指下压':'双指向下',
    '掌面转手背候选':'翻掌','手背转掌面候选':'翻掌','屈指':'收指','伸指':'伸指',
    '指尖接近':'拇食接近','指尖分开':'拇食分开','拇指上抬':'拇指上抬',
    '收指留拇指候选':'收指留拇指','恢复张开':'伸指','摊开':'双手摊开','同时握拳候选':'双手握拳'})
def read(base,name):
    with (base/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def load():
    clips={};files=[]
    for base in (H,S):
        for r in read(base,'clips.csv'):
            tag=r.get('id',r.get('clip'))
            if tag.startswith(('L_','N_')):tag='C_'+tag
            with np.load(base/'fused'/Path(r['filename']).with_suffix('.npz')) as z:clips[tag]=dict(z)
            files.append(dict(clip=tag,filename=r['filename'],session=r['filename'].split('_')[1],
                    use='独立回放' if tag.startswith('D') else '参考或对照'))
    return clips,files
def segment(z,a,b,role,long=False):
    mask=(z['video_ms']>=a)&(z['video_ms']<b)
    strict=z['strict'][mask,:2 if role=='B' else 1].all(1)
    d,err=describe(z['xy'][mask],z['video_ms'][mask],role,long=long)
    return d,err,int(strict.sum()),int(mask.sum())

def calibration(clips):
    for tag,z in clips.items():
        if not tag.startswith('C_L_'):continue
        p=z['xy'][:,0]*[800,450];c=p[:,14]; s=z['scale_px'][:,0]
        kind=tag[4:];ts=z['video_ms']
        if kind.startswith('palm'):
            axis=int(kind[4:] in ('up','down'))
            target={'left':'整掌向左','right':'整掌向右','up':'整掌向上','down':'整掌向下'}[kind[4:]]
            sig=c[:,axis];prom=55
        else:
            target='双指向下'
            sig=((p[:,6,1]+p[:,9,1])/2-c[:,1])/s;prom=.55
        for i,(a,b,sign) in enumerate(ranges(sig,prom),1):
            reverse=sign!=(-1 if target[-1] in '左上' else 1)
            yield dict(segment=tag+'-'+str(i).zfill(2),id=tag,hand='左手',
                phase=REVERSE[target] if reverse else target,start_ms=round(ts[a]),
                end_ms=round(ts[b]) if b<len(ts) else 15000,status='回位' if reverse else '可用候选')
def references(clips):
    pool=[];records=[]
    visual={r['segment']:r for r in read(H,'thumb_review.csv')}
    for p in read(H,'phases.csv')+list(calibration(clips)):
        tag=p['id'];sid=p['segment']
        role={'左手':'L','右手':'R','双手':'B'}[p['hand']]
        label=p['phase'] if tag.startswith('C_') else MAP.get(p['phase'],'')
        a,b=int(p['start_ms']),int(p['end_ms'])
        d,err,strict,n=segment(clips[tag],a,b,role)
        review=visual.get(sid,{})
        if p['status']!='可用候选':err=p['status']
        elif not label:err='未归类'
        elif review.get('transition'):err='混合过渡'
        elif not err and not geometry(label,d['path']):err='运动特征不符'
        from pc.whitelist_profiles import ALIAS
        rec=dict(sample=sid,clip=tag,start_ms=a,end_ms=b,role=role,original=p['phase'],label=label or ALIAS.get(p['phase'],p['phase']),
            thumb=d['thumb'] if d else '',visual=review.get('visual_thumb',''),strict=strict,observed=n,
            status=err or '参考',features=d['features'] if d else None)
        records.append(rec)
        if not err:pool.append(dict(**d,sample=sid,clip=tag,label=label,strict=strict,observed=n))
    return pool,records

def groupby(rows,key):
    groups=defaultdict(list)
    for r in rows:groups[r[key]].append(r)
    return groups

def fit(pool):
    templates=[]
    for label,rows in sorted(groupby(pool,'label').items()):
        byclip=groupby(rows,'clip')
        # Compress each recording to a representative real trajectory, one vote per recording.
        paths=[];refs=[];owners=[]
        for clip,sub in byclip.items():
            series=[x['path'] for x in sub]
            cost=distances(series,series).mean(1)
            best=sub[int(np.argmin(cost))]
            paths.append(best['path']);refs.append(best['sample']);owners.append(clip)
        nearest=[]
        for r in rows:
            d=distances([r['path']],paths)[0]
            across=[x for x,k in zip(d,owners) if k!=r['clip']]
            if across:nearest.append(min(across))
        radius=float(np.clip(np.quantile(nearest,.9)*1.1,.55,1.65)) if nearest else .8
        templates.append(dict(label=label,role=rows[0]['role'],source=refs,paths=paths,
                              radius=round(radius,4),clips=len(owners),members=len(rows)))
    return dict(version='S01-03.v1',channels=CHANNELS,weights=WEIGHT.tolist(),min_margin=MIN_MARGIN,
                reverse=REVERSE,templates=templates,enabled=[x['label'] for x in templates])
def crossvalidate(pool):
    # Neither representatives nor radii may see any part of the held-out recording.
    folds=[]
    for clip,rows in groupby(pool,'clip').items():
        model=fit([p for p in pool if p['clip']!=clip])
        for p in rows:
            res=match_descriptor(p,model)
            pred=res['label'] if res['accepted'] else ''
            folds.append(dict(sample=p['sample'],clip=clip,label=p['label'],prediction=pred,
                correct=int(pred==p['label']),reason=res['reason'],neighbor=res.get('reference','')))
    return folds

def stats(rows,keys=None):
    if not rows:return {}
    keys=keys or rows[0]['features'].keys()
    return {k:np.round(np.percentile([r['features'][k] for r in rows],[10,50,90]),4).tolist() for k in keys}

def admit(pool,model,folds):
    results=[];model['enabled']=[]
    lookup=groupby(pool,'label')
    for label in sorted(set(MAP.values())):
        rows=lookup[label];nc=len(set(r['clip'] for r in rows))
        hits=[r for r in folds if r['label']==label and r['correct']]
        n=len(hits);pred=sum(r['prediction']==label for r in folds)
        support=len(set(r['clip'] for r in hits))
        rec=n/len(rows) if rows else 0;prec=n/pred if pred else 0
        reason=[]
        if len(rows)<4 or nc<2:reason.append('独立样本不足')
        if support<2:reason.append('跨片支持不足')
        if prec<.75 or rec<.4:reason.append('匹配不稳定')
        if not any(r['strict'] for r in rows):reason.append('缺三指严格共识')
        if not reason:model['enabled'].append(label)
        proto=next((p for p in model['templates'] if p['label']==label),{})
        results.append(dict(label=label,samples=len(rows),clips=nc,matched=n,support_clips=support,
            predicted=pred,agreement=round(rec,4) if rows else None,purity=round(prec,4) if pred else None,
            radius=proto.get('radius'),status='白名单' if not reason else '观察',reason='、'.join(reason),
            sources=proto.get('source',[]),summary=stats(rows)))
    return results

def playback(clips,model):
    windows={w['segment']:w for w in read(S,'windows.csv')}
    results=[]
    for p in read(S,'events.csv'):
        tag=p['clip'];a=int(p['start_ms']);b=int(p['end_ms'])
        z=clips[tag]
        # Use simultaneous hand tracks, never the reviewed window's family or thumb field, to query.
        zone=(z['video_ms']>=a-80)&(z['video_ms']<b+80)
        role='B' if zone.any() and (z['detected'][zone,0]==2).mean()>=.5 else 'L'
        d,err,strict,n=segment(z,a-80,b+80,role)
        res=match_descriptor(d,model) if d else dict(accepted=False,reason=err)
        proposal=res.get('label','')
        old={'双手向外摊开':'双手摊开','双手收拳候选':'双手握拳','掌面翻转':'翻掌'}.get(p['motion'],p['motion'])
        decision=res['reason']
        if res['accepted'] and proposal!=old:decision='与原候选分歧'
        if p['note']:decision='反向待核'
        results.append(dict(event=tag+'-'+p['ordinal'].zfill(3),clip=tag,segment=p['segment'],
            family=windows[p['segment']]['family'],start_ms=a,end_ms=b,role=role,original=old,
            proposal=proposal,decision=decision,thumb=res.get('thumb',d['thumb'] if d else ''),
            neighbor=res.get('reference',''),distance=res.get('distance'),margin=res.get('margin'),
            raw_reason=res['reason'],features=d['features'] if d else None))
    return results


def read_mp(files):
    """Use previously archived per-frame landmarks. No second inference or relabeling."""
    db=sqlite3.connect((ROOT/'Database/recordings/gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    result={}
    for src in files:
        if src['session']!='S04':continue
        n=src['frames'];p=np.full((n,2,15,2),np.nan);ts=np.empty(n)
        seen=set()
        for i,t,side,score,pts in db.execute("""SELECT f.idx,f.video_ms,h.side,h.side_score,h.xy15 FROM frames f
            JOIN clips c ON f.clip=c.id LEFT JOIN hand_predictions h USING(clip,idx)
            WHERE c.filename=? ORDER BY f.idx""",(src['filename'],)):
            ts[i]=t
            if side not in ('L','R') or score<.75:continue
            k='LR'.index(side)
            if (i,k) in seen:p[i,k]=np.nan;continue
            seen.add((i,k))
            p[i,k]=[v if v is not None else [np.nan,np.nan] for v in json.loads(pts)]
        p[...,0]=1-p[...,0]
        result[src['clip']]=(p,ts)
    db.close()
    return result

def event_chain(rows,field,source):
    edges=defaultdict(list);triples=defaultdict(list)
    for tag,seq in groupby(rows,'clip').items():
        for a,b in zip(seq,seq[1:]):
            edges[a[field],b[field]].append((tag,int(b['start_ms'])-int(a['end_ms']),a,b))
        for a,b,c in zip(seq,seq[1:],seq[2:]):
            triples[a[field],b[field],c[field]].append(tag)
    ans=[]
    for (a,b),items in edges.items():
        total=sum(len(v) for (k,_),v in edges.items() if k==a)
        ans.append(dict(level=source,prior=a,following=b,n=len(items),clips=len(set(x[0] for x in items)),
            outgoing=total,conditional=round(len(items)/total,4),median_gap_ms=round(float(np.median([x[1] for x in items])),2),
            reverse=int(REVERSE.get(a)==b),evidence=[x[2].get('event',x[2]['segment'])+' → '+x[3].get('event',x[3]['segment']) for x in items]))
    return ans,[dict(level=source,first=a,second=b,third=c,n=len(tags),clips=len(set(tags))) for (a,b,c),tags in triples.items()]

GROUP_KEYS=['TI','TM','IM','thumb_base','index_ext','middle_ext','outer_ext','turn','range_palm_x','range_palm_y',
    'range_pair_x','range_pair_y','range_TI','range_TM','range_IM','range_thumb_base','range_turn','range_separation']
def families(clips,dense):
    wins=[]
    for w in read(S,'windows.csv'):
        tag=w['clip'];a=int(w['start_ms']);b=int(w['end_ms'])
        d,err,strict,n=segment(clips[tag],a,b,w['role'],long=True)
        quality='融合'
        if not d:
            xy,t=dense[tag];m=(t>=a)&(t<b)
            d,_=describe(xy[m],t[m],w['role'],long=True)
            quality='单模型补充' if d else '仅描述'
        wins.append(dict(segment=w['segment'],clip=tag,start_ms=a,end_ms=b,role=w['role'],family=w['family'],
            description=w['action'],thumb=w['thumb'],quality=quality,review=w['review'],usable=int(w['usable']),
            strict=strict,n=n,features=d['features'] if d else None))
    fam=[];profiles={};vec={};links=[]
    for k,rows in groupby(wins,'family').items():
        use=[w for w in rows if w['features']]
        summary=stats(use,GROUP_KEYS)
        if use:
            profiles[k]=[summary[f][1] for f in GROUP_KEYS]
            for w in use:vec[w['segment']]=np.array([w['features'][f] for f in GROUP_KEYS])
        fam.append(dict(family=k,windows=len(rows),clips=len(set(w['clip'] for w in rows)),usable=sum(w['usable'] for w in rows),
            strict=sum(w['strict'] for w in rows),fused=sum(w['quality']=='融合' for w in rows),profiled=len(use),
            typical='',members=[w['segment'] for w in rows],summary=summary))
    matrix=np.array(list(vec.values()))
    scale=np.maximum(.20,np.diff(np.percentile(matrix,[25,75],axis=0),axis=0)[0])
    def dist(a,b):return float(np.sqrt(np.mean(((np.asarray(a)-np.asarray(b))/scale)**2)))
    for f in fam:
        k=f['family']
        if k not in profiles:continue
        f['typical']=min((a for a in f['members'] if a in vec),key=lambda a:dist(vec[a],profiles[k]))
        for other,prof in profiles.items():
            if other==k:continue
            delta=abs((np.array(profiles[k])-prof)/scale)
            links.append(dict(family=k,other=other,distance=round(dist(profiles[k],prof),4),
                    contrasts=[GROUP_KEYS[i] for i in np.argsort(-delta)[:3]]))
    for w in wins:
        opts=sorted((dist(vec[w['segment']],vec[q['segment']]),q['segment']) for q in wins
            if w['features'] and q['features'] and q['family']==w['family'] and q['clip']!=w['clip'])
        w.update(peer=opts[0][1] if opts else '',distance=round(opts[0][0],4) if opts else None)
    return wins,fam,links,scale.tolist()

def augment(test,dense,model):
    for r in test:
        xy,t=dense[r['clip']];sel=(t>=r['start_ms']-80)&(t<r['end_ms']+80)
        d,err=describe(xy[sel],t[sel],r['role'])
        m=match_descriptor(d,model) if d else dict(accepted=False,reason=err)
        pred=m.get('label','')
        status=m['reason']
        if m['accepted'] and pred!=r['original']:status='与原候选分歧'
        if r['decision']=='反向待核':status='反向待核'
        joint='保留待核'
        if r['decision']=='反向待核':joint='反向待核'
        elif status==r['decision']=='辅助支持':joint='双路径支持'
        elif status=='辅助支持' and r['decision'] in ('采样不足','缺点过多','轨迹断开'):joint='仅逐帧支持'
        elif r['decision']=='辅助支持' and not m['accepted']:joint='仅融合支持'
        elif '与原候选分歧' in (status,r['decision']):joint='有分歧'
        r.update(mp_proposal=pred,mp_reason=m['reason'],mp_decision=status,mp_distance=m.get('distance'),
            mp_neighbor=m.get('reference',''),joint=joint)
    return test

def model_stats(db):
    data=defaultdict(list)
    for engine,family,pose,quality,*v in db.execute("""SELECT engine,family,pose,quality,TI,TM,IM,thumb_base FROM model_classes"""):
        data[engine,family].append((pose,quality,v))
    result=[]
    for (k,g),rows in data.items():
        v=[r[2] for r in rows if r[2][0]!=None]
        summary={name:np.percentile(np.asarray(v)[:,i],[10,50,90]).round(4).tolist()
                 for i,name in enumerate(['TI','TM','IM','thumb_base'])} if v else {}
        result.append(dict(engine=k,family=g,observations=len(rows),measured=len(v),
               pose_counts=dict(Counter(x[0] for x in rows)),flags=dict(Counter(x[1] for x in rows)),summary=summary))
    return result

def export(db,name,rows,key):
    from pc.classify_all import save
    save(db,name,rows,key)
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(rows[0].keys())
        w.writerows(db.execute('SELECT * FROM '+name))

def build():
    if not (OUT/'catalog.sqlite').is_file():raise RuntimeError('Run pc.classify_all first')
    db=sqlite3.connect(':memory:')
    with sqlite3.connect((OUT/'catalog.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as source:
        source.backup(db)
    source.close()
    assert db.execute('SELECT count(*) FROM classified_frames').fetchone()[0]==27312
    assert db.execute('SELECT count(*) FROM source_intervals').fetchone()[0]==657
    assert db.execute("SELECT count(*) FROM source_intervals WHERE category<>''").fetchone()[0]==657
    assert db.execute("SELECT count(*) FROM (SELECT clip,frame FROM model_classes GROUP BY clip,frame HAVING count(distinct engine)=3)").fetchone()[0]==9126
    clips,files=load()
    for r in files:
        r['frames']=db.execute("SELECT frames FROM clips WHERE clip=? AND filename=?",(r['clip'],r['filename'])).fetchone()[0]
    dense=read_mp(files)
    wins,fam,links,scale=families(clips,dense)
    pool,records=references(clips)
    folds=crossvalidate(pool)
    model=fit(pool);classes=admit(pool,model,folds)
    test=augment(playback(clips,model),dense,model)
    assert not set(r['clip'] for r in pool)&set(r['clip'] for r in test)
    assert len(test)+len(records)==657
    variants=[]
    for label,rows in groupby(pool,'label').items():
        for state,items in groupby(rows,'thumb').items():
            variants.append(dict(label=label,thumb=state,n=len(items),clips=len(set(r['clip'] for r in items)),
                sources=[r['sample'] for r in items],summary=stats(items,['TI','TM','IM','start_thumb_base','delta_TI','delta_TM','delta_IM'])))
    edges,tri=event_chain(wins,'family','组别')
    e2,t2=event_chain(test,'original','短动作')
    edges+=e2;tri+=t2
    model['context']=[{k:y for k,y in e.items() if k!='evidence'} for e in e2 if e['clips']>=2]
    model['variants']=[{k:v for k,v in r.items() if k!='sources'} for r in variants if r['label'] in model['enabled'] and r['clips']>=2]
    model['metadata']=dict(family_keys=GROUP_KEYS,family_scale=scale,fit='S01-S03',context='S04',frame='mirrored 14+1, normalized xy, missing=NaN')
    model['profiles']={r['label']:r['summary'] for r in classes if r['status']=='白名单'}
    for name,rows,key in [('families',fam,'family'),('windows',wins,'segment'),('similarity',links,'family,other'),
        ('edges',edges,'level,prior,following'),('triples',tri,'level,first,second,third'),
        ('model_stats',model_stats(db),'engine,family'),('examples',records,'sample'),
        ('class_profiles',classes,'label'),('variants',variants,'label,thumb'),('crosscheck',folds,'sample'),
        ('playback',test,'event'),('prototypes',model['templates'],'label')]:
        export(db,name,rows,key)
    db.executescript("""
    CREATE VIEW allowlist AS SELECT c.*,p.paths,p.role FROM class_profiles c JOIN prototypes p USING(label) WHERE c.status='白名单';
    CREATE VIEW all_actions AS SELECT i.*,COALESCE(e.status,p.joint) AS evidence,
      COALESCE(e.features,p.features) AS measured_features FROM source_intervals i
      LEFT JOIN examples e ON i.source=e.sample LEFT JOIN playback p ON i.source=p.event;
    CREATE VIEW paths AS SELECT w.segment,w.family,p.event,p.original,p.proposal,p.mp_proposal,p.joint,
      lag(p.original) OVER (PARTITION BY w.clip ORDER BY p.start_ms) AS previous,
      lead(p.original) OVER (PARTITION BY w.clip ORDER BY p.start_ms) AS following FROM windows w JOIN playback p USING(segment);
    """)
    from pc.whitelist_profiles import add_profiles
    add_profiles(db,export)
    assert db.execute('SELECT count(*) FROM all_actions WHERE evidence IS NOT NULL').fetchone()[0]==657
    assert db.execute('SELECT count(*) FROM paths').fetchone()[0]==262
    assert sum(r['n'] for r in edges if r['level']=='组别')==43
    assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    db.commit()
    tmp=OUT/'gestures.tmp';dest=sqlite3.connect(tmp);db.backup(dest);dest.close();db.close()
    tmp.replace(OUT/'gestures.sqlite')
    (OUT/'allowlist.json').write_text(json.dumps(model,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    print('Allowed:',model['enabled'])
    print('Playback:',Counter(r['joint'] for r in test))
    print('Groups:',Counter(r['quality'] for r in wins))
    print('Connections:',[(r['prior'],r['following'],r['n'],r['clips']) for r in edges if r['level']=='组别' and r['clips']>=2])

if __name__=='__main__':build()
