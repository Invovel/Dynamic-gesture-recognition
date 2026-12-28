"""Pass 1. Catalog every source frame and all three detector outputs before fitting."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sqlite3
import numpy as np
from pc.distill import match,SIDES,ENGINES
from pc.model_paths import MODELS
from pc.stream import features,motion
from pc.whitelist import ROOT

def coarse(name):
    if name.startswith('整掌') or name in ['向左','向右','向上','向下','斜移待核']:return '掌移'
    if name.startswith('双指向') or '摆' in name:return '双指横摆' if '左' in name or '右' in name else '双指屈伸'
    if name.startswith(('双指上','双指下')):return '双指屈伸'
    if name in ['握拳','手掌张开','伸指','收指','恢复张开','屈指']:return '开合'
    if name.startswith(('拇食','指尖','食中')):return '指间'
    if '拇指' in name:return '拇指'
    if name in ['掌像放大','掌像缩小']:return '纵深'
    if name.startswith('双手') or name in ['同时握拳候选','摊开','靠拢']:return '双手'
    if '掌面' in name or '手背' in name or '翻掌' in name:return '翻掌'
    if name.startswith('食指'):return '单指'
    return '换形'

def posture(p):
    root=p[[5,9,13,17]];tips=p[[8,12,16,20]]
    # Batch points are already mirrored. Cancel the reflection in stream.features.
    f=features(p*[-1.,1.])
    e=np.linalg.norm(tips-root,axis=1)/f[2]
    ext=e>.61
    if e.max()<.47:pose='握拳或屈指'
    elif ext.all():pose='张掌'
    elif ext[:2].all() and not ext[2:].any():pose='双指分开' if f[10]>.36 else '双指并伸'
    elif ext.sum()==1:pose='单伸'+'食中无小'[np.argmax(ext)]+'指'
    elif f[6]<.25:pose='拇食靠近'
    else:pose='半屈或换形'
    if e.max()<.47 and f[5]>.69:pose='单伸拇指'
    if f[10]<.13 and ext[:2].all() and not ext[2:].any():pose='双指并伸'
    base=np.linalg.norm(p[4]-p[[0,5,9,13,17]].mean(0))/f[2]
    thumb='外展' if f[5]>.57 and base>.73 else '贴掌' if f[5]<.42 or base<.54 else '中间'
    turn='掌面' if f[8]>.13 else '手背' if f[8]<-.13 else '侧面'
    return pose,thumb,turn,f

def consensus(rows,k,missing):
    votes=Counter(x[k] for x in rows if x['quality']=='正常')
    if not votes:votes=Counter(x[k] for x in rows if x['pose']!='未检出')
    return votes.most_common(1)[0][0] if votes else missing

def model_rows(base,filename,tag,z):
    meta=[json.loads((base/k/Path(filename).with_suffix('.json')).read_text()) for k in ENGINES]
    for d,k in zip(meta,ENGINES):
        assert d['name']==filename and d['model']==MODELS[k]['sha256'] and d['mirror']
        assert len(d['frames'])==len(z['frame'])
    previous={}
    for i,(a,b,c) in enumerate(zip(*(d['frames'] for d in meta))):
        assert a[:2]==b[:2]==c[:2] and a[0]==z['frame'][i]
        mp,rt,yo=a[2],b[2],c[2]
        assert len(mp)==len(rt)
        sides=['LR'[SIDES[h['side']]] for h in mp]
        mapped={j:k for k,j in match(mp,yo).items()}
        t=float(z['video_ms'][i])
        rows=[]
        for engine,hands in zip(ENGINES,(mp,rt,yo)):
            for j,h in enumerate(hands or [None]):
                k=mapped.get(j) if engine=='yolo' else j
                side='-' if h is None else sides[k] if k is not None else '?'
                row=dict(clip=tag,frame=a[0],ms=round(t,3),engine=engine,slot=j,side=side,
                         pose='未检出',thumb='不可判',facing='不可判',motion='无轨迹',quality='未检出',
                         TI=None,TM=None,IM=None,thumb_base=None,palm_x=None,palm_y=None,
                         pair_x=None,pair_y=None,turn=None,scale_px=None,index_ext=None,middle_ext=None)
                if h is not None:
                    v=np.array(h['pts'],float);p=v[:,:2]
                    assert p.shape==(21,2) and np.isfinite(p).all()
                    pose,thumb,turn,f=posture(p);status=[]
                    if k is None:status.append('独立检测未配对')
                    elif sides.count(side)!=1 or mp[k]['score']<.70:status.append('手别不稳')
                    if engine=='yolo' and h['score']<.35:status.append('框分低')
                    if engine!='mediapipe' and min(v[[0,4,5,8,9,12,13,17],2])<(.18 if engine=='rtmpose' else .5):
                        status.append('点分低')
                    if ((p<0)|(p>=[800,450])).any():status.append('局部出框')
                    prev=previous.get((engine,side))
                    label='入画或重获'
                    if k is None or sides.count(side)>1:label='轨迹未配对'
                    else:
                        if prev and 60<=t-prev[0]<=160:
                            label=motion(prev[1],f,None,None) or '保持或微动'
                        previous[engine,side]=t,f
                    if side=='R' and turn!='侧面':turn='掌面' if turn=='手背' else '手背'
                    if side=='?':turn='不可判'
                    row.update(pose=pose,thumb=thumb,facing=turn,motion=label,quality='、'.join(status) or '正常',
                        pair_x=round(float(f[3]),4),pair_y=round(float(f[4]),4),turn=round(float(f[8]),4),
                        scale_px=round(float(f[2]),3),index_ext=round(float(np.linalg.norm(p[8]-p[5])/f[2]),4),
                        middle_ext=round(float(np.linalg.norm(p[12]-p[9])/f[2]),4),
                        TI=round(float(f[6]),4),TM=round(float(np.linalg.norm(p[4]-p[12])/f[2]),4),
                        IM=round(float(f[10]),4),thumb_base=round(float(f[5]),4),
                        palm_x=round(float(f[0]),2),palm_y=round(float(f[1]),2))
                rows.append(row)
        yield rows

def catalog(clips,files,read,H,S,calibration):
    db=sqlite3.connect((ROOT/'Database/recordings/gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    old={r['id']:r for r in read(H,'clips.csv')}
    intervals=defaultdict(list);groups=defaultdict(list)
    for p in read(H,'phases.csv')+list(calibration):
        intervals[p['id']].append((int(p['start_ms']),int(p['end_ms']),p['segment'],p['phase'],p['status']))
    for p in read(S,'events.csv'):
        intervals[p['clip']].append((int(p['start_ms']),int(p['end_ms']),p['clip']+'-'+p['ordinal'].zfill(3),p['motion'],p['note'] or '自动候选'))
    for p in read(S,'windows.csv'):
        groups[p['clip']].append((int(p['start_ms']),int(p['end_ms']),p['segment'],p['role'],p['family'],p['action']))
    frames=[];obs=[];parts=[];support=[];alltimes=0
    for src in files:
        tag=src['clip'];s=src['session'];z=clips[tag];ts=z['video_ms']
        if tag in old:
            r=old[tag];family={'旋转':'翻掌','双指摆动':'双指运动'}.get(r['group'],r['group'])
            role={'左手':'L','右手':'R','双手':'B'}[r['hand']];parent=tag;note=r['chain']
        elif s=='S03':
            parent=tag;role='N' if tag=='C_N_empty' else 'L'
            family='无手背景' if role=='N' else '掌移' if 'palm' in tag else '双指屈伸'
            note={'palmleft':'收拢拇指整掌左移','palmright':'收拢拇指整掌右移','palmup':'收拢拇指整掌上移',
                'palmdown':'收拢拇指整掌下移','pairin':'收拢拇指双指下压','pairout':'外展拇指双指下压','empty':'双手离画'}[tag.split('_')[-1]]
        rows=list(model_rows(H if tag in old else S,src['filename'],tag,z))
        assert len(rows)==len(ts);alltimes+=len(ts)
        for row in rows:obs.extend(row)
        raw=db.execute("""SELECT idx,video_ms FROM frames f JOIN clips c ON c.id=f.clip
                         WHERE c.filename=? ORDER BY idx""",(src['filename'],)).fetchall()
        assert [n for n,_ in raw]==list(range(len(raw))) and np.allclose(ts,[t for _,t in raw[::3]],atol=.001)
        extra=ROOT/'Database/whitelist/supplemental'
        supplement={}
        if tag in ('D02','D03','D04','D05'):
            meta=json.loads((extra/'mediapipe'/Path(src['filename']).with_suffix('.json')).read_text(encoding='utf8'))
            ix=[r[0] for r in meta['frames']]
            assert len(set(ix))==len(ix) and all(i%3 for i in ix)
            sparse={'frame':ix,'video_ms':[raw[i][1] for i in ix]}
            for idx,batch in zip(ix,model_rows(extra,src['filename'],tag,sparse)):
                for det in batch:
                    if det['pose']!='未检出':det['motion']='短窗补测'
                supplement[idx]=batch
                obs.extend(batch)
            alltimes+=len(supplement)
        src['frames']=len(raw);src['samples']=len(ts)+len(supplement)
        prev=None
        for n,t in raw:
            j=int(np.searchsorted(ts,t))
            if j==len(ts) or j and t-ts[j-1]<=ts[j]-t:j-=1
            if s=='S04':
                _,_,parent,role,family,note=next(x for x in groups[tag] if x[0]<=t<x[1])
            sampled=supplement.get(n,rows[j])
            rr=[x for x in sampled if x['side']==('R' if role=='R' else 'L')]
            shape=consensus(rr,'pose','手部失跟');thumb=consensus(rr,'thumb','不可判')
            mot=consensus(rr,'motion','失跟')
            if role=='B':
                right=[x for x in sampled if x['side']=='R']
                shape+=' / '+consensus(right,'pose','右手失跟')
            if role=='N':shape='无手背景';thumb='不适用'
            found=[x for x in intervals[tag] if x[0]<=round(t)<x[1]]
            if found:
                a,b,origin,label,state=found[0]
            else:
                origin=''
                if role=='N':label='无手背景';state='对照'
                elif not rr:label='失跟或离画';state='低证据'
                elif mot=='保持或微动':label='保持或微动';state='间隙估计'
                else:label=mot;state='间隙估计'
            if role=='B' and label=='保持或微动':label='双手间隙'
            key=(parent,origin,label,state)
            if key!=prev:
                part=dict(unit='U%05d'%(len(parts)+1),clip=tag,parent=parent,source=origin,role=role,family=family,
                    context=note,action=label,state=state,first=n,stop=n+1,start_ms=round(t,3),end_ms=0)
                parts.append(part);prev=key
            part['stop']=n+1;part['end_ms']=round(raw[n+1][1] if n+1<len(raw) else raw[-1][1]*len(raw)/(len(raw)-1),3)
            sample=n if n in supplement else int(z['frame'][j])
            frames.append(dict(clip=tag,frame=n,ms=round(t,3),unit=part['unit'],sample=sample,
                               direct=int(n==sample),shape=shape,thumb=thumb,motion=mot))
        for a,b,o,l,st in intervals[tag]:
            support.append(dict(source=o,clip=tag,start_ms=a,end_ms=b,action=l,status=st))
    db.close()
    assert len(clips)==len(files)==59 and len(frames)==27312 and alltimes==9126
    assert len({(r['clip'],r['frame'],r['engine']) for r in obs})==3*alltimes
    assert sum(r['direct'] for r in frames)==alltimes
    assert sum(p['stop']-p['first'] for p in parts)==len(frames)
    assert all(p['action'] and p['family'] for p in parts)
    assert {s['source'] for s in support}=={p['source'] for p in parts if p['source']}
    print('PASS 1',len(files),'clips',len(frames),'indexed frames',len(obs),'detector rows',len(parts),'timeline units',len(support),'source intervals',flush=True)
    return frames,obs,parts,support
