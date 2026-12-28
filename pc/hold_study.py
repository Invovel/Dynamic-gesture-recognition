"""D06-D13 layered offline hand-state index. Descriptive labels only, no OS dispatch."""
from collections import Counter
from itertools import groupby
from pathlib import Path
import numpy as np,sqlite3,json,csv
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Database/hold_study'
DB=ROOT/'Database/recordings/gestures.sqlite'
IDS=[0,2,3,4,5,6,8,9,10,12,13,16,17,20]
POSE={'pair':'双指','triple':'三指','fist':'握拳','open':'摊掌','middle':'中指候选','good':'赞候选','claw':'半握或过渡','unknown':'无可靠左手','uncertain':'拇指待核','index':'食指候选'}
def features(p):
    def dist(i,j):return np.linalg.norm(p[:,i]-p[:,j],axis=-1)
    s=np.maximum(18,np.maximum(dist(0,7),dist(4,12)))
    base=p[:,[0,4,7,10,12],:2].mean(1)
    finger=(p[:,[6,9],:2].mean(1)-base)/s[:,None]
    ext=dist([6,9,11,13],[4,7,10,12])/s[:,None]
    return np.column_stack([base,s,finger,ext,dist(3,4)/s,dist(3,7)/s,(p[:,1,1]-p[:,3,1])/s,
                 dist(3,6)/s,dist(3,9)/s,dist(6,9)/s])
def classify(v):
    if not np.isfinite(v).all():return 'unknown','不可判','不可判'
    _,_,_,x,y,i,m,r,l,ti,tm,ty,*rest=v
    thumb='外展' if tm>=.68 else '收拢' if tm<=.54 else '临界'
    direction='上' if y<-.53 else '下' if y>.18 else '平或斜'
    if min(i,m,r)>.72 and l>.58:pose='open'
    elif min(i,m)>.58 and max(r,l)<.75 and (i+m-r-l)>.21:
        pose={'外展':'triple','收拢':'pair','临界':'uncertain'}[thumb]
    elif m>.81 and max(i,r,l)<.55:pose='middle'
    elif i>.8 and max(m,r,l)<.55:pose='index'
    elif max(i,m,r,l)<.56:
        pose='good' if ty>.64 and ti>.62 and tm>.71 else 'fist'
    else:pose='claw'
    return pose,thumb,direction
def get_data(c,k):
    tag=f'D{k:02d}';name=f'P01_S04_L_stream_{k:04d}.mp4'
    cid,n=c.execute('select id,n from clips where filename=?',(name,)).fetchone()
    if not c.execute('select 1 from motion_runs where clip=?',(cid,)).fetchone():raise RuntimeError('Waiting for '+tag)
    rows=list(c.execute('select idx,video_ms,capture_ms from frames where clip=? order by idx',(cid,)))
    assert len(rows)==n
    p=np.full((n,14,3),np.nan);seen=set()
    for idx,side,score,xyz in c.execute('select idx,side,side_score,xyz21 from hand_predictions where clip=?',(cid,)):
        if idx in seen:p[idx]=np.nan;continue
        seen.add(idx)
        if side!='L' or score<.75:continue
        points=np.asarray(json.loads(xyz))[IDS]*[-800,450,800]+[800,0,0]
        if (points[:,:2]<0).any() or (points[:,:2]>=[800,450]).any():continue
        p[idx]=points
    with np.load(OUT/(tag+'.npz')) as archive:
        t=archive['capture_ms'];v=archive['tracks'][1]
    assert np.allclose(t,[z[2] for z in rows]) and len(t)==n
    track=(v[:,:28].reshape(-1,14,2)/4+.5)*[800,450]
    track[(v[:,28]<0)|(track<0).any((1,2))|(track>=[800,450]).any((1,2))]=np.nan
    f=features(p);tiny=features(track)
    events=list(c.execute('select ordinal,first_frame,stop_frame,motion from motion_ranges join stream_events using(clip,ordinal) where clip=? order by ordinal',(cid,)))
    return tag,name,t,np.array([r[1] for r in rows]),f,tiny,events,p,track
def csvwrite(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def clean(x):
    return round(float(x),4) if np.isfinite(x) else None

def build():
    db=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True)
    frames=[];phases=[];holds=[];summary=[];clipdata={}
    for k in range(6,14):
        tag,name,t,ms,f,tiny,events,p,pred=get_data(db,k)
        labels,thumb,face=map(list,zip(*(classify(v) for v in f)))
        v4=[classify(v)[0] for v in tiny]
        top=np.nanmedian(f[:,1])
        for i,v in enumerate(f):
            h='不可判' if not np.isfinite(v[1]) else '上层' if v[1]<top-15 else '下层' if v[1]>top+15 else '中间'
            row=dict(clip=tag,frame=i,capture_ms=round(t[i],2),video_ms=round(ms[i],2),pose=labels[i],
                 thumb=thumb[i],finger_axis=face[i],height=h,student_pose=v4[i])
            row.update(zip(['cx','cy','scale','relative_x','relative_y','index','middle','ring','pinky','thumb_index_base','thumb_middle_base','thumb_vertical','TI','TM','IM'],map(clean,v)))
            frames.append(row)
        for pose,g in groupby(range(len(t)),key=labels.__getitem__):
            idx=list(g);a=idx[0];b=idx[-1]+1
            if b-a<4 or t[b-1]-t[a]<130:continue
            # Longest stable interval with restricted drift, without bridging tracking gaps.
            best=0;first=a;last=a;j=a
            if pose in ('pair','triple'):
                for i in idx:
                    if i>a and t[i]-t[i-1]>120:j=i
                    while j<i and (np.linalg.norm(np.ptp(f[j:i+1,3:5],axis=0))>.20 or
                        np.linalg.norm(np.ptp(f[j:i+1,:2],axis=0))>.23*f[j,2]):j+=1
                    if t[i]-t[j]>best:best=t[i]-t[j];first=j;last=i
            holds.append(dict(clip=tag,pose=pose,start_frame=a,end_frame=b-1,start_ms=round(ms[a]),end_ms=round(ms[b-1]),
                span_ms=round(t[b-1]-t[a]),axis=Counter(face[a:b]).most_common(1)[0][0],
                stable_ms=round(best),stable_first=first if best else None,stable_last=last if best else None,
                hold_candidate=int(pose=='pair' and best>=500)))
        for ordinal,a,b,motion in events:
            assert 0<=a<b<=len(t)
            idx=[a,a+(b-a-1)//2,b-1]
            pose=Counter(labels[a:b]).most_common(1)[0][0]
            end=labels[b-1]
            direction=motion[-1] if motion.startswith(('双指向','整掌向')) else ''
            intent='无绑定'
            if pose==end=='pair' and direction:intent='滚动候选' if direction in '上下' else '换页候选'
            if pose==end=='triple' and direction in ('左','右'):intent='窗口切换候选'
            phases.append(dict(clip=tag,event=ordinal,old_motion=motion,first=a,mid=idx[1],last=b-1,
                start_ms=round(ms[a]),end_ms=round(ms[b-1]),duration_ms=round(t[b-1]-t[a]),
                pose=pose,tail=end,thumb=thumb[b-1],review=intent))
        mask=np.isfinite(p).all((1,2))&np.isfinite(pred).all((1,2))
        err=np.linalg.norm(pred[:,[3,6,9]]-p[:,[3,6,9],:2],axis=-1)/np.maximum(18,np.maximum(np.linalg.norm(p[:,0,:2]-p[:,7,:2],axis=1),np.linalg.norm(p[:,4,:2]-p[:,12,:2],axis=1)))[:,None]
        for i in range(len(t)):
            frames[-len(t)+i].update({'v4_'+name:clean(value) for name,value in zip(
                 ['x','y','index','middle','ring','pinky','thumb_index','thumb_middle','thumb_vertical','TI','TM','IM'],tiny[i,3:])})
        result=dict(clip=tag,filename=name,frames=len(t),observed=len(t)-labels.count('unknown'),common=int(mask.sum()),
            three20=int((mask&(err<=.20).all(1)).sum()),events=len(events))
        result.update({q:labels.count(q) for q in POSE})
        summary.append(result);clipdata[tag]=(p,pred)
        print(result)
    db.close()
    dest=sqlite3.connect(':memory:')
    for name,rows in [('clips',summary),('frames',frames),('poses',holds),('motions',phases)]:
        csvwrite(name+'.csv',rows)
        types={int:'INTEGER',float:'REAL',str:'TEXT'}
        fields=[f'"{x}" '+types.get(type(next((r[x] for r in rows if r[x] is not None),None)),'REAL') for x in rows[0]]
        dest.execute('create table '+name+'('+','.join(fields)+')')
        dest.executemany('insert into '+name+' values('+','.join('?' for _ in fields)+')',[tuple(r.values()) for r in rows])
    dest.execute('create unique index frame_key on frames(clip,frame)')
    dest.execute('create index class_key on frames(pose,thumb,finger_axis,height)')
    assert dest.execute('pragma integrity_check').fetchone()==('ok',)
    dest.commit();file=sqlite3.connect(OUT/'hold.sqlite');dest.backup(file);file.close();dest.close()
if __name__=='__main__':build()
