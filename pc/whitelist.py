"""Offline gesture reference matcher. Only NumPy is required at query time."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Database'/'whitelist'
CHANNELS=['palm_x','palm_y','pair_x','pair_y','TI','TM','IM','thumb_base','thumb_x','thumb_y',
          'index_ext','middle_ext','turn','separation','right_ext','outer_ext']
# Fixed costs, normalized by hand size, never fitted to the test split.
WEIGHT=np.array([1,1,1,1,.35,.35,.38,.48,.34,.34,.52,.52,.65,1,.8,.52])
CORE=[0,3,4,6,7,9,10,12]
MIN_MARGIN=.10
def norm(a):return np.linalg.norm(a,axis=-1)
def describe(xy,times,role='L',size=(800,450),long=False):
    """xy is normalized mirrored [T,2,15,2] in anatomical L,R order. Missing points are NaN."""
    if role not in ('L','B'):return None,'非目标手别'
    p=np.asarray(xy,float)*size
    t=np.asarray(times,float)
    if p.shape!=(len(t),2,15,2) or np.any(np.diff(t)<=0) or not np.isfinite(t).all():
        raise ValueError('Expected ascending milliseconds and [T,2,15,2] points')
    if len(t)<3:return None,'采样不足'
    required=2 if role=='B' else 1
    base=p[:,:required,CORE]
    valid=(np.isfinite(base)&(base>=0)&(base<=size)).all((1,2,3))
    scales=np.maximum(norm(p[:,:,0]-p[:,:,7]),norm(p[:,:,4]-p[:,:,12]))
    valid &= (scales[:,:required]>=18).all(1)
    if valid.sum()<3 or valid.mean() < (.45 if long else .60):return None,'缺点过多'
    if not long and (np.diff(t[valid]).max()>305 or t[valid][0]-t[0]>155 or t[-1]-t[valid][-1]>155):
        return None,'轨迹断开'
    p=p[valid]; t=t[valid]; s=scales[valid,0]
    x=p[:,0]; c=x[:,[0,4,7,10,12]].mean(1)
    palm=(c-c[0])/np.median(s)
    tip=(x[:,[6,9]].mean(1)-c)/s[:,None]
    thumb=(x[:,3]-c)/s[:,None]
    a=(x[:,4]-x[:,0])/s[:,None];b=(x[:,4]-x[:,12])/s[:,None]
    def dist(i,j):return norm(x[:,i]-x[:,j])/s
    sep=other=np.zeros(len(x))
    if role=='B':
        y=p[:,1];rc=y[:,[0,4,7,10,12]].mean(1)
        sep=(rc[:,0]-c[:,0])/np.median(scales[valid])
        sep=sep-sep[0]
        other=norm(y[:,[6,9]]-y[:,[4,7]]).mean(1)/scales[valid,1]
    outer=(dist(11,10)+dist(13,12))/2
    ok=np.isfinite(outer)
    if ok.sum():outer=np.interp(t,t[ok],outer[ok])
    else:outer=(dist(6,4)+dist(9,7))/2
    v=np.column_stack([palm,tip,dist(3,6),dist(3,9),dist(6,9),dist(3,4),thumb,
                        dist(6,4),dist(9,7),a[:,0]*b[:,1]-a[:,1]*b[:,0],sep,other,outer])
    # Interpolate only for comparing paths, never to replace database labels.
    grid=np.linspace(t[0],t[-1],5)
    path=np.stack([np.interp(grid,t,w) for w in v.T],axis=1)
    q=np.percentile(v,[10,50,90],axis=0)
    start=path[0]; delta=path[-1]-start
    state='外展' if start[7]>.57 and norm(start[8:10])>.73 else (
          '贴掌' if start[7]<.42 or norm(start[8:10])<.54 else '未定')
    feat={k:round(float(q[1,j]),4) for j,k in enumerate(CHANNELS)}
    for j,k in enumerate(CHANNELS):
        feat['delta_'+k]=round(float(delta[j]),4)
        feat['range_'+k]=round(float(q[2,j]-q[0,j]),4)
    feat['start_thumb_base']=round(float(start[7]),4)
    feat['duration_ms']=round(float(t[-1]-t[0]))
    return dict(path=path.round(5).tolist(),features=feat,thumb=state,role=role),''

def distances(x,y):
    """Pairwise distance between sets of five-knot paths, including net change."""
    a=np.asarray(x,float);b=np.asarray(y,float)
    d=(a[:,None]-b[None,:])*WEIGHT
    return np.sqrt(np.mean(np.sum(d*d,axis=-1),axis=-1)*.32+
                   np.sum((d[:,:,-1]-d[:,:,0])**2,axis=-1)*.68)

def path_radius(nearest):
    """Class envelope from nearest paths belonging to other recordings."""
    return float(np.clip(np.quantile(nearest,.9)*1.1,.55,1.65)) if nearest else .8


def geometry(label,path):
    a=np.array(path);d=a[-1]-a[0]
    if label.startswith(('整掌','双指向')):
        offset=0 if label.startswith('整掌') else 2
        axis=0 if label[-1] in '左右' else 1
        sign=-1 if label[-1] in '左上' else 1
        movement=d[offset+axis]*sign
        return bool(movement>max(.30,abs(d[offset+1-axis]),.60*max(abs(d[2-offset:4-offset]))))
    e=d[10:12].mean()
    if label=='双手摊开':return bool(d[13]>.55 and d[0]<-.12 and a[-1,14]>.45 and a[-1,10:12].mean()>.45)
    if label=='双手握拳':return bool(e<-.25 and d[14]<-.25)
    if label=='翻掌':return bool(a[0,12]*a[-1,12]<0 and abs(d[12])>.4)
    if label=='拇食接近':return bool(d[4]<-.20 and a[-1,4]<.45)
    if label=='拇食分开':return bool(d[4]>.20 and a[0,4]<.45)
    if label=='收指留拇指':return bool(e<-.25 and a[-1,7]>.5)
    if label=='拇指上抬':return bool(d[9]<-.20)
    if label=='收指':return bool(e<-.25)
    if label=='伸指':return bool(e>.25)
    return False

def load_model(path=OUT/'allowlist.json'):
    return json.loads(Path(path).read_text(encoding='utf8'))

def match_descriptor(desc,model,previous=None,gap_ms=None,proposal=None):
    matches=[]
    for proto in model['templates']:
        if proto['role']!=desc['role']:continue
        if not geometry(proto['label'],desc['path']):continue
        d=distances([desc['path']],proto['paths'])[0]
        ix=int(d.argmin())
        matches.append((float(d[ix]),proto['label'],proto['source'][ix],proto['radius']))
    if not matches:return dict(accepted=False,reason='无对应运动或幅度不足')
    matches.sort()
    d,label,ref,radius=matches[0]
    margin=1-d/max(1e-9,matches[1][0]) if len(matches)>1 else 1.
    reason=''
    if d>radius:reason='超出类内距离'
    elif margin<MIN_MARGIN:reason='近邻冲突'
    elif label not in model['enabled']:reason='类别仅观察'
    elif previous and gap_ms is not None and 0<=gap_ms<900 and model.get('reverse',{}).get(previous)==label:
        reason='可能回位，保留待核'
    elif proposal is not None and proposal!=label:reason='与原候选分歧'
    # Only expose recurring links as context. Never override rejection with a transition.
    context=next((e for e in model.get('context',[]) if e['prior']==previous and e['following']==label),None)
    variant=next((v for v in model.get('variants',[]) if v['label']==label and v['thumb']==desc['thumb']),None)
    return dict(accepted=not reason,reason=reason or '辅助支持',label=label,reference=ref,
                distance=round(d,4),radius=radius,margin=round(margin,4),thumb=desc['thumb'],
                context=context,variant_clips=variant['clips'] if variant else 0)

def match(xy,ms,role='L',model=None,size=(800,450),previous=None,gap_ms=None,proposal=None):
    """Query a pre-segmented track. No action is ever executed."""
    desc,err=describe(xy,ms,role,size)
    if not desc:return dict(accepted=False,reason=err)
    return match_descriptor(desc,model if model is not None else load_model(),previous,gap_ms,proposal)

if __name__=='__main__':
    import argparse,sqlite3
    ap=argparse.ArgumentParser(description='查看已归档片段及跨录像匹配结果，不执行命令')
    ap.add_argument('source',help='例如 B0002-01 或 D02-011')
    key=ap.parse_args().source
    db=sqlite3.connect((OUT/'gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    db.row_factory=sqlite3.Row
    sample=db.execute('SELECT * FROM sequence_all WHERE source=?',(key,)).fetchone()
    if not sample:ap.error('未知片段编号')
    result=dict(sample)
    for sql in ['SELECT prediction,reason,neighbor FROM crosscheck WHERE sample=?',
                'SELECT proposal,mp_proposal,joint,neighbor,mp_neighbor FROM playback WHERE event=?']:
        found=db.execute(sql,(key,)).fetchone()
        if found:result.update(found)
    result['measurements']=[]
    for row in db.execute("SELECT engine,hand,status,measured,summary,delta FROM signatures WHERE level='相位' AND source=?",(key,)):
        m=dict(row)
        for field in ('summary','delta'):
            values=json.loads(m[field]) if m[field] else {}
            m[field]={k:v for k,v in values.items() if k.removeprefix('delta_') in ('TI','TM','IM','thumb_base','pair_x','pair_y')}
        result['measurements'].append(m)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    db.close()
