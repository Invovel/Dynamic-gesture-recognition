"""Run from project root with python -m pc.v9_train. Never loads network code or live video."""
import csv,hashlib,json,pickle,sqlite3
from collections import Counter
import numpy as np
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits
from pc.v9_direction import ROOT,OUT,MODEL,LABELS,SHREC,describe,image_points,triplet,Model
from pc.teacher import IDS

DB=ROOT/'Database'
SOURCE=ROOT/'References'/'DD-Net'/'data'/'SHREC'
HASH={'train':'e7fbc94eeeec9a210a19e34eee38f50fa82c013b12cc373f9ea4a88ba58eb82c',
      'test':'c0b10e831bf3ba0f9d227bfc0839a37ed3b0193902cb2e555fe3924eacbabd73'}


class Reader(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name) in [('numpy.core.multiarray','_reconstruct'),('numpy.core.multiarray','scalar'),
                             ('numpy','dtype'),('numpy','ndarray')]:
            return super().find_class(module,name)
        raise ValueError((module,name))


def public(split):
    with (SOURCE/(split+'.pkl')).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=HASH[split]:raise ValueError('unexpected SHREC copy')
        f.seek(0)
        data=Reader(f,encoding='latin1').load()
    rows=[]
    for i,(raw,coarse,fine) in enumerate(zip(data['pose'],data['coarse_label'],data['fine_label'],strict=True)):
        p=raw.reshape(-1,22,3)[:,SHREC,:2]*[1.,-1.]
        label=LABELS[int(coarse)-7] if 7<=coarse<=10 else 'other'
        rows.append((f'SHREC-{split}-{i}',label,triplet(p,True),'single' if int(fine)%2 else 'whole'))
    return rows


def readcsv(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def local_label(name):
    for k,d in zip('右左上下',LABELS):
        if name in ('向'+k,'指尖向'+k+'摆','双指向'+k+'摆','双指向'+k,'整掌向'+k):return d
    return {'双指上抬':'raised','双指下压':'lowered'}.get(name,'other')


def personal():
    folder=DB/'hand_study'
    with np.load(folder/'consensus_14plus1.npz') as z:
        clip,t,points=z['clip'],z['video_ms'],image_points(z['xy_mirror'][:,0])
    rows=[]
    for r in readcsv(folder/'phases.csv'):
        if r['hand']!='左手':continue
        use=(clip==r['id'])&(t>=float(r['start_ms'])-15)&(t<=float(r['end_ms'])+15)
        x=points[use]
        x=x[np.isfinite(x).all(axis=(1,2))]
        if len(x)<3:continue
        rows.append((r['segment'],local_label(r['phase']),triplet(x),r['phase']))
    return rows


def stream_test():
    # These are previous rule labels, not independent human intentions.
    with sqlite3.connect((DB/'recordings'/'gestures.sqlite').as_uri()+'?mode=ro',uri=True) as con:
        rows=[]
        for r in readcsv(DB/'stream_study'/'events.csv'):
            if '双手' in r['motion']:continue
            q=con.execute("""SELECT h.xyz21 FROM hand_predictions h JOIN clips c ON c.id=h.clip
                JOIN frames f ON f.clip=h.clip AND f.idx=h.idx
                WHERE c.filename=? AND h.side='L' AND f.video_ms BETWEEN ? AND ? ORDER BY h.idx""",
                (f"P01_S04_L_stream_{int(r['clip'][1:]):04d}.mp4",float(r['start_ms'])-1,float(r['end_ms'])+1))
            p=np.asarray([json.loads(v) for v, in q])
            points=None
            if len(p)>=3:
                p[:,:,0]=1-p[:,:,0]
                points=triplet(image_points(p[:,list(IDS)]))
            rows.append((r['clip']+'-'+r['ordinal'],local_label(r['motion']),points,r['motion']))
    return rows


def fit(rows,path,personal_weight=1):
    y=np.array([LABELS.index(r[1]) for r in rows])
    p=np.stack([r[2] for r in rows])
    source=np.array([r[0].startswith('SHREC') for r in rows])
    weights=np.zeros(len(y))
    for public_set in np.unique(source):
        for k in range(5):
            use=(source==public_set)&(y==k)
            if not use.any():continue
            weights[use]=(1. if public_set else personal_weight)*(2 if k==4 else 1)/use.sum()
    weights/=weights.mean()
    xs=[];ys=[]
    for sign,perm in [((1,1),[0,1,2,3,4]),((-1,1),[1,0,2,3,4]),
                      ((1,-1),[0,1,3,2,4]),((-1,-1),[1,0,3,2,4])]:
        xs.append(describe(p*sign))
        ys.append(np.take(perm,y))
    x=np.concatenate(xs)
    learner=MLPClassifier(hidden_layer_sizes=(24,),activation='tanh',alpha=.4,random_state=42,
                          max_iter=360,batch_size=128,learning_rate_init=.004,tol=.001,n_iter_no_change=10)
    with threadpool_limits(limits=1):
        learner.fit(x,np.concatenate(ys),sample_weight=np.tile(weights,4))
    w,v=learner.coefs_
    b,a=learner.intercepts_
    np.savez(path,labels=LABELS[:len(learner.classes_)],w=w.astype('f4'),v=v.astype('f4'),a=a.astype('f4'),b=b.astype('f4'))
    return Model(path)


def evaluate(model,rows,name):
    result=[]
    valid=[r for r in rows if r[2] is not None]
    scores=model.scores(describe(np.stack([r[2] for r in valid])))
    lookup={r[0]:s for r,s in zip(valid,scores)}
    for uid,label,p,group in rows:
        probs=lookup.get(uid)
        predicted='missing' if probs is None else (LABELS[int(np.argmax(probs))] if probs.max()>=.60 else 'other')
        result.append([uid,group,label,predicted,round(float(probs.max()),4) if probs is not None else ''])
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','group','expected','prediction','score'])
        w.writerows(result)
    def summarize(data):
        return {l:[sum(t==l==p for _,_,t,p,_ in data),sum(t==l for _,_,t,p,_ in data)] for l in LABELS}
    table={'all':summarize(result),'missing':sum(r[3]=='missing' for r in result)}
    for g in ['whole','single']:
        if any(r[1]==g for r in result):table[g]=summarize([r for r in result if r[1]==g])
    print(name,table)
    return table


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    MODEL.parent.mkdir(parents=True,exist_ok=True)
    train,test,local,stream=public('train'),public('test'),personal(),stream_test()
    info={'hash':HASH,'public_train':Counter(r[1] for r in train),'local_train':Counter(r[1] for r in local)}
    print(info)
    with (OUT/'training.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','class','variant'])
        w.writerows((r[0],r[1],r[3]) for r in train+local)
    for key,rows,path in [('local',local,OUT/'local.npz'),('public',train,OUT/'public.npz'),
                          ('mixed',train+local,OUT/'mixed.npz')]:
        model=fit(rows,path,.65)
        info[key]={'bytes':model.nbytes,'public':evaluate(model,test,key+'_shrec'),
                   'personal':evaluate(model,stream,key+'_D01-D05')}
    summary={k:[0,0] for k in LABELS}
    for i in range(1,6):
        fold=f'D{i:02d}-'
        fit_rows=[r for r in stream if r[2] is not None and not r[0].startswith(fold)]
        held=[r for r in stream if r[0].startswith(fold)]
        net=fit(train+local+fit_rows,OUT/(fold+'heldout.npz'),1.5)
        counts=evaluate(net,held,fold+'heldout')['all']
        for k,(correct,n) in counts.items():
            summary[k][0]+=correct
            summary[k][1]+=n
    print('leave_clip_out',summary)
    final_rows=train+local+[r for r in stream if r[2] is not None]
    net=fit(final_rows,MODEL,1.5)
    info['adapted']={'bytes':net.nbytes,'leave_clip_out':summary,'train_n':len(final_rows),
                     'public':evaluate(net,test,'adapted_shrec')}
    with (OUT/'training.csv').open('a',encoding='utf8',newline='') as f:
        csv.writer(f).writerows((r[0],r[1],r[3]) for r in stream if r[2] is not None)
    # Conditional head can be used only after the separate motion gate.
    eligible=[r for r in final_rows if r[1]!='other']
    head=fit(eligible,MODEL.with_name('axis.npz'),1.5)
    info['axis']={'train_n':len(eligible),'bytes':head.nbytes,
        'public':evaluate(head,[r for r in test if r[1]!='other'],'axis_shrec')}
    held={}
    for i in range(1,6):
        prefix=f'D{i:02d}-'
        net=fit([r for r in eligible if not r[0].startswith(prefix)],OUT/(prefix+'axis.npz'),1.5)
        result=evaluate(net,[r for r in stream if r[0].startswith(prefix) and r[1]!='other'],prefix+'axis')
        for k,(correct,n) in result['all'].items():
            a,b=held.get(k,(0,0))
            held[k]=[a+correct,b+n]
    info['axis']['leave_clip_out']=held
    print('conditional axis',held)
    (OUT/'scores.json').write_text(json.dumps(info,indent=2),encoding='utf8')


if __name__=='__main__':main()
