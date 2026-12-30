"""Compare a small pose gate on the V4 coordinates using held-out clips, not random frames."""
from pc.hold_study import OUT,csvwrite
import numpy as np
import sqlite3,json
from sklearn.ensemble import RandomForestClassifier

def fit(x,y):
    clf=RandomForestClassifier(n_estimators=12,max_depth=5,min_samples_leaf=14,random_state=37,n_jobs=1)
    return clf.fit(x,y)
def export(clf):
    trees=[]
    for e in clf.estimators_:
        t=e.tree_;nodes=[]
        for i,feature in enumerate(t.feature):
            if feature<0:
                nodes.append([-1,*np.rint(t.value[i,0]*255).astype(int).tolist()])
            else:nodes.append([int(feature),int(np.floor(t.threshold[i])),int(t.children_left[i]),int(t.children_right[i])])
        trees.append(nodes)
    return trees
def run(trees,x):
    y=[]
    for v in x:
        votes=np.zeros(3)
        for tree in trees:
            n=tree[0]
            while n[0]>=0:n=tree[n[2] if v[n[0]]<=n[1] else n[3]]
            votes+=n[1:]
        best=int(votes.argmax())
        y.append(best if votes[best]>=.60*255*len(trees) else 0)
    return np.asarray(y)
def build():
    db=sqlite3.connect(OUT/'hold.sqlite')
    fields=['v4_'+k for k in ('x','y','index','middle','ring','pinky','thumb_index','thumb_middle','thumb_vertical','TI','TM','IM')]
    data=db.execute('select clip,frame,pose,student_pose,finger_axis,'+','.join(fields)+' from frames order by clip,frame').fetchall()
    codes={'pair':1,'triple':2}
    x=np.asarray([r[5:] for r in data],float)
    y=np.array([codes.get(r[2],0) for r in data])
    base=np.array([codes.get(r[3],0) for r in data])
    group=np.array([r[0] for r in data])
    # Only the tiny 2D estimates are exposed to the classifier.
    visible=np.isfinite(x).all(1)
    good=np.array([r[2]!='unknown' for r in data])
    x=np.clip(np.rint(np.nan_to_num(x)*48),-127,127).astype(np.int8)
    pred=np.zeros(len(y),int);rows=[]
    for g in np.unique(group):
        tr=(group!=g)&visible&good;te=(group==g)&visible
        clf=fit(x[tr],y[tr]);pred[te]=run(export(clf),x[te])
    for scope,mask in [(g,group==g) for g in np.unique(group)]+[('all',good),('up',np.array([r[4]=='上' for r in data])),('down',np.array([r[4]=='下' for r in data]))]:
        for name,z in [('geometry',base),('forest',pred)]:
            m=mask&good
            total=lambda a:int(np.sum(m&a))
            rows.append(dict(scope=scope,method=name,neutral=total(y==0),neutral_to_command=total((y==0)&(z>0)),
                pair=total(y==1),pair_hit=total((y==1)&(z==1)),triple=total(y==2),triple_hit=total((y==2)&(z==2)),
                swapped=total((y>0)&(z>0)&(y!=z)),unavailable=total(~visible)))
    csvwrite('validation.csv',rows)
    print(rows[-6:])
    db.execute('drop table if exists held_out')
    db.execute('create table held_out(clip text,frame integer,hypothesis text,primary key(clip,frame))')
    db.executemany('insert into held_out values (?,?,?)',[(r[0],r[1],['none','pair','triple'][int(z)]) for r,z in zip(data,pred)])
    db.commit();db.close()
    use=visible&good
    trees=export(fit(x[use],y[use]))
    content=dict(purpose='offline_review_only',features=fields,scale=48,confidence=.60,classes=['none','pair','triple'],trees=trees)
    (OUT/'pose_gate.json').write_text(json.dumps(content,separators=(',',':')),encoding='utf8')
if __name__=='__main__':build()
