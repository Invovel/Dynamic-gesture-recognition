"""Make a reviewable S03/S04 batch without touching historical study results."""
from pathlib import Path
import csv,json,sqlite3,os,hashlib
import numpy as np
from pc.teacher import ROOT
from pc.stream import REVERSE

OUT=ROOT/'Database/stream_study'
BASE=ROOT/'Database/recordings'
def read(filename):
    with (OUT/filename).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def table(db,name,rows,primary):
    keys=list(rows[0])
    cols=[]
    for k in keys:
        v=next((r[k] for r in rows if r[k] is not None),'')
        dtype='INTEGER' if isinstance(v,int) else 'REAL' if isinstance(v,float) else 'TEXT'
        cols.append(f'"{k}" {dtype}')
    db.execute(f'CREATE TABLE {name}('+','.join(cols)+', PRIMARY KEY('+primary+'))')
    db.executemany('INSERT INTO '+name+' VALUES('+','.join(['?']*len(keys))+')',
        (tuple(r[k] for k in keys) for r in rows))
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

def main():
    src=sqlite3.connect((BASE/'gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    clips=[];segments=[];details=[];observations=[];samples=[];page={}
    groups=read('sequence_review.csv')
    for path in sorted((OUT/'fused').glob('*.npz')):
        z=dict(np.load(path))
        s4='_S04_' in path.stem
        tag='D'+path.stem[-2:] if s4 else path.stem.split('_S03_')[-1].split('_000')[0]
        name=path.stem+'.mp4'
        cid,n,sha=src.execute('SELECT id,n,sha256 FROM clips WHERE filename=?',(name,)).fetchone()
        with (BASE/'raw'/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        frames=src.execute('SELECT idx,video_ms,capture_ms,png FROM frames WHERE clip=? ORDER BY idx',(cid,)).fetchall()
        assert len(frames)==n and len(list((BASE/'frames'/name).glob('*.png')))==n
        assert np.array_equal(z['frame'],np.arange(0,n,3))
        assert np.allclose(z['video_ms'],[r[1] for r in frames[::3]],atol=.001)
        assert np.allclose(z['capture_ms'],[r[2] for r in frames[::3]])
        ts=z['video_ms']
        span=round(frames[-1][1]*n/(n-1))
        assert span==(20000 if s4 else 15000)
        seen=z['detected']
        bilateral=np.zeros(len(ts),dtype=bool)
        events=[];parts=[]
        if s4:
            assert src.execute("SELECT version FROM motion_runs WHERE clip=?",(cid,)).fetchone()==('stream-v1',)
            for num,a,b,motion,thumb in src.execute("""SELECT ordinal,start_ms,end_ms,motion,thumb
                 FROM stream_events JOIN motion_ranges USING(clip,ordinal) WHERE clip=? ORDER BY ordinal""",(cid,)):
                assert 0<=a<b<=span
                prev=events[-1] if events else None
                gap=a-prev['end_ms'] if prev else None
                note='反向待核' if prev and REVERSE.get(prev['motion'])==motion and gap<900 and not prev['note'] else ''
                events.append(dict(clip=tag,ordinal=num,start_ms=a,end_ms=b,gap_ms=gap,motion=motion,thumb=thumb,note=note))
            for r in groups:
                if int(r['clip'])!=int(tag[1:]):continue
                a,b=round(float(r['start'])*1000),round(float(r['end'])*1000)
                assert a==(parts[-1]['end_ms'] if parts else 0) and b>a
                if r['role']=='B':bilateral|=(ts>=a)&(ts<b)
                parts.append(dict(segment=tag+'-'+str(len(parts)+1).zfill(2),clip=tag,start_ms=a,end_ms=b,
                    family=r['family'],action=r['action'],thumb=r['thumb'],role=r['role']))
            assert parts[-1]['end_ms']==span
        valid=z['usable'][:,0]&(~bilateral|z['usable'][:,1])
        strict=z['strict'][:,0]&(~bilateral|z['strict'][:,1])
        if tag=='N_empty':valid[:]=strict[:]=False
        clip=dict(clip=tag,filename=name,frames=n,ms=span,sampled=len(ts),usable=int(valid.sum()),strict=int(strict.sum()),
                  mp=int((seen[:,0]>0).sum()),rt=int((seen[:,1]>0).sum()),yolo=int((seen[:,2]>0).sum()),
                  raw_events=len(events),windows=len(parts),reverse=sum(bool(e['note']) for e in events))
        clips.append(clip)
        for p in parts:
            a,b=p['start_ms'],p['end_ms']
            keep=(ts>=a)&(ts<b)
            p.update(sampled=int(keep.sum()),usable=int(valid[keep].sum()),strict=int(strict[keep].sum()))
            for e in events:
                if a<=(e['start_ms']+e['end_ms'])/2<b:e['segment']=p['segment']
            p['raw_events']=sum(e.get('segment')==p['segment'] for e in events)
            p['review']='优先回看' if p['usable']<.5*p['sampled'] or not p['strict'] else '常规'
        if s4:
            assert sum(p['raw_events'] for p in parts)==len(events)
            assert sum(p['usable'] for p in parts)==clip['usable']
            points=np.rint(np.nan_to_num(z['xy']*[800,450],nan=-1)).astype(int)
            page[tag]=dict(clip=clip,parts=parts,events=events,
                time=np.round(ts,3).tolist(),frame=z['frame'].tolist(),xy=points.tolist(),
                masks=z['source_mask'].tolist(),quality=(valid.astype(int)+strict.astype(int)).tolist())
            details.extend(events)
            segments.extend(parts)
        def dist(u,v):
            return float(np.linalg.norm((u-v)*[800,450]))
        for i,t in enumerate(ts):
            row=len(samples)
            samples.append((tag,z['frame'][i],t,z['capture_ms'][i],valid[i],strict[i],bilateral[i],z['xy'][i],z['source_mask'][i]))
            for h in range(1+int(bilateral[i])):
                pt=z['xy'][i,h];size=z['scale_px'][i,h]
                feat=[]
                for u,v in [(3,6),(3,9),(6,9),(3,4)]:
                    d=dist(pt[u],pt[v])/float(size)
                    feat.append(round(float(d),4) if np.isfinite(d) else None)
                observations.append(dict(clip=tag,frame=int(z['frame'][i]),video_ms=round(float(t),3),hand='LR'[h],npz_row=row,
                    usable=int(z['usable'][i,h]),strict=int(z['strict'][i,h]),TI=feat[0],TM=feat[1],IM=feat[2],thumb_index_base=feat[3]))
    src.close()
    assert len(clips)==12 and len(page)==5 and len(segments)==len(groups)
    assert sum(x['frames'] for x in clips)==6152
    tag,frame,t,capture,good,high,both,xy,mask=map(np.asarray,zip(*samples))
    orig=xy.copy();orig[...,0]=1-orig[...,0]
    assert np.array_equal(mask!=0,np.isfinite(xy[:,:,:14]).all(-1))
    np.savez_compressed(OUT/'S03_S04_14plus1.npz',clip=tag,frame=frame,video_ms=t,capture_ms=capture,
            usable=good,strict=high,bilateral=both,xy_mirror=xy,xy_original=orig,valid=np.isfinite(xy).all(-1),source_mask=mask)
    tmp=OUT/'sequence.tmp'
    db=sqlite3.connect(':memory:')
    for name,data,pk in [('clips',clips,'clip'),('windows',segments,'segment'),('events',details,'clip,ordinal'),('fingers',observations,'clip,frame,hand')]:
        table(db,name,data,pk)
    db.executescript("""
        CREATE TABLE samples(npz_row INTEGER PRIMARY KEY, clip TEXT REFERENCES clips(clip),
          frame INTEGER, video_ms REAL, capture_ms REAL, usable INTEGER, strict INTEGER,
          bilateral INTEGER, segment TEXT REFERENCES windows(segment), UNIQUE(clip,frame));
        CREATE TABLE landmarks(npz_row INTEGER REFERENCES samples(npz_row),
          hand TEXT, point INTEGER, x_mirror REAL, y REAL, x_original REAL,
          source_mask INTEGER, PRIMARY KEY(npz_row,hand,point));
        CREATE VIEW points AS SELECT s.clip,s.frame,s.video_ms,s.segment,s.usable,
          s.strict,p.* FROM samples s JOIN landmarks p USING(npz_row);
        CREATE TABLE models(engine TEXT PRIMARY KEY, name TEXT, sha256 TEXT);
    """)
    manifest=json.loads((ROOT/'Models/manifest.json').read_text(encoding='utf8'))
    for k in ('mediapipe','rtmpose','yolo'):
        for c in clips:
            pred=json.loads((OUT/k/Path(c['filename']).with_suffix('.json')).read_text())
            assert pred['model']==manifest[k]['sha256'] and pred['name']==c['filename']
            assert len(pred['frames'])==c['sampled']
        db.execute('INSERT INTO models VALUES (?,?,?)',(k,manifest[k]['name'],manifest[k]['sha256']))
    for i,code in enumerate(tag.tolist()):
        part=next((r['segment'] for r in page.get(code,{}).get('parts',[]) if r['start_ms']<=t[i]<r['end_ms']),None)
        assert (part is not None)==(code in page)
        db.execute('INSERT INTO samples VALUES(?,?,?,?,?,?,?,?,?)',
            (i,code,int(frame[i]),float(t[i]),float(capture[i]),int(good[i]),int(high[i]),int(both[i]),part))
        db.executemany('INSERT INTO landmarks VALUES(?,?,?,?,?,?,?)',
            ((i,'LR'[h],j,float(x),float(y),float(1-x),int(mask[i,h,j]) if j<14 else None)
             for h in (0,1) for j,(x,y) in enumerate(xy[i,h])))
    db.execute("""CREATE VIEW chain AS SELECT clip,segment,action,
        lag(action) OVER (PARTITION BY clip ORDER BY start_ms) AS previous,
        lead(action) OVER (PARTITION BY clip ORDER BY start_ms) AS following FROM windows""")
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    db.commit()
    with sqlite3.connect(tmp) as file:
        db.backup(file)
        assert file.execute('PRAGMA integrity_check').fetchone()==('ok',)
    file.close();tmp.replace(OUT/'S03_S04.sqlite')
    template=Path(__file__).with_name('sequence_report.html').read_text(encoding='utf-8-sig')
    (OUT/'连续动作整理.html').write_text(template.replace('/*DATA*/null',json.dumps(page,ensure_ascii=False,allow_nan=False)),encoding='utf8')
    for tag,x in page.items():print(tag,x['clip'])
    print('Ready',len(segments),len(details))
if __name__=='__main__':main()
