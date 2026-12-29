"""Build a separate, queryable study database. Raw archives are never written here."""
import sqlite3
from pathlib import Path
import numpy as np
from pc.distill import OUT,FUSED,key
from pc.verify_study import read

TABLES={
    'clips':'id','phases':'segment','thumb_review':'segment',
    'direction_shortlist':'segment','finger_features':'id,frame,hand',
    'landmark_quality':'id,hand,point','similar_pairs':'segment','flip_check':'id'
}
STRINGS=set('id filename hand group chain thumb_review review phases segment phase thumb status similar part q25 q50 q75 visual_thumb transition'.split())
REAL=set('TI TM IM thumb_index_base thumb_length index_length middle_length ring_length little_length pair_dx pair_dy thumb_dx thumb_dy palm_turn distance'.split())

def ingest(db,table,pk):
    rows=read(table+'.csv')
    columns=list(rows[0])
    def kind(k):
        if k in STRINGS:return 'TEXT'
        if k in REAL or (k in ('mp_rt','mp_yolo','rt_yolo') and table=='clips') or (k=='usable' and table in ('phases','similar_pairs')):return 'REAL'
        return 'INTEGER'
    spec=[f'"{k}" {kind(k)}' for k in columns]
    spec.append(f'PRIMARY KEY ({pk})')
    if table!='clips':spec.append('FOREIGN KEY(id) REFERENCES clips(id)')
    if 'segment' in columns and table!='phases':spec.append('FOREIGN KEY(segment) REFERENCES phases(segment)')
    db.execute(f'CREATE TABLE {table}('+','.join(spec)+')')
    db.executemany(f'INSERT INTO {table} VALUES ('+','.join('?' for k in columns)+')',
                   ([r[k] or None for k in columns] for r in rows))

def run():
    target=OUT/'hand_study.sqlite'
    tmp=target.with_suffix('.building')
    if tmp.exists():raise FileExistsError(tmp)
    db=sqlite3.connect(tmp)
    try:
        db.execute('PRAGMA foreign_keys=ON')
        with db:
            for t,pk in TABLES.items():ingest(db,t,pk)
            db.executescript("""
            CREATE TABLE samples(id TEXT REFERENCES clips(id),frame INTEGER,video_ms REAL,
               capture_ms REAL,usable INTEGER,strict INTEGER,npz_row INTEGER UNIQUE,
               PRIMARY KEY(id,frame));
            CREATE TABLE landmarks(id TEXT, frame INTEGER, hand TEXT, point INTEGER,
               x_mirror REAL,y REAL,x_original REAL,source_mask INTEGER,
               PRIMARY KEY(id,frame,hand,point),
               FOREIGN KEY(id,frame) REFERENCES samples(id,frame));
            CREATE VIEW directions AS
            SELECT p.segment,p.id,c.filename,p.phase,p.start_ms,p.end_ms,p.thumb AS geometry,
                t.visual_thumb,t.transition,t.priority,p.similar,p.distance
            FROM phases p JOIN clips c USING(id) JOIN thumb_review t USING(segment);
            CREATE VIEW snapshots AS
            SELECT s.*,c.filename,'frames/'||c.filename||'/'||printf('%06d.png',s.frame) AS png
            FROM samples s JOIN clips c USING(id);
            CREATE VIEW logic_chain AS
            SELECT id,segment,phase,status,start_ms,end_ms,
              lag(phase) OVER (PARTITION BY id ORDER BY start_ms) AS previous_phase,
              lead(phase) OVER (PARTITION BY id ORDER BY start_ms) AS next_phase
            FROM phases;
            """)
            with np.load(OUT/'consensus_14plus1.npz') as data:
                idx={(k,int(n)):i for i,(k,n) in enumerate(zip(data['clip'],data['frame']))}
            for code,filename,role in db.execute('SELECT id,filename,hand FROM clips').fetchall():
                with np.load(FUSED/(Path(filename).stem+'.npz')) as f:
                    z=dict(f)
                assert code==key(Path(filename).stem)
                hands={'左手':[0],'右手':[1],'双手':[0,1]}[role]
                for i,n in enumerate(z['frame'].tolist()):
                    valid=int(z['usable'][i,hands].all())
                    row=idx.get((code,n))
                    assert valid==(row is not None)
                    db.execute('INSERT INTO samples VALUES (?,?,?,?,?,?,?)',
                       (code,n,float(z['video_ms'][i]),float(z['capture_ms'][i]),valid,int(z['strict'][i,hands].all()),row))
                    values=[]
                    for h in hands:
                        for j,(x,y) in enumerate(z['xy'][i,h].tolist()):
                            mask=int(z['source_mask'][i,h,j]) if j<14 else None
                            values.append((code,n,'LR'[h],j,x,y,1-x,mask))
                    db.executemany('INSERT INTO landmarks VALUES (?,?,?,?,?,?,?,?)',values)
            assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
            assert not db.execute('PRAGMA foreign_key_check').fetchall()
            assert db.execute('SELECT count(*),sum(usable),sum(strict) FROM samples').fetchone()==(7063,5200,1585)
            assert db.execute('SELECT count(*),sum(priority) FROM directions').fetchone()==(99,34)
            assert db.execute('SELECT count(*) FROM landmarks').fetchone()==(7963*15,)
            assert db.execute('SELECT count(*) FROM logic_chain').fetchone()==(359,)
            for code,a,b,first,stop,n,m in db.execute('SELECT id,start_ms,end_ms,first_row,stop_row,usable_frames,strict_frames FROM direction_shortlist'):
                assert db.execute('SELECT min(npz_row),max(npz_row)+1,count(*),sum(strict) FROM samples WHERE id=? AND round(video_ms)>=? AND round(video_ms)<? AND usable=1',(code,a,b)).fetchone()==(first,stop,n,m)
    finally:
        db.close()
    tmp.replace(target)
    print('Verified study tables and NPZ offsets:',target)
if __name__=='__main__':run()
