"""Build the classified layer independently. No fitting until all checks pass."""
import sqlite3,json,csv
from pc.gesture_catalog import catalog
from pc.whitelist_profiles import ALIAS
from pc.build_whitelist import H,S,OUT,load,read,calibration
def save(db,name,rows,pk=''):
    assert rows,name
    keys=list(rows[0])
    def kind(k):
        value=next((r[k] for r in rows if r[k] is not None),None)
        return 'INTEGER' if isinstance(value,int) else 'REAL' if isinstance(value,float) else 'TEXT'
    spec=','.join('"'+k+'" '+kind(k) for k in keys)
    if pk:spec+=', PRIMARY KEY('+pk+')'
    db.execute('CREATE TABLE '+name+' ('+spec+')')
    def normalized(v):return json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')) if isinstance(v,(dict,list)) else v
    db.executemany('INSERT INTO '+name+' VALUES('+','.join('?' for k in keys)+')',
        ([normalized(r[k]) for k in keys] for r in rows))
def main():
    clips,files=load()
    frames,obs,parts,support=catalog(clips,files,read,H,S,calibration(clips))
    for row in support:
        row['category']=ALIAS.get(row['action'],row['action'])
    assert all(r['category'] for r in support)
    OUT.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(':memory:')
    for name,r,key in [('clips',files,'clip'),('timeline',parts,'unit'),('frame_index',frames,'clip,frame'),
            ('detectors',obs,'clip,frame,engine,slot'),('source_intervals',support,'source')]:save(db,name,r,key)
    db.executescript("""
    CREATE VIEW classified_frames AS SELECT f.*,t.parent,t.source,t.family,t.action,t.state,t.role,t.context
       FROM frame_index f JOIN timeline t USING(unit);
    CREATE VIEW model_classes AS SELECT d.*,t.family,t.action,t.state,t.role,t.unit FROM detectors d
        JOIN frame_index f USING(clip,frame) JOIN timeline t USING(unit);
    CREATE INDEX origin ON timeline(source);
    CREATE INDEX parent_idx ON timeline(parent);
    CREATE INDEX unit_idx ON frame_index(unit);
    """)
    assert db.execute('SELECT count(*) FROM classified_frames').fetchone()[0]==27312
    assert db.execute('SELECT count(*) FROM model_classes').fetchone()[0]==len(obs)
    assert db.execute("SELECT count(*) FROM (SELECT clip,frame FROM detectors GROUP BY clip,frame HAVING count(distinct engine)<>3)").fetchone()[0]==0
    assert db.execute('PRAGMA integrity_check').fetchone()==('ok',)
    db.commit()
    tmp=OUT/'catalog.tmp'
    other=sqlite3.connect(tmp);db.backup(other);other.close();db.close()
    tmp.replace(OUT/'catalog.sqlite')
if __name__=='__main__':main()
