"""Check source identities, full snapshot indexes and the link to fused predictions."""
import hashlib, sqlite3
from pc.distill import RAW,OUT

def run():
    base=RAW.parent
    db=sqlite3.connect((base/'gestures.sqlite').as_uri()+'?mode=ro',uri=True)
    try:
        db.execute("ATTACH DATABASE ? AS study",((OUT/'hand_study.sqlite').as_uri()+'?mode=ro',))
        assert db.execute('PRAGMA main.integrity_check').fetchone()==('ok',)
        assert not db.execute('PRAGMA main.foreign_key_check').fetchall()
        records=db.execute('SELECT c.id,c.filename,c.sha256,c.n FROM main.clips c JOIN study.clips p ON c.filename=p.filename').fetchall()
        assert len(records)==47,len(records)
        total=0
        for i,name,sha,n in records:
            with (RAW/name).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            frames=db.execute('SELECT idx,png FROM main.frames WHERE clip=? ORDER BY idx',(i,)).fetchall()
            assert len(frames)==n and frames[0][0]==0 and frames[-1][0]==n-1
            files={p.name for p in (base/'frames'/name).glob('*.png') if p.stat().st_size>0}
            assert len(files)==n and all(path==f'frames/{name}/{k:06d}.png' and f'{k:06d}.png' in files for k,path in frames)
            total+=n
        assert total==21160
        count,err1,err2=db.execute("""SELECT count(*),max(abs(s.video_ms-f.video_ms)),max(abs(s.capture_ms-f.capture_ms))
          FROM study.snapshots s JOIN main.clips c ON s.filename=c.filename
          JOIN main.frames f ON f.clip=c.id AND f.idx=s.frame AND f.png=s.png""").fetchone()
        print('MP4s, PNGs, sampled links, max video/capture drift in ms:',len(records),total,count,err1,err2)
        assert count==7063 and err1<1 and err2<.01
    finally:
        db.close()
if __name__=='__main__':run()
