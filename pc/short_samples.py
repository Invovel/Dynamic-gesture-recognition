"""Fill every S04 interval falling between two points of the three-frame grid."""
from pathlib import Path
import json,sqlite3,sys,csv
import cv2 as cv
from pc.model_paths import MODELS
from pc.whitelist import ROOT,OUT

def collect(engine):
    dest=OUT/'supplemental'
    base=ROOT/'Database/recordings'
    db=sqlite3.connect((base/'gestures.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
    if engine=='rtmpose':
        import pc.hand_rt as rt
        rt.OUT=dest
        infer=rt.predict
    elif engine=='yolo':
        from pc.hand_yolo import predict as infer
    cv.setNumThreads(1)
    folder=dest/engine
    folder.mkdir(parents=True,exist_ok=True)
    with (ROOT/'Database/stream_study/events.csv').open(encoding='utf-8-sig') as f:events=list(csv.DictReader(f))
    for cid,name in db.execute("SELECT id,filename FROM clips WHERE filename LIKE '%S04_L_stream%'"):
        tag='D'+Path(name).stem[-2:]
        universe=db.execute("SELECT idx,video_ms,capture_ms,png FROM frames WHERE clip=? ORDER BY idx",(cid,)).fetchall()
        need={}
        for e in events:
            if e['clip']!=tag:continue
            items=[x for x in universe if int(e['start_ms'])<=round(x[1])<int(e['end_ms'])]
            if not any(x[0]%3==0 for x in items):
                for x in items:need[x[0]]=x
        if not need:continue
        rows=[]
        for i,(idx,t,cap,png) in enumerate(sorted(need.values())):
            if engine=='mediapipe':
                hands=[]
                for side,score,pts in db.execute("SELECT side,side_score,xyz21 FROM hand_predictions WHERE clip=? AND idx=? ORDER BY slot",(cid,idx)):
                    hands.append(dict(side={'L':'R','R':'L'}[side],score=score,
                       pts=[[(1-x)*800,y*450,z*800] for x,y,z in json.loads(pts)]))
            else:
                im=cv.flip(cv.resize(cv.imread(str(base/png)),(800,450),interpolation=cv.INTER_AREA),1)
                hands=infer(im,Path(name).stem,i)
            rows.append([idx,cap,hands])
        print(engine,tag,[(r[0],len(r[2])) for r in rows])
        (folder/(Path(name).stem+'.json')).write_text(json.dumps(dict(name=name,model=MODELS[engine]['sha256'],size=[800,450],mirror=True,frames=rows)),encoding='utf8')
    db.close()
if __name__=='__main__':collect(sys.argv[1])
