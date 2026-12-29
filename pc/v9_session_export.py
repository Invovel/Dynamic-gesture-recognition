"""Export one finished recording. Keep observations, machine votes and human targets separate."""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np


def export(path):
    import cv2 as cv
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    try:
        meta=json.loads(db.execute('SELECT json FROM metadata').fetchone()[0])
        rows=[json.loads(x[0]) for x in db.execute('SELECT payload FROM events ORDER BY seq')]
        if not rows or rows[-1]['packet']!='END':
            raise ValueError('Recording not finished')
        if db.execute('PRAGMA quick_check').fetchone()[0]!='ok':
            raise ValueError('Database integrity error')
        count=rows[-1]['frames']
        times=np.array(db.execute('SELECT capture_ms FROM frames ORDER BY frame').fetchall()).ravel()
        if len(times)!=count or count<2 or np.any(np.diff(times)<=0):
            raise ValueError('Incomplete frame sequence')
        out=path.with_suffix('')
        out.mkdir(exist_ok=True)
        fps=(count-1)*1000/(times[-1]-times[0])
        ms=np.empty(count,np.int64)
        costs=np.empty(count)
        points=np.full((count,1,21,3),np.nan,np.float32)
        world=np.full_like(points,np.nan)
        side=np.zeros((count,1))
        movie=None
        video=out/(path.stem+'.mp4')
        if meta['images']:
            movie=cv.VideoWriter(str(video),cv.VideoWriter_fourcc(*'mp4v'),fps,(640,360))
            if not movie.isOpened():
                raise RuntimeError('Cannot open MP4 output')
        try:
            with (out/'frames.csv').open('w',encoding='utf-8-sig',newline='') as f:
                writer=csv.writer(f)
                cursor=db.execute('SELECT * FROM frames ORDER BY frame')
                writer.writerow([k[0] for k in cursor.description if k[0] not in ('points','world','jpeg')])
                for i,row in enumerate(cursor):
                    if row[0]!=i:
                        raise ValueError('Missing frame')
                    writer.writerow(row[:6]+row[8:13])
                    ms[i],costs[i]=row[1],row[3]
                    if row[6]:
                        points[i,0]=np.frombuffer(row[6],'<f4').reshape(21,3)
                        world[i,0]=np.frombuffer(row[7],'<f4').reshape(21,3)
                        side[i,0]=row[5] if row[4]=='Left' else -row[5]
                    if movie is not None:
                        image=cv.imdecode(np.frombuffer(row[-1],np.uint8),cv.IMREAD_COLOR)
                        if image is None or image.shape!=(360,640,3):
                            raise ValueError(f'Bad JPEG {i}')
                        movie.write(image)
        finally:
            if movie is not None:
                movie.release()
        if movie is not None:
            check=cv.VideoCapture(str(video))
            try:
                if not check.isOpened() or int(check.get(cv.CAP_PROP_FRAME_COUNT))!=count:
                    raise ValueError('Video length mismatch')
            finally:
                check.release()
        video.with_suffix('.timing.json').write_text(json.dumps(times.tolist()),encoding='utf8')
        np.savez_compressed(out/(path.stem+'.npz'),ms=ms,points=points,world=world,
                            side=side,costs=costs,capture_ms=times)
        primary=[r for r in rows if r.get('mode')=='assist']
        for r in rows:
            if any(i<0 or i>=count for i in r.get('sample_frames',())):
                raise ValueError('Invalid keyframe index')
        with (out/'events.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        stats=dict(meta=meta,frames=count,seconds=(times[-1]-times[0])/1000,fps=fps,
                   detected=int((side!=0).sum()),confirmed_left=int((side>=.75).sum()),
                   trials=rows[-1]['trials'],packets=Counter(r['packet'] for r in primary),
                   decisions=Counter(r['gesture_id'] for r in primary if r['decision']),
                   guarded=Counter(r['guard'] for r in primary if r['decision']),
                   used=sum(bool(r['reserve_used']) for r in primary),
                   reserve_outcomes=Counter(r['reason'] for r in primary if r['reserve_used']))
        for key in ('group_send_gap_ms','reserve_send_gap_ms'):
            values=[r[key] for r in primary if key in r]
            if values:
                stats[key]=dict(n=len(values),median=float(np.median(values)),
                                p95=float(np.percentile(values,95)),maximum=max(values))
        (out/'summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
        print(out,stats,flush=True)
    finally:
        db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',type=Path,nargs='+')
    for path in parser.parse_args().files:
        export(path)
