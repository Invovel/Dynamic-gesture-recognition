"""Optional local recording of a real Compare-V9 run. No inferred target labels."""
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from queue import Full, Queue

import numpy as np


class Session:
    def __init__(self,path,bank,camera,images=False):
        self.path=path
        self.images=images
        self.queue=Queue(maxsize=90)
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.job=self.pool.submit(self._write,dict(
            started=datetime.now().astimezone().isoformat(),camera=camera,
            bank=str(bank),images=images,source='camera',version=1,
            coordinates='unmirrored normalized image xyz and MediaPipe world xyz, 21x3 little-endian float32',
            times='capture_ms from monotonic clock after read, ms is detector time',
            pixels='640x360 JPEG, no overlays' if images else None))

    def _put(self,item):
        while not self.job.done():
            try:
                self.queue.put(item,timeout=.2)
                return
            except Full:
                continue
        self.job.result()

    def frame(self,i,ms,elapsed,cost,hands,lane,target,image):
        h=hands[0] if hands else None
        self._put(('frame',(i,ms,elapsed,cost,h.side_hint if h else None,
                            float(h.side_score) if h else None,h.image if h else None,
                            h.world if h else None,lane.cam.session,lane.cam.state,
                            lane.waiting,lane.cam.inside_count if lane.points is not None else None,
                            target or None,image if self.images else None)))

    def event(self,row):
        self._put(('event',row))

    def close(self):
        try:
            self._put(None)
            self.job.result()
        finally:
            self.pool.shutdown()

    def _write(self,meta):
        db=sqlite3.connect(self.path)
        try:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE metadata (json TEXT);
                CREATE TABLE frames (frame INTEGER PRIMARY KEY, ms INTEGER, capture_ms REAL,
                    detector_ms REAL, hand TEXT, confidence REAL, points BLOB, world BLOB,
                    session INTEGER, state TEXT, waiting TEXT, inside_count INTEGER,
                    target TEXT, jpeg BLOB);
                CREATE TABLE events (seq INTEGER PRIMARY KEY, frame INTEGER, mode TEXT,
                    session INTEGER, packet TEXT, decision TEXT, guard TEXT, payload TEXT);
                CREATE INDEX by_session ON events(mode,session,frame);
            """)
            db.execute('INSERT INTO metadata VALUES (?)',(json.dumps(meta,ensure_ascii=False),))
            db.commit()
            while (item:=self.queue.get()) is not None:
                kind,data=item
                if kind=='event':
                    db.execute('INSERT INTO events VALUES (NULL,?,?,?,?,?,?,?)',
                               (*(data.get(k) for k in ('frame','mode','session','packet','decision','guard')),
                                json.dumps(data,ensure_ascii=False)))
                    continue
                f=list(data)
                for idx in (6,7):
                    if f[idx] is not None:
                        f[idx]=np.asarray(f[idx],dtype='<f4').reshape(21,3).tobytes()
                if f[-1] is not None:
                    import cv2 as cv
                    ok,jpg=cv.imencode('.jpg',f[-1],[cv.IMWRITE_JPEG_QUALITY,90])
                    if not ok:
                        raise RuntimeError('JPEG encode failed')
                    f[-1]=jpg.tobytes()
                db.execute('INSERT INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)',f)
                if f[0]%15==0:
                    db.commit()
            db.commit()
        finally:
            db.close()
