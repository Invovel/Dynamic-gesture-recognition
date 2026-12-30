import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from pc import stream,guide,record,segment,video_db

def sequence():
    # Six straight moves with unequal pauses, two immediate reversals and a late final move.
    x=np.interp(np.arange(400)*50,[0,1000,1600,2200,2400,3000,6000,6500,7100,18200,18800,19950],
                [400,400,500,400,400,500,500,400,500,500,400,400])
    return [(i*50,{'L':np.array([[v,200.]]*21)+np.array([[0,80] if j==0 else [0,0] for j in range(21)])}) for i,v in enumerate(x)]

class StreamTests(unittest.TestCase):
    def test_timing(self):
        self.assertEqual(guide.DURATION,20)
        self.assertEqual(guide.prompt('stream',0)[0],'录制 20 秒')
        self.assertEqual(guide.prompt('stream',19.91)[0],'录制 1 秒')
        self.assertEqual(segment.mode_for(record.next_path(Path('.'),4,'stream').name),'stream')
    def test_sequence(self):
        result=list(stream.events(sequence()))
        self.assertEqual([e.motion for e in result],['整掌向左','整掌向右']*3)
        self.assertTrue(all(a.stop<=b.first for a,b in zip(result,result[1:])))
        self.assertGreater(result[-1].first*50,17000)
        self.assertEqual(list(stream.events([(t,{'R':p['L']}) for t,p in sequence()])),[])
        self.assertEqual(list(stream.events([(t,{}) for t,p in sequence()])),[])
    def test_db(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            db=video_db.connect(base)
            try:
                name='P01_S04_L_stream_0001.mp4'
                db.execute("INSERT INTO clips VALUES(1,?,'test',400,800,450)",(name,))
                seq=sequence()
                db.executemany("INSERT INTO frames VALUES(1,?,?,?,?)",
                               [(i,t,t,str(i)) for i,(t,_) in enumerate(seq)])
                def fake(model,mp,png,w,h):
                    xy=seq[int(png.name)][1]['L']/[w,h]
                    return [('L',.99,[[float(x),float(y),0.] for x,y in xy],[])]
                with patch.object(segment,'detect',fake):
                    segment.analyze(db,base,(1,name,800,450),None,None,'test')
                segment.export(db,base)
                with (base/'personal/continuous.csv').open(encoding='utf-8-sig',newline='') as f:
                    rows=list(csv.DictReader(f))
                self.assertEqual(len(rows),6)
                self.assertIn('回位',rows[1]['note'])
                self.assertGreater(int(rows[-1]['end_ms']),18000)
                page=(base/'personal/连续动作复核.html').read_text(encoding='utf8')
                self.assertIn(name,page)
                self.assertNotIn('/*DATA*/null',page)
            finally:
                db.close()
