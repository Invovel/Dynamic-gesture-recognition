import unittest
import numpy as np
from pc.v5_filter import Filter,signals,schedules
from pc.v5_stream import Stream

def templates():
    return [dict(label=d,role='proxy',stage=s,vector=[0.0]*(13 if s=='mid' else 11))
            for s in ['start','mid','tail'] for d in ['up','down']]

class V5Test(unittest.TestCase):
    def test_endpoint_cannot_leak(self):
        engine=Filter(templates())
        x=np.zeros((10,14))
        x[:,2]=50
        x[4,1]=-40
        result=engine.verify(x[:3],x[4:5])
        self.assertEqual(result[1],'up')
        x[5:]=np.nan
        self.assertEqual(engine.verify(x[:3],x[4:5]),result)
        self.assertEqual(engine.verify(x[:3],x[3:4])[1],'')
        self.assertEqual(engine.verify(x[:3],x[5:6])[1],'')
    def test_layout_and_rejection(self):
        for n in [9,10,14]:
            q=np.zeros((2,n*2+1))
            q[:,0]=.3
            q[1,-1]=-1
            x=signals(q,n)
            self.assertTrue(np.isfinite(x[0]).all())
            self.assertTrue(np.isnan(x[1]).all())
    def test_branch_cannot_replace_main_bank(self):
        branch=[dict(t,role='branch') for t in templates()]
        with self.assertRaises(ValueError):Filter(branch,True)
    def test_stale_frames_and_interruption(self):
        s=Stream(Filter(templates()),True)
        v=np.zeros(14)
        v[2]=50
        for ts in (0,32,62,62,49):
            self.assertEqual(s.push(ts,v),'')
        self.assertEqual(len(s.samples),3)
        s.push(190,v+np.nan)
        self.assertFalse(s.samples)
    def test_unique_slots(self):
        for start,ix in schedules():
            self.assertTrue(start<=min(ix) and max(ix)<6)
            self.assertEqual(tuple(sorted(set(ix))),ix)
