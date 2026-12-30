import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pc.v9_turn import TurnModel, describe, summarize


def trace(points, start='three', end='three'):
    labels = [start]+['whole']*(len(points)-2)+[end]
    return summarize([SimpleNamespace(ms=i*33, fingers=label, f={'scale':60.},
                                      circle_points=p+np.array([[10,5],[0,0],[5,0]]))
                      for i,(label,p) in enumerate(zip(labels,points))])


def vector(points, pose='three'):
    poses = np.zeros((6,15,3))
    poses[:,[6,9],:2] = points[np.linspace(0,len(points)-1,6,dtype=int),None,:]/[640,360]
    return describe(trace(points,pose,pose), poses)


class TurnTests(unittest.TestCase):
    def setUp(self):
        theta = np.linspace(0,2*np.pi,25)
        self.path = 80*np.stack([np.cos(theta),np.sin(theta)],axis=1)
        self.line = np.stack([np.zeros(25),30*theta],axis=1)
        self.model = TurnModel.fit([vector(path) for path in
                                    (self.path,self.path[::-1],self.line,self.line[:,::-1])],
                                   ['ccw','cw','other','other'])

    def test_evidence_at_both_ends(self):
        for ends in [('whole','four'),('two','four'),('whole','three')]:
            self.assertIsNone(trace(self.path,*ends))
        self.assertEqual(trace(self.path,'two','three').pose,'two')
        self.assertEqual(trace(self.path).count,25)
        self.assertIsNone(trace(self.path[:2]))

    def test_mirror_swaps_direction_preserving_turn_score(self):
        for pose in ('two','three'):
            a = self.model.predict(vector(self.path,pose))
            b = self.model.predict(vector(self.path*[-1,1]+[400,100],pose))
            self.assertEqual((a[0],b[0]),('ccw','cw'))
            self.assertAlmostEqual(a[1],b[1])
            self.assertAlmostEqual(a[2],1-b[2])

    def test_strokes_and_stationary_points(self):
        for path in (self.line,self.line[::-1],self.line[:,::-1],self.line*0):
            self.assertEqual(self.model.predict(vector(path))[0],'')
        with self.assertRaises(ValueError):
            describe(trace(self.path),np.zeros((3,15,3)))

    def test_model_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.npz'
            self.model.save(path)
            x = vector(self.path)
            self.assertEqual(self.model.predict(x),TurnModel.load(path).predict(x))
            np.savez(path,scale=np.zeros(9),detect=np.zeros(10),orient=np.zeros(5))
            with self.assertRaises(ValueError):
                TurnModel.load(path)
