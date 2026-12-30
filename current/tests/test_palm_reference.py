import unittest
import numpy as np
from pc.palm_reference import orientation, Turn, disagreement


class ReferenceTest(unittest.TestCase):
    def test_mirrored_left_right(self):
        p=np.zeros((21,3))
        p[5]=[1,-1,0]
        p[17]=[-1,-1,0]
        self.assertEqual(orientation(p,'Left'),'palm')
        self.assertEqual(orientation(p,'Right'),'back')
        p[:,0]*=-1
        self.assertEqual(orientation(p,'Left'),'back')
        self.assertEqual(orientation(p,'Right'),'palm')
        p[:,2]=p[:,0]*5
        self.assertEqual(orientation(p,'Right'),'edge')
        self.assertEqual(orientation(p,''),'unknown')

    def test_turn_is_a_transition(self):
        t=Turn()
        results=[t.push('Left',s,i*33) for i,s in enumerate(
            ['back']*9+['edge']*2+['palm']*4+['back']*2+['palm']*6)]
        self.assertEqual([r for r in results if r],['back-palm'])

    def test_drop_or_change_of_hand(self):
        for side,stamp in [('Right',99),('Left',400)]:
            t=Turn()
            for i in range(3):
                self.assertFalse(t.push('Left','palm',33*i))
            for i in range(3):
                self.assertFalse(t.push(side,'back',stamp+33*i))

    def test_tip_error(self):
        xy=np.zeros((14,2))
        xy[7]=[.1,0]
        p=xy.copy()
        p[3,0]=.2
        self.assertEqual(disagreement(p,xy),[2.,0.,0.])
