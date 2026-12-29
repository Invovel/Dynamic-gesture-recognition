from pc.palm_trigger import Palm, Review, pack, decode, meets_deadlines
import numpy as np
import unittest

class PalmTest(unittest.TestCase):
    def test_one_wake_one_verify(self):
        p=Palm()
        events=[p.push(i,33*i,prob,0) for i,prob in enumerate([1]*30+[0]*20+[1]*12)]
        self.assertEqual([i for i,x in enumerate(events) if x=='wake'],[2,52])
        self.assertEqual([i for i,x in enumerate(events) if x=='verify'],[30])
    def test_interrupt_before_verify(self):
        p=Palm()
        for i in range(3):p.push(i,33*i,1,0)
        self.assertEqual(p.push(3,100,0,1),'cancel')
        self.assertFalse(any(p.push(i,i*33,0,0) for i in range(4,12)))
    def test_two_clocks(self):
        self.assertTrue(meets_deadlines(20,22,60))
        self.assertFalse(meets_deadlines(20,22,61))
        self.assertFalse(meets_deadlines(20,10,51))
        self.assertFalse(meets_deadlines(20,10,None))
    def test_packet(self):
        p=pack(5,77,np.full((14,2),.5),np.eye(11)[0],1.,0.,1)
        self.assertEqual(len(p),98)
        self.assertEqual(decode(p)[:2],(5,77))
        s=Review({})
        self.assertEqual(s.push(p),'armed')
        self.assertEqual(s.push(p),'')
        with self.assertRaises(ValueError):decode(p[:-1])
        self.assertEqual(s.push(pack(6,99,np.full((14,2),.5),np.eye(11)[1],0.,1.,3)),'cancel')
        self.assertFalse(s.armed)
