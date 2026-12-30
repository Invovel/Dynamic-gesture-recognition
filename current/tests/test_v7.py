import unittest
import numpy as np
from pc.palm_v7 import Capture, Review, motion, thumbnail, combine, stop_packet
from pc.palm_trigger import features, pack


class CaptureTest(unittest.TestCase):
    def play(self,op,d=2):
        g = Capture()
        return [(i,g.push(i,i*33,p,0,d)) for i,p in enumerate(op)]

    def test_open_sustain_and_reopen(self):
        log = self.play([1]*30+[0]*40+[1]*20+[0]*15)
        self.assertEqual([(i,a) for i,a in log if a],[(2,'wake'),(39,'verify'),(72,'wake'),(99,'verify')])

    def test_slow_and_static(self):
        signal = [1]*6+[0]*20
        self.assertEqual(self.play(signal,.6)[18][1],'verify')
        self.assertNotIn('verify',[a for _,a in self.play(signal,0)])

    def test_cancel_during_gap_and_no_retrigger(self):
        g = Capture()
        log = [g.push(i,i*33,float(i<7),float(10<=i<=19),1) for i in range(40)]
        self.assertEqual([a for a in log if a],['wake','cancel'])

    def test_moderate_fist(self):
        g = Capture()
        self.assertFalse(g.push(0,0,0,.5,.1))
        self.assertEqual(g.push(1,33,0,.5,.1),'cancel')

    def test_restart_on_loss(self):
        for i,ms,present in [(3,250,True),(4,100,True),(3,99,False)]:
            g = Capture()
            for j in range(3):
                g.push(j,j*33,1,0,0)
            self.assertEqual(g.push(i,ms,0,0,2,present),'stop')
            self.assertFalse(g.armed)

    def test_thumbnail(self):
        a = thumbnail(np.zeros((72,88),np.uint8))
        b = thumbnail(np.full((72,88),255,np.uint8))
        self.assertEqual(motion(a,b),250)
        self.assertEqual(motion(b,a),250)

    def test_whitelist_once_and_expiry(self):
        p = np.full((14,2),.5)
        q = p.copy()
        q[6,0] += .05
        bank = {'raised':features(q[None])[0]}
        pkt = lambda i,kind: pack(i,i*33,p if kind==1 else q,np.eye(11)[2],float(kind==1),0,kind)
        r = Review(bank)
        self.assertEqual(r.push(pkt(1,1),33),'wake')
        self.assertEqual(r.push(pkt(2,2),106),'raised')
        self.assertEqual(r.push(pkt(3,2),99),'')
        r.push(pkt(4,1),132)
        self.assertEqual(r.push(pkt(5,2),206),'expired')
        r.push(pkt(6,1),198)
        self.assertEqual(r.push(stop_packet(7,231),231),'stop')
        self.assertEqual(r.push(pkt(8,2),264),'')
        r = Review({})
        r.push(pkt(1,1),33)
        self.assertEqual(r.push(pkt(2,2),66),'')

    def test_refine_exclusive(self):
        p = np.eye(11)[5]*.6+np.eye(11)[1]*.4
        result = combine(p,np.eye(11)[6])
        self.assertAlmostEqual(result[6],.6)
        self.assertAlmostEqual(result.sum(),1)
        self.assertAlmostEqual(result[1],.4)
        self.assertTrue(np.array_equal(combine(p,np.eye(11)[3]),p))
