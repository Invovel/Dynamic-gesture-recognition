import unittest
import numpy as np
from pc.v8_flow import (START,FIRST,VERIFY,EXTRA,STOP,CANCEL,BASE,Camera,Receiver,
                        profile,calibration,pack,unpack,opened,features,timing)


def palm():
    p=np.zeros((15,3))
    p[:14,:2]=np.array([[250,290],[290,255],[315,238],[349,219],
        [280,200],[300,151],[325,100],[250,194],[250,150],[250,90],
        [220,202],[191,105],[200,212],[142,120]])/[640,360]
    p[14]=p[list(BASE)].mean(0)
    return p


class Dummy:
    def prefetch(self,f):pass
    def distances(self,f):return {'a':.2,'b':.2}


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.c=profile()
        self.c['gestures']={k:dict(bounds={'index':[0,3]},command='custom') for k in 'ab'}
        self.b=Receiver(self.c,Dummy())
        self.p=palm()
        self.assertTrue(opened(features(self.p)))

    def emit(self,kind,t,mask=3,delay=12,completed=None):
        d=pack(kind,1,t,t,.96,self.p,calibration(self.c),mask)
        self.assertEqual(len(d),24 if kind in (STOP,CANCEL) else 114)
        return self.b.push(d,t+delay,completed)

    def arm(self):
        self.assertEqual(self.emit(START,10,0).status,'armed')
        self.assertEqual(self.emit(FIRST,100).status,'first')

    def test_open_and_loss(self):
        cam=Camera(self.c)
        out=[cam.push(i,30*i,.98,self.p) for i in range(7)]
        self.assertEqual([unpack(d)[0] for d in out if d],[START])
        self.assertEqual(unpack(cam.push(7,210,0,None))[0],STOP)

    def test_fallback_no_reset(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250).status,'fallback')
        self.assertEqual(self.emit(EXTRA,300,1).status,'expired')

    def test_fallback_unresolved(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250).status,'fallback')
        self.assertEqual(self.emit(EXTRA,283).status,'conflict')
        self.assertEqual(self.emit(EXTRA,295,1).status,'orphan')

    def test_fallback_ok(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250).status,'fallback')
        self.assertEqual(self.emit(EXTRA,283,2).prediction,'b')

    def test_budget(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250,completed=230).status,'no_budget')

    def test_late(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250,1,completed=200).status,'expired')

    def test_no_candidates(self):
        self.arm()
        self.assertEqual(self.emit(VERIFY,250,0).status,'unknown')

    def test_single(self):
        self.arm()
        r=self.emit(VERIFY,250,1)
        self.assertEqual((r.prediction,r.binding),('a','custom'))
        self.assertEqual(self.emit(VERIFY,251,1).status,'orphan')

    def test_stop(self):
        self.arm()
        self.assertEqual(self.emit(CANCEL,120,0).status,'cancel')
        self.assertEqual(self.emit(VERIFY,250).status,'orphan')

    def test_unseen(self):
        self.b.bank.distances=lambda f:{}
        self.arm()
        self.assertEqual(self.emit(VERIFY,250,1).status,'unseen')

    def test_invalid(self):
        self.arm()
        d=pack(VERIFY,1,250,250,.96,self.p,calibration(dict(self.c,zone=[0,0,1,1])),1)
        self.assertEqual(self.b.push(d,265).status,'invalid')
        self.assertEqual(self.b.push(d[:7],265).status,'invalid')

    def test_order(self):
        self.arm()
        self.assertEqual(self.emit(FIRST,100).status,'stale')
        self.assertEqual(self.emit(VERIFY,150).status,'premature')

    def test_timing(self):
        self.assertEqual([timing(10,t) for t in (None,9,50,51,70,71)],
                         ['unverified','early','ideal','limit','limit','expired'])

    def test_acceptance(self):
        from pc.v8_accept import assess
        rows=[dict(expected='a',prediction='a',stage=2,verify_ms=200,end_ms=210,ack_ms=240) for _ in range(20)]
        opts=dict(device=True,independent=True,memory_checked=True)
        self.assertFalse(assess(rows)['meets_limit'])
        rows[-1]['prediction']=''
        rows[-2]['stage']=3
        self.assertTrue(assess(rows,**opts)['meets_ideal'])
        rows[0]['ack_ms']=260
        self.assertFalse(assess(rows,**opts)['meets_ideal'])
        self.assertTrue(assess(rows,**opts)['meets_limit'])
        rows[0]['ack_ms']=261
        self.assertFalse(assess(rows,**opts)['meets_limit'])
        rows[0]['ack_ms']=None
        self.assertFalse(assess(rows,**opts)['meets_limit'])
