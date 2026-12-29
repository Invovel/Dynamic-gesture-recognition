import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from pc.v9_compare import Lane
from pc.v9_early import prefix_features
from pc.v9_latency import compare
from pc.v9_turn_train import screen_label


class EarlyTests(unittest.TestCase):
    def test_operator_labels(self):
        self.assertEqual([screen_label(x) for x in ('cw','ccw','raised','lowered')],
                         ['ccw','cw','raised','lowered'])

    def test_prefix_invariant_to_screen_offset(self):
        f=dict(scale=55,x=1,y=0,index=1,middle=1,thumb=1,ratio=1,face=1,spread=1)
        def make(x):
            return [SimpleNamespace(f=f,center=np.array([x+i,2]),fingers='three',
                                    circle_points=np.array([[x+i,1],[x+i,5],[x+i,3]]),
                                    wrist=0.) for i in range(6)]
        x=prefix_features(make(0))
        np.testing.assert_allclose(x,prefix_features(make(41)))
        self.assertTrue(np.isfinite(x).all())

    def test_preflight_keeps_real_receiver_and_guard_untouched(self):
        class Probe:
            reviewed_pose='whole'
            count=0
            def push(self,*args,**kwargs):
                self.count+=1
                return SimpleNamespace(status=self.status,decision=self.decision)
        lane=Lane.__new__(Lane)
        lane.cam=SimpleNamespace(samples=[SimpleNamespace(fingers='whole') for _ in range(6)])
        lane.rx=Probe()
        lane.guard=Mock()
        lane.turn_model=None
        lane.early_model=Mock()
        lane.early_model.predict.return_value=dict(label='left',nearest='left',share=.8)
        for status,decision,accepted in [('preview','left',True),('candidate','right',False),
                                         ('fallback','',False),('expired','',False),('unknown','',False)]:
            lane.rx.status=status
            lane.rx.decision=decision
            self.assertEqual(lane.check_prefix(b'',100),accepted)
            self.assertEqual(lane.rx.count,0)
        lane.guard.check.assert_not_called()
        lane.rx.status='preview'
        lane.rx.decision='left'
        lane.cam.samples[0].fingers='three'
        self.assertFalse(lane.check_prefix(b'',100))

    def test_paired_windows_keep_lost_duplicate_and_changed_outputs(self):
        def row(i,action=''):
            return dict(frame=i,packet='VERIFY' if action else 'START',decision=action,
                        gesture_id=action,ms=i*10,first_progress_ms=20,response_ms=i*10+19,verify_ms=i*10)
        before=[row(i) if i%10==0 else row(i,'cw') for i in (0,8,10,18,20,28,30,38)]
        after=[row(6,'cw'),row(22,'cw'),row(24,'cw'),row(37,'ccw')]
        pairs=compare(before,after)
        self.assertEqual([p['matched'] for p in pairs],[True,False,False,False])
        self.assertEqual((pairs[0]['base_motion'],pairs[0]['fast_motion']),(79,59))
