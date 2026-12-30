"""Gesture input must remain independent of a visible mouse hand and native mouse use."""
import unittest

import numpy as np

from pc.v8_bank import Bank, DEST
from pc.v8_flow import START, FIRST, VERIFY, EXTRA, CANCEL, STOP, Result, profile, IDS
from pc.v8_position import Observation
from pc.v9_direction import MODEL
from pc.v9_input import LeftHand, ShortcutPreview, UplinkPreview
from pc.v9_motion import MotionCamera, MotionReceiver


def observation(cx=.4, label='Left'):
    points=np.tile([250/640,200/360,0.],(21,1))
    points[list(IDS),:2]=np.array([
        [250,290],[290,255],[315,238],[349,219],[280,200],[300,151],[325,100],
        [250,194],[250,150],[250,90],[220,202],[191,105],[200,212],[142,120]
    ])/[640,360]
    points[:,0]=1-(cx+.6*(points[:,0]-.39))
    points[:,1]=.5+.6*(points[:,1]-.5)
    return Observation(label,.98,points,None)


class TestLeftHand(unittest.TestCase):
    def setUp(self):
        self.camera=MotionCamera(profile())
        self.hand=LeftHand(self.camera.c)
        self.i=0

    def frame(self,*hands):
        self.i+=1
        return self.hand.push(self.camera,hands,self.i,33*self.i)

    def arm(self):
        left=observation()
        before=left.image.copy()
        mouse=observation(.78,'Right')
        self.frame(mouse,left)
        self.frame(left,mouse)
        p,_,_,packet=self.frame(mouse,left)
        self.assertEqual(packet[1],START)
        self.assertAlmostEqual(p[14,0],.4,delta=.02)
        np.testing.assert_array_equal(before,left.image)

    def test_right_or_outside_cannot_start(self):
        for h in (observation(.38,'Right'),observation(.78,'Right'),observation(.78)):
            for _ in range(4):
                self.assertIsNone(self.frame(h)[3])
        self.assertEqual(self.camera.session,0)

    def test_no_handoff_to_mouse(self):
        self.arm()
        p,_,reason,packet=self.frame(observation(.80,'Right'))
        self.assertIsNone(p)
        self.assertEqual((reason,packet[1]),('left_unconfirmed',STOP))
        self.assertEqual(self.camera.state,'idle')

    def test_right_hand_at_same_location_cannot_take_over(self):
        self.arm()
        p,_,reason,packet=self.frame(observation(.4,'Right'))
        self.assertIsNone(p)
        self.assertEqual((reason,packet[1]),('left_unconfirmed',STOP))
        for _ in range(2):
            self.assertIsNone(self.frame(observation())[3])
        self.assertEqual(self.frame(observation())[3][1],START)

    def test_fast_left_hand_does_not_change_identity(self):
        self.arm()
        p,_,reason,packet=self.frame(observation(.55))
        self.assertIsNotNone(p)
        self.assertEqual(reason,'')
        self.assertEqual(packet[1],FIRST)
        self.assertEqual(self.camera.session,1)

    @unittest.skipUnless(MODEL.exists(),'V9 weights required')
    def test_comparison_preview_follows_local_reversal_before_loss(self):
        from unittest.mock import patch
        from pc.v9_compare import Lane
        with patch('pc.v9_compare.Bank') as bank:
            bank.return_value.distances.return_value={}
            lane=Lane('rules',None)
        for i in range(3):
            lane.push(i,33*i,[observation()])
        up,down=observation(),observation()
        up.image[:,1]-=.08
        down.image[:,1]+=.08
        # A tracks each frame, B cannot predict until the triplet is sent.
        self.assertIsNone(lane.push(3,99,[up]))
        self.assertEqual(lane.predicted,'raised')
        self.assertIsNone(lane.push(4,132,[down]))
        self.assertEqual(lane.predicted,'lowered')
        self.assertEqual(lane.rx.predicted,'')
        self.assertIsNone(lane.push(5,165,[]))
        self.assertEqual(lane.cam.visibility_reason,'tracking_pause')
        self.assertEqual(lane.predicted,'lowered')
        self.assertEqual(lane.count,0)
        for i in range(6,21):
            self.assertIsNone(lane.push(i,33*i,[]))
        loss=lane.push(21,693,[])
        self.assertEqual(loss['local_prediction'],'lowered')
        self.assertEqual(loss['reason'],'missing_landmarks')
        for i in range(22,25):
            lane.push(i,33*i,[observation()])
        self.assertEqual(lane.predicted,'')
        self.assertEqual(lane.cam.session,2)

    @unittest.skipUnless((DEST/'D20.npz').exists() and (DEST/'bank/index.json').exists()
                         and MODEL.exists(),'local D20 and V9 weights required')
    def test_recorded_strokes_with_concurrent_mouse_hand(self):
        with np.load(DEST/'D20.npz') as z:
            raw,side,times=z['points'],z['side'],z['ms']

        def replay(add_mouse):
            c=profile()
            a,b=MotionCamera(c),MotionReceiver(c,Bank(c,DEST/'bank'))
            hand=LeftHand(c)
            keys=ShortcutPreview({'left':'PageUp','right':'PageDown'})
            events=[]
            for i,(points,s,ms) in enumerate(zip(raw,side,times)):
                hands=[]
                if s:
                    q=points.copy()
                    q[:,0]=1-q[:,0]
                    hands.append(Observation('Left' if s>0 else 'Right',abs(s),q,None))
                if add_mouse:
                    # The second hand moves across the boundary and detection
                    # order changes. The two runs must emit identical gestures.
                    hands.insert(i%2,observation(.65+.12*np.sin(i/8),'Right'))
                _,_,_,data=hand.push(a,hands,i,ms)
                if data:
                    result=b.push(data,ms+15)
                    if data[1]==VERIFY:a.request(result.status=='fallback')
                    state,chord=keys.review(a.session,data[1],result)
                    if result.decision:
                        events.append((i,result.decision,state,chord))
            return events

        alone=replay(False)
        self.assertTrue(any(chord for _,_,_,chord in alone))
        self.assertEqual(replay(True),alone)


class TestBurstReserve(unittest.TestCase):
    def test_even_model_agreement_cannot_skip_a_two_way_review(self):
        from pc.v9_burst import BurstReceiver
        from pc.v9_trajectory import Evidence
        from unittest.mock import patch
        with patch('pc.v9_motion.Model'):
            rx=BurstReceiver(dict(profile(),use_templates=False),None)
        rx.reviewed_pose='three'
        rx.evidence=Evidence(dx=-.4,dy=-.7)
        rx.reviewed=('raised',)
        rx.candidates=['raised']
        rx.nearest='raised'
        result=rx.resolve_directions(VERIFY,'raised',{'raised':.1},'raised',('left','raised'),False,132,120)
        self.assertEqual(result.status,'fallback')
        self.assertEqual(set(result.labels),{'left','raised'})
        self.assertFalse(result.decision)
        self.assertEqual(rx.state,'ambiguous')

    def test_preparation_does_not_spend_action_budget(self):
        from pc.v9_burst import BurstCamera
        cam=BurstCamera(profile())
        hand=LeftHand(cam.c)
        kinds=[]
        for i in range(80):
            data=hand.push(cam,[observation()],i,i*33)[-1]
            if data:
                kinds.append(data[1])
        self.assertEqual(kinds,[START])
        for i in range(80,100):
            data=hand.push(cam,[observation(.30)],i,i*33)[-1]
            if data:
                kinds.append(data[1])
        self.assertEqual(kinds,[START,FIRST,VERIFY,EXTRA])

    def test_contested_uses_only_a_changed_pose_or_times_out(self):
        from pc.v9_burst import BurstCamera
        for recover in (True,False):
            cam=BurstCamera(profile())
            hand=LeftHand(cam.c)
            for i in range(20):
                data=hand.push(cam,[observation(.4 if i<3 else .30)],i,i*33)[-1]
                if data and data[1]==VERIFY:
                    cam.request(True)
                    break
            self.assertTrue(cam.awaiting_evidence)
            for t in range(1,20):
                data=hand.push(cam,[observation(.23 if recover and t>=5 else .30)],i+t,(i+t)*33)[-1]
                if data:
                    break
            self.assertGreaterEqual(t,5)
            self.assertEqual(data[1],EXTRA if recover else STOP)

    def test_tracking_pause_resumes_but_known_coverage_cancels(self):
        from pc.v9_burst import BurstCamera
        cam=BurstCamera(profile())
        hand=LeftHand(cam.c)
        for i in range(3):
            hand.push(cam,[observation()],i,i*33)
        for i in range(3,7):
            self.assertIsNone(hand.push(cam,[],i,i*33)[-1])
        hand.push(cam,[observation(.30)],7,231)
        self.assertEqual((cam.session,cam.state),(1,'first'))
        h=observation()
        h.image[list(IDS)[:5],0]=.1
        self.assertEqual(hand.push(cam,[h],8,264)[-1][1],CANCEL)

    def test_next_observation_without_ack(self):
        from pc.v9_burst import BurstCamera, read_three
        for delay in (12,37,65):
            cam=BurstCamera(profile())
            hand=LeftHand(cam.c)
            for i in range(3):
                hand.push(cam,[observation()],i,i*33)
            groups=[]
            for i in range(3,18):
                data=hand.push(cam,[observation(.30)],i,i*33)[-1]
                if data:
                    self.assertIn(data[1],(FIRST,VERIFY))
                    groups.append([s.frame for s in read_three(data,cam.c)])
                    if data[1]==VERIFY:
                        break
            self.assertEqual(groups,[[3,5,7],[9,11,13]])
            self.assertIsNone(hand.push(cam,[observation(.30)],i,i*33)[-1])
            extra=hand.push(cam,[observation(.30)],i+1,i*33+delay)[-1]
            self.assertEqual(extra[1],EXTRA)
            self.assertIsNone(hand.push(cam,[observation(.30)],i+2,i*33+delay+15)[-1])

    def test_unused_does_not_reopen_or_duplicate_a_command(self):
        guard=UplinkPreview()
        guard.sent=guard.session=1
        self.assertEqual(guard.check(1,EXTRA,Result('unused'),90,60),('unused',None))
        self.assertEqual(guard.sent,1)
        self.assertIsNone(guard.expected)

    def test_actual_time_overrides_link_estimate(self):
        from unittest.mock import patch
        from pc.v9_burst import BurstReceiver
        with patch('pc.v9_motion.Model'):
            rx=BurstReceiver(dict(profile(),use_templates=False),None)
        rx.deadline=160
        self.assertEqual(rx.request_extra(('left','left'),{},120,100).status,'conflict')
        self.assertEqual(rx.request_extra(('left','lowered'),{},140,100).status,'fallback')
        self.assertEqual(rx.deadline,160)
        guard=UplinkPreview()
        guard.session=1
        guard.expected=EXTRA
        result=Result('candidate',('left',),'left')
        self.assertEqual(guard.check(1,EXTRA,result,161,rx.deadline),('expired',None))


class TestUplink(unittest.TestCase):
    verified=Result('candidate',('left',),prediction='left')

    def arm(self):
        guard=UplinkPreview()
        self.assertEqual(guard.check(1,START,Result('armed'),0,None),('pending',None))
        self.assertEqual(guard.check(1,FIRST,Result('first'),30,None),('pending',None))
        return guard

    def test_once_after_review(self):
        guard=self.arm()
        self.assertEqual(guard.check(1,VERIFY,Result('fallback'),150,210),('fallback',None))
        self.assertEqual(guard.check(1,EXTRA,self.verified,180,210),
                         ('pass',{'session':1,'gesture':'left'}))
        self.assertEqual(guard.check(1,EXTRA,self.verified,190,210),('duplicate',None))

    def test_no_replay_after_cancel_loss_or_rejection(self):
        for kind,r in [(STOP,Result('lost')),(CANCEL,Result('cancel')),
                       (VERIFY,Result('preview',proposal='left')),
                       (VERIFY,Result('candidate',('left','lowered'),prediction='left')),
                       (VERIFY,Result('conflict'))]:
            guard=self.arm()
            self.assertIsNone(guard.check(1,kind,r,150,210)[1])
            self.assertIsNone(guard.check(1,VERIFY,self.verified,160,210)[1])
        self.assertEqual(self.arm().check(1,VERIFY,self.verified,211,210),('expired',None))


class TestShortcutPreview(unittest.TestCase):
    def test_only_verified_once(self):
        keys=ShortcutPreview({'left':'Ctrl+PageUp'})
        r=Result('candidate',prediction='left')
        for kind in (START,FIRST,CANCEL,STOP):
            self.assertEqual(keys.review(1,kind,r),('',''))
        self.assertEqual(keys.review(1,VERIFY,Result('fallback')),('',''))
        self.assertEqual(keys.review(1,EXTRA,r),('preview','Ctrl+PageUp'))
        self.assertEqual(keys.review(1,EXTRA,r),('duplicate',''))
        self.assertEqual(keys.review(2,VERIFY,r),('preview','Ctrl+PageUp'))

    def test_unassigned_and_unverified(self):
        self.assertEqual(ShortcutPreview({'left':None}).review(1,VERIFY,Result('candidate',prediction='left')),
                         ('unassigned',''))
        keys=ShortcutPreview({'left':'Left'})
        for i,result in enumerate([Result('preview',proposal='left'),Result('expired'),
                                   Result('geometry',prediction='left'),Result('unseen')]):
            self.assertEqual(keys.review(i,VERIFY,result),('unverified',''))

    def test_no_mouse_or_sticky_keys(self):
        for key in ['MouseLeft','WheelDown','Ctrl','Alt+','Shift+Shift+A','Ctrl+Click']:
            with self.assertRaises(ValueError):
                ShortcutPreview({'left':key})
