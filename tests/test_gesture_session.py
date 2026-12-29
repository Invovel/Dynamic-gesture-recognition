import unittest
from pc.gesture_session import Session,Observation,Sampler

class GestureSession(unittest.TestCase):
    def stroke(self,pose='pair',direction='up'):
        s=Session()
        self.assertEqual(s.push(Observation(0,pose,direction,new_stroke=True)),'preview')
        event=s.push(Observation(70,pose,direction,endpoint=True,stable=True,
                                 travel=-1.2 if direction=='up' else 1.2))
        return s,event
    def test_hold(self):
        s,action=self.stroke()
        self.assertEqual(action,'scroll_up')
        for t in [170,270,370,470,569]:
            self.assertEqual(s.push(Observation(t,'pair',endpoint=True,stable=True)),'wait')
        self.assertEqual(s.push(Observation(570,'pair',endpoint=True,stable=True)),'hold_up')
        self.assertEqual(s.push(Observation(620,'pair',endpoint=True,stable=True)),'wait')
        self.assertEqual(s.push(Observation(650,'fist')),'stop')
        for t in range(680,2681,50):self.assertEqual(s.push(Observation(t,'fist')),'idle')
        self.assertEqual(s.push(Observation(2700,'pair','down',True)),'preview')
    def test_interrupt(self):
        for a in [Observation(110,'claw'),Observation(110,'open'),Observation(110,'triple'),
                  Observation(110,'pair',ir_present=False),Observation(110,'pair',single_left=False),
                  Observation(110,'unknown'),Observation(110,'pair',valid=False)]:
            s,_=self.stroke();self.assertEqual(s.push(a),'stop')
        s,_=self.stroke();self.assertEqual(s.tick(190),'stop')
        self.assertEqual(s.push(Observation(110,'pair')),'stale')
    def test_one_pulse_then_return_without_reversal(self):
        for direction,reverse in [('up','down'),('down','up')]:
            s,event=self.stroke(direction=direction)
            self.assertEqual(event,'scroll_'+direction)
            self.assertEqual(s.push(Observation(100,'pair',reverse)),'stop')
            self.assertEqual(s.push(Observation(160,'pair',reverse,new_stroke=True)),'wait')
            self.assertEqual(s.push(Observation(200,'pair',reverse,centered=True)),'ready')
            self.assertIsNone(s.sustained(200))
            self.assertEqual(s.push(Observation(250,'pair',direction,new_stroke=True)),'preview')
            self.assertEqual(s.push(Observation(320,'pair',endpoint=True,stable=True,
                                                travel=-1.2 if direction=='up' else 1.2)),event)

    def test_no_repeat_until_hold_then_level_output(self):
        s,event=self.stroke(direction='down')
        self.assertEqual(event,'scroll_down')
        for t in range(100,570,50):
            self.assertEqual(s.push(Observation(t,'pair',endpoint=True,stable=True)),'wait')
            self.assertIsNone(s.sustained(t))
        self.assertEqual(s.push(Observation(570,'pair',endpoint=True,stable=True)),'hold_down')
        for t in range(600,2000,50):
            self.assertEqual(s.push(Observation(t,'pair','up',endpoint=True)),'wait')
            self.assertEqual(s.sustained(t),'scroll_down')
        self.assertIsNone(s.sustained(2070))
        self.assertEqual(s.tick(2070),'stop')
        self.assertIsNone(s.sustained(2080))

    def test_alternate_without_fist(self):
        s=Session()
        events=[]
        for i,direction in enumerate(['up','down','up','down']):
            t=i*180
            for a in [Observation(t,'pair',direction,new_stroke=True),
                      Observation(t+70,'pair',endpoint=True,stable=True,
                                  travel=-1.2 if direction=='up' else 1.2),
                      Observation(t+110,'pair',centered=True)]:
                events.append(s.push(a))
        self.assertEqual([x for x in events if x.startswith('scroll_')],
                         ['scroll_up','scroll_down']*2)
        self.assertFalse(any(x.startswith('hold_') for x in events))

    def test_static_start_is_not_a_command(self):
        s=Session()
        for t in range(0,1300,40):
            self.assertEqual(s.push(Observation(t,'pair','up',endpoint=True,stable=True)),'wait')
            self.assertIsNone(s.sustained(t))
    def test_preparation_and_branch_cannot_dispatch(self):
        for phase in ('preparation','branch','return'):
            s=Session()
            for t in range(0,1200,40):
                self.assertEqual(s.push(Observation(t,'pair','up',t==0,True,True,
                                                    phase=phase,travel=-2.5)),'observe')
                self.assertIsNone(s.sustained(t))

    def test_travel_decides_pulse_dwell_decides_repeat(self):
        s=Session()
        s.push(Observation(0,'pair','down',True))
        for i,travel in enumerate([None,-2,.6,.2,.8],1):
            self.assertEqual(s.push(Observation(70*i,'pair',endpoint=True,stable=True,
                                                travel=travel)),'wait')
        self.assertEqual(s.push(Observation(400,'pair',travel=1.1)),'scroll_down')
        for t in range(480,981,100):
            output=s.push(Observation(t,'pair',endpoint=True,stable=True,travel=1.3))
            self.assertEqual(output,'hold_down' if t==980 else 'wait')
        self.assertEqual(s.sustained(995),'scroll_down')
        self.assertEqual(s.push(Observation(1000,'pair',phase='return')),'stop')
        self.assertIsNone(s.sustained(1000))
    def test_modifier_and_rearm(self):
        for pose,name in [('pair','page'),('triple','window')]:
            for direction in ['left','right']:
                s,action=self.stroke(pose,direction)
                self.assertEqual(action,name+'_'+direction)
                self.assertEqual(s.push(Observation(140,pose,direction,True,True,True)),'wait')
                self.assertEqual(s.push(Observation(170,'open')),'locate')
        s=Session()
        self.assertEqual(s.push(Observation(0,'triple','up',True)),'wait')
        self.assertEqual(s.push(Observation(10,'pair','right',True)),'preview')
        self.assertEqual(s.push(Observation(100,'triple','right',endpoint=True,stable=True)),'discard')
    def test_confirmation(self):
        for pose,answer in [('good','confirm'),('middle','reject')]:
            s=Session()
            for i in range(10):self.assertEqual(s.push(Observation(50*i,pose,stable=True)),'idle')
            for t in range(500,800,50):
                self.assertEqual(s.push(Observation(t,pose,stable=True,confirmation_context=True)),'wait')
            self.assertEqual(s.push(Observation(800,pose,stable=True,confirmation_context=True)),answer)
            self.assertEqual(s.push(Observation(860,pose,stable=True,confirmation_context=True)),'wait')
    def test_ir(self):
        s=Sampler()
        self.assertFalse(s.ask(0,False))
        self.assertTrue(s.ask(30,True))
        self.assertTrue(s.ask(100,True))
        self.assertFalse(s.ask(135,True,early=True))
        self.assertTrue(s.ask(160,True,early=True,turn=True))
        self.assertTrue(s.ask(200,None,early=True))
        self.assertTrue(s.ask(230,True,early=True))
        self.assertTrue(s.ask(360,True,early=True))
        self.assertTrue(s.ask(380,True,early=True,tail=True))
