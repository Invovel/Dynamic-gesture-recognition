import unittest
from random import Random
import numpy as np

from pc.v9_phase import phases, density, draw_phases
from pc.v9_sampling import PhaseSampler


class PhaseTests(unittest.TestCase):
    def test_common_phase_independent_of_speed_and_winding(self):
        t=np.linspace(0,1,51)
        path=np.column_stack([np.cos(t*6.28),np.sin(t*6.28)])
        a,dt=phases(t*600,path)
        b,longer=phases(53+t*1200,path*[1,-1])
        np.testing.assert_allclose(a,b)
        self.assertEqual(longer,2*dt)
        self.assertIsNone(phases(t,path*0))

    def test_empirical_peaks_follow_motion_not_absolute_frame(self):
        t=np.linspace(0,1,60)
        early=density([phases(t,np.column_stack([np.minimum(t,a),t*0]))[0]
                       for a in (.45,.55,.65)])
        late=density([phases(t,np.column_stack([np.maximum(t,a),t*0]))[0]
                      for a in (.35,.45,.55)])
        self.assertTrue(np.all(early.argmax(1)<late.argmax(1)))
        actual=[]
        for seed in range(30):
            picked=draw_phases(early,Random(seed))
            self.assertTrue(np.all(np.diff(picked)>0))
            self.assertTrue(np.all(early[np.arange(6),np.rint(100*picked).astype(int)]>=early.max(1)/2))
            np.testing.assert_array_equal(picked,draw_phases(early,Random(seed)))
            actual.append(tuple(picked))
        self.assertGreater(len(set(actual)),1)

    def test_six_fresh_frames_random_intervals_same_plan_for_both_directions(self):
        c=density([np.linspace(.09,.9,6)+i for i in [-.05,0,.05]])
        model={'circle':dict(density=c.tolist(),duration=800)}
        outcomes=set()
        for seed in range(20):
            config=dict(sampling_seed=seed,timing_profiles=model)
            a,b=PhaseSampler(config,3),PhaseSampler(config,3)
            a.prepare('cw','two',True)
            b.prepare('ccw','three',True)
            np.testing.assert_array_equal(a.plan,b.plan)
            first=[(t,t) for t in range(0,int(a.first_span)+30,30)]
            a.sent_at=first[-1][0]
            last=[(t,t) for t in range(a.sent_at+30,a.sent_at+int(a.second_span)+30,30)]
            frames=a.choose(first)+a.choose(last,True)
            self.assertEqual(sorted(set(frames)),frames)
            self.assertEqual(len(frames),6)
            self.assertEqual(frames[2],a.sent_at)
            self.assertEqual(frames[5],last[-1][0])
            outcomes.add(tuple(np.diff(frames)))
        self.assertGreater(len(outcomes),1)
