import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import numpy as np

from full.data import personal
from full.features import checkpoints, describe
from full.model import FullModel, calibrate, training_arrays
from full.preview import load_personal
from full.train import evaluate
from pc.v9_compare import Lane
from pc.v9_early import LABELS


def trajectory(period):
    f = dict(scale=55, x=1, y=0, index=1, middle=1, thumb=1, ratio=1, face=1, spread=1)
    return [SimpleNamespace(ms=i*period, f=f, center=np.array([i, 2]), fingers='three',
                            circle_points=np.array([[i, 1], [i, 5], [i, 3]]), wrist=i*.01)
            for i in range(12)]


class FullTests(unittest.TestCase):
    def test_time_and_causality(self):
        a, b = trajectory(33), trajectory(66)
        x, y = describe(a[:6]), describe(b[:6])
        np.testing.assert_array_equal(x[:41], y[:41])
        self.assertEqual((x[41], y[41]), (165, 330))
        self.assertAlmostEqual(x[43], 2*y[43])
        a[-1].center[0] += 10
        np.testing.assert_array_equal(checkpoints(a)[0], x)
        with self.assertRaises(ValueError):
            describe(trajectory(0))

    def test_world_skeleton_cannot_see_future_motion(self):
        samples = trajectory(33)
        pose = np.random.default_rng(42).normal(size=(len(samples), 22, 3))
        before = checkpoints(samples, pose)
        pose[6:] *= 2
        after = checkpoints(samples, pose)
        self.assertEqual(before.shape[1], 1820)
        np.testing.assert_array_equal(before[0], after[0])
        self.assertFalse(np.array_equal(before[-1], after[-1]))

    def test_equal_weight_and_cost(self):
        x = np.zeros((3, 113))
        x[:, 41] = [0, 100, 200]
        train = [('a', 'left', x), ('b', 'right', x[:1])]
        _, _, w = training_arrays(train)
        self.assertAlmostEqual(w[:3].sum(), w[3])
        prob = [np.array([[.3, .7], [.9, .1], [.95, .05]])]
        classes = np.array(['left', 'right'])
        policy = calibrate(train[:1], prob, classes, .1, min_actions=1)
        self.assertTrue(policy[2]['wait'])  # waiting corrects the wrong prediction
        self.assertFalse(policy[4]['wait'])  # stable prediction
        self.assertTrue(policy[0]['wait'])  # no evidence for this bin
        self.assertFalse(calibrate(train[:1], prob, classes, 12, min_actions=1)[2]['wait'])

    def test_wait_does_not_call_receiver_or_guard(self):
        lane = Lane.__new__(Lane)
        lane.cam = SimpleNamespace(samples=trajectory(33))
        lane.rx, lane.guard, lane.early_model = Mock(), Mock(), Mock()
        lane.early_model.predict.return_value = dict(wait=True)
        self.assertFalse(lane.check_prefix(b'', 363))
        lane.rx.push.assert_not_called()
        lane.guard.check.assert_not_called()

    def test_reject_public_model_for_camera(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/'model.joblib'
            joblib.dump(FullModel('shrec'), path)
            with self.assertRaises(ValueError):
                load_personal(path)

    def test_session_isolation(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)/'labels.csv'
            p.write_text('file,session,start,end,label,split\na.npz,s1,0,8,left,train\n'
                         'b.npz,s1,0,8,right,test\n', encoding='utf8')
            with self.assertRaisesRegex(ValueError, 'Session split'):
                personal(p)

    def test_personal_fit_and_radius(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            path = folder/'labels.csv'
            with path.open('w', newline='', encoding='utf8') as f:
                writer = csv.writer(f)
                writer.writerow(['file', 'session', 'start', 'end', 'label', 'split'])
                for split in ('train', 'calibration', 'test'):
                    # Synthetic landmarks exercise the input contract, not accuracy.
                    rng = np.random.default_rng(len(split))
                    points = rng.uniform(.39, .56, (96, 1, 21, 3))
                    np.savez(folder/(split+'.npz'), points=points, ms=np.arange(96)*34,
                             side=np.ones((96, 1)))
                    for i, label in enumerate((*LABELS, 'other')):
                        writer.writerow([split+'.npz', split, i*12, i*12+11, label, split])
            groups = personal(path)
            model = FullModel('personal', trees=4).fit(groups['train'], groups['calibration'])
            self.assertEqual(evaluate(model, groups['test'])['actions'], 8)
            model.radii = {label: 0 for label in LABELS}
            self.assertEqual(model.predict(trajectory(33))['nearest'], '')
            self.assertTrue(model.predict(trajectory(33)[:3])['wait'])
            joblib.dump(model, folder/'model.joblib')
            self.assertEqual(load_personal(folder/'model.joblib').domain, 'personal')

    def test_motion_features_are_causal_and_keep_baseline_inputs(self):
        samples = trajectory(33)
        pose = np.random.default_rng(42).normal(size=(12, 22, 3))
        for skeleton, size in [(None, 113), (pose, 1820)]:
            before = checkpoints(samples, skeleton, dynamics=True)
            self.assertTrue(np.isfinite(before).all())
            self.assertGreater(before.shape[1], size)
            np.testing.assert_array_equal(before[:, :size], checkpoints(samples, skeleton))
            samples[-1].center[0] += 100
            pose[6:] *= 3
            after = checkpoints(samples, skeleton, dynamics=True)
            np.testing.assert_array_equal(before[0], after[0])
            self.assertFalse(np.array_equal(before[-1, size:], after[-1, size:]))

    def test_exit_requires_stable_category_evidence_and_cost(self):
        model = FullModel('personal', prefix_size=113)
        model.forest.classes_ = np.array(['left', 'other', 'right'])
        model.policy = [dict(wait=False) for _ in range(5)]
        p = np.array([[.9, .1, 0], [.9, .1, 0], [.6, .4, 0], [0, 0, 1],
                      [0, 0, 1], [0, 1, 0], [0, 1, 0]])
        combined = p.copy()
        combined[3] = [.55, 0, .45]
        np.testing.assert_array_equal(model.eligible(p, combined, np.arange(7)*100), [0, 1, 0, 0, 0, 0, 0])
        model.policy[-1]['wait'] = True
        self.assertFalse(model.eligible(p, combined, np.arange(7)*100).any())

    def test_personal_dual_model_roundtrip(self):
        x = checkpoints(trajectory(33), dynamics=True)
        rows = [('a', 'left', x), ('b', 'right', x+1)]
        model = FullModel('personal', trees=4, prefix_size=113).fit(rows, rows)
        self.assertEqual(model.completion.n_features_in_, x.shape[1]-64)
        self.assertEqual(model.predict(trajectory(33)[:7])['reason'], 'need_history')
        self.assertEqual(model.predict(trajectory(33))['label'], 'left')
        with TemporaryDirectory() as temp:
            path = Path(temp)/'model.joblib'
            joblib.dump(model, path)
            loaded = load_personal(path)
            np.testing.assert_allclose(loaded.probabilities(rows), model.probabilities(rows))

    def test_calibrated_minimum_observation_time(self):
        model = FullModel('personal', prefix_size=113)
        model.forest.classes_ = np.array(['left', 'right'])
        model.policy = [dict(wait=False) for _ in range(5)]
        p = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
        x = np.zeros((4, 113))
        x[:, 41] = [200, 300, 400, 500]
        rows = [('a', 'left', x)]
        self.assertEqual(model.calibrate_minimum(rows, [(p, p)]), 400)
        model.delay_cost = 10.
        self.assertEqual(model.calibrate_minimum(rows, [(p, p)]), 0)
        model.minimum_ms = 400
        self.assertEqual(model.predict(trajectory(33))['reason'], 'minimum_duration')

    def test_early_offer_requires_agreement_with_receiver(self):
        lane = Lane.__new__(Lane)
        lane.cam = SimpleNamespace(samples=trajectory(33))
        lane.rx, lane.guard, lane.early_model, lane.turn_model = Mock(), Mock(), Mock(), None
        lane.early_model.predict.return_value = dict(wait=False, share=.9, label='left', nearest='')
        lane.rx.push.return_value = SimpleNamespace(status='candidate', decision='right')
        self.assertFalse(lane.check_prefix(b'', 363))
        lane.rx.push.return_value = SimpleNamespace(status='candidate', decision='left')
        self.assertTrue(lane.check_prefix(b'', 363))
        lane.guard.check.assert_not_called()

    def test_first_generation_personal_weights_still_predict(self):
        x = checkpoints(trajectory(33))
        rows = [('a', 'left', x), ('b', 'right', x+1)]
        model = FullModel('personal', trees=4).fit(rows, rows)
        del model.prefix_size, model.minimum_ms
        self.assertEqual(model.predict(trajectory(33))['label'], 'left')

    def test_no_early_trigger_for_interference(self):
        model = FullModel('personal', prefix_size=113)
        model.forest.classes_ = np.array(['other', 'right'])
        model.policy = [dict(wait=False) for _ in range(5)]
        p = np.array([[1., 0.], [1., 0.]])
        self.assertFalse(model.eligible(p, p, [500, 600]).any())
