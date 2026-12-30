import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from full.data import personal
from full.local import inspect, prompt_scores, annotations, RECORDING
from full.recordings import read_stream
from pc.v9_session import Session


class LocalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clips = self.root/'Database'/'v9'/'comparison'
        self.clips.mkdir(parents=True)
        self.source = self.clips/'capture.sqlite'
        self.out = self.root/'out'

    def record(self, finished=True):
        session = Session(self.source, 'bank', 0)
        lane = SimpleNamespace(cam=SimpleNamespace(session=1, state='idle'), waiting='', points=None)
        rng = np.random.default_rng(42)
        try:
            for i in range(12):
                hand = SimpleNamespace(side_hint='Left' if i else 'Right', side_score=.95,
                                       image=rng.uniform(.39, .56, (21, 3)), world=None)
                session.frame(i, i*34, i*34, 3, [hand], lane, '', None)
            session.event(dict(packet='TRIAL', frame=0, expected='left'))
            session.event(dict(packet='SCORE', frame=11, expected='left', answers=[['right']]))
            if finished:
                session.event(dict(packet='END', frames=12))
        finally:
            session.close()

    def test_read_only_inventory_with_reviewed_and_prompt_labels(self):
        self.record()
        with sqlite3.connect(self.source) as db:
            db.execute("UPDATE frames SET jpeg=x'00'")
        db.close()
        before = self.source.read_bytes()
        cal = self.clips.parent/'calibration'
        (cal/'v1').mkdir(parents=True)
        (cal/'active.json').write_text('{"version":"v1"}')
        (cal/'v1'/'intervals.json').write_text(json.dumps([
            dict(source='capture', role='negative', start=0, end=5),
            dict(source='capture', role='positive', label='thumb', start=6, end=11)]))
        d = inspect(self.root, self.out)
        self.assertEqual(d['labels'], dict(other=1, thumb=1))
        self.assertIn('other', d['missing_candidate_labels'])
        r = d['sessions']['capture']
        self.assertEqual((r['usable'], r['right'], r['short']), (11, 1, 1))
        self.assertEqual(r['prompt_scores']['left->right'], 1)
        with (self.out/'candidates.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row['label'] for row in rows], ['other', 'thumb', ''])
        self.assertTrue(all(row['split'] == '' for row in rows))
        self.assertEqual(self.source.read_bytes(), before)

    def test_incomplete_and_duplicate_sources(self):
        self.record(finished=False)
        with self.assertRaisesRegex(ValueError, 'Unfinished'):
            read_stream(self.source)
        self.assertIn('error', inspect(self.root, self.out)['sessions']['capture'])
        path = self.clips/'labels.csv'
        path.write_text('file,session,start,end,label,split\n'
                        'capture.sqlite,s1,0,8,left,train\n'
                        'capture/capture.npz,s2,0,8,left,test\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate original'):
            personal(path)

    def test_mirrored_labels_and_failed_trials(self):
        folder = self.clips/RECORDING
        (folder/'turn-screen').mkdir(parents=True)
        (folder/'turn-screen'/'targets.csv').write_text('round,frame,target\n3,11,ccw\n')
        starts = [dict(packet='START', session=3, frame=1, mode='assist')]
        self.assertEqual(list(annotations(RECORDING, folder, [], starts)), [(1, 11, 'ccw', 'turn-screen')])
        trials = [dict(packet='SCORE', expected=e, answers=[a]) for e, a in
                  [('none', ['cw']), ('left', []), ('right', ['right', 'right']), ('none', [])]]
        self.assertEqual(prompt_scores(trials), dict(trials=4, exact=1, miss=1,
                                                    multiple=1, false_activation=1))

    def test_npz_invalid_clock(self):
        path = self.clips/'bad.npz'
        np.savez(path, points=np.zeros((2, 1, 21, 3)), side=np.ones((2, 1)), ms=[1, 1])
        with self.assertRaisesRegex(ValueError, 'Invalid V9'):
            read_stream(path)

    def test_export_only_trial(self):
        folder = self.clips/'capture'
        folder.mkdir()
        np.savez(folder/'capture.npz', points=np.zeros((7, 1, 21, 3)),
                 side=np.zeros((7, 1)), ms=np.arange(7)*34)
        (folder/'events.csv').write_text("packet,frame,expected,answers\nTRIAL,0,none,\n"
                                         "SCORE,6,none,[['left']]\n")
        report = inspect(self.root, self.out)
        self.assertEqual(report['prompts'], 1)
        self.assertEqual(report['sessions']['capture']['prompt_scores']['false_activation'], 1)
