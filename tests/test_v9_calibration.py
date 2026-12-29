import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pc.v9_calibrate import build, role, score
from pc.v9_import_140349 import intervals, purpose
from pc.v9_reference import nearest_turn
from pc.v9_whitelist import active_bundle


class CalibrationTests(unittest.TestCase):
    def test_union_preserves_each_human_interval(self):
        def sample(i,a,b,action='left'):
            return dict(session=i,id=str(i),start=a,end=b,label=action,
                        role='positive',pose='whole',pre='是')
        result=intervals([sample(3,19,25),sample(1,10,17),sample(2,13,19),
                          sample(4,26,30),sample(5,13,17,'right')])
        self.assertEqual([(r['start'],r['end']) for r in result],[(10,25),(13,17),(26,30)])
        self.assertEqual([(r['start'],r['end']) for r in result[0]['ranges']],[(10,17),(13,19),(19,25)])

    def test_140349_review_roles_do_not_overwrite_trigger_rules(self):
        for key in (8,64):
            self.assertEqual(purpose(key,'lowered','whole'),'boundary')
        self.assertEqual(purpose(31,'lowered','whole'),'training')
        self.assertEqual(purpose(67,'left','whole'),'positive')
        self.assertEqual(purpose(70,'other','whole'),'mixed')
        for direction in ('cw','ccw'):
            self.assertEqual(purpose(76,direction,'whole'),'circle')

    def test_preview_cannot_count_as_guard_pass_or_wrong_pose_hit(self):
        r=dict(start=3,end=6,label='raised',pose='three')
        event=dict(decision='raised',guard='unverified',gesture_id='two_raised',
                   frame=6,receiver='preview',reason='trajectory_only',finger_pose='two')
        result=score(r,[dict(event,frame=2,guard='pass'),event])
        self.assertEqual(result['outcome'],'命中')
        self.assertFalse(result['passed'])
        self.assertFalse(result['grouped'])
        self.assertTrue(score(dict(r,pose='whole'),[dict(event,gesture_id='four_raised')])['grouped'])

    def test_manual_bank_excludes_other_roles_and_held_out_recording(self):
        self.assertEqual(role('D20-0042-0056','left','three'),'training')
        self.assertEqual(role('D16-0105-0114','lowered','two'),'mixed')
        for direction in ('cw','ccw'):
            self.assertEqual(role('a',direction,'whole'),'circle')
        refs=[dict(source='X',role=name) for name in ('training','circle','negative','other','mixed')]
        refs.extend([dict(source='X',role='positive'),dict(source='Y',role='positive')])
        with TemporaryDirectory() as tmp, patch('pc.v9_calibrate.export',return_value=Path(tmp)):
            bank=build(Path(tmp),{},refs,omit='Y')
            self.assertEqual(json.loads((bank/'human.json').read_text(encoding='utf8')),[refs[-2]])

    def test_turn_comparison_requires_two_distinct_classes(self):
        right=dict(id='A',label='right',pose='whole',tilt=[.8,.9])
        flip=dict(id='B',label='palm_to_back',pose='whole',tilt=[.2,.3])
        self.assertFalse(nearest_turn([.8,.9],[right]))
        refs=[right,flip]
        self.assertFalse(nearest_turn([.5,.6],refs))
        self.assertEqual(nearest_turn([.79,.91],refs)['label'],'right')
        self.assertEqual(nearest_turn([.21,.29],refs)['label'],'flip')
        self.assertFalse(nearest_turn([.8,.9],[dict(right,pose='three'),flip]))

    def test_active_pointer_must_stay_in_calibration_directory(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            pointer=root/'active.json'
            with patch('pc.v9_whitelist.ACTIVE',pointer),patch('pc.v9_whitelist.CALIBRATION',root):
                self.assertIsNone(active_bundle())
                pointer.write_text('{"version":"../other"}',encoding='utf8')
                with self.assertRaises(ValueError):
                    active_bundle()
