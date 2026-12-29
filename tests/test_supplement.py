import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from pc import record,supplement

class SupplementTests(unittest.TestCase):
    def test_resume_and_repeat(self):
        with TemporaryDirectory() as d:
            raw=Path(d)
            plan=supplement.Plan(raw)
            for mode,_,_ in supplement.TAKES:
                self.assertEqual(plan.mode,mode)
                path=plan.destination(raw)
                path.write_bytes(b'test')
                path.with_suffix('.timing.json').write_text('[]')
                plan.advance(path)
                self.assertTrue(supplement.Plan(raw).finished==plan.finished)
                self.assertEqual(supplement.Plan(raw).index,plan.index)
            self.assertTrue(plan.finished)
            plan.select(ord('1'))
            self.assertEqual(plan.destination(raw).name,'P01_S03_L_palmleft_0002.mp4')
    def test_confirm_each(self):
        with TemporaryDirectory() as d, ExitStack() as stack:
            raw=Path(d)
            plan=supplement.Plan(raw)
            cam=stack.enter_context(patch.object(record.cv,'VideoCapture')).return_value
            cam.read.return_value=True,np.zeros((72,128,3),np.uint8)
            for k,v in [('imshow',None),('destroyAllWindows',None),('getWindowProperty',1)]:
                stack.enter_context(patch.object(record.cv,k,return_value=v))
            stack.enter_context(patch.object(record.cv,'waitKey',side_effect=[32,-1,-1,13,-1,-1,ord('6'),32,-1,13,27]))
            stack.enter_context(patch.object(record,'time')).monotonic.side_effect=[1,4,6,6.1,50,80,100,101,106,106.1,110]
            save=stack.enter_context(patch.object(record,'save'))
            files=record.record(raw,3,repeat=True,plan=plan)
            self.assertEqual([f.name for f in files],['P01_S03_L_palmleft_0001.mp4','P01_S03_L_pairout_0001.mp4'])
            self.assertEqual([c.args[2] for c in save.call_args_list],[[6,6.1],[106,106.1]])
            self.assertEqual(plan.mode,'L_palmright')
            cam.release.assert_called_once()
