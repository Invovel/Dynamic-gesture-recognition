import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from tools.select_v1 import duration_group, local_segments, project


class SelectionTests(unittest.TestCase):
    def test_window(self):
        self.assertEqual([duration_group(t) for t in (999,1000,1500,1501)],
                         ["short","selected","selected","long"])
        for n, hz in [(36,30),(72,60),(144,120)]:
            self.assertEqual(duration_group(n*1000/hz), "selected")

    def test_segments(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"segments.csv"
            path.write_text("start_ms,end_ms,outcome\n500,1620,completed\n600,420,completed\n"
                            "0,1300,cancelled\n,,completed\n")
            self.assertEqual([r[-1] for r in local_segments(path)],
                             ["selected","review","cancelled","review"])

    def test_palm(self):
        src = np.arange(2*22*3).reshape(2,22,3)
        pts = project(src)
        self.assertEqual(pts.shape,(2,15,3))
        np.testing.assert_allclose(pts[:,14],src[:,[0,6,10,14,18]].mean(1))
        np.testing.assert_array_equal(pts[:,13],src[:,21])
