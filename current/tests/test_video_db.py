"""Synthetic camera, database and handedness checks. No camera access."""
import csv
import json
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pc import guide, record, segment, video_db


class VideoTests(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(list(guide.MODES), ["free", "spread", "fists"])
        for mode in guide.MODES:
            self.assertEqual(guide.prompt(mode, None)[0], "等待确认")
            self.assertEqual(guide.prompt(mode, -5)[0], "准备 5 秒")
            self.assertEqual(segment.mode_for(record.next_path(Path("."), 2, mode).name), mode)
        self.assertIsNone(segment.mode_for("P01_S01_R_02_right.mp4"))

    def test_mirror_only_in_preview(self):
        frame = np.zeros((90,900,3),np.uint8)
        frame[:,:450] = 255
        view = guide.preview(frame,"free",None)
        self.assertEqual(view[-1,-1,0],255)
        self.assertEqual(view[-1,0,0],0)
        self.assertEqual(frame[-1,0,0],255)

    def fake_camera(self, stack, times, keys):
        camera = stack.enter_context(patch.object(record.cv,"VideoCapture")).return_value
        camera.read.return_value = True, np.zeros((72,128,3),np.uint8)
        for name, value in [("imshow",None),("destroyAllWindows",None),("getWindowProperty",1)]:
            stack.enter_context(patch.object(record.cv,name,return_value=value))
        stack.enter_context(patch.object(record.cv, "waitKey", side_effect=keys))
        stack.enter_context(patch.object(record,"time")).monotonic.side_effect = times

    def test_explicit_choice_and_pause(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            base = Path(folder)
            self.fake_camera(stack, [0,1,6,6.1,6.2,8,60,61,66,66.1,67],
                             [ord("2"),32,-1,-1,13,-1,-1,32,-1,13,27])
            save = stack.enter_context(patch.object(record, "save"))
            files = record.record(base,repeat=True)
            self.assertEqual([segment.mode_for(p.name) for p in files], ["spread","free"])
            self.assertEqual(save.call_count,2)
            self.assertEqual(save.call_args_list[1].args[2][0],66)

    def test_roundtrip(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            base = Path(folder)
            path = base/"P01_S02_L_free_0001.mp4"
            self.fake_camera(stack, [0,1,4.99]+[5+i/20 for i in range(401)], [32]+[-1]*402)
            self.assertEqual(record.record(base), [path])
            stack.close()
            self.assertEqual(len(json.loads(path.with_suffix(".timing.json").read_text())),400)
            db = video_db.connect(base)
            try:
                for _ in range(2):
                    video_db.archive(db,base,path)
                self.assertEqual(db.execute("SELECT count(*),max(capture_ms),max(video_ms) FROM frames")
                                 .fetchone(),(400,19950,19950))
                self.assertEqual(len(list(base.rglob("*.png"))),400)
                row = db.execute("SELECT id,filename,width,height FROM clips").fetchone()
                def hands(model, mp, png, w, h):
                    i = int(png.stem)
                    x = min(i, 24)/50
                    return [(side,.99,[(x,.5,0)]*21,[None]*15) for side in ("R","L")]
                with patch.object(segment,"detect",hands):
                    segment.analyze(db,base,row,None,None,"test")
                self.assertEqual(db.execute("SELECT count(*) FROM hand_predictions").fetchone(),(800,))
                segment.export(db,base)
                labels = base/"personal/definitions.csv"
                with labels.open(encoding="utf-8-sig",newline="") as f:
                    rows = list(csv.reader(f))
                self.assertEqual(len(rows),2)
                self.assertEqual(rows[1][1:],["","",""])
                rows[1][1]="my gesture"
                with labels.open("w",encoding="utf-8-sig",newline="") as f:
                    csv.writer(f).writerows(rows)
                segment.export(db,base)
                with labels.open(encoding="utf-8-sig",newline="") as f:
                    self.assertEqual(list(csv.reader(f)),rows)
            finally:
                db.close()

    def test_right_mouse_and_two_hands(self):
        stationary = np.zeros((21,2))
        right = [(i*50, {"L":stationary, "R":stationary+i*4}) for i in range(30)]
        both = [(i*50, {"L":stationary-i*4, "R":stationary+i*4}) for i in range(30)]
        for mode in guide.MODES:
            self.assertEqual(list(segment.intervals(right,mode)),[])
            self.assertEqual(len(list(segment.intervals(both,mode))),1)
        self.assertEqual(segment.selected([("L",.6,[],[]),("R",.99,[],[]),("R",.99,[],[])],10,10),{})

    def test_pause_splits_motion(self):
        samples = [(i*50, {"L":np.full((21,2),4*(min(10,i) + max(i-40,0)))}) for i in range(55)]
        ranges = list(segment.intervals(samples,"free"))
        self.assertEqual(len(ranges),2)
        self.assertLess(ranges[0][1],ranges[1][0])
        self.assertEqual(list(segment.intervals(samples,"fists")),[])
