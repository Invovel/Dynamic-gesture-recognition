from types import SimpleNamespace
import unittest

from pc.teacher import project, compare


class TeacherTests(unittest.TestCase):
    def setUp(self):
        self.hand = [SimpleNamespace(x=i/20, y=0.5) for i in range(21)]

    def test_selection(self):
        points = project(self.hand)
        self.assertEqual([round(x*20) for x, y in points[:14]],
                         [0,2,3,4,5,6,8,9,10,12,13,16,17,20])
        self.assertAlmostEqual(points[14][0], 44/100)

    def test_missing(self):
        self.assertEqual(project(None), [None]*15)
        self.hand[4].x = -0.2
        self.assertIsNone(project(self.hand)[3])
        self.assertIsNotNone(project(self.hand)[14])
        self.hand[5].y = float("nan")
        self.assertIsNone(project(self.hand)[14])

    def test_compare(self):
        points = project(self.hand)
        points[2] = None
        label = dict(width=300, height=400, points=[
            dict(id=0, state="visible", x=0, y=205),
            dict(id=1, state="estimated"),
            dict(id=2, state="visible"),
            dict(id=14, state="derived")])
        self.assertEqual(compare(points, label), (2,[1.0]))


if __name__ == "__main__":
    unittest.main()
