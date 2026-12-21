import unittest
from reproduce.startup1214 import archive_rows, timelines


class TestStartup(unittest.TestCase):
    def test_archive(self):
        data = list(timelines(archive_rows()))
        self.assertEqual(len(data), 6)
        for _, spread, points in data:
            self.assertLess(spread, 18)
            self.assertEqual([r for t, r in points], ["?"] * 8)
            for i in range(1, 8):
                gap = points[i][0] - points[i-1][0]
                self.assertTrue(11 <= gap <= 57 if i in (1, 3, 5) else 475 < gap < 543)

    def test_order_uses_shared_origin(self):
        rows = [dict(burst="b", width=2, position=i, dispatch=d, first=t, replica=r)
                for i, d, t, r in [(0, 1, 4, "1"), (1, 2, 3, "0")]]
        self.assertEqual(list(timelines(rows)), [("b", 1000, [(2000, "0"), (3000, "1")])])
        with self.assertRaises(ValueError):
            list(timelines(rows[:1]))
        with self.assertRaises(ValueError):
            list(timelines([rows[0], rows[0]]))
