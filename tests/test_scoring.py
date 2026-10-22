"""Small regression test for the existing target scoring API."""

import unittest

import numpy as np

from target_detection.detector import Target


class TargetScoringTest(unittest.TestCase):
    def setUp(self):
        edges = np.zeros((3, 7))
        edges[:, 0] = (42, 71, 100)
        self.target = Target((120, 120), ((120, 120), (34, 34), 0),
                             edges, np.arange(0, 360, 45, dtype=float))

    def test_center(self):
        self.assertEqual(self.target.region_at(120, 120), (0, None, 100))

    def test_known_sector(self):
        self.assertEqual(self.target.region_at(145, 130), (1, 0, 90))

    def test_outside(self):
        self.assertIsNone(self.target.region_at(230, 120))


if __name__ == "__main__":
    unittest.main()
