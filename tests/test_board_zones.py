"""Independent printed-score reference for all 25 zones of this board."""
import unittest

import numpy as np

from target_detection.detector import Target


class PrintedZonesTest(unittest.TestCase):
    def test_all_printed_zones(self):
        edges = np.zeros((3, 7))
        edges[:, 0] = (50, 85, 120)
        target = Target((128, 128), ((128, 128), (40, 40), 0),
                        edges, np.arange(0, 360, 45, dtype=float), 6)
        self.assertEqual(target.region_at(128, 128)[2], 100)
        printed = ((90, 60, 70, 80, 90, 60, 70, 80),
                   (30, 40, 20, 50, 30, 40, 20, 50), (10,) * 8)
        for ring, radius in enumerate((35, 65, 100)):
            for sector, expected in enumerate(printed[ring]):
                angle = np.deg2rad(292.5 + 45 * sector)
                point = 128 + radius * np.array([np.cos(angle), np.sin(angle)])
                with self.subTest(ring=ring + 1, sector=sector):
                    self.assertEqual(target.region_at(*point)[2], expected)


if __name__ == '__main__':
    unittest.main()
