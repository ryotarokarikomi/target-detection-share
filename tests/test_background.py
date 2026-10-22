import unittest

import cv2
import numpy as np

from target_detection.background import NovelBallTracker, RegisteredBoard
from test_scoring import TargetScoringTest


class BackgroundTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        fixture = TargetScoringTest()
        fixture.setUp()
        self.target = fixture.target
        rng = np.random.default_rng(42)
        self.base = rng.integers(70, 150, (240, 240, 3), dtype=np.uint8)
        self.base = cv2.GaussianBlur(self.base, (3, 3), .6)
        # A static circle/digit and an existing ball are background evidence.
        cv2.putText(self.base, '90', (75, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (250, 250, 250), 2)
        self.ball(self.base, (140, 150))
        self.tracker = NovelBallTracker(analysis_interval=0)

    @staticmethod
    def ball(image, point):
        cv2.circle(image, point, 7, (0, 190, 30), -1)
        cv2.line(image, (point[0]-5, point[1]-5), (point[0]+5, point[1]+5), (240, 240, 240), 3)

    def warm_up(self):
        for i in range(21):
            self.assertEqual(self.tracker.update(self.base, self.target, i*.04), [])

    def test_static_digits_and_initial_ball_are_not_new_throws(self):
        for i in range(60):
            self.assertEqual(self.tracker.update(self.base, self.target, i*.04), [])

    def test_reset_ignores_pending_balls_and_later_ball_still_counts(self):
        self.warm_up()
        frame = self.base.copy()
        self.ball(frame, (170, 140))
        for i in range(21, 28):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])
        self.tracker.reset_scores()
        for i in range(28, 55):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])
        self.ball(frame, (85, 150))
        events = []
        for i in range(55, 85):
            events += self.tracker.update(frame, self.target, i*.04)
        self.assertEqual(len(events), 1)
        self.assertLess(np.linalg.norm(np.array(events[0].center)-(85, 150)), 3)
        self.tracker.reset_scores()
        for i in range(85, 110):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])

    def test_registration_under_small_camera_translation(self):
        board = RegisteredBoard(self.base, self.target)
        shifted = cv2.warpAffine(self.base, np.float32([[1, 0, 1.2], [0, 1, -.8]]), (240, 240))
        image = board.align(shifted)
        self.assertIsNotNone(image)
        self.assertLess((board.difference(image)>0).mean(), .01)
