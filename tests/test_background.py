import unittest
from unittest.mock import patch

import cv2
import numpy as np

from target_detection.background import NovelBallTracker, RegisteredBoard, novel_candidates
import test_scoring


class BackgroundTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        fixture = test_scoring.TargetScoringTest()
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

    def test_empty_scene_avoids_expensive_circle_search(self):
        board = RegisteredBoard(self.base, self.target)
        with patch('target_detection.background.detect_balls') as search:
            result = novel_candidates(self.base, self.target, board, board.reference,
                                      np.zeros(board.mask.shape, np.uint8))
        self.assertEqual(result, [])
        search.assert_not_called()

    def test_analysis_size_validates_before_opening_a_source(self):
        with self.assertRaises(ValueError):
            NovelBallTracker(analysis_max_side=128)
        self.assertEqual(NovelBallTracker(analysis_max_side=384).analysis_max_side, 384)

    def test_new_ball_covering_part_of_counted_ball_has_its_own_event(self):
        self.warm_up()
        frame = self.base.copy()
        self.ball(frame, (80, 160))
        events = []
        for i in range(21, 50):
            events += self.tracker.update(frame, self.target, i*.04)
        self.assertEqual(len(events), 1)
        self.ball(frame, (90, 160))
        for i in range(50, 85):
            events += self.tracker.update(frame, self.target, i*.04)
        self.assertEqual(len(events), 2)
        for i in range(85, 110):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])

    def test_reset_uses_current_frame_even_between_analysis_samples(self):
        self.warm_up()
        frame = self.base.copy()
        self.ball(frame, (80, 160))
        self.tracker.reset_scores(frame, self.target)
        for i in range(21, 55):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])

    def test_reset_while_board_missing_rebases_on_return(self):
        self.warm_up()
        frame = self.base.copy()
        self.ball(frame, (80, 160))
        self.tracker.update(frame, None, 1.)
        self.tracker.reset_scores(frame, None)
        for i in range(26, 60):
            self.assertEqual(self.tracker.update(frame, self.target, i*.04), [])

    def test_confirmed_surface_stays_in_same_illumination_coordinates(self):
        self.warm_up()
        frame = self.base.copy()
        self.ball(frame, (80, 160))
        events = []
        for i in range(21, 110):
            if i == 50:
                self.ball(frame, (90, 160))
            bright = np.uint8(np.clip(frame.astype(float)*(1+.12*np.sin(i*.08)), 0, 255))
            events += self.tracker.update(bright, self.target, i*.04)
        self.assertEqual(len(events), 2)
