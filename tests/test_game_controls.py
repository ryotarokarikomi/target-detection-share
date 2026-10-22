import unittest

import cv2

from target_detection.attachment import AttachedBall
from target_detection.scoreboard import Scoreboard
from target_detection.scoring import ScoreKeeper
from test_scoring import TargetScoringTest


class GameControlsTest(unittest.TestCase):
    def test_initial_score_and_reset_do_not_recount_saved_id(self):
        fixture = TargetScoringTest()
        fixture.setUp()
        keeper = ScoreKeeper(20)
        ball = AttachedBall(1, (200, 120), 5, 0)
        self.assertEqual(keeper.add(ball, fixture.target, 1).total, 30)
        keeper.reset()
        self.assertEqual((keeper.total, keeper.initial_score, keeper.events), (0, 0, []))
        self.assertIsNone(keeper.add(ball, fixture.target, 2))
        new = keeper.add(AttachedBall(2, (120, 120), 5, 2), fixture.target, 3)
        self.assertEqual((new.throw, new.total, new.session), (1, 100, 2))

    def test_button_releases_inside_only_and_consumes_once(self):
        panel = Scoreboard.__new__(Scoreboard)
        panel._reset_requested = False
        panel.on_mouse(cv2.EVENT_LBUTTONUP, 1299, 690)
        self.assertFalse(panel.consume_reset())
        panel.on_mouse(cv2.EVENT_LBUTTONDOWN, 1400, 690)
        self.assertFalse(panel.consume_reset())
        panel.on_mouse(cv2.EVENT_LBUTTONUP, 1400, 690)
        self.assertTrue(panel.consume_reset())
        self.assertFalse(panel.consume_reset())

    def test_invalid_initial_score(self):
        for value in (-1, 1.5):
            with self.assertRaises(ValueError):
                ScoreKeeper(value)
