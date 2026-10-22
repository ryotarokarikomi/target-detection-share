import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2

from target_detection.attachment import AttachedBall
from target_detection.scoreboard import Scoreboard
from target_detection.scoring import ScoreKeeper
import test_scoring


class GameControlsTest(unittest.TestCase):
    def test_initial_score_and_reset_do_not_recount_saved_id(self):
        fixture = test_scoring.TargetScoringTest()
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

    def test_end_of_video_reset_does_not_reprocess_still_image(self):
        import numpy as np
        from target_detection.game import run_ball_game
        frame = np.zeros((100, 100, 3), np.uint8)
        capture = Mock()
        capture.get.return_value = 25
        capture.read.side_effect = [(True, frame), (False, None)]
        tracker = Mock()
        tracker.update.return_value = []
        panel = Mock()
        panel.draw.return_value = frame
        panel.consume_reset.side_effect = [False, True]
        args = SimpleNamespace(confirm_seconds=.6, initial_score=20, source='movie.mp4',
            output=None, events=None, metrics=None, max_side=800, no_smooth=False,
            width=1280, height=720, no_window=False, font=None, no_track=False,
            print=False, realtime=False)
        with patch('target_detection.game.NovelBallTracker', return_value=tracker), \
             patch('target_detection.game.TargetTracker') as target_tracker, \
             patch('target_detection.scoreboard.Scoreboard', return_value=panel), \
             patch('target_detection.game.cv2.namedWindow'), \
             patch('target_detection.game.cv2.resizeWindow'), \
             patch('target_detection.game.cv2.setMouseCallback'), \
             patch('target_detection.game.cv2.imshow'), \
             patch('target_detection.game.cv2.destroyAllWindows'), \
             patch('builtins.print'), \
             patch('target_detection.game.cv2.getWindowProperty', return_value=1), \
             patch('target_detection.game.cv2.waitKey', side_effect=[-1, -1, ord('q')]):
            run_ball_game(args, lambda *a: capture, Mock())
        tracker.update.assert_called_once()
        target_tracker.return_value.update.assert_called_once()
        tracker.reset_scores.assert_called_once()
        self.assertEqual(capture.read.call_count, 2)
