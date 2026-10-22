import unittest

from target_detection.attachment import AttachmentTracker, AttachedBall
from target_detection.balls import BallCandidate
from target_detection.scoring import ScoreKeeper
import test_scoring


class AttachmentTest(unittest.TestCase):
    def test_static_ball_confirms_after_duration_once(self):
        tracker = AttachmentTracker()
        candidate = BallCandidate((50, 50), 10)
        hits = []
        for i in range(51):
            new = tracker.update([candidate], i * 0.04)
            if i < 15:
                self.assertEqual(new, [])
            hits.extend(new)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].ball_id, 1)

    def test_flying_and_short_lived_balls_do_not_score(self):
        tracker = AttachmentTracker()
        for i in range(40):
            self.assertEqual(tracker.update([BallCandidate((i * 4, 50), 10)], i * 0.04), [])
        tracker.reset()
        for i in range(10):
            self.assertEqual(tracker.update([BallCandidate((50, 50), 10)], i * 0.04), [])
        self.assertEqual(tracker.update([], 1.0), [])
        self.assertEqual(tracker.confirmed, [])

    def test_missing_target_breaks_confirmation_but_retains_confirmed_ids(self):
        tracker = AttachmentTracker()
        candidate = BallCandidate((50, 50), 10)
        for i in range(12):
            tracker.update([candidate], i * 0.04)
        tracker.missing(0.5)
        self.assertEqual(tracker.update([candidate], 0.6), [])
        hits = []
        for i in range(1, 21):
            hits += tracker.update([candidate], 0.6 + i * 0.04)
        self.assertEqual(len(hits), 1)
        tracker.missing(2)
        self.assertEqual(tracker.update([candidate], 3), [])
        self.assertEqual(len(tracker.confirmed), 1)

    def test_overlapping_proposal_is_not_another_ball(self):
        tracker = AttachmentTracker()
        for i in range(20):
            tracker.update([BallCandidate((50, 50), 14)], i * 0.04)
        for i in range(20, 50):
            self.assertEqual(tracker.update([BallCandidate((68, 65), 11)], i * 0.04), [])
        self.assertEqual(len(tracker.confirmed), 1)

    def test_reset_and_backwards_time(self):
        tracker = AttachmentTracker()
        tracker.update([], 1)
        with self.assertRaises(ValueError):
            tracker.update([], 0)
        tracker.reset()
        self.assertEqual(tracker.update([], 0), [])

    def test_distinct_supported_peaks_can_confirm_touching_balls(self):
        tracker = AttachmentTracker()
        for i in range(22):
            tracker.update([BallCandidate((50, 50), 10)], i*.04)
        hits = []
        for i in range(22, 50):
            hits += tracker.update([BallCandidate((50, 50), 10, separable=True),
                                    BallCandidate((65, 50), 10, separable=True)], i*.04)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].ball_id, 2)

    def test_non_integer_frame_rate_and_intermittent_observations(self):
        tracker = AttachmentTracker()
        candidate = BallCandidate((50, 50), 10)
        fps = 24.99851199333373
        hits = []
        for i in range(0, 50, 2):
            if i == 6:
                continue
            hits += tracker.update([candidate], i / fps)
        self.assertEqual(len(hits), 1)


class ScoreKeeperTest(unittest.TestCase):
    def setUp(self):
        fixture = test_scoring.TargetScoringTest()
        fixture.setUp()
        self.target = fixture.target

    def test_accumulation_and_deduplication(self):
        keeper = ScoreKeeper()
        self.assertEqual(keeper.total, 0)
        for i, (point, score, total) in enumerate([
                ((99, 171), 20, 20), ((200, 120), 10, 30),
                ((92, 131), 80, 110), ((131, 148), 60, 170)], 1):
            ball = AttachedBall(i, point, 5, i)
            event = keeper.add(ball, self.target, i)
            self.assertEqual((event.score, event.total), (score, total))
            self.assertIsNone(keeper.add(ball, self.target, i + 0.1))
        keeper.reset()
        self.assertEqual(keeper.total, 0)
        self.assertEqual(keeper.events, [])
        self.assertEqual(keeper.session, 2)

    def test_no_target_and_outside_are_not_scored(self):
        keeper = ScoreKeeper()
        self.assertIsNone(keeper.add(AttachedBall(1, (120, 120), 5, 0), None, 1))
        self.assertIsNone(keeper.add(AttachedBall(2, (300, 300), 5, 0), self.target, 1))
        self.assertEqual(keeper.total, 0)


if __name__ == '__main__':
    unittest.main()
