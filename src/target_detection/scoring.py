"""Append-only score events, independent of image processing."""

import csv
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ScoreEvent:
    session: int
    throw: int
    ball_id: int
    timestamp: float
    x: float
    y: float
    score: int
    total: int


class ScoreKeeper:
    def __init__(self):
        self.session = 1
        self.events = []
        self._counted = set()

    @property
    def total(self):
        return self.events[-1].total if self.events else 0

    def add(self, ball, target, timestamp):
        """Score a confirmed ball once using the existing region_at API."""
        if target is None or ball.ball_id in self._counted:
            return None
        region = target.region_at(*ball.center)
        if region is None:
            return None
        event = ScoreEvent(self.session, len(self.events) + 1, ball.ball_id,
                           float(timestamp), *map(float, ball.center),
                           region[2], self.total + region[2])
        self.events.append(event)
        self._counted.add(ball.ball_id)
        return event

    def reset(self):
        """Start a new session; callers also reset the ball tracker."""
        self.session += 1
        self.events.clear()
        self._counted.clear()


class EventWriter:
    """Stream events to CSV, preserving earlier sessions after a reset."""
    def __init__(self, path):
        self.file = open(path, 'w', newline='', encoding='utf-8-sig')
        self.writer = csv.DictWriter(self.file, fieldnames=list(ScoreEvent.__dataclass_fields__))
        self.writer.writeheader()
        self.file.flush()

    def write(self, event):
        self.writer.writerow(asdict(event))
        self.file.flush()

    def close(self):
        self.file.close()
