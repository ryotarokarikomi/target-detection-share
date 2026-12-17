"""Persistent ball tracking and board-relative attachment confirmation.

Attachment is an image-based proxy: a round object must remain at the same
board-relative location and size for a measured duration. Confirmed IDs remain
reserved until reset, including during occlusion or target detection loss.
"""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .balls import BallCandidate, detect_balls


@dataclass(frozen=True)
class AttachedBall:
    ball_id: int
    center: tuple
    radius: float
    first_seen: float


@dataclass
class _Track:
    anchor: np.ndarray
    radius: float
    first_seen: float
    last_seen: float
    samples: list = field(default_factory=list)
    analyses: int = 1  # how many times the candidates were looked at since first_seen


# 確認中のボールの半径がこの割合(小さいほうの半径に対して)より大きく変わったら，確認の時間をやり直す
RADIUS_JUMP = 0.6


# 大きい円が，小さい円をこの倍率まで広げた円の中に収まり，半径が小さい円の CONTAIN_MAX 倍までなら，
# 同じ球の陰とつながった円とみなす(AttachmentTracker.update)
CONTAIN_SLACK = 1.15
CONTAIN_MAX = 2.5


def _contains(p, r, q, s):
    """2つの円 (p, r)・(q, s) の大きいほうが，小さいほうをほぼ含むか(半径の違いが大きすぎるものは除く)．"""
    small, large = sorted((r, s))
    if large > CONTAIN_MAX * small:
        return False
    return np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)) + small <= CONTAIN_SLACK * large


class AttachmentTracker:
    """Image-independent persistence filter, in registered board pixels."""
    def __init__(self, confirm_seconds=0.6, max_gap=0.18):
        if confirm_seconds <= 0 or max_gap <= 0:
            raise ValueError('Confirmation duration and maximum gap must be positive')
        self.confirm_seconds = confirm_seconds
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.pending = []
        self.confirmed = []
        self._next_id = 1
        self._time = None

    def missing(self, timestamp):
        # A missing board must never count as evidence of continued attachment.
        self.pending.clear()
        self._time = timestamp

    def update(self, candidates, timestamp):
        if self._time is not None and timestamp < self._time:
            raise ValueError('Timestamps must be monotonic; reset after seeking')
        self._time = timestamp
        self.pending = [t for t in self.pending if timestamp - t.last_seen <= self.max_gap]
        for track in self.pending:
            track.analyses += 1
        used = set()
        newly_attached = []
        # Deterministic order, but no coordinates/scores specific to a video.
        for candidate in sorted(candidates, key=lambda c: c.edge_support, reverse=True):
            point, radius = np.asarray(candidate.center), candidate.radius
            if any(np.linalg.norm(point - b.center) <
                   (0.65 * max(radius, b.radius) if candidate.separable else radius + b.radius)
                   for b in self.confirmed):
                continue
            matches = [(np.linalg.norm(point - t.anchor), i, t)
                       for i, t in enumerate(self.pending) if i not in used
                       and np.linalg.norm(point - t.anchor) < 0.8 * max(radius, t.radius)]
            if matches:
                distance, index, track = min(matches, key=lambda m: m[0])
                # 小さいボールは輪郭の1〜2画素の違いで半径が数割変わる．相対差だけで確認時間を
                # リセットすると，遠くで止まっていてもいつまでも確定できないので，画素の誤差も許す．
                # 遠いボールは，影とつながった大きな円(半径が約 1.5 倍)とボールだけの円を行き来するので，
                # 中心が動かなければ，小さいほうの半径の RADIUS_JUMP 倍までの違いではやり直さない．
                # 同じ色の区画に付いた同じ色の球は，陰とつながった倍ほどの円とボールだけの円を行き来した．
                # 大きい円が小さい円をほぼ含むなら同じ球とみなし，やり直さずに小さいほうの円を使う．
                if _contains(point, radius, track.anchor, track.radius):
                    if radius < track.radius:
                        track.anchor, track.radius = point.copy(), radius
                    point, radius = track.anchor, track.radius
                elif distance > 0.45 * track.radius or abs(radius - track.radius) > max(2.5, RADIUS_JUMP * min(radius, track.radius)):
                    track.anchor, track.radius = point.copy(), radius
                    track.first_seen, track.samples, track.analyses = timestamp, [], 1
            else:
                track = _Track(point.copy(), radius, timestamp, timestamp)
                self.pending.append(track)
                index = len(self.pending) - 1
            used.add(index)
            track.last_seen = timestamp
            track.samples.append((timestamp, point, radius))
            duration = timestamp - track.first_seen
            if duration + 1e-8 < self.confirm_seconds or len(track.samples) < 8:
                continue
            # Sparse sightings separated by gaps do not prove continuous presence. Counted per
            # analysis, not per second: a slow computer looks less often but sees it every time.
            coverage = len(track.samples) / track.analyses
            if coverage + 1e-3 < 0.8:
                continue
            center = tuple(np.median([s[1] for s in track.samples], axis=0))
            ball = AttachedBall(self._next_id, center,
                                float(np.median([s[2] for s in track.samples])), track.first_seen)
            self._next_id += 1
            self.confirmed.append(ball)
            newly_attached.append(ball)
        self.pending = [t for t in self.pending
                        if not any(np.linalg.norm(t.anchor - b.center) < b.radius
                                   for b in self.confirmed)]
        return newly_attached


class BallTracker:
    """Propose balls, align to the first board, confirm, and return image pixels.

    No clean-board image is needed. Strong appearance evidence bootstraps balls
    already visible at startup. Subsequent arrivals can also be supported by
    registered colour changes relative to the first observed image.
    """
    def __init__(self, confirm_seconds=0.6, *, use_change=True, use_appearance=True,
                 analysis_interval=0.075):
        self.attachments = AttachmentTracker(confirm_seconds)
        self.use_change = use_change
        self.use_appearance = use_appearance
        self.analysis_interval = analysis_interval
        self.reset()

    def reset(self):
        self.attachments.reset()
        self.reference = None
        self.status = 'waiting'
        self.candidates = []
        self.last_matrix = None
        self.timestamp = 0.0
        self._last_analysis = float('-inf')

    def _initialize(self, frame, target):
        x, y, w, h = target.bounding_box()
        pad = round(0.04 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
        self.rect = (x0, y0, x1, y1)
        crop = frame[y0:y1, x0:x1]
        self.reference = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB), (3, 3), 0)
        small = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (256, 256))
        self.reference_gray = small.astype(np.float32) / 255
        self.scale = np.array([256 / crop.shape[1], 256 / crop.shape[0]])
        mask = np.zeros(crop.shape[:2], np.uint8)
        outline = np.rint(target.outline() - [x0, y0]).astype(np.int32)
        cv2.fillPoly(mask, [outline], 255)
        self.mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        self.warp = np.eye(2, 3, dtype=np.float32)

    def _align(self, frame):
        x0, y0, x1, y1 = self.rect
        crop = frame[y0:y1, x0:x1]
        if crop.shape[:2] != self.reference.shape[:2]:
            return None
        gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (256, 256))
        try:
            correlation, warp = cv2.findTransformECC(
                self.reference_gray, gray.astype(np.float32) / 255,
                self.warp.copy(), cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 1e-3), self.mask, 5)
        except cv2.error:
            return None
        if correlation < 0.85 or not np.isfinite(warp).all():
            return None
        self.warp = warp
        matrix = warp.astype(float).copy()
        matrix[:, :2] = matrix[:, :2] * self.scale[None, :] / self.scale[:, None]
        matrix[:, 2] /= self.scale
        lab = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB), (3, 3), 0)
        registered = cv2.warpAffine(lab, matrix, (crop.shape[1], crop.shape[0]),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        change = cv2.bitwise_not(cv2.inRange(cv2.absdiff(self.reference, registered),
                                           (0, 0, 0), (25, 25, 25)))
        # Registration/blur residuals along printed strokes are thin; a newly
        # attached ball changes a filled patch, not just a text outline.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        change = cv2.morphologyEx(change.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
        return matrix, change

    def _to_image(self, ball):
        matrix = self.last_matrix
        x0, y0, _, _ = self.rect
        center = matrix[:, :2] @ ball.center + matrix[:, 2] + [x0, y0]
        radius = ball.radius * np.sqrt(abs(np.linalg.det(matrix[:, :2])))
        return replace(ball, center=tuple(center), radius=float(radius))

    @property
    def confirmed(self):
        return [self._to_image(b) for b in self.attachments.confirmed] if self.last_matrix is not None else []

    @property
    def pending(self):
        if self.last_matrix is None:
            return []
        return [self._to_image(AttachedBall(0, tuple(t.anchor), t.radius, t.first_seen))
                for t in self.attachments.pending]

    def update(self, frame, target, timestamp):
        self.timestamp = timestamp
        self.candidates = []
        if target is None:
            self.status = 'no_target'
            self.attachments.missing(timestamp)
            return []
        # Board tracking/display still run every frame. Ball appearance is
        # sampled at <=13.3Hz to leave time for display and recording at 25fps.
        # Confirmation uses source timestamps, never the number of video frames.
        if self.status == 'tracking' and timestamp - self._last_analysis < self.analysis_interval:
            return []
        self._last_analysis = timestamp
        if self.reference is None:
            self._initialize(frame, target)
        aligned = self._align(frame)
        if aligned is None:
            self.status = 'unaligned'
            self.attachments.missing(timestamp)
            return []
        matrix, changed = aligned
        self.last_matrix = matrix
        inverse = cv2.invertAffineTransform(matrix)
        x0, y0, _, _ = self.rect
        scale = np.sqrt(abs(np.linalg.det(matrix[:, :2])))
        accepted = []
        for candidate in detect_balls(frame, target):
            point = inverse[:, :2] @ (np.array(candidate.center) - [x0, y0]) + inverse[:, 2]
            radius = candidate.radius / scale
            px, py = np.rint(point).astype(int)
            rr = max(2, round(radius * 0.7))
            y, x = np.ogrid[-rr:rr + 1, -rr:rr + 1]
            patch = changed[max(0, py - rr):py + rr + 1, max(0, px - rr):px + rr + 1]
            change_fraction = (float(patch[x * x + y * y <= rr * rr].mean())
                               if patch.shape == (2 * rr + 1, 2 * rr + 1) else 0.0)
            appearance = (candidate.brightness >= 0.78 and candidate.contrast >= 45
                          and candidate.edge_support >= 0.55 and candidate.center_lift > 20)
            foreground = change_fraction >= 0.3 and candidate.edge_support >= 0.5
            if (not self.use_appearance and not self.use_change
                    or self.use_appearance and appearance
                    or self.use_change and foreground):
                accepted.append(replace(candidate, center=tuple(point), radius=float(radius)))
                self.candidates.append(candidate)
        self.status = 'tracking'
        return [self._to_image(b) for b in self.attachments.update(accepted, timestamp)]
