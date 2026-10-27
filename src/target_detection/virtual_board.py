"""仮想の的．付いたボールを，正面から見た理想の的の上にためていく．

位置は，外縁を 1 とした半径と，真上の白線(区画 0 が始まる白線のうち画像の上を向いたもの．top_line)から時計回りの角度(度)で持つ．
正面図ではこの白線を真上に描く．
画像の座標ではなく的に対する位置なので，カメラが斜めでも，動いても，的を一時的に見失っても変わらない．
角度は白線と白線の間を 45° ずつに，半径は中心の円・輪の境目・外縁を layout の値に合わせて伸び縮みさせる
(斜めから見て楕円に写った的でも，正面の円の上の点になる)．
"""

from dataclasses import dataclass

import numpy as np

from . import layout
from .detector import FOURIER_ORDER, _ellipse_rho, _fourier_basis


@dataclass(frozen=True)
class Hit:
    """仮想の的に置いたボール．"""

    ball_id: int
    throw: int  # 何投目か(scoring.ScoreEvent.throw)
    timestamp: float
    angle: float  # 真上の白線(top_line)から時計回りの角度(度)
    radius: float  # 外縁を 1 とした中心からの距離
    ring: int  # 0 が中心の円(100点)
    sector: int | None  # 中心の円では None
    score: int
    size: float = 0.0  # ボールの半径(その向きの外縁までの距離を 1 とした割合)

    @property
    def point(self):
        """外縁を半径 1 とした正面図の座標 (x 右, y 下)．区画 0 の始まりが真上．"""
        t = np.deg2rad(self.angle)
        return self.radius * np.sin(t), -self.radius * np.cos(t)


def top_line(target):
    """区画 0 が始まる白線の番号のうち，画像の上で上を向いているもの(y が小さい向き)．

    点数は 4 区画ごとに同じ並びなので，target.sector_offset は 180° 離れた2本のどちらにもなりうる．
    カメラが動いて的の傾きが変わると入れ替わり，ためたボールを 180° 反対に戻してしまうので，
    pose.correspondences と同じく，上を向いているほうを真上とする(カメラは大きく横に傾けない)．
    """
    n = layout.NUM_SECTORS
    candidates = [target.sector_offset, (target.sector_offset + n // 2) % n]
    return min(candidates, key=lambda k: np.sin(np.deg2rad(target.line_angles[k])))


def to_board(target, x, y):
    """画素 (x, y) を，仮想の的の (角度, 半径) に直す．x, y が配列なら，まとめて直した配列を返す．"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    scalar = x.ndim == 0
    x, y = np.atleast_1d(x), np.atleast_1d(y)
    dx, dy = x - target.center[0], y - target.center[1]
    distance = np.hypot(dx, dy)
    a = np.rad2deg(np.arctan2(dy, dx)) % 360

    n = layout.NUM_SECTORS
    lines = target.line_angles
    i = (np.searchsorted(lines, a, side="right") - 1) % n
    span = (lines[(i + 1) % n] - lines[i]) % 360
    sector = (i - top_line(target)) % n
    angle = (sector + (a - lines[i]) % 360 / span) * 360 / n

    # 中心の円の中は楕円の大きさに対する割合で，外は境目の間を直線で結んで伸び縮みさせる(np.interp と同じく，外縁の外は 1)
    rho = _ellipse_rho(target.center_ellipse, np.stack([x, y], 1))
    knots = np.column_stack([distance / np.maximum(rho, 1e-9),
                             _fourier_basis(np.deg2rad(a), FOURIER_ORDER) @ target.edge_coefs.T])
    values = (layout.DISC_EDGE,) + layout.RING_EDGES
    radius = np.full(len(x), values[-1])
    for k in reversed(range(len(values) - 1)):  # 内側の区間ほど後で上書きする
        inside = distance < knots[:, k + 1]
        f = np.clip((distance - knots[:, k]) / np.maximum(knots[:, k + 1] - knots[:, k], 1e-9), 0, 1)
        radius[inside] = (values[k] + f * (values[k + 1] - values[k]))[inside]
    radius = np.where(rho < 1, layout.DISC_EDGE * rho, radius)
    angle, radius = np.where(distance == 0, 0.0, angle), np.where(distance == 0, 0.0, radius)
    return (float(angle[0]), float(radius[0])) if scalar else (angle, radius)


def from_board(target, angle, radius):
    """仮想の的の (角度, 半径) を，今の的(Target)の画素 (x, y) に戻す(to_board の逆)．配列なら，まとめて戻した配列を返す．"""
    angle, radius = np.asarray(angle, float), np.asarray(radius, float)
    scalar = angle.ndim == 0
    angle, radius = np.atleast_1d(angle), np.atleast_1d(radius)
    n = layout.NUM_SECTORS
    sector, f = np.divmod(angle / (360 / n), 1)
    lines = target.line_angles
    i = (sector.astype(int) + top_line(target)) % n
    a = (lines[i] + f * ((lines[(i + 1) % n] - lines[i]) % 360)) % 360
    t = np.deg2rad(a)
    center, direction = np.asarray(target.center, float), np.stack([np.cos(t), np.sin(t)], 1)
    # その向きの上で，to_board の半径が radius になる距離を二分法で探す(to_board の半径は距離について増えていく)
    low, high = np.zeros(len(a)), 2 * (_fourier_basis(t, FOURIER_ORDER) @ target.edge_coefs[-1])
    for _ in range(40):
        middle = (low + high) / 2
        points = center + middle[:, None] * direction
        below = to_board(target, points[:, 0], points[:, 1])[1] < radius
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    x, y = (center + ((low + high) / 2)[:, None] * direction).T
    return (float(x[0]), float(y[0])) if scalar else (x, y)


def _image_angle(target, x, y):
    return np.rad2deg(np.arctan2(y - target.center[1], x - target.center[0])) % 360


class VirtualBoard:
    """仮想の的．点を付けたボールを Hit としてためる．ファイルには残さない．"""

    def __init__(self):
        self.hits = []

    def add(self, event, target, ball_radius=0.0):
        """点を付けたボール(scoring.ScoreEvent)を，そのときの的(Target)で仮想の的に置き，Hit を返す．

        ball_radius はボールの画素の半径．的が動いたあとに，今の画像でのボールの大きさを求めるのに使う．
        """
        angle, radius = to_board(target, event.x, event.y)
        ring, sector, score = target.region_at(event.x, event.y)
        outer = float(np.ravel(target.outer_radius(_image_angle(target, event.x, event.y)))[0])
        hit = Hit(event.ball_id, event.throw, event.timestamp, angle, radius, ring, sector, score, ball_radius / outer)
        self.hits.append(hit)
        return hit

    def clear(self):
        self.hits.clear()

    def balls_in_image(self, target):
        """ためたボールを，今の的(Target)の画素の (ball_id, (x, y), 半径) の一覧にして返す．"""
        if not self.hits:
            return []
        xs, ys = from_board(target, [h.angle for h in self.hits], [h.radius for h in self.hits])
        outer = target.outer_radius(_image_angle(target, xs, ys))
        return [(h.ball_id, (float(x), float(y)), h.size * float(r)) for h, x, y, r in zip(self.hits, xs, ys, outer)]
