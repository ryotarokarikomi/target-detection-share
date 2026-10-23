"""仮想の的．付いたボールを，正面から見た理想の的の上にためていく．

位置は，外縁を 1 とした半径と，区画 0 の始まりの白線から時計回りの角度(度)で持つ．正面図では区画 0 の始まりを真上に描く．
画像の座標ではなく的に対する位置なので，カメラが斜めでも，動いても，的を一時的に見失っても変わらない．
角度は白線と白線の間を 45° ずつに，半径は中心の円・輪の境目・外縁を layout の値に合わせて伸び縮みさせる
(斜めから見て楕円に写った的でも，正面の円の上の点になる)．
"""

from dataclasses import dataclass

import numpy as np

from . import layout
from .detector import _ellipse_rho


@dataclass(frozen=True)
class Hit:
    """仮想の的に置いたボール．"""

    ball_id: int
    throw: int  # 何投目か(scoring.ScoreEvent.throw)
    timestamp: float
    angle: float  # 区画 0 の始まりの白線から時計回りの角度(度)
    radius: float  # 外縁を 1 とした中心からの距離
    ring: int  # 0 が中心の円(100点)
    sector: int | None  # 中心の円では None
    score: int

    @property
    def point(self):
        """外縁を半径 1 とした正面図の座標 (x 右, y 下)．区画 0 の始まりが真上．"""
        t = np.deg2rad(self.angle)
        return self.radius * np.sin(t), -self.radius * np.cos(t)


def to_board(target, x, y):
    """画素 (x, y) を，仮想の的の (角度, 半径) に直す．"""
    dx, dy = x - target.center[0], y - target.center[1]
    distance = float(np.hypot(dx, dy))
    if distance == 0:
        return 0.0, 0.0
    a = np.rad2deg(np.arctan2(dy, dx)) % 360

    lines = target.line_angles
    i = (np.searchsorted(lines, a, side="right") - 1) % layout.NUM_SECTORS
    span = (lines[(i + 1) % layout.NUM_SECTORS] - lines[i]) % 360
    sector = (i - target.sector_offset) % layout.NUM_SECTORS
    angle = (sector + (a - lines[i]) % 360 / span) * 360 / layout.NUM_SECTORS

    # 中心の円の中は楕円の大きさに対する割合で，外は境目の間を直線で結んで伸び縮みさせる
    rho = float(_ellipse_rho(target.center_ellipse, np.array([[x, y]], float))[0])
    if rho < 1:
        return float(angle), layout.DISC_EDGE * rho
    edges = [float(np.ravel(target.edge_radius(ring, a))[0]) for ring in range(1, len(target.edge_coefs) + 1)]
    radius = np.interp(distance, [distance / rho] + edges, (layout.DISC_EDGE,) + layout.RING_EDGES)
    return float(angle), float(radius)


class VirtualBoard:
    """仮想の的．点を付けたボールを Hit としてためる．ファイルには残さない．"""

    def __init__(self):
        self.hits = []

    def add(self, event, target):
        """点を付けたボール(scoring.ScoreEvent)を，そのときの的(Target)で仮想の的に置き，Hit を返す．"""
        angle, radius = to_board(target, event.x, event.y)
        ring, sector, score = target.region_at(event.x, event.y)
        hit = Hit(event.ball_id, event.throw, event.timestamp, angle, radius, ring, sector, score)
        self.hits.append(hit)
        return hit

    def clear(self):
        self.hits.clear()
