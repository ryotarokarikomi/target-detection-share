"""的の一部しか写っていないときに，的の場所をおおまかに推定する．

ロボットを的の全体が写る所へ動かすのに使う．動く向きと距離がおおまかに分かればよく，
動いて見える部分が増えるほど，推定は正確になる．次の順に試す．
1. 的が全部写っていれば detect_target．
2. 中心が写っていれば，detector.locate_partial(白線の交点と，見えている角度だけで当てはめた外縁)．
3. 中心が画像の外にあるときなどは，外縁の弧と白線に円を当てる(_fit_arc)．
   外縁の弧は，色の付いた所の輪郭のうち，外側のすぐ近くに黒い縁があるもの．白線は中心を通るので，円の中心が白線の上に乗るように当てる．
   斜めから見ると的は楕円に写るが，弧が短いと楕円は決まらないので円にする(中心のずれはその分大きくなる)．
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .detector import (_ANGLE_BASIS, DARK_VALUE, HUE_RANGES, LINE_MIN_ANGLE, MAX_SIDE, REFERENCE_SIZE, _disk, color_masks,
                       detect_target, locate_partial)

# 外縁(色の端)の半径(cm)．外側の白い境目(pose.RING_RADII_CM の 26.5cm)の，画像で測った外縁との比 0.717 から．
# 外縁は黒い縁の影と見分けにくく，メジャーでははっきり測れなかったので，距離はおおまかな値になる
OUTER_RADIUS_CM = 37.0

# 外縁の弧(_fit_arc)を探すときの決まり．長さは画像の長い辺に対する割合
ARC_CLOSE = 0.03  # 白線と数字を埋めるために色の付いた所を閉じるカーネルの大きさ
ARC_DARK_DEPTH = 0.012  # 輪郭のすぐ外の黒い縁を探す深さ
ARC_MIN_POINTS = 40  # 外縁の弧に要る点の数
ARC_TOLERANCE = 0.01  # 円に乗っているとみなす半径方向のずれ(円の半径に対する割合)
ARC_MIN_SPAN = 25  # 外縁の弧が円の中心から見て広がっていなければならない角度(度)
ARC_INLIERS = 0.6  # 外縁の弧の点のうち，円に乗っていなければならない割合
# 円の外縁のすぐ内側の帯(半径のこの範囲．外側の輪)のうち，画像に入る所で的の色でなければならない割合．
# 白も数えると，白い壁の前の黄色い物と暗い棚の縁を外縁の弧とみなした
ARC_BAND = (0.8, 0.97)
ARC_FILL = 0.6
ARC_MAX_RADIUS = 3  # 円の半径の上限(画像の長い辺に対する倍率．まっすぐな縁を大きな円とみなさないように)
LINE_LENGTH = 0.12  # 白線とみなす線分の長さの下限
LINE_BAND = 0.015  # 白線の両脇の色を調べる距離
LINE_WEIGHT = 3.0  # 円を当てるときの，白線の条件1つの重み(外縁の弧の点1つに対する．点の数で割る前)
TRIALS = 200


@dataclass
class PartialEstimate:
    """推定した的の場所．座標は画像の画素で，中心は画像の外に出ることもある．"""

    center: tuple  # 的の中心 (x, y)
    radius: float  # 外縁の半径(画素．角度でならしたもの)
    method: str  # 求め方．whole(全部写っている)，center(中心が写っている)，arc(外縁の弧と白線)
    seen: float  # 外縁が見えている角度の割合(0〜1)．大きいほど確か
    target: object = None  # 全部写っているときの検出の結果(Target)

    def offset(self, shape):
        """画像の中心から的の中心へのずれ (dx, dy)(画素)．ロボットを動かす向き．"""
        h, w = shape[:2]
        return self.center[0] - w / 2, self.center[1] - h / 2

    def direction(self, camera_matrix):
        """カメラの正面から見た的の中心の向き (左右, 上下)(度)．右と上が正．camera_matrix は画像と同じ解像度で測ったもの．"""
        fx, fy, cx, cy = camera_matrix[0, 0], camera_matrix[1, 1], camera_matrix[0, 2], camera_matrix[1, 2]
        return float(np.degrees(np.arctan2(self.center[0] - cx, fx))), float(np.degrees(np.arctan2(cy - self.center[1], fy)))

    def distance(self, camera_matrix):
        """カメラから的までのおおよその距離(cm)．写った外縁の大きさから求める(斜めから見ると短めに出る)．"""
        focal = (camera_matrix[0, 0] + camera_matrix[1, 1]) / 2
        return float(focal * OUTER_RADIUS_CM / self.radius)


def estimate_partial(image, try_whole=True):
    """的の一部しか写っていない画像から，的の場所を推定する．見つからなければ None．

    try_whole が False なら，detect_target は試さない(すでに試して見つからなかったとき)．
    """
    target = detect_target(image) if try_whole else None
    if target is not None:
        radius = float(np.mean(target.outer_radius(np.arange(0, 360, 5))))
        return PartialEstimate(target.center, radius, "whole", 1.0, target)
    found = locate_partial(image)
    if found is not None:
        center, outer_coef, seen = found
        return PartialEstimate(center, float(np.mean(_ANGLE_BASIS @ outer_coef)), "center", seen)
    return _fit_arc(image)


def _fit_arc(image):
    """外縁の弧と白線に円を当てる．求まらなければ None．"""
    size = max(image.shape[:2])
    scale = min(1.0, MAX_SIDE / size)
    small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    side = max(h, w)
    masks = color_masks(small)
    colored = np.zeros((h, w), np.uint8)
    for name in HUE_RANGES:
        colored |= masks[name]
    if not colored.any():
        return None

    # 色の付いた所を閉じて白線と数字を埋め，いちばん大きい領域を的の見えている面とする
    face = cv2.morphologyEx(colored, cv2.MORPH_CLOSE, _disk(ARC_CLOSE * side))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(face)
    if n < 2:
        return None
    face = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    rim = _rim_points(face, small, side)
    if len(rim) < ARC_MIN_POINTS:
        return None
    lines = _white_lines(masks["white"] & face, colored, side)

    rng = np.random.default_rng(0)
    best, best_count = None, 0
    tol = lambda r: max(1.5, ARC_TOLERANCE * r)  # noqa: E731
    for i in range(TRIALS):
        if lines and i % 2:
            circle = _circle_on_line(rim[rng.choice(len(rim), 2, replace=False)], *lines[rng.integers(len(lines))])
        else:
            circle = _circle_through(rim[rng.choice(len(rim), 3, replace=False)])
        if circle is None or not 0 < circle[1] < ARC_MAX_RADIUS * side:
            continue
        count = np.count_nonzero(np.abs(np.hypot(*(rim - circle[0]).T) - circle[1]) < tol(circle[1]))
        if count > best_count:
            best, best_count = circle, count
    if best is None:
        return None
    # 乗っている点と，中心の近くを通る白線で当て直す
    for _ in range(3):
        on = rim[np.abs(np.hypot(*(rim - best[0]).T) - best[1]) < 2 * tol(best[1])]
        near = [line for line in lines if abs(line[1] @ (best[0] - line[0])) < 0.05 * best[1]]
        refit = _fit_circle(on, near)
        if refit is None:
            break
        best = refit
    center, radius = best
    if not 0 < radius < ARC_MAX_RADIUS * side:
        return None
    on = rim[np.abs(np.hypot(*(rim - center).T) - radius) < tol(radius)]
    if len(on) < ARC_MIN_POINTS or len(on) < ARC_INLIERS * len(rim):
        return None
    angle = np.degrees(np.arctan2(*(on - center).T[::-1])) % 360
    occupied = np.unique(angle.astype(int))
    span = 360 - np.diff(np.r_[occupied, occupied[0] + 360]).max() + 1
    if span < ARC_MIN_SPAN:
        return None
    # 外縁のすぐ内側の帯(外側の輪)で画像に入る所の大半は，的の色のはず
    ys, xs = np.mgrid[0:h:2, 0:w:2]
    distance = np.hypot(xs - center[0], ys - center[1]) / radius
    band = (distance >= ARC_BAND[0]) & (distance <= ARC_BAND[1])
    if np.count_nonzero(band) == 0 or np.count_nonzero(colored[ys, xs][band]) < ARC_FILL * np.count_nonzero(band):
        return None
    return PartialEstimate(tuple(float(v) / scale for v in center), float(radius) / scale, "arc", float(span) / 360)


def _rim_points(face, image, side):
    """面の輪郭のうち，画像の端に乗らず，外側のすぐ近くに黒い縁の暗い画素があるもの．"""
    h, w = face.shape
    contours, _ = cv2.findContours(face, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    margin = 3
    keep = (contour[:, 0] >= margin) & (contour[:, 1] >= margin) & (contour[:, 0] < w - margin) & (contour[:, 1] < h - margin)
    # 輪郭の外向きの向き:面の中の点から離れる向き(前後の点を結ぶ向きに垂直)
    tangent = np.roll(contour, -3, 0) - np.roll(contour, 3, 0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    normal /= np.maximum(np.hypot(*normal.T), 1e-9)[:, None]
    probe = np.round(contour + 2 * normal).astype(int)
    inside = face[np.clip(probe[:, 1], 0, h - 1), np.clip(probe[:, 0], 0, w - 1)] > 0
    normal[inside] *= -1
    value = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 2]
    dark = np.zeros(len(contour), bool)
    for depth in np.linspace(1, max(3, ARC_DARK_DEPTH * side), 5):
        p = np.round(contour + depth * normal).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
        dark |= ok & (value[np.clip(p[:, 1], 0, h - 1), np.clip(p[:, 0], 0, w - 1)] < DARK_VALUE)
    return contour[keep & dark]


def _white_lines(white, colored, side):
    """白線の候補 (直線上の点, 単位法線) の並び．長い白の線分のうち，両脇が的の色のもの．向きと位置が近いものは1本にまとめる．"""
    h, w = white.shape
    length = LINE_LENGTH * side
    found = cv2.HoughLinesP(white, 1, np.pi / 360, max(5, int(length / 2)), minLineLength=length, maxLineGap=length / 5)
    if found is None:
        return []
    band = LINE_BAND * side
    lines = []
    for x0, y0, x1, y1 in sorted(found.reshape(-1, 4), key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        ends = np.array([[x0, y0], [x1, y1]], float)
        d = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
        normal = np.array([-d[1], d[0]])
        if any(abs(normal @ n) > np.cos(np.deg2rad(LINE_MIN_ANGLE)) and abs((ends[0] - q) @ n) < 2 * band for q, n in lines):
            continue
        t = np.linspace(0.1, 0.9, 9)[:, None]
        points = ends[0] + t * (ends[1] - ends[0])
        both = np.ones(len(points), bool)
        for sign in (-1, 1):
            x, y = np.round(points + sign * band * normal).astype(int).T
            ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            both &= ok & (colored[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > 0)
        if np.count_nonzero(both) >= 0.6 * len(points):
            lines.append((ends.mean(0), normal))
    return lines


def _circle_through(points):
    """3 点を通る円 (中心, 半径)．"""
    (x1, y1), (x2, y2), (x3, y3) = points
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 ** 2 + y1 ** 2, x2 ** 2 + y2 ** 2, x3 ** 2 + y3 ** 2
    center = np.array([(s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d,
                       (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d])
    return center, float(np.hypot(*(points[0] - center)))


def _circle_on_line(points, point, normal):
    """中心が直線(point を通り法線が normal)の上にあり，2 点を通る円．"""
    a, b = points
    middle, chord = (a + b) / 2, b - a
    direction = np.array([normal[1], -normal[0]])
    denom = chord @ direction
    if abs(denom) < 1e-9:
        return None
    t = chord @ (middle - point) / denom
    center = point + t * direction
    return center, float(np.hypot(*(a - center)))


def _fit_circle(points, lines):
    """点に円を当てる(代数的な当て方)．白線があれば，円の中心がその上に乗る条件も重みを付けて加える．

    円 x^2 + y^2 + D x + E y + F = 0 の中心は (-D/2, -E/2) なので，中心が直線 n・c = n・q に乗る条件も D, E について線形になる．
    """
    if len(points) < 3:
        return None
    rows = [np.column_stack([points, np.ones(len(points))])]
    rhs = [-(points ** 2).sum(1)]
    weight = LINE_WEIGHT * np.sqrt(len(points))
    for q, n in lines:
        rows.append(weight * np.array([[-n[0] / 2, -n[1] / 2, 0.0]]))
        rhs.append(weight * np.array([n @ q]))
    a, b = np.vstack(rows), np.concatenate(rhs)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    center = np.array([-d / 2, -e / 2])
    r2 = center @ center - f
    if not np.isfinite(r2) or r2 <= 0:
        return None
    return center, float(np.sqrt(r2))
