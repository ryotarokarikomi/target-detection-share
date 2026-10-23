"""検出結果を画像に描く．"""

import cv2
import numpy as np

from . import layout

OUTLINE_COLOR = (255, 0, 255)
LINE_COLOR = (0, 0, 0)
TEXT_COLOR = (0, 0, 0)


def draw_target(image, target):
    """検出した的の外縁・輪・白線と，各区画の点数を描いた画像を返す．"""
    out = image.copy()
    # 1280×720 で，線は 1px(外縁は 2px)，数字は太さ 2px になる大きさ
    size = max(image.shape[:2])
    thickness = max(1, round(size / 1000))
    text_thickness = max(1, round(size / 700))
    num_rings = len(target.edge_coefs)

    angle = np.linspace(0, 360, 360, endpoint=False)
    for ring in range(1, num_rings + 1):
        points = target.point_at(angle, target.edge_radius(ring, angle))
        color = OUTLINE_COLOR if ring == num_rings else LINE_COLOR
        width = thickness + 1 if ring == num_rings else thickness
        cv2.polylines(out, [points.round().astype(np.int32)], True, color, width, cv2.LINE_AA)
    cv2.ellipse(out, target.center_ellipse, LINE_COLOR, thickness, cv2.LINE_AA)

    disc_radius = max(target.center_ellipse[1]) / 2
    for a in target.line_angles:
        start = target.point_at(a, disc_radius)
        end = target.point_at(a, target.outer_radius(a)[0])
        cv2.line(out, _int(start), _int(end), LINE_COLOR, thickness, cv2.LINE_AA)

    # 各区画の中央に点数を書く
    font_scale = size / 1800
    lines = np.r_[target.line_angles, target.line_angles[0] + 360]
    for ring in range(1, num_rings + 1):
        for i in range(layout.NUM_SECTORS):
            a = (lines[i] + lines[i + 1]) / 2 % 360
            inner = disc_radius if ring == 1 else target.edge_radius(ring - 1, a)[0]
            outer = target.edge_radius(ring, a)[0]
            x, y = _int(target.point_at(a, (inner + outer) / 2))
            _, _, score = target.region_at(x, y)
            _put_center_text(out, str(score), (x, y), font_scale, text_thickness)
    center = _int(target.center)
    _put_center_text(out, str(layout.CENTER_SCORE), center, font_scale, text_thickness)
    return out


def draw_pose(image, pose, camera_matrix, distortion, axis_cm=15.0):
    """的の中心に的の座標軸(x 赤・y 緑・z 青，長さ axis_cm)を描き，画面の左下にカメラの位置と向きを書く．"""
    size = max(image.shape[:2])
    thickness = max(1, round(size / 500))
    cv2.drawFrameAxes(image, camera_matrix, distortion, pose.rvec, pose.tvec, axis_cm, thickness)
    x, y, z = pose.position
    lines = [
        f"camera x {x:+.0f}  y {y:+.0f}  z {z:+.0f} cm",
        f"distance {pose.distance:.0f} cm  angle {pose.viewing_angle:.0f} deg",
        f"azimuth {pose.azimuth:+.0f} deg  elevation {pose.elevation:+.0f} deg",
    ]
    _put_lines(image, lines)
    return image


PARTIAL_COLOR = (0, 140, 255)


def draw_partial(image, estimate, camera_matrix=None):
    """的の一部しか写っていないときの推定(partial.PartialEstimate)を描く．

    推定した外縁の円と，画像の中心から的の中心へ向かう矢印を描き，左下に向き・距離・外縁が見えている割合を書く．
    向きと距離は camera_matrix(画像と同じ解像度で測ったもの)があるときだけ．
    """
    size = max(image.shape[:2])
    h, w = image.shape[:2]
    thickness = max(1, round(size / 500))
    center = _int(estimate.center)
    cv2.circle(image, center, int(estimate.radius), PARTIAL_COLOR, thickness + 1, cv2.LINE_AA)
    # 矢印は画像の中に収まるよう，画像の中心から的の中心への向きに，短い辺の 0.35 倍の長さで描く
    middle = np.array([w / 2, h / 2])
    d = np.subtract(estimate.center, middle)
    if np.hypot(*d) > 1:
        end = middle + d / np.hypot(*d) * min(np.hypot(*d), 0.35 * min(h, w))
        cv2.arrowedLine(image, _int(middle), _int(end), PARTIAL_COLOR, 2 * thickness + 1, cv2.LINE_AA, tipLength=0.2)
    lines = [f"partial ({estimate.method})  seen {estimate.seen:.0%}"]
    if camera_matrix is not None:
        horizontal, vertical = estimate.direction(camera_matrix)
        lines.append(f"direction {horizontal:+.0f} deg right, {vertical:+.0f} deg up")
        lines.append(f"distance ~{estimate.distance(camera_matrix):.0f} cm")
    _put_lines(image, lines)
    return image


def _put_lines(image, lines):
    """画面の左下に，暗くした帯の上に白い文字を何行か書く(OpenCV の文字は日本語を描けないので英語)．"""
    scale = max(image.shape[:2]) / 1280
    font, font_scale, text_thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, max(1, round(2 * scale))
    step = int(30 * scale)
    top = image.shape[0] - step * len(lines) - int(10 * scale)
    width = max(cv2.getTextSize(t, font, font_scale, text_thickness)[0][0] for t in lines) + int(20 * scale)
    image[top:, :width] = (0.4 * image[top:, :width]).astype(np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(image, text, (int(10 * scale), top + step * (i + 1) - int(8 * scale)), font, font_scale,
                    (255, 255, 255), text_thickness, cv2.LINE_AA)


def _int(point):
    return round(float(point[0])), round(float(point[1]))


def _put_center_text(image, text, center, scale, thickness):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    origin = (center[0] - w // 2, center[1] + h // 2)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, TEXT_COLOR, thickness, cv2.LINE_AA)


BOARD_VIEW_RINGS = ((70, 70, 70), (95, 95, 95), (120, 120, 120))  # 輪 3, 2, 1 の地の色(正面図は点数の区画だけを見せる)
DISC_VIEW_COLOR = (150, 90, 200)
HIT_COLOR = (189, 224, 101)
LATEST_HIT_COLOR = (60, 200, 255)
HIT_RADIUS = 0.06  # 外縁を 1 としたボールの半径(正面図で見やすい大きさ．実際の大きさではない)


def draw_virtual_board(hits, size=240):
    """仮想の的(virtual_board.Hit の一覧)の正面図を，size×size の画像で返す．区画 0 の始まりを真上に描く．

    輪の境目は layout の値で描き，ボールを点で載せる．最後のボールは色を変え，何投目かを書く．
    """
    image = np.full((size, size, 3), 25, np.uint8)
    middle = size / 2
    radius = 0.44 * size
    thickness = max(1, round(size / 200))

    def at(r, angle):
        t = np.deg2rad(angle)
        return _int((middle + r * radius * np.sin(t), middle - r * radius * np.cos(t)))

    c = _int((middle, middle))
    cv2.circle(image, c, round(1.04 * radius), (10, 10, 10), -1, cv2.LINE_AA)
    for edge, color in zip(layout.RING_EDGES[::-1], BOARD_VIEW_RINGS):
        cv2.circle(image, c, round(edge * radius), color, -1, cv2.LINE_AA)
        cv2.circle(image, c, round(edge * radius), (235, 235, 235), thickness, cv2.LINE_AA)
    for k in range(layout.NUM_SECTORS):
        a = k * 360 / layout.NUM_SECTORS
        cv2.line(image, at(layout.DISC_EDGE, a), at(1, a), (235, 235, 235), thickness, cv2.LINE_AA)
    cv2.circle(image, c, round(layout.DISC_EDGE * radius), DISC_VIEW_COLOR, -1, cv2.LINE_AA)

    font_scale = size / 700
    edges = (layout.DISC_EDGE,) + layout.RING_EDGES
    for ring in range(1, len(layout.RING_EDGES) + 1):
        for k in range(layout.NUM_SECTORS):
            p = at((edges[ring - 1] + edges[ring]) / 2, (k + 0.5) * 360 / layout.NUM_SECTORS)
            _put_view_text(image, str(layout.score_of(ring, k)), p, font_scale, (200, 200, 200), 1)

    ball = max(3, round(HIT_RADIUS * radius))
    for i, hit in enumerate(hits):
        x, y = hit.point
        p = _int((middle + x * radius, middle + y * radius))
        latest = i == len(hits) - 1
        cv2.circle(image, p, ball, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(image, p, ball - 1, LATEST_HIT_COLOR if latest else HIT_COLOR, -1, cv2.LINE_AA)
        if latest:
            _put_view_text(image, str(hit.throw), (p[0], p[1] - 2 * ball), size / 500, LATEST_HIT_COLOR, 2)
    return image


def _put_view_text(image, text, center, scale, color, thickness):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    origin = (center[0] - w // 2, center[1] + h // 2)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
