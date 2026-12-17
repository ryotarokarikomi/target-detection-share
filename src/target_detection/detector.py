"""画像から的の位置と点数の配置を求める．

処理の流れ:
1. ゆるい範囲で的の5色(赤・ピンク・黄・緑・青)を HSV で取り出し，周りを4色に囲まれたピンクの円(100点)を探す．
   これは大まかな中心で，色の範囲を決め直すのと，網を選ぶのに使う．
   ボールなどで見つからなければ，色の領域に当てた大まかな楕円の中に仮の円を置く．
2. 中心の円のすぐ外に写っている色から，その画像での色の範囲(彩度と白の明るさの下限)を決め直す．
   照明やカメラによって色の濃さや明るさが大きく変わるため．
   決め直した範囲で色を取り出し，いちばん大きい領域に楕円を当てる(大まかな大きさ)．
3. 白線と境目の白い円がつながった網から，ハフ変換で白線の直線を探し，その交点を的の中心とする．
   中心にボールが集まって中心の円が隠れても，白線は外側が見えているので交点はずれない．
   斜めから見ても白線は直線のまま中心を通るので，ピンクの円に当てた楕円の中心より正しい．
   直線が3本そろわなければ，ピンクの円の中心を使う．
4. 中心から放射状に見て，角度ごとに外縁までの距離を求め，低次のフーリエ級数で当てはめる．
   斜めから見たときのゆがみや，布の的のたわみも，この当てはめで吸収する．
5. 区画を分ける8本の白線の角度を画像から直接求める．
6. 輪の境目の白い円も，角度ごとに位置を求めて同じように当てはめる．
7. 内側の輪の色の並びから，どの区画が何点かを決める．

角度は画像の座標(y が下向き)で atan2(dy, dx) を度にしたもので，0〜360 の範囲をとる．
画面上では 0 が右，90 が下，270 が上で，値が増えると時計回りになる．
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import layout

# 的の各色の色相の範囲 (下限, 上限) の並び．OpenCV の色相は 0〜180．
# 色相は 180 で 0 に戻るので，赤は両端に分ける．ピンク(色相 170〜174)と赤(178〜3)は 176 で分ける．
HUE_RANGES = {
    "red": ((0, 8), (177, 180)),
    "magenta": ((160, 176),),
    "yellow": ((12, 30),),
    "green": ((35, 85),),
    "blue": ((100, 130),),
}
RING1_COLOR_NAMES = ("red", "yellow", "green", "blue")  # 中心の円のすぐ外の輪にある色
# 彩度の下限のうち，最も低い値．暗く色の薄いカメラ(Anker PowerConf C200，室内)でも取れるようにした．
# 実際の下限は，画像ごとに的に写っている色の彩度の中央値の SATURATION_RATIO 倍にする(この値より下げない)．
# 固定の値にしないのは，サンプル写真では机の木の色(彩度 100〜160)が，カメラでは的の黄(彩度 117〜175)と重なるため．
MIN_SATURATION = {"red": 80, "magenta": 70, "yellow": 70, "green": 50, "blue": 50}
SATURATION_RATIO = 0.7
MIN_VALUE = 50
# 白は，彩度が WHITE_MAX_SAT 以下で，明るさが的の白の中央値の WHITE_VALUE_RATIO 倍(MIN_WHITE_VALUE より下げない)以上
WHITE_MAX_SAT = 70
WHITE_VALUE_RATIO = 0.75
MIN_WHITE_VALUE = 100
# 的の外縁の黒い縁．明るさ DARK_VALUE 未満の画素が DARK_PIXELS 続いたら，外縁を探すのをそこで止める．
# 縁の明るさは 16〜51 ほど，的の色の部分は暗いほうから1割でも 91 以上だった．
# 縁がないと，白い壁の前では縁を越えて壁を白線の続きとみなし，画像の端まで進んでしまった
DARK_VALUE = 65
DARK_PIXELS = 4
# 検出した外縁のすぐ外(外縁の平均の半径に対するこの範囲)に，暗い画素がある角度が RIM_MIN より少なければ，的とみなさない．
# 人が的の前にいるとき，顔を的とみなしたり外縁が体に沿って崩れたりしたものは 0.41〜0.88，正しいものは 0.92 以上だった
RIM_DEPTH = (-0.01, 0.06)
RIM_MIN = 0.9
# 中心の円の候補は，その半径のこの倍率の間の輪に，的の色が並んでいるかを調べる
DISC_CHECK = (1.5, 2.1)

# 画素数で決めた値(カーネルの大きさなど)は，長い辺がこの大きさの画像に合わせてある．
# ほかの大きさの画像では，長い辺に比例させて使う．
REFERENCE_SIZE = 1440
MAX_SIDE = 800  # 速くするため，長い辺がこれより大きい画像は縮小してから処理する
BOARD_SHRINK = 3  # 的の大まかな位置は，この分の1に縮めた画像で求める

NUM_ANGLES = 720  # 外縁を測る角度の数(0.5° ごと)
FOURIER_ORDER = 3  # 外縁や輪の境目の当てはめに使うフーリエ級数の次数
# 的の一部が画像の外に出ているとき(locate_partial)の外縁の当てはめ．外縁を測れた角度の割合が PARTIAL_SEEN 以上なら 3 次のフーリエ級数．
# それより少なければ，2 次・1 次(中心のずれた円)のフーリエ級数と，見えている外縁の点に当てた楕円を試し，
# 見えている外縁のすぐ外に黒い縁が最も多く並ぶものを使う．
# 見えない角度まで 3 次で延ばすと形が大きく崩れた．どれか1つに決めると，2 次は見えない角度で半径が負になり，
# 1 次は斜めから見た楕円の弧に合わず，楕円は外れた点に引かれることがあった
PARTIAL_SEEN = 0.95
PARTIAL_MIN_SEEN = 0.1  # 外縁を測れた角度がこれより少なければ，推定しない
# 見えている外縁のすぐ外に黒い縁がある角度の割合の下限．画像の端の近くは縁が切れやすいので，RIM_MIN より下げる．
# その代わり，中心にピンクの円が見えていることを求める(白線を取り違えて，中心のない所を中心にしたものを除く)
PARTIAL_RIM_MIN = 0.7
GAP_PIXELS = 25  # 外縁を探すとき，的ではない画素がこれだけ続いたら的の外に出たとみなす
LINE_BANDS = ((0.42, 0.64), (0.72, 0.95))  # 白線を探す半径の範囲(外縁を1とした比)
LINE_MIN_SEPARATION = 20.0  # 白線どうしの最小の角度差(度)
LINE_MARGIN_DEGREES = 4  # 輪の境目を探すとき，区切りの白線からこの角度以内は使わない
# 外縁は，中心の円の半径の2倍か，網の大きさのこの割合の遠いほうから外へ探す(中心に集まったボールの山で止まらないように)
OUTER_SCAN_START = 0.35
# 輪の境目を探すとき，外縁までの距離のこの割合より内側の白は使わない(中心の円を囲む白い輪や白いボール．輪 1 の境目は 0.42)
RING_EDGE_MIN = 0.3
# 輪の境目の白は，外縁との比が layout.RING_EDGES に近いものを選ぶ．1回目はこの割合(外縁の半径に対する)以内で最も近いもの，
# 当てはめたあとは，その位置からこの割合以内で最も近いもの
RING_SEARCH = 0.12
RING_REFINE = 0.04
RING_WIDE = 2.0  # 境目の太さのこの倍より太い白の連続は，真ん中でなく端から境目を決める
# 見つけたピンクの円を 100 点の範囲として使うのは，その中心が白線の交点から LINE_DISC(網の大きさに対する割合)以内にあり，
# 縁が DISC_SUPPORT 以上見えているときだけ．そうでなければ(ボールで隠れた・欠けた)，外縁の layout.DISC_EDGE 倍の楕円を使う
LINE_DISC = 0.04
DISC_SUPPORT = 0.9

# 白線の直線を探す(_line_center)ときの決まり．長さは網の大きさ(大まかな中心から網の白までの距離の WEB_PERCENTILE %点．
# ほぼ外縁の半径になる)に対する割合．中心の円の大きさは，ボールで欠けると小さな欠片を円と取り違えることがあるので使わない．
# 速くするため，網を LINE_SHRINK 分の1に縮めてハフ変換をかけ，見つけた直線の近く(LINE_BAND)にある元の大きさの画素で当て直す．
# 当て直すときは，大まかな中心から LINE_SKIP_CENTER 以内の画素(中心の円の周りの白い輪と，ボールが集まる所)は使わない．
# 白線の直線は大まかな中心から LINE_NEAR_CENTER 以内を通るものだけを使う
# (中心の円が隠れて大まかな中心がずれても入るように，また輪の境目の円(0.42〜)の接線を拾わないように)
WEB_PERCENTILE = 98
# 白線と境目は，色の付いた区画の凸包の中だけで探す(_colored_hull)．区画を白線をまたいでつなぐ円の直径，
# 凸包を広げる円の直径(REFERENCE_SIZE の画像での画素)と，絞るのに要る凸包の面積(中心の円に対する倍率)
HULL_CLOSE = 15
# 区画をつなぐ円の直径がこれ(px)より大きいときは，画像を縮めてから閉じる．人が中心の円を隠すと，
# 的全体を中心の円とみなして直径が 500px ほどになり，閉じるだけで 2.6 秒かかってアプリが固まった
HULL_CLOSE_MAX = 41
HULL_CLOSE_DISC = 0.7  # 区画をつなぐ円の直径の下限(中心の円の半径に対する倍率)
HULL_CLOSE_BOARD = 0.05  # 同じく，的の大まかな楕円の短い径に対する倍率
HULL_MARGIN = 5
HULL_MIN_AREA = 9
HULL_CANDIDATES = 5  # 凸包が中心を囲むかを調べる領域の数(大きい順)
LINE_SHRINK = 3
LINE_HOUGH_THETA = 0.5  # 度
LINE_MIN_VOTES = 0.5
LINE_NEAR_CENTER = 0.35
LINE_BAND = 0.025
LINE_SKIP_CENTER = 0.22
LINE_MIN_ANGLE = 10.0  # 別の直線とみなす角度の差(度)
LINE_CROSS_TOLERANCE = 0.03  # 交点から各直線までの距離の上限
# 向かい合う白線の角度の差が 180° からこれ(度)より離れていれば，白線を取り違えたとみなす．
# 止めたカメラの正しい結果では最大 3.6°，手が白線を隠して腕の縁を白線とみなしたものは 13〜40° だった
LINE_PAIR_MAX = 6.0


@dataclass
class Target:
    """検出した的．"""

    center: tuple  # 的の中心(白線の交点．求まらなければピンクの円の中心)の画素座標 (x, y)
    center_ellipse: tuple  # 中心の円(100点)の楕円(cv2.fitEllipse の形式)．隠れていれば外縁の layout.DISC_EDGE 倍
    edge_coefs: np.ndarray  # 輪 1, 2, 3 の外側の境目までの距離を表すフーリエ係数．最後が外縁
    line_angles: np.ndarray  # 8本の白線の角度(度，昇順)
    sector_offset: int = 0  # 区画 0 (内側の輪が青の90点)が始まる白線の番号

    def transformed(self, scale=1.0, offset=(0, 0)):
        """座標を scale 倍してから offset だけずらした的を返す(縮小や切り出しをした画像の結果を元に戻す)．"""
        (cx, cy), (w, h), a = self.center_ellipse
        ox, oy = offset
        return Target(
            (self.center[0] * scale + ox, self.center[1] * scale + oy),
            ((cx * scale + ox, cy * scale + oy), (w * scale, h * scale), a),
            self.edge_coefs * scale, self.line_angles.copy(), self.sector_offset)

    def edge_radius(self, ring, angle):
        """角度(度)の方向の，中心から輪 ring (1〜3) の外側の境目までの距離(画素)．"""
        return _fourier_basis(np.deg2rad(angle), FOURIER_ORDER) @ self.edge_coefs[ring - 1]

    def outer_radius(self, angle):
        """角度(度)の方向の，中心から外縁までの距離(画素)．"""
        return self.edge_radius(len(self.edge_coefs), angle)

    def outline(self, num=360):
        """外縁の点列(画素座標)．"""
        angle = np.linspace(0, 360, num, endpoint=False)
        return self.point_at(angle, self.outer_radius(angle))

    def point_at(self, angle, radius):
        """中心から角度(度)の方向に radius 画素離れた点の座標．"""
        t = np.deg2rad(angle)
        return np.stack([self.center[0] + radius * np.cos(t), self.center[1] + radius * np.sin(t)], -1)

    def bounding_box(self):
        """外縁を囲む長方形 (x, y, 幅, 高さ)．"""
        return cv2.boundingRect(self.outline().astype(np.float32))

    def region_at(self, x, y):
        """画素 (x, y) が属する区画を (輪, 区画, 点数) で返す．的の外なら None．

        輪は 0 が中心の円(100点)で，外側へ 1, 2, 3 と増える．中心の円では区画は None．
        """
        rings, sectors, scores = self._regions(np.atleast_1d(x), np.atleast_1d(y))
        if rings[0] < 0:
            return None
        sector = None if rings[0] == 0 else int(sectors[0])
        return int(rings[0]), sector, int(scores[0])

    def score_map(self, shape):
        """画像と同じ大きさの配列に，各画素の点数を入れて返す．的の外は 0．"""
        h, w = shape[:2]
        ys, xs = np.mgrid[0:h, 0:w]
        _, _, scores = self._regions(xs.ravel(), ys.ravel())
        return scores.reshape(h, w)

    def _regions(self, x, y):
        dx = x - self.center[0]
        dy = y - self.center[1]
        angle = np.rad2deg(np.arctan2(dy, dx)) % 360
        distance = np.hypot(dx, dy)

        edges = _fourier_basis(np.deg2rad(angle), FOURIER_ORDER) @ self.edge_coefs.T
        rings = (distance[:, None] >= edges).sum(1) + 1
        rings[rings > len(self.edge_coefs)] = -1
        rings[_inside_ellipse(self.center_ellipse, x, y)] = 0

        start = np.searchsorted(self.line_angles, angle, side="right") - 1
        sectors = (start - self.sector_offset) % layout.NUM_SECTORS

        table = np.zeros((len(self.edge_coefs) + 2, layout.NUM_SECTORS), int)
        table[0] = layout.CENTER_SCORE
        for i, row in enumerate(layout.SECTOR_SCORES):
            table[i + 1] = row
        scores = table[rings, sectors]  # 的の外 (-1) は最後の行(すべて 0)を参照する
        return rings, sectors, scores


def color_masks(image, saturation=None, white_value=MIN_WHITE_VALUE, hsv=None):
    """的の各色と白の領域を 0/1 の配列で返す．

    saturation は色ごとの彩度の下限(省略すると MIN_SATURATION)，white_value は白の明るさの下限．
    """
    if hsv is None:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = saturation or MIN_SATURATION
    masks = {}
    for name, ranges in HUE_RANGES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, (lo, saturation[name], MIN_VALUE), (hi, 255, 255))
        masks[name] = mask // 255
    masks["white"] = cv2.inRange(hsv, (0, 0, white_value), (180, WHITE_MAX_SAT, 255)) // 255
    masks["dark"] = cv2.inRange(hsv, (0, 0, 0), (180, 255, DARK_VALUE - 1)) // 255
    return masks


def detect_target(image, max_side=MAX_SIDE, full_size=None):
    """BGR 画像から的を検出する．見つからなければ None を返す．

    長い辺が max_side より大きい画像は縮小して処理し，結果の座標は元の画像に合わせて返す．
    max_side を None にすると縮小しない．
    image が大きい画像から切り出したものなら，full_size に元の画像の長い辺を渡す．
    元の画像と同じ倍率で縮小し，カーネルなども同じ大きさで処理する(切り出したときと全体を見たときで結果がずれないように)．
    """
    size = full_size or max(image.shape[:2])
    scale = 1.0 if max_side is None or size <= max_side else max_side / size
    unit = size * scale / REFERENCE_SIZE
    if scale == 1.0:
        return _detect(image, unit)
    target = _detect(cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), unit)
    return None if target is None else target.transformed(1 / scale)


def locate_partial(image, max_side=MAX_SIDE):
    """的の一部しか写っていなくても，中心と外縁を求める(partial.estimate_partial が使う)．求まらなければ None．

    中心は detect_target と同じく白線の交点(なければピンクの円の中心)で，外縁は見えている角度だけで当てはめる．
    白線 8 本や輪の境目は求めない．中心にピンクの円が見えていることと，見えている外縁のすぐ外に黒い縁があることを確かめる．
    返すのは (中心, 外縁の係数(Target.edge_coefs の最後と同じ形), 外縁を測れた角度の割合)．座標は元の画像に合わせる．
    """
    size = max(image.shape[:2])
    scale = 1.0 if max_side is None or size <= max_side else max_side / size
    small = image if scale == 1.0 else cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found = _locate(small, size * scale / REFERENCE_SIZE, whole=False)
    if found is None:
        return None
    seen, disc = found["seen"], found["disc"]
    if seen.mean() < PARTIAL_MIN_SEEN:
        return None
    if disc is None or np.hypot(*np.subtract(disc[0], found["center"])) > LINE_DISC * found["web_radius"]:
        return None
    radii = _ANGLE_BASIS @ found["outer_coef"]
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        return None
    if _rim_share(found["polar"]["dark"], found["polar"]["inside"], radii, seen) < PARTIAL_RIM_MIN:
        return None
    return tuple(v / scale for v in found["center"]), found["outer_coef"] / scale, float(seen.mean())


def _locate(image, unit, whole=True):
    """中心と外縁までを求める(_detect の前半)．途中の結果を辞書で返す．求まらなければ None．

    whole なら，外縁(とすぐ外の黒い縁)が画像の端にかかるものは None にする．そうでなければ，見えている角度だけで外縁を当てはめる．
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    loose = color_masks(image, hsv=hsv)
    disc = _find_disc(loose, unit)
    rough = disc if disc is not None else _board_disc(loose, unit)
    if rough is None:
        return None
    disc_radii = sorted(np.array(rough[1]) / 2)

    masks = color_masks(image, *_adapt_thresholds(hsv, rough), hsv=hsv)
    colored = np.zeros(image.shape[:2], np.uint8)
    for name in HUE_RANGES:
        colored |= masks[name]
    board = _board_ellipse(colored, unit)
    masks["web"] = _white_web(masks["white"] & _colored_hull(colored, rough[0], disc_radii, unit, board), rough[0], disc_radii, board)
    # 網の大きさ(ほぼ外縁の半径)．中心の円の大きさは，ボールで欠けると小さな欠片を円と取り違えることがあるので，これも使う
    web_points = cv2.findNonZero(masks["web"])
    web_points = np.zeros((0, 2)) if web_points is None else web_points.reshape(-1, 2).astype(np.float64)
    distance = np.hypot(*(web_points - rough[0]).T)
    web_radius = np.percentile(distance, WEB_PERCENTILE) if len(distance) else 6 * disc_radii[1]

    center = _line_center(masks["web"], web_points[distance > LINE_SKIP_CENTER * web_radius], rough[0], web_radius)
    if center is None:
        if disc is None:
            return None
        center = disc[0]
    center = tuple(float(v) for v in center)
    if not whole and not (0 <= center[0] < image.shape[1] and 0 <= center[1] < image.shape[0]):
        return None  # 中心が画像の外なら，極座標で外縁を測れない

    # 的の大きさの見当．大まかな楕円が求まらないときは，中心の円と網の大きさから見積もる．
    # 楕円が背景を含んで大きくなりすぎることがあるので，中心の円の 12 倍(網の大きさの 1.3 倍のほうが大きければそれ)と
    # 画像の対角線までに抑える(抑えないと，極座標に変換する画像が OpenCV の扱える大きさを超えて止まった)
    max_radius = int(0.75 * max(board[1])) if board is not None else int(max(9 * disc_radii[1], 1.3 * web_radius))
    max_radius = max(10, min(max_radius, int(max(12 * disc_radii[1], 1.3 * web_radius)), int(np.hypot(*image.shape[:2]))))
    polar = {name: _to_polar(mask, center, max_radius) for name, mask in masks.items() if name != "magenta"}
    polar["colored"] = _to_polar(colored, center, max_radius)
    polar["inside"] = _to_polar(np.ones(image.shape[:2], np.uint8), center, max_radius)

    gap = max(3, round(GAP_PIXELS * unit))
    dark_run = max(2, round(DARK_PIXELS * unit))
    start = int(min(max(2 * disc_radii[1], OUTER_SCAN_START * web_radius), max_radius - 1))
    outer = _scan_outer_radius(polar["colored"], polar["white"], polar["dark"], polar["inside"], start, gap, dark_run)
    seen = (outer > 0) & (outer < max_radius - 1)  # 外縁を測れた角度
    if whole or seen.mean() >= PARTIAL_SEEN:
        outer_coef = _fit_fourier(outer, seen)
    else:
        candidates = [_fit_fourier(outer, seen, 2), _fit_fourier(outer, seen, 1)]
        radii = _ellipse_radii(center, outer, seen)
        if radii is not None:
            candidates.append(_fit_fourier(radii, np.ones(NUM_ANGLES, bool)))
        scored = []
        for coef in candidates:
            r = None if coef is None else _ANGLE_BASIS @ coef
            if r is not None and np.all(np.isfinite(r)) and np.all(r > 0):
                scored.append((_rim_share(polar["dark"], polar["inside"], r, seen), coef))
        outer_coef = max(scored, key=lambda x: x[0])[1] if scored else None
    if outer_coef is None:
        return None
    # 的が全部写っていることを前提にする．外縁(とそのすぐ外の黒い縁)が画像の端にかかっていれば，写っていないとみなす
    if whole and not _inside_image(center, _ANGLE_BASIS @ outer_coef * (1 + RIM_DEPTH[1]), image.shape):
        return None
    return {"center": center, "outer_coef": outer_coef, "seen": seen, "polar": polar, "disc": disc, "disc_radii": disc_radii,
            "loose": loose, "web_radius": web_radius}


def _detect(image, unit):
    found = _locate(image, unit)
    if found is None:
        return None
    center, outer_coef, polar, disc, disc_radii = (found[k] for k in ("center", "outer_coef", "polar", "disc", "disc_radii"))
    loose, web_radius = found["loose"], found["web_radius"]

    line_angles = _find_lines(polar["web"], polar["inside"], outer_coef)
    if line_angles is None:
        return None
    edge_coefs = _fit_ring_edges(polar["web"], polar["inside"], outer_coef, line_angles, disc_radii)

    near = disc is not None and np.hypot(*np.subtract(disc[0], center)) < LINE_DISC * web_radius
    center_ellipse = disc if near and _disc_support(loose["magenta"], disc, unit) >= DISC_SUPPORT else _hidden_disc(center, outer_coef)
    disc_radius = max(center_ellipse[1]) / 2

    # 中心の円・輪の境目・外縁が，どの角度でも内側から順に並んでいなければ検出の失敗とみなす
    angle = np.arange(NUM_ANGLES) * 2 * np.pi / NUM_ANGLES
    radii = _fourier_basis(angle, FOURIER_ORDER) @ edge_coefs.T
    if not np.all(np.isfinite(radii)) or np.any(radii[:, 0] <= disc_radius) or np.any(np.diff(radii, axis=1) <= 0):
        return None
    # 向かい合う2本の白線は中心を通る1本の直線なので，ちょうど 180° 離れる．手や腕が白線を隠し，その縁を白線とみなすと，
    # 相手のない白線ができるので返さない
    if _pair_error(line_angles) > LINE_PAIR_MAX:
        return None
    # 人の顔や体を的とみなしたり，人が重なって外縁が崩れたりしたものは，外縁のすぐ外に黒い縁がないので返さない
    if _rim_share(polar["dark"], polar["inside"], radii[:, -1]) < RIM_MIN:
        return None
    target = Target(center, center_ellipse, edge_coefs, line_angles)
    target.sector_offset = _sector_offset(polar, target, disc_radius)
    return target


def _ellipse_radii(center, outer, seen):
    """見えている角度の外縁の点に楕円を当て，中心からすべての角度の楕円までの距離を返す．当てられなければ None．"""
    angle = np.arange(NUM_ANGLES) * 2 * np.pi / NUM_ANGLES
    direction = np.stack([np.cos(angle), np.sin(angle)], 1)
    points = np.asarray(center) + outer[seen, None] * direction[seen]
    if len(points) < 5:
        return None
    (ex, ey), (w, h), a = cv2.fitEllipse(points.astype(np.float32))
    if not np.all(np.isfinite([ex, ey, w, h])) or min(w, h) <= 0 or max(w, h) > 4 * 2 * outer[seen].max():
        return None
    # 中心から向き direction に進んだ点 p = center + t d が楕円に乗る t(正のほう)
    t = np.deg2rad(a)
    rotation = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    scale = np.array([2 / w, 2 / h])
    p0 = (rotation @ (np.asarray(center) - [ex, ey])) * scale
    d = (direction @ rotation.T) * scale
    qa, qb, qc = (d ** 2).sum(1), 2 * d @ p0, p0 @ p0 - 1
    if qc >= 0:  # 中心が楕円の外
        return None
    return (-qb + np.sqrt(qb ** 2 - 4 * qa * qc)) / (2 * qa)


def _inside_image(center, radii, shape):
    """中心から角度ごと(NUM_ANGLES 方向)に radii 離れた点が，すべて大きさ shape の画像に入るか．"""
    angle = np.arange(NUM_ANGLES) * 2 * np.pi / NUM_ANGLES
    x = center[0] + radii * np.cos(angle)
    y = center[1] + radii * np.sin(angle)
    h, w = shape[:2]
    return bool(np.all((x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)))


def _pair_error(line_angles):
    """各白線について，180° 先に最も近い白線との角度の差(度)を求め，その最大を返す．"""
    a = np.asarray(line_angles)
    return float(_angle_diff(a[:, None] + 180, a[None]).min(1).max())


def _rim_share(polar_dark, polar_inside, outer, use=None):
    """外縁のすぐ外(RIM_DEPTH)に黒い縁の暗い画素がある角度の割合．use があれば，その角度だけを数える．

    その範囲が画像に入る角度だけを数える(外縁が画像の端にかかる的は先に除いているので，ふつうはすべての角度)．数えられる角度がなければ 1 を返す．
    """
    num_angles, max_radius = polar_dark.shape
    mean = outer.mean()
    index = np.arange(max_radius)[None]
    lo, hi = outer[:, None] + RIM_DEPTH[0] * mean, outer[:, None] + RIM_DEPTH[1] * mean
    band = (index >= lo) & (index <= hi)
    counted = (hi[:, 0] < max_radius) & np.all(polar_inside | ~band, 1)
    if use is not None:
        counted &= use
    if not counted.any():
        return 1.0
    return float(np.mean((polar_dark & band).any(1)[counted]))


def _hidden_disc(center, outer_coef):
    """中心の円が隠れて(ボールなど)使えないときの，中心の円の楕円．外縁の layout.DISC_EDGE 倍の形を中心に置く．"""
    angle = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    radius = layout.DISC_EDGE * (_fourier_basis(angle, FOURIER_ORDER) @ outer_coef)
    points = np.stack([center[0] + radius * np.cos(angle), center[1] + radius * np.sin(angle)], 1)
    return cv2.fitEllipse(points.astype(np.float32))


def _board_ellipse(colored, unit):
    """色の付いた領域のうち最も大きいものの輪郭に，RANSAC で楕円を当てる．

    大まかな位置が分かればよいので，速くするため BOARD_SHRINK 分の1に縮めて求める．
    """
    small = cv2.resize(colored, None, fx=1 / BOARD_SHRINK, fy=1 / BOARD_SHRINK, interpolation=cv2.INTER_AREA)
    ellipse = _board_ellipse_at(small, unit / BOARD_SHRINK)
    if ellipse is None:
        return None
    (cx, cy), (w, h), a = ellipse
    k = colored.shape[1] / small.shape[1]
    return (cx * k, cy * k), (w * k, h * k), a


def _board_ellipse_at(colored, unit):
    opened = cv2.morphologyEx(colored, cv2.MORPH_OPEN, _disk(25 * unit))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _disk(41 * unit))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    if n < 2:
        return None
    largest = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(largest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    # 的が画像の端で切れているとき，端に沿った輪郭は的の外縁ではないので除く
    h, w = colored.shape
    on_border = (points[:, 0] <= 1) | (points[:, 1] <= 1) | (points[:, 0] >= w - 2) | (points[:, 1] >= h - 2)
    points = points[~on_border]
    if len(points) < 20:
        return None

    # 輪郭は背景の物とつながって出っ張ることがあるので，外れた点に強い RANSAC で当てる．
    # 候補の良さは，速くするため間引いた点で数える
    rng = np.random.default_rng(0)
    # 楕円は5点で決まる．点の6割が外縁に乗っていれば，150回でほぼ確実に外縁だけの5点を引ける
    sparse = points[::max(1, len(points) // 200)]
    best, best_count = None, 0
    for _ in range(150):
        sample = points[rng.choice(len(points), 5, replace=False)]
        ellipse = cv2.fitEllipse(sample)
        (cx, cy), axes, _ = ellipse
        if not np.all(np.isfinite([cx, cy, *axes])) or min(axes) < 50 * unit:
            continue
        count = np.count_nonzero(_ellipse_residual(ellipse, sparse) < 0.01)
        if count > best_count:
            best, best_count = ellipse, count
            if best_count > 0.9 * len(sparse):  # ほとんどの点が乗っていれば十分
                break
    if best is None:
        return None
    inliers = points[_ellipse_residual(best, points) < 0.01]
    return cv2.fitEllipse(inliers)


def _find_disc(masks, unit):
    """中心のピンクの円を探し，楕円を当てて返す．見つからなければ None．

    ピンクの領域のうち，すぐ外の輪(DISC_CHECK)に的の4色が並んでいるものを選ぶ．
    椅子などほかのピンクの物は，周りに4色が並ばないので選ばれない．
    """
    # 円の中の白い数字で領域が分かれないよう，先に閉じてから小さな雑音を消す
    magenta = cv2.morphologyEx(masks["magenta"], cv2.MORPH_CLOSE, _disk(15 * unit))
    magenta = cv2.morphologyEx(magenta, cv2.MORPH_OPEN, _disk(5 * unit))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(magenta)
    h, w = magenta.shape
    best, best_score = None, None
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 30:
            continue
        # 調べる輪が入る範囲だけを切り出して数える
        pad = int(DISC_CHECK[1] * max(bw, bh) / 2) + 2
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        contours, _ = cv2.findContours((labels[y0:y1, x0:x1] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(max(contours, key=cv2.contourArea))
        if len(hull) < 5:
            continue
        ellipse = cv2.fitEllipse(hull)
        (cx, cy), axes, angle = ellipse
        if area < 0.5 * np.pi * axes[0] * axes[1] / 4:  # 円に近い形だけを候補にする
            continue
        ring = np.zeros((y1 - y0, x1 - x0), np.uint8)
        outer = ((cx, cy), (axes[0] * DISC_CHECK[1], axes[1] * DISC_CHECK[1]), angle)
        inner = ((cx, cy), (axes[0] * DISC_CHECK[0], axes[1] * DISC_CHECK[0]), angle)
        cv2.ellipse(ring, outer, 1, -1)
        cv2.ellipse(ring, inner, 0, -1)
        ring_area = np.count_nonzero(ring)
        if ring_area == 0:
            continue
        counts = np.array([np.count_nonzero(masks[c][y0:y1, x0:x1] & ring) for c in RING1_COLOR_NAMES])
        covered = counts.sum() / ring_area
        num_colors = np.count_nonzero(counts >= 0.1 * max(counts.sum(), 1))
        if num_colors < 3 or covered < 0.4:
            continue
        score = (num_colors, covered)
        if best_score is None or score > best_score:
            refined = _refine_disc(labels[y0:y1, x0:x1] == i, ellipse)
            (ecx, ecy), eaxes, eangle = refined
            best, best_score = ((ecx + x0, ecy + y0), eaxes, eangle), score
    return best


def _board_disc(masks, unit):
    """中心の円が見つからないときの仮の円．的の5色の領域に当てた大まかな楕円の中心に，layout.DISC_EDGE の大きさで置く．"""
    colored = np.zeros(masks["magenta"].shape, np.uint8)
    for name in HUE_RANGES:
        colored |= masks[name]
    board = _board_ellipse(colored, unit)
    if board is None:
        return None
    center, axes, angle = board
    return center, (axes[0] * layout.DISC_EDGE, axes[1] * layout.DISC_EDGE), angle


def _disc_support(magenta, ellipse, unit):
    """楕円の縁のうち，内側がピンクで外側がピンクでない所の割合(指などで隠れていない縁の割合)．"""
    (cx, cy), (w, h), angle = ellipse
    pad = int(0.7 * max(w, h)) + 2
    H, W = magenta.shape
    x0, y0, x1, y1 = max(0, int(cx) - pad), max(0, int(cy) - pad), min(W, int(cx) + pad), min(H, int(cy) + pad)
    mask = cv2.morphologyEx(magenta[y0:y1, x0:x1], cv2.MORPH_CLOSE, _disk(15 * unit))
    t = np.deg2rad(np.arange(0, 360, 5))
    a = np.deg2rad(angle)
    u = np.stack([w / 2 * np.cos(t), h / 2 * np.sin(t)], 1)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    edge = u @ rot.T

    def sample(k):
        p = np.round(edge * k + [cx - x0, cy - y0]).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < mask.shape[1]) & (p[:, 1] < mask.shape[0])
        values = np.zeros(len(p), bool)
        values[ok] = mask[p[ok, 1], p[ok, 0]] > 0
        return values

    return float(np.mean(sample(0.85) & ~sample(1.2)))


def _refine_disc(component, ellipse):
    """中心の円の形を整えてから，楕円を当て直す．

    閉じる処理で，赤い区画と白い輪の境目にあるピンクに近い色の点がつながり，円に細い出っ張りができることがある
    (そのまま当てると，楕円がはみ出した)．穴を埋めてから，円の半径の半分ほどのカーネルで開いて出っ張りを消す．
    楕円は凸なので，その半径より小さいカーネルで開いても形は変わらない．
    """
    mask = component.astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 1, -1)
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _disk(0.5 * min(ellipse[1]) / 2))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return ellipse
    contour = max(contours, key=cv2.contourArea)
    return cv2.fitEllipse(contour) if len(contour) >= 5 else ellipse


def _adapt_thresholds(hsv, disc):
    """中心の円とそのすぐ外の輪に写っている色から，この画像での彩度と白の明るさの下限を決める．"""
    region = np.zeros(hsv.shape[:2], np.uint8)
    (cx, cy), axes, angle = disc
    cv2.ellipse(region, ((cx, cy), (axes[0] * DISC_CHECK[1], axes[1] * DISC_CHECK[1]), angle), 1, -1)
    disc_mask = np.zeros_like(region)
    cv2.ellipse(disc_mask, disc, 1, -1)
    region &= 1 - disc_mask
    pixels = hsv[region > 0]
    disc_pixels = hsv[disc_mask > 0]

    saturation = {}
    for name, ranges in HUE_RANGES.items():
        source = disc_pixels if name == "magenta" else pixels
        hue = np.zeros(len(source), bool)
        for lo, hi in ranges:
            hue |= (source[:, 0] >= lo) & (source[:, 0] <= hi)
        s = source[hue & (source[:, 1] >= MIN_SATURATION[name]) & (source[:, 2] >= MIN_VALUE), 1]
        saturation[name] = max(MIN_SATURATION[name], int(SATURATION_RATIO * np.median(s))) if len(s) >= 20 else MIN_SATURATION[name]
    white = pixels[(pixels[:, 1] <= WHITE_MAX_SAT) & (pixels[:, 2] >= MIN_WHITE_VALUE), 2]
    white_value = max(MIN_WHITE_VALUE, int(WHITE_VALUE_RATIO * np.median(white))) if len(white) >= 20 else MIN_WHITE_VALUE
    return saturation, white_value


def _colored_hull(colored, center, disc_radii, unit, board=None):
    """中心を含む色の付いた領域の凸包(的の外縁の内側)を 0/1 の配列で返す．求まらなければ全体を 1 にする．

    的を留める白い留め具やホワイトボードの白は，外縁の黒い縁が細く写ると白線とつながり，
    白線の交点が的の外に出る．白線と輪の境目は色の付いた区画に挟まれているので，その凸包の中だけを使う．
    区画を分ける白線をまたいで1つの領域にするため，白線より太い円で閉じてから選ぶ．
    中心にボールが集まると，中心の画素はボールの上にあるので，凸包が中心を囲む領域のうち最も大きいものを選ぶ．
    """
    everything = np.ones_like(colored)
    # 白線の太さは的の大きさで変わるので，中心の円の半径と，的の大まかな楕円(board)の短い径に対する大きさも下限にする．
    # 中心の円はボールで欠けると小さく求まるので，楕円があればそれも使う
    size = max(HULL_CLOSE * unit, HULL_CLOSE_DISC * disc_radii[1], HULL_CLOSE_BOARD * min(board[1]) if board is not None else 0)
    closed = _close(colored, size)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    point = tuple(float(v) for v in center)
    hull = None
    for label in 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:HULL_CANDIDATES]:
        candidate = cv2.convexHull(cv2.findNonZero((labels == label).astype(np.uint8)))
        if cv2.pointPolygonTest(candidate, point, False) >= 0:
            hull = candidate
            break
    # 中心の円より十分大きくなければ，区画がつながらなかったとみなして絞らない
    if hull is None or cv2.contourArea(hull) < HULL_MIN_AREA * np.pi * disc_radii[1] ** 2:
        return everything
    mask = np.zeros_like(colored)
    cv2.fillConvexPoly(mask, hull, 1)
    return cv2.dilate(mask, _disk(HULL_MARGIN * unit))


def _white_web(white, center, disc_radii, board=None):
    """白い領域のうち，境目の白い円と区切りの白線がつながった網の部分だけを取り出す．

    数字の白は色の中に浮いていて網とつながらないので，ここで取り除かれる．
    網は中心の円を囲む白い輪を含むので，その輪の上に画素がある領域のうち，最も大きいものを選ぶ．
    中心の円がボールで欠けて小さな欠片を円と取り違えると，その周りの輪が白いボールにしか当たらないことがあるので，
    board(的の大まかな楕円)があれば，その半径の 0.3 倍の輪(中心の円と輪 1 の境目の間で，白線だけが横切る)も調べる．
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white)
    ring = np.zeros_like(white)
    thickness = max(2, int(0.3 * disc_radii[0]))
    cv2.circle(ring, np.round(center).astype(int), int(disc_radii[1] + thickness), 1, thickness)
    if board is not None:
        cv2.circle(ring, np.round(center).astype(int), int(0.3 * max(board[1]) / 2), 1, thickness)
    touched = np.bincount(labels[ring > 0], minlength=n) > 0
    touched[0] = False
    if not touched.any():  # ボールなどで輪が隠れて網に届かないときは，いちばん大きい白の領域を使う
        touched[1:] = True
    area = np.where(touched, stats[:, cv2.CC_STAT_AREA], 0)
    return (labels == np.argmax(area)).astype(np.uint8)


def _line_center(web, points, rough, web_radius):
    """網の白からハフ変換で白線の直線を探し，その交点を返す．見つからなければ None．

    向かい合う2本の白線は，的の中心を通る1本の直線になる(斜めから見ても直線のまま)ので，4本の直線の交点が中心になる．
    境目の白い円は，直線としての票が白線よりずっと少ないので選ばれない．
    points は当て直しに使う網の画素の座標(大まかな中心の近くを除いたもの)，rough は大まかな中心，
    web_radius は網の大きさ(長さの決まりはこれに対する割合)．
    """
    small = cv2.resize(web, None, fx=1 / LINE_SHRINK, fy=1 / LINE_SHRINK, interpolation=cv2.INTER_AREA)
    small = (small > 0).astype(np.uint8)
    threshold = max(10, int(LINE_MIN_VOTES * web_radius / LINE_SHRINK))
    found = cv2.HoughLinesWithAccumulator(small, 1, np.deg2rad(LINE_HOUGH_THETA), threshold)
    if found is None:
        return None
    lines = []  # (直線上の点, 向き)
    thetas = []
    for rho, theta, _ in found.reshape(-1, 3):  # 票の多い順
        normal = np.array([np.cos(theta), np.sin(theta)])
        rho = rho * LINE_SHRINK + (LINE_SHRINK - 1) / 2 * normal.sum()  # 縮めた画像の画素の中心を元の座標に直す
        if abs(normal @ rough - rho) > LINE_NEAR_CENTER * web_radius:
            continue
        if any(_angle_diff(2 * np.rad2deg(theta), 2 * t) < 2 * LINE_MIN_ANGLE for t in thetas):  # 直線の向きは 180 度で同じ
            continue
        near = points[np.abs(points @ normal - rho) < max(2.0, LINE_BAND * web_radius)]
        if len(near) < LINE_MIN_VOTES * web_radius:
            continue
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
        thetas.append(np.rad2deg(theta))
        if len(lines) == layout.NUM_SECTORS // 2:
            break
    # 交点から遠い直線(白線ではなかったもの)を除きながら，最小二乗で交点を求める
    while len(lines) >= 3:
        normals = [np.array([-d[1], d[0]]) for _, d in lines]
        a = sum(np.outer(n, n) for n in normals)
        b = sum(np.outer(n, n) @ q for n, (q, _) in zip(normals, lines))
        cross = np.linalg.solve(a, b)
        distance = np.array([abs(n @ (cross - q)) for n, (q, _) in zip(normals, lines)])
        if distance.max() < max(1.0, LINE_CROSS_TOLERANCE * web_radius):
            return tuple(cross)
        lines.pop(int(np.argmax(distance)))
    return None


def _to_polar(mask, center, max_radius):
    """マスクを極座標に変換する．行が角度，列が中心からの距離．"""
    # WARP_FILL_OUTLIERS がないと，画像の外にあたる画素が初期化されず毎回違う値になる
    flags = cv2.WARP_POLAR_LINEAR + cv2.INTER_NEAREST + cv2.WARP_FILL_OUTLIERS
    return cv2.warpPolar(mask, (max_radius, NUM_ANGLES), center, max_radius, flags) > 0


def _scan_outer_radius(polar_colored, polar_white, polar_dark, polar_inside, min_radius, gap, dark_run):
    """角度ごとに，中心から外へ向かって最後に色が付いている距離を求める．

    白線や数字は的の一部として扱い，的でない画素が gap 個続くか，黒い縁の暗い画素が dark_run 個続いたところで打ち切る．
    外縁より先に画像の端に出た角度は，外縁が分からないので 0 を返す．
    """
    outside = ~(polar_colored | polar_white)
    dark = polar_dark & ~polar_colored
    outside[:, :min_radius] = False
    dark[:, :min_radius] = False
    full = _runs_from(outside, gap) | _runs_from(dark, dark_run)
    cut = np.where(full.any(1), full.argmax(1), polar_colored.shape[1])
    index = np.arange(polar_colored.shape[1])
    colored_before_cut = polar_colored & (index[None] < cut[:, None])
    outer = np.where(colored_before_cut.any(1), polar_colored.shape[1] - 1 - colored_before_cut[:, ::-1].argmax(1), 0)
    left_image = ~polar_inside[np.arange(len(cut)), np.minimum(cut, polar_colored.shape[1] - 1)]
    outer[left_image] = 0
    return outer


def _runs_from(mask, length):
    """各位置から始まる length 個が，すべて mask であるか(行ごと)．"""
    cumsum = np.pad(np.cumsum(mask, 1), ((0, 0), (1, length)), mode="edge")
    cumsum[:, 0] = 0
    return (cumsum[:, length:-1] - cumsum[:, :-length - 1]) >= length


def _fit_fourier(values, valid, order=FOURIER_ORDER):
    """角度ごとの値を，外れた値を除きながらフーリエ級数で当てはめる．

    order が FOURIER_ORDER より小さければ，それより高い次数の係数を 0 にして当てはめる(係数の数は FOURIER_ORDER のときと同じ)．
    """
    columns = 1 + 2 * order
    coef = _fit_fourier_columns(values, valid, columns)
    if coef is None:
        return None
    return np.r_[coef, np.zeros(_ANGLE_BASIS.shape[1] - columns)]


def _fit_fourier_columns(values, valid, columns):
    basis = _ANGLE_BASIS[:, :columns]
    use = valid.copy()
    coef = None
    for _ in range(10):
        if np.count_nonzero(use) < basis.shape[1] * 4:
            return None
        b = basis[use]
        coef = np.linalg.solve(b.T @ b, b.T @ values[use])
        residual = np.abs(values - basis @ coef)
        mad = np.median(residual[use]) + 1
        new_use = valid & (residual < 3 * mad)
        if np.array_equal(new_use, use):
            break
        use = new_use
    return coef


def _fit_with_inner(values, valid, inner_coef):
    """角度ごとの値を当てはめる．値のない角度は，すぐ内側の境目に比を掛けた値で補う．

    ボールや薄く写った区画で境目の白が見えない角度が続くと，見えている角度だけで当てはめると，そこで形が崩れる．
    内側の境目の形を借りて補う．
    """
    if inner_coef is None or valid.all():
        return _fit_fourier(values, valid)
    if np.count_nonzero(valid) < NUM_ANGLES * 0.2:
        return None
    angle = np.arange(NUM_ANGLES) * 2 * np.pi / NUM_ANGLES
    inner = _fourier_basis(angle, FOURIER_ORDER) @ inner_coef
    ratio = np.median(values[valid] / inner[valid])
    return _fit_fourier(np.where(valid, values, ratio * inner), np.ones(NUM_ANGLES, bool))


def _find_lines(polar_white, polar_inside, outer_coef, *, peak_ratio=0.5):
    """区画を分ける8本の白線の角度を求める．

    ボールなどで見えない白線は，反対側(180° 先)の白線から補う．
    """
    num_angles, max_radius = polar_white.shape
    angle = np.arange(num_angles) * 360 / num_angles
    outer = _fourier_basis(np.deg2rad(angle), FOURIER_ORDER) @ outer_coef
    radius = np.arange(max_radius)[None] / outer[:, None]
    profile = np.zeros(num_angles)
    for lo, hi in LINE_BANDS:
        band = (radius >= lo) & (radius < hi)
        visible = (band & polar_inside).sum(1)
        ratio = (polar_white & band).sum(1) / np.maximum(visible, 1)
        ratio[visible < 0.3 * band.sum(1)] = 0
        profile += ratio
    profile /= len(LINE_BANDS)
    profile = np.convolve(np.r_[profile[-2:], profile, profile[:2]], np.ones(5) / 5, "valid")

    peaks = []
    min_gap = LINE_MIN_SEPARATION * num_angles / 360
    for i in np.argsort(profile)[::-1]:
        if profile[i] < peak_ratio * profile.max() or len(peaks) == layout.NUM_SECTORS:
            break
        if all(min(abs(i - j), num_angles - abs(i - j)) >= min_gap for j in peaks):
            peaks.append(i)

    # 白線には幅があるので，山の頂上付近の重心を角度とする
    lines = []
    offsets = np.arange(-6, 7)
    for i in peaks:
        weights = np.clip(profile[(i + offsets) % num_angles] - 0.5 * profile[i], 0, None)
        if weights.sum() == 0:  # 山の高さが 0 のとき(0 で割って角度が NaN にならないように)
            lines.append(angle[i])
            continue
        lines.append((angle[i] + (offsets * weights).sum() / weights.sum() * 360 / num_angles) % 360)

    for a in list(lines):
        if len(lines) == layout.NUM_SECTORS:
            break
        opposite = (a + 180) % 360
        if all(_angle_diff(opposite, b) >= LINE_MIN_SEPARATION for b in lines):
            lines.append(opposite)
    if len(lines) != layout.NUM_SECTORS or _pair_error(lines) > LINE_PAIR_MAX:
        # 遠くて白線が1本薄くなったり，ボールが白線を途中で切ったりすると，数字や白とみなした緑などの
        # 弱い山が8本目に入る．通常の候補で向かい合う線がそろわないときだけ，強い山から選び直し，
        # 欠けた白線を反対側から補う．斜めの的では本物の白線にも強弱があるので，最初から条件を厳しくしない．
        # 補った後も180°の対応を確かめる．以前は小さい的だけにしていたが，手が重なったフレームを余分に
        # 検出するためで，ボールを検出する間は的がしっかり写っている前提にしたので，どの大きさでも使う．
        if peak_ratio == 0.5:
            return _find_lines(polar_white, polar_inside, outer_coef, peak_ratio=0.8)
        return None
    return np.sort(lines)


def _fit_ring_edges(polar_web, polar_inside, outer_coef, line_angles, disc_radii):
    """輪の境目の白い円を，角度ごとに見つけて当てはめる．

    角度ごとの白の連続のうち，外縁との比が layout.RING_EDGES に最も近いもの(RING_SEARCH 以内)を選んで当てはめ，
    当てはめた位置に最も近いもの(RING_REFINE 以内)で当て直す．
    薄く写った区画が白とみなされて境目とつながると，白の連続が太くなり真ん中が境目からずれるので，
    太すぎる白は色の付いた側の端から境目を決める(nearest)．
    内側から何番目の白かで数えると，中心の近くで太く写った白線のかけらや白いボールを境目とみなすことがあった．
    白い円が見つからないときは，おおよその位置(外縁との比)を使う．
    """
    num_angles, max_radius = polar_web.shape
    angle = np.arange(num_angles) * 360 / num_angles
    near_line = np.min([_angle_diff(angle, a) for a in line_angles], 0) < LINE_MARGIN_DEGREES

    # 角度ごとの白の連続(始まりと終わり)を，すべての角度についてまとめて求める
    white = np.pad(polar_web, ((0, 0), (1, 1)))
    rows, starts = np.nonzero(~white[:, :-1] & white[:, 1:])
    _, ends = np.nonzero(white[:, :-1] & ~white[:, 1:])
    outer = _fourier_basis(np.deg2rad(angle), FOURIER_ORDER) @ outer_coef
    keep = (ends > disc_radii[0]) & ~near_line[rows] & ((starts + ends) / 2 >= RING_EDGE_MIN * outer[rows])
    rows, starts, ends = rows[keep], starts[keep], ends[keep]  # 白は starts から ends - 1 まで
    widths = ends - starts
    # 境目の白い円の太さ．白の連続の多くは境目なので，その中央値とする(的の外の白などの長いものは除く)
    width = np.median(widths[widths < 0.1 * outer[rows]]) if np.any(widths < 0.1 * outer[rows]) else 1.0

    def nearest(expected, tolerance):
        """角度ごとに，expected に最も近い白の連続から測った境目の (距離, 測れたか)．

        ふつうは白の連続の真ん中を境目とする．薄く写った区画などがつながって RING_WIDE 倍より太い白は，
        両端のうち expected に近いほう(色の付いた区画との境がはっきりしている側)から，境目の太さの半分だけ入った所とする．
        """
        inner_side = starts + (width - 1) / 2
        outer_side = ends - 1 - (width - 1) / 2
        side = np.where(np.abs(inner_side - expected[rows]) <= np.abs(outer_side - expected[rows]), inner_side, outer_side)
        position = np.where(widths > RING_WIDE * width, side, (starts + ends - 1) / 2)
        radius = np.zeros(num_angles)
        valid = np.zeros(num_angles, bool)
        diff = np.abs(position - expected[rows])
        use = diff < tolerance * outer[rows]
        order = np.lexsort((diff[use], rows[use]))
        r, p, e = rows[use][order], position[use][order], ends[use][order]
        first = np.r_[True, r[1:] != r[:-1]] if len(r) else np.zeros(0, bool)
        radius[r[first]] = p[first]
        valid[r[first]] = polar_inside[r[first], np.minimum(e[first], max_radius - 1)]
        return radius, valid

    coefs = []
    for edge in layout.RING_EDGES[:-1]:
        coef = None
        expected = edge * outer
        for tolerance in (RING_SEARCH, RING_REFINE):
            radius, valid = nearest(expected, tolerance)
            # 輪 2 の境目が見えない角度は，輪 1 の境目から補う
            fitted = _fit_with_inner(radius, valid, coefs[-1] if coefs else None)
            if fitted is None:
                break
            coef = fitted
            expected = _ANGLE_BASIS @ coef
        coefs.append(edge * outer_coef if coef is None else coef)
    coefs.append(outer_coef)
    return np.array(coefs)


def _sector_offset(polar, target, disc_radius):
    """内側の輪の各区画の色を調べ，layout.RING1_COLORS の並びに最もよく合う区画の番号の付け方を返す．"""
    num_angles, max_radius = polar["white"].shape
    index = np.arange(max_radius)
    colors = sorted(set(layout.RING1_COLORS))
    lines = np.r_[target.line_angles, target.line_angles[0] + 360]
    observed = []
    for i in range(layout.NUM_SECTORS):
        # 白線の近くを避けて，区画の内側だけを見る
        angles = np.arange(lines[i] + 4, lines[i + 1] - 4, 360 / num_angles) % 360
        rows = (angles * num_angles / 360).astype(int) % num_angles
        inner = 1.2 * disc_radius
        outer = 0.9 * target.edge_radius(1, angles)
        window = (index[None] >= inner) & (index[None] < outer[:, None])
        counts = [(polar[name][rows] & window).sum() for name in colors]
        observed.append(colors[int(np.argmax(counts))] if max(counts) > 0 else None)

    matches = [
        sum(observed[i] == layout.RING1_COLORS[(i - offset) % layout.NUM_SECTORS] for i in range(layout.NUM_SECTORS))
        for offset in range(layout.NUM_SECTORS)
    ]
    return int(np.argmax(matches))


def _angle_diff(a, b):
    """2つの角度(度)の差の絶対値(0〜180)．"""
    return np.abs((np.asarray(a) - b + 180) % 360 - 180)


def _fourier_basis(theta, order):
    theta = np.atleast_1d(theta)
    columns = [np.ones_like(theta)]
    for k in range(1, order + 1):
        columns += [np.cos(k * theta), np.sin(k * theta)]
    return np.stack(columns, -1)


# NUM_ANGLES 個の角度でのフーリエ級数の基底．何度も使うので先に作っておく
_ANGLE_BASIS = _fourier_basis(np.arange(NUM_ANGLES) * 2 * np.pi / NUM_ANGLES, FOURIER_ORDER)


def _ellipse_rho(ellipse, points):
    """楕円の大きさを1としたときの，楕円の中心から各点までの距離．"""
    (cx, cy), (w, h), angle = ellipse
    t = np.deg2rad(angle)
    dx = points[:, 0] - cx
    dy = points[:, 1] - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    return np.hypot(u / (w / 2), v / (h / 2))


def _ellipse_residual(ellipse, points):
    """楕円の大きさを1としたときの，各点の楕円からのずれ(半径方向)．"""
    return np.abs(_ellipse_rho(ellipse, points) - 1)


def _inside_ellipse(ellipse, x, y):
    return _ellipse_rho(ellipse, np.stack([x, y], 1).astype(np.float64)) < 1


def _close(mask, size):
    """0/1 の mask を直径 size の円で閉じる．円が HULL_CLOSE_MAX より大きければ，縮めた画像で閉じて元の大きさに戻す．"""
    if size <= HULL_CLOSE_MAX:
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(size))
    factor = int(np.ceil(size / HULL_CLOSE_MAX))
    h, w = mask.shape[:2]
    small = cv2.resize(mask, (max(1, w // factor), max(1, h // factor)), interpolation=cv2.INTER_AREA)
    small = np.uint8(small > 0)
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, _disk(size / factor))
    return np.uint8(cv2.resize(closed, (w, h), interpolation=cv2.INTER_NEAREST) > 0) | mask


def _disk(size):
    size = max(3, round(size) | 1)  # 3 以上の奇数にする
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
