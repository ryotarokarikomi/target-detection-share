"""動画で的を追い続ける．

前のフレームで的が見つかっていれば，その周りだけを切り出して検出する．
切り出すと処理する画素が減って速くなり，背景の物に惑わされにくくもなる．
見失ったら，画像全体から探し直す．

また，フレームごとの結果をそのまま使うと細かく揺れるので，時間の方向にならす(smooth=True)．
- 新しい結果を，前のフレームまでのならした値に少しずつ混ぜる．大きく動いたときは混ぜる割合を上げて遅れないようにする．
- ならした値から大きく外れた結果は捨てる．ただし RESET_FRAMES フレーム続いたら，的が本当に動いたとみなして合わせ直す．
- 見失ったら，前の値は返さずに None を返す(的が全部ちゃんと写っているか，写っていないかの2択にする)．
  短く見失ったあとも，ならす処理を続けられるよう，ならした値は FORGET_FRAMES フレームまで覚えておく．
"""

import numpy as np

from .detector import MAX_SIDE, Target, detect_target

MARGIN = 0.3  # 前のフレームの外接矩形を，幅・高さのこの割合だけ広げて切り出す

ALPHA_MIN = 0.1  # 止まっているときに，新しい結果を混ぜる割合
# 中心の動きがこれ(外縁の半径に対する割合)，または白線の角度の変化が LINE_MOVING(度)に近づくほど，
# 混ぜる割合を上げる(この値で 1)．手で持って回すと，中心はあまり動かず白線だけが回るので，白線の変化も見る．
# 白線の角度は，止まっていても LINE_NOISE(度)ほど揺れるので，それを超えた分だけを数える．
# 形の変化(輪の境目や外縁までの距離)は，止まっているときの揺れ(3%)が傾けたときの変化(1.4%)より大きいので使わない
MOVING = 0.02
LINE_NOISE = 0.6
LINE_MOVING = 2.0
JUMP = 0.15  # 中心がこれ(外縁の半径に対する割合)以上離れた結果は外れとみなす
SIZE_JUMP = 0.1  # 外縁の大きさがこの割合以上変わった結果は外れとみなす
LINE_JUMP = 15.0  # 白線がこれ(度)以上離れた結果は外れとみなす
RESET_FRAMES = 3  # 外れがこれだけ続いたら，新しい結果に合わせ直す
FORGET_FRAMES = 5  # 見失ってこれだけ続いたら，ならした値を捨てる


class TargetTracker:
    def __init__(self, max_side=MAX_SIDE, margin=MARGIN, smooth=True):
        self.max_side = max_side
        self.margin = margin
        self.smooth = smooth
        self.last = None  # 最後に検出した結果(切り出す場所に使う)
        self.smoothed = None  # ならした結果
        self.outliers = 0  # 外れが続いた数
        self.missing = 0  # 見失って続いた数

    def update(self, frame):
        """新しいフレームで的を検出して返す．見つからなければ None．"""
        target = self._detect_near_last(frame) if self.last is not None else None
        if target is None:
            target = detect_target(frame, self.max_side)
        self.last = target
        if not self.smooth:
            return target
        return self._smooth(target)

    def reset(self):
        self.last = self.smoothed = None
        self.outliers = self.missing = 0

    def _detect_near_last(self, frame):
        h, w = frame.shape[:2]
        x, y, bw, bh = self.last.bounding_box()
        x0 = max(0, int(x - self.margin * bw))
        y0 = max(0, int(y - self.margin * bh))
        x1 = min(w, int(x + bw + self.margin * bw))
        y1 = min(h, int(y + bh + self.margin * bh))
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        target = detect_target(frame[y0:y1, x0:x1], self.max_side, full_size=max(h, w))
        if target is None:
            return None
        return target.transformed(offset=(x0, y0))

    def _smooth(self, target):
        if target is None:
            self.missing += 1
            if self.missing > FORGET_FRAMES:
                self.smoothed = None
            return None
        self.missing = 0
        if self.smoothed is None:
            self.smoothed, self.outliers = target, 0
            return target

        s = self.smoothed
        angles = np.arange(0, 360, 10)
        radius = s.outer_radius(angles).mean()
        moved = np.hypot(*(np.array(target.center) - s.center)) / radius
        resized = abs(target.outer_radius(angles).mean() / radius - 1)
        # ならした白線それぞれに，新しい結果の最も近い白線を対応させる
        diff = (target.line_angles[None] - s.line_angles[:, None] + 180) % 360 - 180
        nearest = np.abs(diff).argmin(1)
        line_diff = diff[np.arange(len(s.line_angles)), nearest]
        # 区画 0 が始まる白線(区画の番号の付け方)が同じか
        same_sectors = nearest[s.sector_offset] == target.sector_offset
        if moved > JUMP or resized > SIZE_JUMP or np.abs(line_diff).max() > LINE_JUMP or not same_sectors:
            self.outliers += 1
            if self.outliers >= RESET_FRAMES:
                self.smoothed, self.outliers = target, 0
            return self.smoothed
        self.outliers = 0

        turned = max(0.0, np.abs(line_diff).max() - LINE_NOISE) / (LINE_MOVING - LINE_NOISE)
        change = max(moved / MOVING, turned)
        alpha = float(np.clip(change, ALPHA_MIN, 1.0))
        center = tuple(np.array(s.center) + alpha * (np.array(target.center) - s.center))
        (ecx, ecy), (ew, eh), ea = s.center_ellipse
        (tcx, tcy), (tw, th), ta = target.center_ellipse
        angle = (ea + alpha * ((ta - ea + 90) % 180 - 90)) % 180
        ellipse = ((ecx + alpha * (tcx - ecx), ecy + alpha * (tcy - ecy)), (ew + alpha * (tw - ew), eh + alpha * (th - eh)), angle)
        coefs = s.edge_coefs + alpha * (target.edge_coefs - s.edge_coefs)
        lines = (s.line_angles + alpha * line_diff) % 360
        order = np.argsort(lines)
        offset = int(np.flatnonzero(order == s.sector_offset)[0])
        self.smoothed = Target(center, ellipse, coefs, lines[order], offset)
        return self.smoothed
