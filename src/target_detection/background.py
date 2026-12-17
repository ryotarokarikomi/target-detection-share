"""Registered board-relative novelty. No printed zone is a forbidden area.

The startup image includes existing balls. New circles must change a filled
area relative to that image; appearance alone cannot count a printed digit.
"""
from dataclasses import replace

import cv2
import numpy as np

from .attachment import AttachmentTracker, AttachedBall
from .balls import BallCandidate, detect_balls
from .virtual_board import from_board


class RegisteredBoard:
    def __init__(self, frame, target, max_side=640):
        x, y, w, h = target.bounding_box()
        pad = round(max(w, h) * .04)
        self.x, self.y = max(0, x-pad), max(0, y-pad)
        self.x1, self.y1 = min(frame.shape[1], x+w+pad), min(frame.shape[0], y+h+pad)
        crop = frame[self.y:self.y1, self.x:self.x1]
        self.scale = min(1., max_side/max(crop.shape[:2]))
        self.reference = cv2.resize(crop, None, fx=self.scale, fy=self.scale)
        self.height, self.width = self.reference.shape[:2]
        self.size = (self.width, self.height)
        self.gray = cv2.resize(cv2.cvtColor(self.reference, cv2.COLOR_BGR2GRAY), (256, 256))
        self.gray = self.gray.astype(np.float32)/255
        self.lab = cv2.GaussianBlur(cv2.cvtColor(self.reference, cv2.COLOR_BGR2LAB), (3, 3), .7)
        self.mask = np.zeros(self.reference.shape[:2], np.uint8)
        points = np.rint((target.outline()-[self.x, self.y])*self.scale).astype(np.int32)
        cv2.fillPoly(self.mask, [points], 255)
        self.mask = cv2.erode(self.mask, np.ones((3, 3), np.uint8))
        self.small_mask = cv2.resize(self.mask, (256, 256), interpolation=cv2.INTER_NEAREST)
        self.unsquash = _unsquash(self.mask)
        self.warp = np.eye(2, 3, dtype=np.float32)
        self.matrix = np.eye(2, 3, dtype=float)

    def align(self, frame):
        crop = frame[self.y:self.y1, self.x:self.x1]
        if crop.size == 0:
            return None
        image = cv2.resize(crop, self.size)
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (256, 256)).astype(np.float32)/255
        try:
            quality, warp = cv2.findTransformECC(self.gray, gray, self.warp.copy(),
                cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-4),
                self.small_mask, 5)
        except cv2.error:
            return None
        if quality < .85 or not np.isfinite(warp).all():
            return None
        # Reject a substantial camera move rather than manufacturing novelty.
        if abs(np.linalg.det(warp[:, :2])-1) > .25 or np.linalg.norm(warp[:, 2]) > 32:
            return None
        self.warp = warp
        scale = np.array([256/self.width, 256/self.height])
        matrix = warp.astype(float).copy()
        matrix[:, :2] *= scale[None, :]/scale[:, None]
        matrix[:, 2] /= scale
        self.matrix = matrix
        return cv2.warpAffine(image, matrix, self.size,
                             flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def correct_illumination(self, image):
        sample_mask = self.mask[::6, ::6] > 0
        source = image[::6, ::6][sample_mask].astype(float)
        reference = self.reference[::6, ::6][sample_mask].astype(float)
        sq = np.quantile(source, [.2, .5, .8], axis=0)
        rq = np.quantile(reference, [.2, .5, .8], axis=0)
        gain = np.clip((rq[2]-rq[0])/np.maximum(sq[2]-sq[0], 10), .7, 1.4)
        offset = np.clip(rq[1]-gain*sq[1], -35, 35)
        return np.uint8(np.clip(image.astype(np.float32)*gain+offset, 0, 255))

    def difference(self, image, threshold=22, *, corrected=False, whole=False):
        """Changed pixels on the board, or in the whole registered image (whole=True)."""
        if not corrected:
            image = self.correct_illumination(image)
        lab = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), (3, 3), .7)
        delta = lab.astype(np.float32)-self.lab
        # Robust global illumination correction uses board pixels, not balls.
        sample = delta[::4, ::4][self.mask[::4, ::4] > 0]
        delta -= np.median(sample, axis=0)
        changed = np.uint8(np.max(np.abs(delta), axis=2) > threshold)
        if not whole:
            changed *= self.mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel)

    def to_image(self, ball):
        p = self.matrix[:, :2] @ ball.center+self.matrix[:, 2]
        r = ball.radius*np.sqrt(abs(np.linalg.det(self.matrix[:, :2])))
        return replace(ball, center=tuple(p/self.scale+[self.x, self.y]), radius=float(r/self.scale))


def _unsquash(mask):
    """2x2 matrix that turns the board outline (an ellipse when seen obliquely) into a circle.

    A ball is squashed like the board, so its shape is judged after this matrix.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours or len(max(contours, key=len)) < 5:
        return np.eye(2)
    _, (w, h), angle = cv2.fitEllipse(max(contours, key=len))
    if min(w, h) <= 0:
        return np.eye(2)
    t = np.deg2rad(angle)
    rotation = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return rotation @ np.diag([min(w, h)/w, min(w, h)/h]) @ rotation.T


def foreground_circles(image, changed, board_mask, *, min_fill=.28, min_roundness=.35, unsquash=None):
    """Filled circular changes, in registered pixels; excludes thin stroke residuals.

    unsquash (RegisteredBoard.unsquash) makes an obliquely seen ball round before judging
    whether a blob is elongated, so a single ball is not split into two.
    """
    diameter = min(image.shape[:2])
    if unsquash is not None:  # the short side of an obliquely seen board is shortened too
        diameter = min(max(image.shape[:2]), diameter/np.linalg.svd(unsquash, compute_uv=False).min())
    min_r, max_r = max(3., .009*diameter), .05*diameter
    contours, _ = cv2.findContours(changed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(12, np.pi*min_r**2*.25):
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        # A merged blob can contain two touching spheres or one sphere plus a
        # narrow shadow/text residual. Distance peaks keep the thick spherical
        # portions while rejecting thin tails. Only separated strong peaks grant
        # permission to attach an overlapping observation as a distinct ball.
        bx, by, bw, bh = cv2.boundingRect(contour)
        if unsquash is None:
            elongated = max(bw,bh)/max(1,min(bw,bh)) > 1.35
        else:
            _, _, uw, uh = cv2.boundingRect(np.float32(contour[:, 0] @ unsquash.T))
            elongated = max(uw,uh)/max(1,min(uw,uh)) > 1.35
        if elongated or radius > max_r:
            local = np.zeros((bh+4,bw+4),np.uint8)
            shifted = contour-np.array([[[bx-2,by-2]]])
            cv2.drawContours(local,[shifted],-1,255,-1)
            distance = cv2.distanceTransform(local,cv2.DIST_L2,5)
            maxima = (distance >= cv2.dilate(distance,np.ones((3,3),np.uint8))-.01)
            points = np.argwhere(maxima & (distance >= max(min_r,.75*distance.max())))
            peaks=[]
            for py,px in sorted(points,key=lambda p:distance[tuple(p)],reverse=True):
                r = float(distance[py,px])
                if r>max_r or any(np.hypot(px-qx,py-qy)<1.2*max(r,qr) for qx,qy,qr in peaks):
                    continue
                peaks.append((int(px),int(py),r))
            if peaks:
                for px,py,r in peaks:
                    center=(float(px+bx-2),float(py+by-2))
                    if board_mask[int(center[1]),int(center[0])]:
                        candidates.append(BallCandidate(center,r,edge_support=1.,separable=len(peaks)>1))
                continue
        if not min_r <= radius <= max_r:
            continue
        perimeter = cv2.arcLength(contour, True)
        fill = area/(np.pi*radius**2)
        roundness = 4*np.pi*area/max(perimeter**2, 1)
        if fill < min_fill or roundness < min_roundness:
            continue
        px, py = int(round(x)), int(round(y))
        if not (0 <= py < changed.shape[0] and 0 <= px < changed.shape[1] and board_mask[py, px]):
            continue
        candidates.append(BallCandidate((float(x), float(y)), float(radius),
                                       edge_support=float(fill), contrast=float(roundness)))
    return sorted(candidates, key=lambda c: c.edge_support, reverse=True)


def novel_candidates(frame, target, board, image, changed):
    """Prefer complete foreground objects; use Hough only for unresolved blobs.

    This avoids replacing a stable, filled object's centre with a fluctuating
    circle fitted to a nearby printed stroke. Empty scenes require no Hough pass.
    """
    accepted = foreground_circles(image, changed, board.mask, unsquash=board.unsquash)
    filled = list(accepted)
    unresolved = changed.copy()
    for c in filled:
        cv2.circle(unresolved, tuple(np.rint(c.center).astype(int)), round(c.radius*1.5), 0, -1)
    if cv2.countNonZero(unresolved) < max(20, (min(image.shape[:2])*.009)**2*np.pi):
        return accepted
    inverse = cv2.invertAffineTransform(board.matrix)
    for candidate in detect_balls(frame, target):
        point = inverse[:, :2] @ ((np.array(candidate.center)-[board.x,board.y])*board.scale)+inverse[:, 2]
        radius = candidate.radius*board.scale/np.sqrt(abs(np.linalg.det(board.matrix[:, :2])))
        px, py = np.rint(point).astype(int)
        rr = max(2, round(radius*.65))
        if px-rr<0 or py-rr<0 or px+rr>=board.width or py+rr>=board.height:
            continue
        yy,xx=np.ogrid[-rr:rr+1,-rr:rr+1]
        fraction = (changed[py-rr:py+rr+1,px-rr:px+rr+1][xx*xx+yy*yy<=rr*rr]>0).mean()
        if fraction < .6 or candidate.edge_support < .5:
            continue
        if any(np.linalg.norm(point-c.center) < 1.3*max(radius,c.radius) for c in filled):
            continue
        accepted.append(replace(candidate,center=tuple(point),radius=float(radius),
                                edge_support=float(fraction+candidate.brightness)))
    return accepted


# ボールの影．明るさを補正した Lab 画像(L は 0〜255)で，円の内側(半径の SHADOW_INSIDE 倍)が背景より
# 平均で SHADOW_DARK より暗くなり，明るさの差の標準偏差が SHADOW_FLAT より小さく(一様に暗い)，
# 色(a, b)の差の平均が SHADOW_COLOR より小さいものは，ボールとして数えない．
# ただし，近く(大きいほうの半径の SHADOW_NEAR 倍以内)に影でないボールの候補か確定したボールがあるときだけ．
# 2.5m の実写(data/virtual_truth_250.mp4)の確定の時点で，影は標準偏差 3〜12・色 2〜11 で，ボールの中心から
# 半径の 1.2〜3.4 倍の所にあった(3.4 倍は，影の近い所がボールと一緒に背景になったあとに残った下の端)．
# 黄の区画の赤いボールも標準偏差 12.8・色 14 と影に近いので，近さも条件にする．
SHADOW_INSIDE = .7
SHADOW_DARK = 10
SHADOW_FLAT = 18
SHADOW_COLOR = 12
SHADOW_NEAR = 4
# 背景の色(a, b)の長さがこれ以下なら灰色(白線・数字)とみなし，色の差をそのまま色合いの変わり方にする
SHADOW_GRAY = 5

# Smallest radius of a new ball relative to the median radius of the confirmed balls.
MIN_BALL_SIZE = .5

# How far from the center of a confirmed ball (relative to its radius) the changed area it
# belongs to becomes background with it (NovelBallTracker._remember_attached).
BALL_REST = 2.5

# Smallest radius of a ball relative to the target's outer radius, used when no scored ball
# tells the real size (at startup, after a reset, and when comparing the backgrounds before and
# after rebuilding). The synthetic balls are 0.065; residuals of the two views were about 0.02,
# and the thin strip left where a head covering the rim moved away split into pieces of 0.02-0.033.
TARGET_MIN_SIZE = .035

# 明るさを補正したLab画像で，球の差として残す値．同じ緑の区画に付いた緑の球は
# 差が18以下の本体と，差の大きい小さな影に分かれるので，本体の差も拾って丸い領域にする．
BALL_CHANGE = 12

# D を押して背景を記録したあと，人や手が的の前にいる・重ね合わせられない・的が見つからない状態が
# この秒数続いたら，その D を取り消す(D を押し直してもらう)．その間に付いたボールは数えない．
# 人が出たあとに探し直すと，手の跡や影をボールとして数えた．1フレームだけ的の検出が落ちても取り消さないよう少し待つ
CANCEL_SECONDS = .3

# 背景を記録している間に，的の写りのくっきり具合(ラプラシアンの分散)の最大と最小の比がこれを超えたら，
# ピントが合い直している途中とみなして記録をやり直す．ぼやけた画面を背景にしたあとピントが合うと，
# 的の数字や線をボールとして数えた．止まっているときの比は録画で 1.03 ほど(中央値)
SHARP_STEADY = 1.1


def _sharpness(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mask > 0].var())

# A head or a hand in front of the board comes from outside it; a ball stays on it. A change
# outside the board larger than OCCLUDER_AREA (relative to the square of the outer radius; a ball
# sticking out over the rim is below 0.006) marks the changes on the board within OCCLUDER_REACH
# (relative to the outer radius) of it, and the changed areas they belong to, as not balls.
# When they stay still for the confirmation time, they become background, so what is left
# after the head moves away is not counted either.
OCCLUDER_AREA = .01
OCCLUDER_REACH = .15
# Changes outside the board thinner than this (relative to the outer radius) are not counted as an occluder.
OCCLUDER_THICKNESS = .03
# Pixels at the edge of the registered image, which change when the alignment shifts a little.
OCCLUDER_MARGIN = 4

# While recording the background, a frame that differs from the previous one in more than this
# fraction of the board means something is moving in front of it; the recording starts again
# so the background does not keep a person or a hand that moves away later.
STILL_CHANGE = .01


def _occluder(board, whole, changed):
    """Pixels of changed (on the board) that a head or a hand in front of it made, or None.

    whole: changed pixels in the whole registered image (RegisteredBoard.difference(whole=True)).
    See OCCLUDER_AREA.
    """
    outer = np.sqrt(cv2.countNonZero(board.mask)/np.pi)
    outside = whole.copy()
    outside[board.mask > 0] = 0
    m = OCCLUDER_MARGIN
    outside[:m], outside[-m:], outside[:, :m], outside[:, -m:] = 0, 0, 0, 0
    # Thin residuals along the rim (the two views of a moved target do not line up exactly) are not a head.
    thin = 2*round(OCCLUDER_THICKNESS*outer/2)+1
    outside = cv2.morphologyEx(outside, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(outside)
    large = 1+np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > OCCLUDER_AREA*outer**2)
    if not len(large):
        return None
    occluder = np.uint8(np.isin(labels, large))
    size = 2*round(OCCLUDER_REACH*outer)+1
    near = cv2.dilate(occluder, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    _, labels = cv2.connectedComponents(changed)
    touched = np.unique(labels[(near > 0) & (changed > 0)])
    return occluder | np.uint8(np.isin(labels, touched[touched > 0])) | (near & (changed > 0))


def _ballness(lab, center, radius):
    """How much of the inside of a circle has colors not found in the ring around it, in Lab.

    The printed strokes under a ball continue outside it, so the board explains its own colors;
    a ball, even of the color of its sector, is shaded and does not. Comparing this before and
    after a change tells a ball attached from a ball removed. The ring reaches 3 radii so that a
    white digit under a ball is explained by the white lines; the 75th percentile picks up the
    shaded part of a ball of the color of its sector.
    """
    x, y = np.asarray(center, float)
    outer = 3*radius
    x0, y0 = max(0, int(x-outer)), max(0, int(y-outer))
    x1, y1 = min(lab.shape[1], int(x+outer)+1), min(lab.shape[0], int(y+outer)+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    distance = np.hypot(xx-x, yy-y)
    window = lab[y0:y1, x0:x1].astype(np.float32)
    inside, ring = window[distance <= .8*radius], window[(distance >= 1.3*radius) & (distance <= outer)]
    if not len(inside) or not len(ring):
        return 0.
    inside, ring = inside[::max(1, len(inside)//150)], ring[::max(1, len(ring)//300)]
    nearest = np.linalg.norm(inside[:, None]-ring[None], axis=2).min(axis=1)
    return float(np.percentile(nearest, 75))


def _shadow_stats(lab, background, center, radius):
    """円の内側(半径の SHADOW_INSIDE 倍)で，背景からの明るさの差の平均と標準偏差，色合いの変わり方の平均を返す．

    影は色を灰色の側へ薄くするだけで，色合いは変えない．色(a, b)の差のうち，背景の色の向きに沿って
    薄くなった分は数えず，向きから外れた分と，濃くなった分だけを色合いの変わり方とする．
    """
    x, y = np.asarray(center, float)
    reach = SHADOW_INSIDE*radius
    x0, y0 = max(0, int(x-reach)), max(0, int(y-reach))
    x1, y1 = min(lab.shape[1], int(x+reach)+1), min(lab.shape[0], int(y+reach)+1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.hypot(xx-x, yy-y) <= reach
    if not inside.any():
        return 0., 0., 0.
    before = background[y0:y1, x0:x1][inside].astype(np.float32)
    delta = lab[y0:y1, x0:x1][inside].astype(np.float32)-before
    chroma = before[:, 1:]-128
    length = np.linalg.norm(chroma, axis=1, keepdims=True)
    direction = np.where(length > SHADOW_GRAY, chroma/np.maximum(length, 1e-6), 0)
    along = (delta[:, 1:]*direction).sum(1)
    across = np.linalg.norm(delta[:, 1:]-along[:, None]*direction, axis=1)
    return float(delta[:, 0].mean()), float(delta[:, 0].std()), float((across+np.maximum(along, 0)).mean())


def _is_shadow(lab, background, center, radius):
    """ボールの影のように見えるか．影は背景より一様に暗くなるだけで，色はほとんど変わらない．

    ボールは，区画と同じ色でも光の当たる所と陰になる所があるので，明るさの差がばらつく．
    """
    dark, spread, color = _shadow_stats(lab, background, center, radius)
    return dark < -SHADOW_DARK and spread < SHADOW_FLAT and color < SHADOW_COLOR


def _without_shadows(lab, background, candidates, confirmed):
    """ボールのすぐそばにある影を候補から除く．

    影はボールがなければできないので，影のように見えても，近く(大きいほうの半径の SHADOW_NEAR 倍以内)に
    影でない候補か確定したボールがなければ残す(一様に暗く写るボールを消さないため)．
    """
    shadow = [_is_shadow(lab, background, c.center, c.radius) for c in candidates]
    balls = [(np.asarray(c.center), c.radius) for c, s in zip(candidates, shadow) if not s]
    balls += [(np.asarray(b.center), b.radius) for b in confirmed]
    return [c for c, s in zip(candidates, shadow)
            if not s or not any(np.linalg.norm(np.asarray(c.center)-p) < SHADOW_NEAR*max(c.radius, r) for p, r in balls)]


def _moved(previous, image, mask):
    """Whether something moved in front of the board between two aligned images (see STILL_CHANGE).

    Thin changes along printed strokes (a jitter of a pixel or so) are removed; a moving
    head or hand leaves thick areas.
    """
    delta = np.uint8(np.max(cv2.absdiff(previous, image), axis=2) > 30)*(mask > 0)
    delta = cv2.morphologyEx(delta, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return np.count_nonzero(delta) > STILL_CHANGE*np.count_nonzero(mask)


def _continue_pending(lab, previous, changed, pending, candidates):
    """一度見つけた球は，背景との差と画像の安定を確かめて確認を続ける．"""
    if not pending or previous is None or previous.shape != lab.shape:
        return candidates
    previous_lab = cv2.GaussianBlur(cv2.cvtColor(previous, cv2.COLOR_BGR2LAB), (3, 3), .7)
    result = list(candidates)
    for track in pending:
        if any(np.linalg.norm(np.asarray(c.center) - track.anchor) < .8 * max(c.radius, track.radius)
               for c in result):
            continue
        px, py = np.rint(track.anchor).astype(int)
        rr = max(2, round(.65 * track.radius))
        if px-rr < 0 or py-rr < 0 or px+rr >= lab.shape[1] or py+rr >= lab.shape[0]:
            continue
        yy, xx = np.ogrid[-rr:rr+1, -rr:rr+1]
        circle = xx*xx + yy*yy <= rr*rr
        region = np.s_[py-rr:py+rr+1, px-rr:px+rr+1]
        fraction = np.mean(changed[region][circle] > 0)
        delta = np.max(cv2.absdiff(lab[region], previous_lab[region]), axis=2)[circle]
        # 新しい差が球の中心付近に残り，前の画像から動いていないときだけ補う．
        # 数字を隠した球では，丸い形や色の判定を毎回取り直すと確認が途切れる．
        if fraction >= .6 and np.median(delta) <= 6:
            result.append(BallCandidate(tuple(track.anchor), track.radius, edge_support=float(fraction)))
    return result


def _to_board_pixels(board, point):
    """Image pixels (one point or rows of points) to the registered pixels of board (inverse of RegisteredBoard.to_image)."""
    inverse = cv2.invertAffineTransform(board.matrix)
    return ((np.asarray(point, float)-[board.x, board.y])*board.scale) @ inverse[:, :2].T+inverse[:, 2]


class NovelBallTracker:
    """Frozen startup background plus continuous .6 s attachment confirmation.

    Resetting scores records the background again as at startup, so objects
    visible at reset, including unconfirmed ones, cannot become a new throw.
    """
    def __init__(self, confirm_seconds=.6, analysis_interval=.075, analysis_max_side=640,
                 virtual=None, rebuild_seconds=.5, gated=False, detect_seconds=0.):
        if analysis_max_side < 256:
            raise ValueError('Ball analysis size must be at least 256 pixels')
        # gated: look for new balls only while detecting (arm), as the robot does: find the target,
        # arm, shoot, detect the ball, aim again. Between shots the camera moves; comparing the
        # backgrounds before and after a move made false balls, so nothing is counted then, and the
        # scored balls are drawn from the virtual board on the target where it is now.
        self.gated = gated
        # 背景を記録してからボールを待つ秒数．0 以下なら，ボールを見つけるか次に検出を始めるまで待ち続ける
        self.detect_seconds = detect_seconds
        self._armed = False
        self._arm_requested = False
        self._armed_until = None
        self._target = None  # the target of the last frame, to draw the scored balls on it
        self.attachments = AttachmentTracker(confirm_seconds)
        self.analysis_interval = analysis_interval
        self.analysis_max_side = analysis_max_side
        self.board = None
        self.status = 'waiting'
        self.timestamp = 0.
        self._last_analysis = float('-inf')
        self._startup_time = None
        self._startup = []
        self._startup_sharp = []
        self._restart = False  # record the background again at the next aligned frame (reset_scores)
        self.candidates = []
        self._knn = None
        self._reserved = None
        # When the board cannot be aligned for rebuild_seconds (the target or camera moved, or the
        # target left the view and came back elsewhere), record the background again at the current
        # pose. Balls already scored are carried over from the virtual board (virtual_board.VirtualBoard),
        # which keeps them relative to the target, so they are not counted twice.
        self.virtual = virtual
        self.rebuild_seconds = rebuild_seconds
        self._unaligned_since = None
        self._relocating = False
        self._aligned_target = None  # the target of the last aligned frame
        self._previous = None  # (board, target) before rebuilding, to find balls attached while away
        self._occluded_since = None  # when something in front of the board was first seen (_without_occluders)
        # D を押して検出している間に，人や手が的の前にいる(重ね合わせられないときも含む)．アプリは的なしとして扱う
        self.occluded = False
        self.cancelled = False  # 検出中に人や手が入って，D を取り消した(次に D を押すまで)
        self._interrupted_since = None
        self._last_corrected = None  # the previous analysed image, to see whether the occluder is still

    def _background_model(self):
        self._knn = cv2.createBackgroundSubtractorKNN(history=200, dist2Threshold=400, detectShadows=True)
        for _ in range(12):
            self._knn.apply(self.board.reference, learningRate=.5)

    def _remember_attached(self, image, balls, changed=None):
        """Confirmed balls become local background; their IDs remain reserved.

        This prevents two touching balls from forever being one foreground blob.
        The fixed difference still sees a second ball that covers part of the
        first, while the adaptive model cannot revive the already-scored ball.
        The changed area the ball belongs to (within BALL_REST of its center) becomes
        background too: a ball of the color of its sector is often found from a part of
        it, and the rest of it must not become another ball later.
        """
        if self._reserved is None:
            self._reserved = np.zeros(self.board.mask.shape, np.uint8)
        labels = cv2.connectedComponents(changed)[1] if changed is not None else None
        for ball in balls:
            patch = np.zeros_like(self._reserved)
            center = tuple(np.rint(ball.center).astype(int))
            cv2.circle(patch, center, round(ball.radius*1.5), 255, -1)
            if labels is not None:
                near = np.zeros_like(patch)
                cv2.circle(near, center, round(ball.radius*BALL_REST), 255, -1)
                own = np.unique(labels[(patch > 0) & (changed > 0)])
                rest = np.uint8(np.isin(labels, own[own > 0]))*near
                patch |= cv2.dilate(rest, np.ones((5, 5), np.uint8))
            self.board.reference[patch>0] = image[patch>0]
            self._reserved |= patch
        if balls:
            self.board.lab = cv2.GaussianBlur(cv2.cvtColor(self.board.reference, cv2.COLOR_BGR2LAB), (3, 3), .7)

    def _without_occluders(self, corrected, changed, timestamp):
        """changed without what a head or a hand in front of the board made (see OCCLUDER_AREA)."""
        board = self.board
        occluder = _occluder(board, board.difference(corrected, 18, corrected=True, whole=True), changed)
        previous, self._last_corrected = self._last_corrected, corrected
        if previous is not None and previous.shape != corrected.shape:
            previous = None  # from the board before rebuilding
        if occluder is None:
            self._occluded_since = None
            return changed
        changed = changed.copy()
        changed[occluder > 0] = 0
        if self._occluded_since is None or previous is None or _moved(previous, corrected, occluder):
            self._occluded_since = timestamp
        elif timestamp-self._occluded_since >= self.attachments.confirm_seconds:
            area = cv2.dilate(occluder, np.ones((5, 5), np.uint8)) > 0
            board.reference[area] = corrected[area]
            board.lab = cv2.GaussianBlur(cv2.cvtColor(board.reference, cv2.COLOR_BGR2LAB), (3, 3), .7)
            self._background_model()
            self._occluded_since = None
        return changed

    def _rebuild(self, frame, target, timestamp):
        """Start recording the background again at the current pose (see __init__)."""
        self._previous = (self.board, self._aligned_target) if self._aligned_target is not None else None
        if self.gated:  # nothing is counted from comparing the backgrounds before and after a move
            self._previous, self._armed_until = None, None
        self.board = RegisteredBoard(frame, target, max_side=self.analysis_max_side)
        self._startup_time = timestamp
        self._startup = []
        self._relocating = True
        self._unaligned_since = None
        self._restart = False  # the new background already includes everything visible
        self.attachments.pending.clear()
        self.attachments.confirmed = []  # their coordinates belong to the old board
        self._reserved = None
        self._occluded_since = None
        self._last_corrected = None  # its size belongs to the old board

    def recover(self, frame, target, timestamp):
        """After an error in update, record the background again at the current pose.

        The camera is expected to move, so an error must not stop the game: the scored balls
        are carried over from the virtual board as when the target moved. Without a target,
        the background is recorded when it is found again.
        """
        self.attachments.pending.clear()
        if target is None or self.board is None:
            self._restart = True
            return
        self._aligned_target = None  # the old background may be what failed
        try:
            self._rebuild(frame, target, timestamp)
        except Exception:  # start over as at startup; the scored balls stay on the virtual board
            self.board = None
            self._startup, self._startup_time, self._relocating = [], None, False
            self.attachments.confirmed = []

    def _carry_over(self, target):
        """Scored balls become confirmed balls of the new board, keeping their IDs.

        They are already in the new background; confirming them also stops nearby
        changes from becoming a new ball and keeps the adaptive model off them.
        """
        if self.virtual is None:
            return
        scale = self.board.scale/np.sqrt(abs(np.linalg.det(self.board.matrix[:, :2])))
        self._reserved = np.zeros(self.board.mask.shape, np.uint8)
        for ball_id, point, radius in self.virtual.balls_in_image(target):
            point = _to_board_pixels(self.board, point)
            ball = AttachedBall(ball_id, tuple(point), float(radius*scale), self.timestamp)
            self.attachments.confirmed.append(ball)
            cv2.circle(self._reserved, tuple(np.rint(point).astype(int)), round(ball.radius*1.5), 255, -1)

    def _attached_while_away(self, target):
        """Balls that appeared while the board could not be aligned, as new confirmed balls in image pixels.

        The previous background is mapped onto the new one through the virtual target
        coordinates (a homography between the two views of the flat board). New filled
        circles that are not carried-over balls were attached while away. Both images
        were stable over the startup median, so no further confirmation is needed.
        """
        previous, self._previous = self._previous, None
        if previous is None:
            return []
        old_board, old_target = previous
        angles, radii = np.meshgrid(np.arange(0, 360, 22.5), (.3, .55, .8, 1.))
        old_points = np.float32(_to_board_pixels(old_board, np.column_stack(from_board(old_target, angles.ravel(), radii.ravel()))))
        new_points = np.float32(_to_board_pixels(self.board, np.column_stack(from_board(target, angles.ravel(), radii.ravel()))))
        homography, _ = cv2.findHomography(old_points, new_points)
        if homography is None:
            return []
        old = cv2.warpPerspective(old_board.reference, homography, self.board.size, flags=cv2.INTER_AREA)
        seen = cv2.warpPerspective(old_board.mask, homography, self.board.size, flags=cv2.INTER_NEAREST)
        changed = self.board.difference(old)  # old image against the new background
        changed[cv2.erode(seen, np.ones((5, 5), np.uint8)) == 0] = 0
        # A head or a hand in front of the board in one of the two backgrounds is not a ball.
        whole = self.board.difference(old, whole=True)
        whole[cv2.erode(np.uint8(old.any(axis=2)), np.ones((5, 5), np.uint8)) == 0] = 0
        occluder = _occluder(self.board, whole, changed)
        if occluder is not None:
            changed[occluder > 0] = 0
        # Small residuals of the two views line up along printed strokes and the rim; keep only
        # ball-sized circles: the size of scored balls when known, otherwise AWAY_MIN_SIZE.
        outer = np.sqrt(cv2.countNonZero(self.board.mask)/np.pi)
        sizes = [h.size for h in self.virtual.hits if h.size > 0] if self.virtual is not None else []
        low, high = ((.6*np.median(sizes)*outer, 1.6*np.median(sizes)*outer) if sizes
                     else (TARGET_MIN_SIZE*outer, np.inf))
        new_balls = []
        old_lab = cv2.GaussianBlur(cv2.cvtColor(old, cv2.COLOR_BGR2LAB), (3, 3), .7)
        for candidate in foreground_circles(self.board.reference, changed, self.board.mask):
            point = np.asarray(candidate.center)
            if not low <= candidate.radius <= high:
                continue
            if _ballness(self.board.lab, point, candidate.radius) <= _ballness(old_lab, point, candidate.radius):
                continue  # removed while away, not attached
            if any(np.linalg.norm(point-b.center) < candidate.radius+b.radius
                   for b in self.attachments.confirmed+new_balls):
                continue
            ball = AttachedBall(self.attachments._next_id, tuple(point), candidate.radius, self.timestamp)
            self.attachments._next_id += 1
            new_balls.append(ball)
        self.attachments.confirmed.extend(new_balls)
        if new_balls:
            if self._reserved is None:
                self._reserved = np.zeros(self.board.mask.shape, np.uint8)
            for ball in new_balls:
                cv2.circle(self._reserved, tuple(np.rint(ball.center).astype(int)), round(ball.radius*1.5), 255, -1)
        return [self.board.to_image(b) for b in new_balls]

    def _interrupt(self, timestamp):
        """検出中(背景を記録したあと)に的が見えない．CANCEL_SECONDS 続いたら，この D を取り消す．"""
        if not (self.gated and self._armed and self._startup_time is None):
            return
        if self._interrupted_since is None:
            self._interrupted_since = timestamp
        elif timestamp-self._interrupted_since >= CANCEL_SECONDS:
            self._armed, self.cancelled, self._interrupted_since = False, True, None
            self.attachments.pending.clear()

    def arm(self):
        """Start detecting (gated): record the background at the next frame with the target, then
        count the first new ball, or give up after detect_seconds (never, if it is 0). Call it before
        shooting, and shoot when status becomes 'tracking' (the background must not include the ball).
        Calling it again while detecting records the background again and starts over (外れた発射の次など)."""
        self._arm_requested = True

    @property
    def armed(self):
        return self._armed or self._arm_requested

    @property
    def confirmed(self):
        if self.gated and self.virtual is not None:
            # From the virtual board, so they follow the target while the camera moves between shots.
            return [AttachedBall(ball_id, point, radius, 0.)
                    for ball_id, point, radius in self.virtual.balls_in_image(self._target)] if self._target else []
        return [self.board.to_image(b) for b in self.attachments.confirmed] if self.board else []

    @property
    def pending(self):
        return [self.board.to_image(AttachedBall(0, tuple(t.anchor), t.radius, t.first_seen))
                for t in self.attachments.pending] if self.board else []

    def reset_scores(self, frame=None, target=None):
        """Forget the counted balls and record the background again from the next aligned frames.

        One frame at the moment of the reset is not used as the background: a head or a hand
        that moved a little right after it left changes that became new balls 0.6 s later.
        Ball IDs keep increasing, because ScoreKeeper does not count an ID it has seen.
        """
        self.attachments.pending.clear()
        self.attachments.confirmed = []
        self._reserved = None
        self._previous = None
        self._relocating = False
        self._restart = True

    def update(self, frame, target, timestamp):
        self.timestamp = timestamp
        self._target = target
        self.occluded = False
        if target is None:
            self.status = 'no_target'
            self.attachments.missing(timestamp)
            self._interrupt(timestamp)
            return []
        if timestamp-self._last_analysis < self.analysis_interval:
            return []
        self._last_analysis = timestamp
        if self.gated and (not self._armed or self._arm_requested):
            if not self._arm_requested:
                self.status = 'cancelled' if self.cancelled else 'idle'
                self.attachments.pending.clear()
                return []
            self._arm_requested, self._armed, self.cancelled = False, True, False
            self._interrupted_since = None
            self._aligned_target = None
            self._rebuild(frame, target, timestamp)  # records the background, carrying the scored balls over
        if self.board is None:
            self.board = RegisteredBoard(frame, target, max_side=self.analysis_max_side)
            self._startup_time = timestamp
        image = self.board.align(frame)
        if image is None:
            self.status = 'unaligned'
            self.attachments.missing(timestamp)
            # 検出している間はカメラを動かさない前提なので，背景を記録し直さずに，また重ね合わせられるまで待つ．
            # 人が的を隠して重ね合わせられないとき，記録し直すと，その間に付いたボールが背景に入った
            self.occluded = self.gated
            self._interrupt(timestamp)
            if self._unaligned_since is None:
                self._unaligned_since = timestamp
            elif self.gated:
                pass
            elif timestamp-self._unaligned_since >= self.rebuild_seconds:
                self._rebuild(frame, target, timestamp)
            return []
        self._unaligned_since = None
        self._aligned_target = target
        if self._restart:
            self._restart = False
            self._startup_time = timestamp
            self._startup = []
        if self._startup_time is not None:
            sharp = _sharpness(image, self.board.mask)
            if self._startup and (_moved(self._startup[-1], image, self.board.mask)
                                  or max(self._startup_sharp + [sharp]) > SHARP_STEADY*min(self._startup_sharp + [sharp])):
                self._startup_time = timestamp
                self._startup = []
            if not self._startup:
                self._startup_sharp = []
            self._startup.append(image)
            self._startup_sharp.append(sharp)
            self._startup, self._startup_sharp = self._startup[-8:], self._startup_sharp[-8:]
            self.status = 'relocating' if self._relocating and not self.gated else 'initializing'
            if timestamp-self._startup_time < .6 or len(self._startup) < 5:
                return []
            median = np.median(self._startup, axis=0).astype(np.uint8)
            self.board.reference = median
            self.board.lab = cv2.GaussianBlur(cv2.cvtColor(median, cv2.COLOR_BGR2LAB), (3, 3), .7)
            self._startup_time = None
            self._startup.clear()
            self._background_model()
            if self._relocating:
                self._carry_over(target)
                self._relocating = False
                return self._attached_while_away(target)
            return []
        if self.gated:
            if self._armed_until is None:
                self._armed_until = timestamp+self.detect_seconds if self.detect_seconds > 0 else np.inf
            elif timestamp > self._armed_until:  # no ball came
                self._armed = False
                self.status = 'idle'
                self.attachments.pending.clear()
                return []
        corrected = self.board.correct_illumination(image)
        if self.gated:
            # 人や手が的の前にいる間はボールを探さない(検出している間は的がしっかり写っている前提)．
            # 人が写った画像を丸ごと調べると重く，アプリが止まって見えた．続いたら D を取り消す(_interrupt)
            whole = self.board.difference(corrected, 18, corrected=True, whole=True)
            if _occluder(self.board, whole, self.board.difference(corrected, BALL_CHANGE, corrected=True)) is not None:
                self.status, self.occluded = 'no_target', True
                self.attachments.missing(timestamp)
                self._last_corrected = None
                self._interrupt(timestamp)
                return []
            self._interrupted_since = None
        changed = self.board.difference(corrected, BALL_CHANGE, corrected=True)
        adaptive = np.uint8(self._knn.apply(corrected, learningRate=.001) == 255)*self.board.mask
        adaptive = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if self._reserved is not None:
            adaptive[self._reserved>0] = 0
        changed = cv2.bitwise_or(changed, adaptive)
        previous = self._last_corrected
        changed = self._without_occluders(corrected, changed, timestamp)
        accepted = novel_candidates(frame, target, self.board, image, changed)
        if self.attachments.confirmed:
            # Balls are all the same size: much smaller changes next to them are not balls.
            size = MIN_BALL_SIZE*np.median([b.radius for b in self.attachments.confirmed])
        else:
            size = TARGET_MIN_SIZE*np.sqrt(cv2.countNonZero(self.board.mask)/np.pi)
        accepted = [c for c in accepted if c.radius >= size]
        # A ball that was in the background and was removed leaves a change too (see _ballness).
        lab = cv2.GaussianBlur(cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB), (3, 3), .7)
        accepted = [c for c in accepted
                    if _ballness(lab, c.center, c.radius) > _ballness(self.board.lab, c.center, c.radius)]
        if self.attachments.confirmed:
            # Previously accepted surfaces are now background. A newly changed
            # filled object may be a separate sphere even if it touches an old ID.
            accepted = [replace(c, separable=True) for c in accepted]
        accepted = _continue_pending(lab, previous, changed, self.attachments.pending, accepted)
        accepted = _without_shadows(lab, self.board.lab, accepted, self.attachments.confirmed)
        self.candidates = accepted
        self.status = 'tracking'
        new_balls = self.attachments.update(accepted, timestamp)
        self._remember_attached(corrected, new_balls, changed)
        if self.gated and len(new_balls) > 1:
            # 1回の発射で付くボールは1つ．同時に確定したときは，最もボールらしいものだけを数える
            # (ほかは背景に取り込み，数えない)．ピントが合い直したとき，的の数字や線を3つ同時に確定した
            new_balls = [max(new_balls, key=lambda b: _ballness(lab, b.center, b.radius)-_ballness(self.board.lab, b.center, b.radius))]
        if self.gated and new_balls:
            self._armed = False  # one shot, one ball
        return [self.board.to_image(b) for b in new_balls]
