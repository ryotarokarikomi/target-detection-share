"""検出した的から，的に対するカメラの位置と向きを求める．

的の上の座標(cm)は，的の中心を原点とし，正面から見て右が x，上が y，的から手前(カメラのある側)が z．
8 本の白線と 2 本の白い境目が交わる点(16 点)と中心について，画像の上の位置と的の上の位置を対応させ，
カメラの内部パラメータ(calibration/camera.json．scripts/calibrate_camera.py で測る)を使って cv2.solvePnP で求める．
外縁は黒い縁の影と見分けにくく実寸がはっきりしないので使わない．

的の色の並びは 4 区画ごとに繰り返すので，色だけでは的の上下が決まらない．
区画 0 (内側の輪が青の 90 点)が始まる白線は真上の白線(layout の決まり)で，その候補は 180° 離れた2本ある．
カメラは逆さまではないとして，画像の上で上を向いているほうを真上の白線とする．
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import layout

# 白い境目(白線の中央)の半径(cm)．内側(輪 1 と輪 2 の間)，外側(輪 2 と外側の輪の間)．
# 本物の的をメジャーで測った直径 32.5cm・53cm の半分．中心の白い縁は直径 13cm，黒い縁の外側は直径 75.5cm
RING_RADII_CM = (16.25, 26.5)
CALIBRATION = Path(__file__).resolve().parents[2] / "calibration" / "camera.json"


@dataclass
class CameraPose:
    """的に対するカメラの位置と向き．"""

    rvec: np.ndarray  # 的の座標からカメラの座標への回転(cv2.Rodrigues の形)
    tvec: np.ndarray  # カメラの座標で見た的の中心の位置(cm)
    position: np.ndarray  # 的の座標で見たカメラの位置 (x, y, z)(cm)
    error: float  # 対応させた点を写し直したときの，画像の上でのずれの平均(px)

    @property
    def distance(self):
        """カメラから的の中心までの距離(cm)．"""
        return float(np.linalg.norm(self.tvec))

    @property
    def viewing_angle(self):
        """的の正面(z 軸)と，的の中心からカメラへの向きのなす角(度)．0 なら真正面から見ている．"""
        return float(np.degrees(np.arccos(self.position[2] / np.linalg.norm(self.position))))

    @property
    def azimuth(self):
        """的の中心から見たカメラの左右の向き(度)．正なら正面から見て右．"""
        return float(np.degrees(np.arctan2(self.position[0], self.position[2])))

    @property
    def elevation(self):
        """的の中心から見たカメラの上下の向き(度)．正なら上．"""
        return float(np.degrees(np.arctan2(self.position[1], np.hypot(self.position[0], self.position[2]))))


def load_camera(path=CALIBRATION):
    """calibrate_camera.py の結果から，(カメラ行列, ゆがみの係数, 画像の大きさ) を読む．"""
    data = json.loads(Path(path).read_text())
    return np.array(data["camera_matrix"]), np.array(data["distortion"]), tuple(data["image_size"])


def correspondences(target, ring_radii=RING_RADII_CM):
    """(的の上の点(cm)，画像の上の点(px)) の組を返す．中心と，各白線と白い境目が交わる点．"""
    lines = np.asarray(target.line_angles)
    n = layout.NUM_SECTORS
    # 区画 0 が始まる白線の候補(180° 離れた2本)のうち，画像の上で上を向いているもの(y が小さい向き)を真上の白線とする
    candidates = [target.sector_offset, (target.sector_offset + n // 2) % n]
    top = min(candidates, key=lambda k: np.sin(np.deg2rad(lines[k])))
    model, image = [(0.0, 0.0, 0.0)], [target.center]
    for k, a in enumerate(lines):
        phi = np.deg2rad(90 - 360 / n * ((k - top) % n))  # 真上から時計回り(正面から見て)
        for ring, radius in enumerate(ring_radii, 1):
            model.append((radius * np.cos(phi), radius * np.sin(phi), 0.0))
            image.append(target.point_at(a, target.edge_radius(ring, a)[0]))
    return np.float64(model), np.float64(image)


def estimate_pose(target, camera_matrix, distortion, ring_radii=RING_RADII_CM):
    """検出した的(画像の座標は camera_matrix を測ったときと同じ解像度)から，カメラの位置と向きを求める．求まらなければ None．"""
    model, image = correspondences(target, ring_radii)
    # 的は平らなので，平面の点に向いた方法で初めの値を求め，すべての点で当て直す
    ok, rvec, tvec = cv2.solvePnP(model, image, camera_matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(model, image, camera_matrix, distortion, rvec, tvec)
    projected = cv2.projectPoints(model, rvec, tvec, camera_matrix, distortion)[0].reshape(-1, 2)
    rotation, _ = cv2.Rodrigues(rvec)
    position = -rotation.T @ tvec.ravel()
    return CameraPose(rvec.ravel(), tvec.ravel(), position, float(np.mean(np.hypot(*(projected - image).T))))
