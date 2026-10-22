"""Ball proposals; the existing target detector and scoring rules are untouched.

Work on the original-resolution board crop: shrinking the entire image to 800px
would leave these balls only about ten pixels across. Colour alone cannot
separate balls from the identically coloured board.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BallCandidate:
    center: tuple
    radius: float
    brightness: float = 0.0
    contrast: float = 0.0
    edge_support: float = 0.0
    center_lift: float = 0.0
    separable: bool = False


def detect_balls(frame, target):
    """Return circular proposals in original image pixels, not scored hits.

    ``brightness`` is the fraction of radial samples whose core is brighter
    than the surrounding board. ``edge_support`` measures colour separation
    across the circumference. Printed digits are deliberately retained here;
    appearance/change evidence and persistence are checked by BallTracker.
    """
    if target is None:
        return []
    x, y, w, h = target.bounding_box()
    x, y = max(0, x), max(0, y)
    crop = frame[y:min(frame.shape[0], y + h), x:min(frame.shape[1], x + w)]
    if min(crop.shape[:2]) < 30:
        return []
    scale = min(1.0, 720 / max(crop.shape[:2]))
    image = cv2.resize(crop, None, fx=scale, fy=scale) if scale < 1 else crop
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1)
    diameter = min(image.shape[:2])
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1.5, max(8, diameter * 0.025),
        param1=100, param2=18, minRadius=max(4, round(diameter * 0.013)),
        maxRadius=max(6, round(diameter * 0.033)))
    if circles is None:
        return []
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    direction = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    circles = circles[0]
    centers, radii = circles[:, :2], circles[:, 2]

    def sample(k, source, directions=direction):
        points = np.rint(centers[:, None] + k * radii[:, None, None] * directions).astype(int)
        return source[np.clip(points[:, :, 1], 0, image.shape[0] - 1),
                      np.clip(points[:, :, 0], 0, image.shape[1] - 1)]

    # Batch all proposals: Python loops here cost more than the image operations.
    core, outside = sample(0.55, gray).astype(float), sample(1.4, gray).astype(float)
    difference = np.linalg.norm(sample(0.75, lab) - sample(1.2, lab), axis=2)
    contrast = np.linalg.norm(np.median(sample(0.45, lab), axis=1)
                              - np.median(sample(1.4, lab), axis=1), axis=1)
    grid = np.array([(a, b) for a in (-1, -0.5, 0, 0.5, 1)
                     for b in (-1, -0.5, 0, 0.5, 1)])
    lift = np.median(sample(0.25, gray, grid), axis=1) - np.median(outside, axis=1)
    brightness, support = np.mean(core > outside + 15, axis=1), np.mean(difference > 22, axis=1)
    outline = target.outline().astype(np.float32)
    return [BallCandidate((float(x + cx / scale), float(y + cy / scale)), float(r / scale),
                          float(brightness[i]), float(contrast[i]), float(support[i]), float(lift[i]))
            for i, (cx, cy, r) in enumerate(circles)
            if cv2.pointPolygonTest(outline, (float(x + cx / scale), float(y + cy / scale)), False) >= 0]
