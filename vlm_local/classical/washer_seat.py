"""Local wrist refinement of the standing bolt's circular end face."""

import cv2
import numpy as np

from .vision import Camera

MAX_SEAT_CORRECTION_M = .006
_PIXELS_PER_M = 8000


def wrist_circle_center(
    image: np.ndarray, camera: Camera, prior: np.ndarray, radius: float,
    *, inside_bright: bool = True,
) -> np.ndarray | None:
    half = int(np.ceil((radius + MAX_SEAT_CORRECTION_M + .002) * _PIXELS_PER_M))
    offsets = np.arange(-half, half + 1) / _PIXELS_PER_M
    x, y = np.meshgrid(prior[0] + offsets, prior[1] + offsets)
    u, v, depth = camera.project(np.stack((x, y, np.full_like(x, prior[2])), axis=-1))
    if (np.any(depth <= .02) or np.any(u < 1) or np.any(u >= camera.width - 1)
            or np.any(v < 1) or np.any(v >= camera.height - 1)):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    planar = cv2.remap(gray, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    planar = cv2.GaussianBlur(planar, (5, 5), 0).astype(float)
    grid = np.arange(-half, half + 1, 3)
    dx, dy = np.meshgrid(grid, grid)
    delta = np.stack((dx.ravel(), dy.ravel()), axis=-1)
    delta = delta[np.linalg.norm(delta, axis=1) <= MAX_SEAT_CORRECTION_M * _PIXELS_PER_M]
    angles = np.arange(48) * (2 * np.pi / 48)
    unit = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    def samples(r):
        ring = np.rint(unit * (r * _PIXELS_PER_M)).astype(int)
        sample = half + delta[:, None, :] + ring
        return planar[sample[..., 1], sample[..., 0]]

    inner, outer = samples(radius - .0008), samples(radius + .0008)
    contrast = inner - outer if inside_bright else outer - inner
    supported_quadrants = np.sum(np.mean((contrast > 12).reshape(-1, 4, 12), axis=2) >= .35, axis=1)
    best = np.where(supported_quadrants >= 3, np.mean(np.clip(contrast, 0, 55), axis=1), 0)
    index = int(np.argmax(best))
    rival = np.linalg.norm(delta - delta[index], axis=1) >= .0015 * _PIXELS_PER_M
    if best[index] < 13 or best[index] - np.max(best[rival], initial=0) < 2:
        return None
    return prior[:2] + delta[index] / _PIXELS_PER_M
