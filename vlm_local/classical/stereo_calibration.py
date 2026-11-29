"""Observation-only calibration from public static geometry."""

from dataclasses import dataclass
from functools import lru_cache
import logging
from pathlib import Path

import numpy as np

from . import vision as v


SIDES = ("left", "right")
LIMITS = np.array([0.015] * 3 + [np.deg2rad(1.5)] * 3)
WIDE_REACH = np.array([4.] * 3 + [4. / 1.5] * 3)
FIXTURE_STEPS = np.array([0.012, 0.012, np.deg2rad(5.0)])
LOG = logging.getLogger(__name__)


@dataclass
class TableFit:
    points: np.ndarray
    pixels: np.ndarray
    offsets: np.ndarray
    wide: bool = False


def _table_hits(camera, pixels):
    rays = np.column_stack(((pixels[:, 0] - camera.cx) / camera.f,
                            (camera.cy - pixels[:, 1]) / camera.f, -np.ones(len(pixels)))) @ camera.mat.T
    depth = -camera.pos[2] / np.minimum(rays[:, 2], -1e-8)
    return camera.pos + depth[:, None] * rays, rays[:, 2] < 0


def _in_table(camera, pixels, margin):
    pts, below = _table_hits(camera, pixels)
    inside = (below & (pts[:, 0] > v.TABLE_X[0] - margin) & (pts[:, 0] < v.TABLE_X[1] + margin)
              & (pts[:, 1] > v.TABLE_Y[0] - margin) & (pts[:, 1] < v.TABLE_Y[1] + margin))
    return pts, inside


def _sift(cv2, gray, mask):
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 6)).apply(gray)
    keypoints, desc = cv2.SIFT_create(contrastThreshold=0.008).detectAndCompute(gray, mask)
    return np.array([key.pt for key in keypoints], dtype=np.float32).reshape(-1, 2) + 0.5, desc


@lru_cache(maxsize=2)
def _reference(name):
    import cv2

    path = Path(__file__).with_name(f"stereo_table_{name}.png")
    if not path.is_file():
        return None
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape != (360, 640):
        return None
    pos, axes = v.V13.SIDE_CAMERAS[name]
    camera = v.Camera(name, np.array(pos), v._xyaxes_to_mat(axes), v.SIDE_CAMERA_FOVY, 640, 360)
    uv, desc = _sift(cv2, gray, None)
    points, good = _in_table(camera, uv, -0.02)
    if desc is None or not np.any(good):
        return None
    y, x = np.indices(gray.shape, dtype=np.float32)
    _, search = _in_table(camera, np.column_stack((x.ravel(), y.ravel())) + 0.5, 0.1)
    mask = search.reshape(gray.shape).astype(np.uint8) * 255
    return points[good], uv[good], np.ascontiguousarray(desc[good]), mask


def _camera(nominal, x):
    dp, dr = np.split(x * LIMITS, 2)
    return v.Camera(nominal.name, nominal.pos + dp, nominal.mat @ v._rodrigues_batch(dr[None])[0],
                    nominal.fovy_deg, nominal.width, nominal.height)


def _project(camera, points):
    u, w, _ = camera.project(points)
    return np.column_stack((u, w))


def _table_fit(cv2, least_squares, image, nominal, *, adaptive=False):
    reference = _reference(nominal.name)
    if reference is None or image.shape[:2] != (360, 640):
        return None
    points, src, descriptors, mask = reference
    uv, features = _sift(cv2, cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), mask)
    if features is None or len(features) < 24:
        return None
    dx = src[:, None, 0] - uv[None, :, 0]
    dy = src[:, None, 1] - uv[None, :, 1]
    distances = dx * dx + dy * dy
    narrow = _table_matches(cv2, points, src, descriptors, uv, features, distances, 38)
    bounded = (_fit_matches(least_squares, nominal, *narrow) if narrow is not None else None)
    if bounded is not None and bounded[1] <= 1.:
        return bounded[0]
    if not adaptive:
        return None

    # Expand the match window as well as the solve bounds: the nominal
    # correspondence radius may itself exclude the correct wide pose.
    expanded = _table_matches(cv2, points, src, descriptors, uv, features, distances, 80)
    for matches in (expanded, narrow):
        if matches is None:
            continue
        start = bounded[0].offsets if matches is narrow and bounded is not None else np.zeros(6)
        wide, score = _fit_matches(least_squares, nominal, *matches, start=start, reach=WIDE_REACH)
        if score <= 1. and (matches is not narrow or bounded is None or score < bounded[1]):
            return wide
    return None


def _table_matches(cv2, points, src, descriptors, uv, features, distances, radius):
    nearby = (distances < radius ** 2).astype(np.uint8)
    nearest = cv2.BFMatcher().knnMatch(descriptors, features, 2, mask=nearby)
    unique = {}
    for pair in nearest:
        if len(pair) != 2:
            continue
        best, other = pair
        if best.distance < 0.82 * other.distance:
            incumbent = unique.get(best.trainIdx)
            if incumbent is None or best.distance < incumbent.distance:
                unique[best.trainIdx] = best
    if len(unique) < 24:
        return None
    query = [m.queryIdx for m in unique.values()]
    targets = uv[list(unique)]
    _, inliers = cv2.findHomography(src[query], targets, cv2.USAC_MAGSAC, 2.0)
    if inliers is None:
        return None
    ids = np.flatnonzero(inliers)
    if len(ids) < 24 or len(ids) < 0.35 * len(unique):
        return None
    if len(ids) > 240:
        ids = ids[np.linspace(0, len(ids) - 1, 240, dtype=int)]
    xyz, uv = points[np.asarray(query)[ids]], targets[ids]
    if np.any(np.ptp(xyz[:, :2], axis=0) < 0.12):
        return None
    return xyz, uv


def _fit_matches(least_squares, nominal, xyz, uv, *, start=None, reach=None):
    def residual(x):
        return np.r_[(_project(_camera(nominal, x), xyz) - uv).ravel(), 0.18 * x]

    if reach is None:
        fit = least_squares(residual, np.zeros(6), bounds=(-1, 1), loss="soft_l1", ftol=1e-3)
    else:
        # Screen wide starts on sparse matches, then refine the best start
        # using all inliers and the same robust reprojection objective.
        ids = np.arange(0, len(xyz), 4)
        starts = np.vstack((start, np.zeros(6), start + np.eye(6) * reach * 0.5,
                            start - np.eye(6) * reach * 0.5)).clip(-reach, reach)
        distances = [np.median(np.linalg.norm(_project(_camera(nominal, x), xyz[ids]) - uv[ids], axis=1))
                     for x in starts]
        fit = least_squares(residual, starts[np.argmin(distances)], bounds=(-reach, reach),
                            loss="soft_l1", ftol=1e-3)
    pixel_error = np.linalg.norm(residual(fit.x)[:-6].reshape(-1, 2), axis=1)
    score = max(np.median(pixel_error), np.percentile(pixel_error, 90) / 2.)
    return TableFit(xyz, uv, fit.x, wide=reach is not None), score


def anchor_side_cameras(images, nominal, *, adaptive=False):
    if any(side not in nominal for side in SIDES):
        return None
    try:
        import cv2
        from scipy.optimize import least_squares
    except ImportError:
        return None
    fits = {}
    for side in SIDES:
        try:
            if adaptive:
                try:
                    fit = _table_fit(cv2, least_squares, images[side], nominal[side], adaptive=True)
                except Exception as exc:
                    LOG.warning("RC_ADAPTIVE_CALIB failed for %s; using bounded fit: %s", side, exc)
                    fit = _table_fit(cv2, least_squares, images[side], nominal[side])
            else:
                fit = _table_fit(cv2, least_squares, images[side], nominal[side])
        except cv2.error:
            fit = None
        if fit is not None:
            fits[side] = fit
        elif not adaptive:
            return None
    if not fits:
        return None
    cameras = {side: _camera(nominal[side], fit.offsets) for side, fit in fits.items()}
    return cameras, fits


def cached_side_anchors(images, nominal, cache, *, adaptive=False):
    def compute():
        return anchor_side_cameras(images, nominal, adaptive=True) if adaptive else anchor_side_cameras(images, nominal)

    if cache is None:
        return compute()
    if any(images.get(side) is None or side not in nominal for side in SIDES):
        return None
    key = tuple(images[side].shape[:2] for side in SIDES)
    if key not in cache:
        fit = compute()
        if fit is not None:
            cache[key] = fit
    return cache.get(key)


def anchor_info(camera, fit):
    offsets = fit.offsets * LIMITS
    errors = np.linalg.norm(_project(camera, fit.points) - fit.pixels, axis=1)
    return {"dpos": offsets[:3].tolist(), "drot_deg": np.rad2deg(offsets[3:]).tolist(),
            "method": "wide_table_anchor" if fit.wide else "table_anchor", "table_inliers": len(fit.points),
            "reprojection_p50_px": float(np.median(errors))}


def _pedestal_edges(camera):
    radius = 0.076
    xy = np.array([[-radius, -radius], [-radius, radius], [radius, radius], [radius, -radius]])
    by_ray = _project(camera, np.column_stack((xy, np.full(4, 0.1))))[:, 0]
    edges = xy[[by_ray.argmin(), by_ray.argmax()]]
    points = np.column_stack((np.repeat(edges, 7, axis=0), np.tile(np.linspace(0.035, 0.17, 7), 2)))
    inward = np.column_stack((-points[:, :2], np.zeros(len(points))))
    return points, inward


def _edge_correspondences(camera, points, directions, gray, limit=3.0):
    import cv2

    pixel = _project(camera, points)
    normal = _project(camera, points + 0.01 * directions) - pixel
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    offsets = np.linspace(-limit, limit, 13)
    coords = pixel[:, None, :] + normal[:, None, :] * offsets[None, :, None] - 0.5
    signal = cv2.remap(gray, coords[..., 0].astype(np.float32), coords[..., 1].astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.abs(signal[:, 2:] - signal[:, :-2])
    wins = np.argmax(grad, axis=1)
    visible = ((pixel[:, 0] > limit + 1) & (pixel[:, 0] < camera.width - limit - 1)
               & (pixel[:, 1] > limit + 1) & (pixel[:, 1] < camera.height - limit - 1)
               & (grad[np.arange(len(grad)), wins] > 7)
               & (wins > 0) & (wins < grad.shape[1] - 1))
    return visible, pixel + normal * offsets[wins + 1, None], normal


def _fixture_landmarks(camera, pose):
    rel = camera.pos - np.r_[pose[:2], 0.]
    local_camera = v._rot_z(-pose[2]) @ rel
    outline, inward = v._fixture_silhouette_samples(local_camera, n_per_edge=8)
    rings, radial = [], []
    if local_camera[2] > v.FIXTURE_BLOCK_TOP_Z + 0.2:
        theta = np.arange(12) * np.pi / 6
        ring = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(len(theta))))
        for bore in v.FIXTURE_BORES:
            centre = np.r_[bore["xy"], bore["top_z"]]
            rings.extend(centre + (bore["diameter"] / 2 + 0.008) * ring)
            radial.extend(ring)
    return outline, inward, np.asarray(rings).reshape(-1, 3), np.asarray(radial).reshape(-1, 3)


def _fixture_world(points, pose):
    return points @ v._rot_z(pose[2]).T + np.r_[pose[:2], 0.]


def _fixture_corners(cv2, camera, pose, cyan):
    points = np.array([[x, y, v.FIXTURE_BLOCK_TOP_Z]
                       for x in (v.FIXTURE_XM, v.FIXTURE_X1)
                       for y in (v.FIXTURE_Y0, v.FIXTURE_Y1)])
    corners = cv2.goodFeaturesToTrack(cyan, 36, 0.02, 4)
    if corners is None:
        return points[:0], points[:0, :2]
    observed = corners.reshape(-1, 2) + 0.5
    projected = _project(camera, _fixture_world(points, pose))
    delta = np.linalg.norm(projected[:, None] - observed[None, :], axis=2)
    closest = delta.argmin(axis=1)
    good = delta[np.arange(len(points)), closest] < 3.0
    return points[good], observed[closest[good]]


def _bundle_features(image, camera, fixture_pose):
    import cv2

    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0.6)
    cyan = np.clip(image[:, :, 2].astype(np.float32) - image[:, :, 0], 0, 100)
    tables, table_in = v._table_border_samples()
    pedestal, pedestal_in = _pedestal_edges(camera)
    outline, outline_in, bores, bore_in = _fixture_landmarks(camera, fixture_pose)
    static = []
    fixture = []
    for points, inside, signal, relative, weight in (
        (tables, table_in, gray, False, 0.25),
        (pedestal, pedestal_in, gray, False, 0.2),
        (outline, outline_in, cyan, True, 0.45),
        (bores, bore_in, gray, True, 0.25),
    ):
        if not len(points):
            continue
        world = _fixture_world(points, fixture_pose) if relative else points
        direction = inside @ v._rot_z(fixture_pose[2]).T if relative else inside
        ok, px, norm = _edge_correspondences(camera, world, direction, signal)
        if np.any(ok):
            (fixture if relative else static).append((points[ok], px[ok], norm[ok], weight))
    return static, fixture, _fixture_corners(cv2, camera, fixture_pose, cyan)


def refine_stereo_bundle(images, nominal, anchors, fixture_pose):
    from scipy.optimize import least_squares

    initial_cameras, fits = anchors
    constraints = {side: _bundle_features(images[side], initial_cameras[side], fixture_pose) for side in SIDES}
    start = np.r_[fits["left"].offsets, fits["right"].offsets, np.zeros(3)]

    def residual(x):
        pose = fixture_pose + x[12:] * FIXTURE_STEPS
        terms = [0.18 * x[:12], 0.5 * x[12:]]
        for index, side in enumerate(SIDES):
            camera = _camera(nominal[side], x[index * 6:(index + 1) * 6])
            fit = fits[side]
            terms.append((_project(camera, fit.points) - fit.pixels).ravel())
            static, relative, (corners, corner_pixels) = constraints[side]
            # Both images constrain the same fixture pose, not two independently movable fixtures.
            for points, pixels, normal, weight in static:
                terms.append(weight * np.sum((_project(camera, points) - pixels) * normal, axis=1))
            for points, pixels, normal, weight in relative:
                points = _fixture_world(points, pose)
                terms.append(weight * np.sum((_project(camera, points) - pixels) * normal, axis=1))
            terms.append(0.35 * (_project(camera, _fixture_world(corners, pose)) - corner_pixels).ravel())
        return np.concatenate(terms)

    result = least_squares(residual, start, bounds=(-1, 1), loss="soft_l1", ftol=1e-3, max_nfev=20)
    x = result.x
    cameras = {side: _camera(nominal[side], x[i * 6:(i + 1) * 6]) for i, side in enumerate(SIDES)}
    info = {}
    for i, side in enumerate(SIDES):
        offsets = x[i * 6:(i + 1) * 6] * LIMITS
        fit = fits[side]
        errors = np.linalg.norm(_project(cameras[side], fit.points) - fit.pixels, axis=1)
        info[side] = {"dpos": offsets[:3].tolist(), "drot_deg": np.rad2deg(offsets[3:]).tolist(),
                      "method": "stereo_bundle", "table_inliers": len(fit.points),
                      "reprojection_p50_px": float(np.median(errors))}
    return cameras, fixture_pose + x[12:] * FIXTURE_STEPS, info
