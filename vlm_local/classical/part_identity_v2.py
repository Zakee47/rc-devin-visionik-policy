"""Offline shape and metric part identity; independent of the active policy."""

from dataclasses import dataclass
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

from . import v13_cell as V13
from .kinematics import active_embodiment
from . import vision as V


LABELS = ("background", *V.KIT_PARTS, "clutter")
KINDS = ("bolt", "nut", "washer", "clutter")
KIND_LABELS = ([1, 2, 3], [4, 5, 6], [7], [8])
POSES = ("lying", "standing", "leaning", "on_edge")
SIDE_VIEWS = ("left", "right")
CHECKPOINT = "part_identity_v2.pt"
PIXEL_OFFSET = 24.0
MIN_MASK_PIXELS = 14


def _conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class ShapeNet(nn.Module):
    """Predict native-pixel foreground/shape, object centre votes, and pose from a local field."""

    def __init__(self):
        super().__init__()
        self.first = _conv(5, 12)
        self.down1 = nn.Sequential(_conv(12, 16, 2), _conv(16, 16))
        self.down2 = nn.Sequential(_conv(16, 24, 2), _conv(24, 24))
        self.down3 = nn.Sequential(_conv(24, 36, 2), _conv(36, 36), _conv(36, 36))
        self.down4 = nn.Sequential(_conv(36, 48, 2), _conv(48, 48), _conv(48, 48))
        self.up3 = _conv(48 + 36, 32)
        self.up2 = _conv(32 + 24, 24)
        self.up1 = _conv(24 + 16, 20)
        self.up0 = _conv(20 + 12, 20)
        self.classes = nn.Conv2d(20, len(LABELS) + len(POSES), 1)
        self.geometry = nn.Conv2d(20, 6, 1)

    @staticmethod
    def _up(a, b):
        return torch.cat((F.interpolate(a, b.shape[-2:], mode="nearest"), b), dim=1)

    def forward(self, x):
        a = self.first(x)
        b = self.down1(a)
        c = self.down2(b)
        d = self.down3(c)
        e = self.down4(d)
        d = self.up3(self._up(e, d))
        c = self.up2(self._up(d, c))
        b = self.up1(self._up(c, b))
        a = self.up0(self._up(b, a))
        return self.classes(a), self.geometry(a)


def metric_map(cam):
    """Per-pixel table-plane metres/pixel and ray inclination, not a location prior."""
    y, x = np.ogrid[:cam.height, :cam.width]
    rz = ((x + .5 - cam.cx) / cam.f * cam.mat[2, 0]
          - (y + .5 - cam.cy) / cam.f * cam.mat[2, 1] - cam.mat[2, 2])
    meters_per_pixel = np.clip((.012 - cam.pos[2]) / np.minimum(rz, -.08) / cam.f, .00045, .008)
    return np.stack((meters_per_pixel * 400 - 1, np.clip(rz, -1.4, .2) + .5)).astype(np.float32)


def input_tensor(rgb, cam):
    color = np.moveaxis(rgb, -1, 0).astype(np.float32) / 127.5 - 1.0
    return np.concatenate((color, metric_map(cam)))


def _nominal_camera(view, img):
    eye, axes = V13.SIDE_CAMERAS[view]
    h, w = img.shape[:2]
    return V.Camera(view, np.array(eye), V._xyaxes_to_mat(axes), V.SIDE_CAMERA_FOVY, w, h)


def calibrate(images, proprio):
    """Reuse v1's image-only table and fixture calibration, not its part detections."""
    capsules = V._ur12e_capsules(proprio)
    maps, nominal_cameras, preliminary, fixture_views = {}, {}, {}, []
    for name, rgb in images.items():
        nominal = _nominal_camera(name, rgb)
        nominal_cameras[name] = nominal
        maps[name] = V._edge_maps(rgb)
        mask = V._project_capsules_mask(capsules, nominal, pad_px=5.0)
        pre, _ = V._calibrate_side_camera(rgb, name, maps[name], mask, None)
        preliminary[name] = pre
        sf, _, gf, gc = maps[name]
        fixture_views.append((pre, sf, gf, gc, V._project_capsules_mask(capsules, pre, pad_px=5.0)))
    fixture, confidence = V._fit_fixture_pose(fixture_views)
    cameras = {}
    for name, rgb in images.items():
        mask = V._project_capsules_mask(capsules, preliminary[name], pad_px=4.0)
        fit, _ = V._calibrate_side_camera(rgb, name, maps[name], mask, fixture)
        # A weak table edge can send the fit far from the tripod prior.
        nominal = nominal_cameras[name]
        u, _, vt = np.linalg.svd(.2 * nominal.mat + .8 * fit.mat)
        cameras[name] = V.Camera(name, .2 * nominal.pos + .8 * fit.pos, u @ vt, fit.fovy_deg,
                                 fit.width, fit.height)
    return cameras, fixture, confidence


@dataclass
class ViewPart:
    camera: V.Camera
    uv: np.ndarray
    xyz: np.ndarray
    axis: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    logits: np.ndarray
    poses: np.ndarray
    score: float


def mask_features(mask, meters_per_pixel):
    """Outline elongation, head/shank width profile, aperture and thickness proxies."""
    y, x = np.nonzero(mask)
    points = np.column_stack((x, y)).astype(float)
    points -= points.mean(axis=0)
    _, axes = np.linalg.eigh(points.T @ points)
    u, v = (points @ axes[:, ::-1]).T
    lo, hi = u.min(), u.max()
    length, width = hi - lo + 1, np.ptp(v) + 1
    widths = []
    for a, b in zip(np.linspace(lo, hi + 1, 8)[:-1], np.linspace(lo, hi + 1, 8)[1:]):
        valid = (u >= a) & (u < b)
        widths.append((np.ptp(v[valid]) + 1) / width if valid.any() else 0.)
    if np.mean(widths[:2]) < np.mean(widths[-2:]):
        widths.reverse()
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hierarchy = hierarchy[0] if hierarchy is not None else []
    outer = sum(cv2.contourArea(c) for c, h in zip(contours, hierarchy) if h[3] == -1)
    holes = sum(cv2.contourArea(c) for c, h in zip(contours, hierarchy) if h[3] != -1)
    largest = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(largest, True)
    hull = cv2.convexHull(largest)
    hull_area = max(cv2.contourArea(hull), 1)
    hull_vertices = len(cv2.approxPolyDP(hull, .035 * cv2.arcLength(hull, True), True))
    return np.array([math.log(length / width), outer / hull_area, holes / max(outer, 1),
                     4 * math.pi * outer / max(perimeter**2, 1), hull_vertices / 8,
                     length * meters_per_pixel * 20, width * meters_per_pixel * 20,
                     *widths], np.float32)


def _monocular_shape(mask):
    ys, xs = np.nonzero(mask)
    coords = np.column_stack((xs, ys)).astype(float)
    center = coords.mean(axis=0)
    centered = coords - center
    values, axes = np.linalg.eigh(centered.T @ centered / len(coords))
    elongation = math.sqrt((values[1] + .25) / (values[0] + .25))
    closed = cv2.morphologyEx(np.pad(mask.astype(np.uint8), 2), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, tree = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    central_hole = False
    if tree is not None:
        outer = max((i for i, node in enumerate(tree[0]) if node[3] == -1),
                    key=lambda i: cv2.contourArea(contours[i]))
        area = cv2.contourArea(contours[outer])
        for i, node in enumerate(tree[0]):
            if node[3] != outer:
                continue
            m = cv2.moments(contours[i])
            if not max(5., .07 * area) <= m["m00"] <= .57 * area:
                continue
            xy = np.array([m["m10"], m["m01"]]) / m["m00"] - 2.
            if np.linalg.norm(((xy - center) @ axes) / np.sqrt(values + .25)) < .85:
                central_hole = True
                break
    return central_hole, elongation


def _split_votes(ys, xs, vote_x, vote_y, shape):
    if len(ys) < 60:
        return [np.ones(len(ys), dtype=bool)]
    coordinates = np.column_stack((vote_x[ys, xs], vote_y[ys, xs])).astype(np.float32)
    x, y = np.clip(np.rint(coordinates).astype(np.int32), (0, 0), (shape[1] - 1, shape[0] - 1)).T
    votes = np.zeros(shape, np.float32)
    np.add.at(votes, (y, x), 1)
    votes = cv2.GaussianBlur(votes, (0, 0), 2.2)
    peaks = (votes >= cv2.dilate(votes, np.ones((15, 15), np.uint8))) & (votes > .09 * votes.max())
    yy, xx = np.nonzero(peaks)
    if len(xx) < 2 or len(xx) > 5:
        return [np.ones(len(ys), dtype=bool)]
    labels = np.argmin(np.sum((coordinates[:, None, :] - np.column_stack((xx, yy)))**2, axis=-1), axis=1)
    counts = np.bincount(labels, minlength=len(xx))
    if np.any(counts < max(14, len(ys) * .11)):
        return [np.ones(len(ys), dtype=bool)]
    return [labels == j for j in range(len(xx))]


def _resting_height(part, pose, height):
    if pose == "leaning":
        return height if .009 <= height <= .080 else None
    nominal = part.standing_z if pose in ("standing", "on_edge") else part.lying_z
    tolerance = .031 if pose in ("standing", "on_edge") else .025
    if abs(height - nominal) > tolerance:
        return None
    return .80 * nominal + .20 * height


def _projected_span(camera, point, mask):
    _, _, depth = camera.project(point)
    return float(depth) / camera.f * max(mask.shape)


def _supported_center(camera, uv, height, mask, logits, poses):
    if not -.010 <= height <= .084:
        return None
    label = LABELS[int(np.argmax(logits))]
    if label == "background":
        return None
    model = V.KIT_PARTS.get(label)
    if model:
        possible = (0, 1, 2) if model.shape == "bolt" else (0, 3) if model.shape == "nut" else (0,)
        pose = POSES[max(possible, key=lambda i: poses[i])]
        supported = _resting_height(model, pose, height)
        if supported is None:
            return None
        height = supported
    elif height > .041:
        return None
    xyz = camera.intersect_z(*uv, max(height, .001))
    if xyz is None:
        return None
    x, y = xyz[:2]
    embodiment = active_embodiment.get()
    if not (embodiment.spawn_x[0] - .027 <= x <= embodiment.spawn_x[1] + .027 and
            embodiment.spawn_y[0] - .027 <= y <= embodiment.spawn_y[1] + .027 and
            math.hypot(x, y) <= embodiment.spawn_reach + .027):
        return None
    span = _projected_span(camera, xyz, mask)
    maximum = .075 if model is None else (
        model.full_length if model.shape == "bolt" else
        1.155 * model.across_flats if model.shape == "nut" else model.outer_diameter)
    if not max(.009, maximum * .22) <= span <= maximum * 1.55:
        return None
    return xyz


def _parts_in_view(logits, geometry, camera, threshold=.83):
    logits, pose_logits = logits[:len(LABELS)], logits[len(LABELS):]
    exp = np.exp(logits - logits.max(axis=0))
    foreground = 1 - exp[0] / exp.sum(axis=0)
    n, connected, stats, _ = cv2.connectedComponentsWithStats((foreground >= threshold).astype(np.uint8))
    yy, xx = np.indices(foreground.shape, dtype=np.float32)
    vote_x, vote_y = xx + PIXEL_OFFSET * geometry[0], yy + PIXEL_OFFSET * geometry[1]
    parts = []
    for comp in range(1, n):
        bx, by, w, h, area = stats[comp]
        if area < MIN_MASK_PIXELS or area > 25000:
            continue
        ys, xs = np.nonzero(connected[by:by + h, bx:bx + w] == comp)
        ys, xs = ys + by, xs + bx
        for selection in _split_votes(ys, xs, vote_x, vote_y, foreground.shape):
            y, x = ys[selection], xs[selection]
            if len(y) < MIN_MASK_PIXELS:
                continue
            weights = foreground[y, x]
            uv = np.array([np.median(vote_x[y, x]), np.median(vote_y[y, x])]) + .5
            means = np.average(geometry[:, y, x], axis=-1, weights=weights)
            axis = camera.mat @ (means[3:] * [1., -1., -1.])
            axis /= max(1e-7, np.linalg.norm(axis))
            x0, y0i, x1, y1 = int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)
            mask = np.zeros((y1 - y0i, x1 - x0), bool)
            mask[y - y0i, x - x0] = True
            labels = np.average(logits[:, y, x], weights=weights, axis=-1)
            poses = np.average(pose_logits[:, y, x], weights=weights, axis=-1)
            xyz = _supported_center(camera, uv, float(means[2] * .10), mask, labels, poses)
            if xyz is None:
                continue
            parts.append(ViewPart(camera, uv, xyz, axis, mask, (x0, y0i, x1, y1), labels, poses,
                                  float(np.quantile(weights, .70))))
    return parts


def _softmax(x):
    y = np.exp(x - np.max(x))
    return y / np.sum(y)


def _aggregate_kind(logits):
    return np.array([np.logaddexp.reduce(logits[indices]) for indices in KIND_LABELS])


def _reprojection(camera, xyz, uv):
    u, v, _ = camera.project(xyz)
    return float(np.linalg.norm(np.array([u, v]) - uv))


def _matching_span(view, xyz):
    span = _projected_span(view.camera, xyz, view.mask)
    if (_aggregate_kind(view.logits).argmax() == 0 and
            max(view.mask.shape) > 1.6 * min(view.mask.shape)):
        _, ray = view.camera.unproject_ray(*view.uv)
        sine = np.linalg.norm(np.cross(ray, view.axis))
        span /= max(.70, sine)
    return span


def _pair_geometry(left, right):
    difference = left.xyz - right.xyz
    distance = np.linalg.norm(difference * [1., 1., 1.6])
    if distance > .075:
        return None
    midpoint = (left.xyz + right.xyz) * .5
    spans = sorted((_matching_span(left, midpoint), _matching_span(right, midpoint)))
    if spans[0] <= 0.:
        return None
    size_error = math.log(spans[1] / spans[0])
    if size_error > math.log(2.4):
        return None
    a = _softmax(_aggregate_kind(left.logits))
    b = _softmax(_aggregate_kind(right.logits))
    agreement = float(np.sqrt(a * b).sum())
    return distance, size_error, agreement


def _stereo_edge(left, right, geometry):
    distance, size_error, agreement = geometry
    o1, r1 = left.camera.unproject_ray(*left.uv)
    o2, r2 = right.camera.unproject_ray(*right.uv)
    if abs(float(r1 @ r2)) > .96:
        return None
    p, residual = V._triangulate_rays([o1, o2], [r1, r2])
    if (residual > .015 or (p - o1) @ r1 <= .02 or (p - o2) @ r2 <= .02 or not -.014 <= p[2] <= .085 or
            abs(p[2] - right.xyz[2]) > .027 or abs(p[2] - left.xyz[2]) > .035 or
            max(_reprojection(left.camera, p, left.uv), _reprojection(right.camera, p, right.uv)) > 9.):
        return None
    cost = residual + .36 * distance + .016 * size_error + .007 * (1 - agreement)
    if cost > .039:
        return None
    return cost, p


def _association_edge(left, right):
    geometry = _pair_geometry(left, right)
    if geometry is None:
        return None
    stereo = _stereo_edge(left, right, geometry)
    if stereo is not None:
        return stereo
    distance, size_error, agreement = geometry
    midpoint = (left.xyz + right.xyz) * .5
    if (distance <= .062 and size_error < math.log(1.65) and agreement > .78 and
            max(_reprojection(left.camera, midpoint, left.uv),
                _reprojection(right.camera, midpoint, right.uv)) < 19.):
        return .040 + .18 * distance + .012 * size_error, None
    return None


def associate_views(left, right):
    """Associate position and scale; keep triangulation separate from weaker pairs."""
    if not left or not right:
        return [([p], None) for p in (*left, *right)]
    cost = np.full((len(left), len(right) + len(left)), .060)
    edges = {}
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            edge = _association_edge(a, b)
            if edge is None:
                cost[i, j] = 1.
            else:
                cost[i, j], edges[i, j] = edge
    matches = {i: j for i, j in zip(*linear_sum_assignment(cost)) if (i, j) in edges}
    clusters = [([p, right[matches[i]]], edges[i, matches[i]]) if i in matches else ([p], None)
                for i, p in enumerate(left)]
    return clusters + [([p], None) for j, p in enumerate(right) if j not in matches.values()]


def _mask_iou(expected, observed, x0, y0):
    bx, by, ex, ey = observed.bbox
    if bx < x0 or by < y0 or ex - x0 > expected.shape[1] or ey - y0 > expected.shape[0]:
        return 0.
    intersection = np.count_nonzero(expected[by - y0:ey - y0, bx - x0:ex - x0] & observed.mask)
    total = np.count_nonzero(expected) + np.count_nonzero(observed.mask) - intersection
    return float(intersection / max(total, 1))


def _shape_score(part, xyz, rotation, views):
    scores = []
    for p in views:
        projected = V._rasterize_part_in_crop(part, xyz, rotation, p.camera, p.bbox)
        if projected is None:
            return 0.
        (x0, y0, _, _), solid, _ = projected
        scores.append(_mask_iou(solid, p, x0, y0))
    return float(np.mean(scores))


def _rotation_and_axis(part, pose, axis, yaw, xyz):
    if part.shape == "bolt" and pose == "leaning":
        across = np.cross([0., 0., 1.], axis)
        norm = np.linalg.norm(across)
        if norm > .16:
            across /= norm
            return np.column_stack((axis, across, np.cross(axis, across))), axis
        pose = "standing"
    _, rotation, model_axis = V._part_pose_world(part, pose, xyz[0], xyz[1], yaw)
    return rotation, model_axis


def _metric_size(indices, views, xyz, pose, axis, yaw):
    """Compare both outlines against metric CAD silhouettes at validated stereo depth."""
    sizes = []
    for index in indices:
        part = V.KIT_PARTS[LABELS[index]]
        if part.shape == "nut":
            headings = np.arange(6 if pose == "on_edge" else 4) * (math.pi / 6 if pose == "on_edge" else math.pi / 12)
        elif pose == "lying":
            headings = np.array([yaw, yaw - .22, yaw + .22, yaw + math.pi])
        else:
            headings = np.array([yaw])
        candidates = []
        for angle in headings:
            rot, shape_axis = _rotation_and_axis(part, pose, axis, float(angle), xyz)
            candidates.append((_shape_score(part, xyz, rot, views), float(angle), shape_axis))
        score, angle, shape_axis = max(candidates, key=lambda item: item[0])
        sizes.append((index, score, angle, shape_axis))
    return sizes


def _lying_bolt_pose(part, views, xyz, axis, yaw):
    """Refine the long-axis angle from the silhouette using the learned axis for direction."""
    view = max(views, key=lambda p: p.camera.pos[2])
    ys, xs = np.nonzero(view.mask)
    points = np.column_stack((xs, ys)).astype(float)
    center = points.mean(axis=0)
    centered = points - center
    values, vectors = np.linalg.eigh(centered.T @ centered / len(points))
    if values[-1] < 8. or values[-1] < 2.5 * values[0]:
        return xyz, axis, yaw
    span = vectors[:, -1] * np.sqrt(values[-1])
    offset = [view.bbox[0] + .5, view.bbox[1] + .5]
    a = view.camera.intersect_z(*(center + offset - span), xyz[2])
    b = view.camera.intersect_z(*(center + offset + span), xyz[2])
    if a is None or b is None:
        return xyz, axis, yaw
    direction = b - a
    if np.linalg.norm(direction) < .015:
        return xyz, axis, yaw
    if direction @ axis < 0.:
        direction = -direction
    candidate_yaw = math.atan2(direction[1], direction[0])
    old_xyz, old_rot, _ = V._part_pose_world(part, "lying", *xyz[:2], yaw)
    new_xy = view.camera.intersect_z(*view.uv, old_xyz[2]) if len(views) == 1 else xyz
    if new_xy is None:
        return xyz, axis, yaw
    new_xyz, new_rot, new_axis = V._part_pose_world(part, "lying", *new_xy[:2], candidate_yaw)
    if len(views) > 1:
        old_xyz[2] = new_xyz[2] = xyz[2]
    score = _shape_score(part, new_xyz, new_rot, views)
    if score >= .30 and score > _shape_score(part, old_xyz if len(views) > 1 else xyz, old_rot, views):
        return new_xyz, new_axis, candidate_yaw
    return xyz, axis, yaw


def _overlap_small(a, b):
    ax, ay, ex, ey = a.bbox
    bx, by, fx, fy = b.bbox
    x0, y0, x1, y1 = max(ax, bx), max(ay, by), min(ex, fx), min(ey, fy)
    if x1 <= x0 or y1 <= y0:
        return 0.
    intersection = np.count_nonzero(a.mask[y0 - ay:y1 - ay, x0 - ax:x1 - ax] &
                                    b.mask[y0 - by:y1 - by, x0 - bx:x1 - bx])
    return intersection / max(1, min(np.count_nonzero(a.mask), np.count_nonzero(b.mask)))


def suppress_detections(proposals):
    """Suppress shared visible pixels or near-coincident 3D centres, irrespective of class."""
    keep = []
    for det, parts in sorted(proposals, key=lambda p: -p[0]["confidence"]):
        xyz = np.asarray(det["position"])
        duplicate = False
        for old, old_parts in keep:
            prev = np.asarray(old["position"])
            xy = np.linalg.norm(xyz[:2] - prev[:2])
            if xy < .029 and abs(xyz[2] - prev[2]) < .023:
                duplicate = True
            elif xy < .045 and any(a.camera.name == b.camera.name and _overlap_small(a, b) > .42
                                   for a in parts for b in old_parts):
                duplicate = True
            elif xy < .045 and not {p.camera.name for p in parts} & {p.camera.name for p in old_parts}:
                if all(_reprojection(p.camera, prev, p.uv) < 19. for p in parts) and all(
                        _reprojection(p.camera, xyz, p.uv) < 19. for p in old_parts):
                    duplicate = True
            if duplicate:
                break
        if not duplicate:
            keep.append((det, parts))
    return keep


def _match_classical_poses(proposals, classical):
    cost = np.full((len(proposals), len(classical) + len(proposals)), .050)
    for i, (part, views) in enumerate(proposals):
        for j, other in enumerate(classical):
            cost[i, j] = 1.
            if part["shape"] != other.get("shape"):
                continue
            xyz = np.asarray(other["position"])
            distance = np.linalg.norm(np.asarray(part["position"]) - xyz)
            if distance > .048 or min(_reprojection(view.camera, xyz, view.uv) for view in views) > 23.:
                continue
            cost[i, j] = distance
    return {i: classical[j] for i, j in zip(*linear_sum_assignment(cost))
            if j < len(classical) and cost[i, j] < .050}


class PartIdentityV2:
    """No network or sim imports. Load only the two identity files under /weights."""

    def __init__(self, weights_dir=None, *, device="cpu", threads=3, pose_mode="learned"):
        root = Path(weights_dir or os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        checkpoint = root / CHECKPOINT
        shape = root / "part_identity_shape.xml"
        for path in (checkpoint, shape):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.device = torch.device(device)
        self.pose_mode = pose_mode
        self._classical_estimator = V.estimate_scene
        if self.device.type == "cpu":
            torch.set_num_threads(threads)
        self.net = ShapeNet().to(device=self.device, memory_format=torch.channels_last)
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.net.eval()
        self.shape = cv2.ml.RTrees_load(str(shape))

    def _outline_votes(self, view):
        resting = view.camera.intersect_z(*view.uv, .012)
        _, _, depth = view.camera.project(view.xyz if resting is None else resting)
        x = mask_features(view.mask, float(depth) / view.camera.f)[None]
        votes = self.shape.getVotes(x, 0)
        p = np.full(len(LABELS), 1.5)
        p[votes[0]] += votes[1]
        return p / p.sum()

    def _classify(self, views, stereo, *, refine_pose=True):
        qualities = np.array([np.sqrt(p.mask.sum()) * p.score for p in views])
        qualities /= qualities.sum()
        logits = sum(w * p.logits for p, w in zip(views, qualities))
        outline_votes = [self._outline_votes(p) for p in views]
        shape_labels = sum(w * votes for votes, w in zip(outline_votes, qualities))
        shape_kinds = np.array([shape_labels[indices].sum() for indices in KIND_LABELS])
        kind_scores = _aggregate_kind(logits) + .62 * np.log(.055 + shape_kinds)
        if len(views) == 1:
            central_hole, elongation = _monocular_shape(views[0].mask)
            if central_hole:
                kind_scores[0] -= 1.55
                kind_scores[1] += .45
            elif elongation > 1.65:
                kind_scores[0] += min(1.30, 1.30 * (elongation - 1.65))
        kind_prob = _softmax(kind_scores)
        kind_id = int(kind_prob.argmax())
        kind = KINDS[kind_id]
        indices = KIND_LABELS[kind_id]
        mono_idx = int(np.argmax(qualities))
        xyz = views[mono_idx].xyz.copy()
        if stereo is not None:
            xyz = .70 * stereo + .30 * sum(w * p.xyz for p, w in zip(views, qualities))
            xyz[2] = np.clip(xyz[2], .001, .095)
        poses = sum(w * p.poses for p, w in zip(views, qualities))
        possible = [0, 1, 2] if kind == "bolt" else [0, 3] if kind == "nut" else [0]
        pose = POSES[max(possible, key=lambda i: poses[i])]
        axis = sum(w * p.axis for p, w in zip(views, qualities))
        axis /= max(1e-7, np.linalg.norm(axis))
        yaw = math.atan2(float(axis[1]), float(axis[0])) if kind == "bolt" else 0.
        size_scores = views[mono_idx].logits + .32 * np.log(.045 + outline_votes[mono_idx])
        winner = max(indices, key=lambda i: size_scores[i])
        used_metric = False
        if stereo is not None and kind != "clutter":
            measured = _metric_size(indices, views, xyz, pose, axis, yaw)
            if max(x[1] for x in measured) > .27:
                # Per-view learned size is a prior; the stereo contribution is in metric units
                # through the projections at the matched 3D centre.
                size_scores = logits + .32 * np.log(.045 + shape_labels)
                for match_index, match_score, _, _ in measured:
                    size_scores[match_index] += 2.55 * match_score
                winner, _, yaw, axis = max(measured, key=lambda item: size_scores[item[0]])
                used_metric = True
        if refine_pose and kind == "bolt" and pose == "lying":
            xyz, axis, yaw = _lying_bolt_pose(V.KIT_PARTS[LABELS[winner]], views, xyz, axis, yaw)
        if kind in ("washer", "clutter") or (kind == "nut" and pose == "lying"):
            axis = np.array([0., 0., 1.])
        elif kind == "nut" and pose == "on_edge":
            axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
        elif kind == "bolt" and pose == "standing":
            axis = np.array([0., 0., -1.])
        size_prob = _softmax(size_scores[indices])
        identity_confidence = float(kind_prob[kind_id]) * float(size_prob[indices.index(winner)])
        confidence = .17 + .79 * (identity_confidence *
                                  max(p.score for p in views)) ** .5
        label = LABELS[winner]
        return {"kind": label, "shape": kind, "position": xyz.tolist(), "axis": axis.tolist(),
                "yaw": float(yaw), "confidence": float(confidence), "pose": pose,
                "views": [p.camera.name for p in views], "color": "grey",
                "stereo_validated": stereo is not None, "stereo_size": used_metric,
                "v2_identity_confidence": identity_confidence}

    @torch.inference_mode()
    def _predict(self, images, cameras):
        x = np.stack([input_tensor(images[name], cameras[name]) for name in images])
        x = torch.from_numpy(x).to(device=self.device, memory_format=torch.channels_last)
        pad_h, pad_w = (-x.shape[-2]) % 16, (-x.shape[-1]) % 16
        y, g = self.net(F.pad(x, (0, pad_w, 0, pad_h), mode="replicate"))
        y, g = y.cpu().numpy(), g.cpu().numpy()
        return {name: _parts_in_view(y[i, :, :cam.height, :cam.width], g[i, :, :cam.height, :cam.width], cam)
                for i, (name, cam) in enumerate(cameras.items())}

    def estimate_scene(self, obs):
        wire = obs.get("images") or {}
        images = {v: img for v in SIDE_VIEWS if (img := V._decode_image(wire.get(v))) is not None}
        if not images:
            return {"parts": []}
        cameras, fixture, confidence = calibrate(images, obs.get("proprio"))
        parts = self._predict(images, cameras)
        detections = []
        for views, p in associate_views(parts.get("left", []), parts.get("right", [])):
            detection = self._classify(views, p, refine_pose=self.pose_mode == "learned")
            x, y, z = detection["position"]
            dx, dy = x - fixture[0], y - fixture[1]
            c, s = math.cos(fixture[2]), math.sin(fixture[2])
            lx, ly = c * dx + s * dy, -s * dx + c * dy
            if (detection["pose"] != "leaning" and z < .055 and
                    V.FIXTURE_XM + .016 < lx < V.FIXTURE_X1 - .016 and
                    V.FIXTURE_Y0 + .016 < ly < V.FIXTURE_Y1 - .016):
                continue
            detections.append((detection, views))
        proposals = suppress_detections(detections)
        if self.pose_mode != "learned":
            classical = self._classical_estimator(obs)
            self._apply_classical_poses(proposals, classical, images, fixture, obs.get("proprio"))
        parts = [p for p, _ in proposals]
        seats, meta = V._seats_from_fixture_pose(*fixture)
        V._assign_roles(parts, seats, str(obs.get("instruction", "")), None, None)
        return {"parts": parts, "seats": seats, "seat_meta": meta, "fixture_yaw": float(fixture[2]),
                "fixture_position": [*fixture[:2], 0.], "fixture_confidence": confidence}

    def _apply_classical_poses(self, proposals, classical, images, fixture, proprio):
        matches = _match_classical_poses(proposals, classical.get("parts", []))
        capsules = V._ur12e_capsules(proprio)
        contexts = {}
        for i, (part, views) in enumerate(proposals):
            if part["kind"] not in V.KIT_PARTS:
                continue
            part["identity_position"] = part["position"]
            pose = matches.get(i)
            source = "classical_match"
            if pose is None:
                source = "classical_fit"
                fit_views = views if part["stereo_validated"] else [max(views, key=lambda v: v.score * v.mask.sum() ** .5)]
                blobs, cameras = {}, {}
                for view in fit_views:
                    camera = view.camera
                    name = camera.name
                    cameras[name] = camera
                    if name not in contexts:
                        robots = V._project_capsules_mask(capsules, camera, pad_px=4.)
                        contexts[name] = V._segment_view(images[name], camera, robots, fixture)[1]
                    hole, _ = _monocular_shape(view.mask)
                    blobs[name] = V.Blob2D(name, "light", "grey", view.mask, view.bbox, int(view.mask.sum()),
                                           tuple(view.uv), np.zeros(3), 0., 0., hole, 0., False, False)
                anchor = np.asarray(part["position"])
                pose = V._fit_candidate_3d(anchor, "light", "grey", blobs, cameras, contexts, fixture,
                                           allow_leaning=part["pose"] == "leaning", part_id=part["kind"])
            if pose is None:
                part["pose_source"] = "unavailable"
                continue
            part.update(position=np.asarray(pose["position"]).tolist(), axis=np.asarray(pose["axis"]).tolist(),
                        yaw=float(pose["yaw"]), pose=pose["pose"], pose_source=source)

    def confirm_hover(self, rgb, proprio, target):
        """Return a local wrist observation, or None when no consistent instance is visible."""
        if (img := V._decode_image(rgb)) is None:
            return None
        h, w = img.shape[:2]
        camera = V._wrist_camera_from_proprio(proprio, w, h)
        if camera is None:
            return None
        candidates = self._predict({"wrist": img}, {"wrist": camera})["wrist"]
        xyz = np.asarray(target.position)
        valid = [p for p in candidates if np.linalg.norm(p.xyz[:2] - xyz[:2]) <= .036
                 and _reprojection(camera, xyz, p.uv) < 20.]
        if not valid:
            return None
        match = min(valid, key=lambda p: np.linalg.norm(p.xyz[:2] - xyz[:2]))
        return self._classify([match], None)
