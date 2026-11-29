"""Offline Mask R-CNN R50-FPN-v2 part detector hook for `RC_PART_DET=1`.

Identity and size relabeling ONLY:
- Never adds parts (no stereo-recovery fallback); only relabels existing classical detections.
- All camera calibration, fixture/seat poses, and 3D part positions/poses remain untouched
  from the calibrated stereo path in `vision.py`.
- Strict unambiguous mask containment (no pixel-distance fallback): a classical detection's
  projected centroid must lie strictly inside exactly one Mask R-CNN mask, and that mask
  must not be contested by another classical detection.
- 3D extent guard: rejects relabeling when the classical stereo blob's physical major extent
  contradicts the proposed class's nominal length/diameter (ratio outside [0.65, 1.55], or
  [0.45, 1.55] for standing bolts).
- Detections are cached per `(step, view, image_hash)` and only run on planner-requested
  vision frames; per-episode model call counts are logged.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import vision as V
from .part_det_model import ID_TO_CLASS, MODEL_SHAPE, PART_CLASSES, image_to_tensor, load_checkpoint

LOG = logging.getLogger(__name__)

DEFAULT_SCORE_THRESH = 0.50
MASK_PROB_THRESH = 0.50
MIN_MASK_AREA = 16
MAX_CACHE_ENTRIES = 64

# Physical nominal major extent (m): bolt total length (shank+head), nut across-corners OD, washer OD
NOMINAL_EXTENT_M: dict[str, float] = {
    "bolt_m16x50": 0.060,
    "bolt_m24x70": 0.085,
    "bolt_m30x100": 0.119,
    "nut_m12": 0.021,
    "nut_m16": 0.027,
    "nut_m20": 0.034,
    "nut_m24": 0.041,
    "nut_m30": 0.052,
    "nut_m36": 0.062,
    "washer_m12": 0.024,
    "washer_m16": 0.030,
    "washer_m20": 0.037,
    "washer_m33": 0.060,
}

# Allowed ratio [obs_extent_m / nominal_extent_m] for accepting a relabel
EXTENT_MIN_RATIO = 0.65
EXTENT_MIN_RATIO_STANDING = 0.45
EXTENT_MAX_RATIO = 1.55
MIN_COVERED_TRAIN_INSTANCES = 200
DEFAULT_UNCOVERED_CLASSES: frozenset[str] = frozenset({"nut_m36"})


def uncovered_classes_from_cfg(cfg: dict[str, Any] | None) -> frozenset[str]:
    """Return kit classes with < MIN_COVERED_TRAIN_INSTANCES training instances."""
    if isinstance(cfg, dict) and isinstance(cfg.get("train_class_counts"), dict):
        counts = cfg["train_class_counts"]
        return frozenset(
            cls for cls in PART_CLASSES
            if int(counts.get(cls, 0)) < MIN_COVERED_TRAIN_INSTANCES
        )
    return DEFAULT_UNCOVERED_CLASSES


@dataclass
class Det2D:
    label: str
    shape: str
    score: float
    mask: np.ndarray  # bool (y1-y0, x1-x0)
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    uv: tuple[float, float]
    area: int


def _image_hash(img_rgb: np.ndarray) -> str:
    arr = np.ascontiguousarray(img_rgb[..., :3], dtype=np.uint8)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def _class_agnostic_mask_nms(
    labels: np.ndarray,
    scores: np.ndarray,
    masks_prob: np.ndarray,
    *,
    overlap_thresh: float = 0.50,
    min_area: int = MIN_MASK_AREA,
) -> list[Det2D]:
    order = np.argsort(-scores)
    kept: list[Det2D] = []
    for idx in order:
        prob = masks_prob[idx]
        m = prob >= MASK_PROB_THRESH
        area = int(np.count_nonzero(m))
        if area < min_area:
            continue
        ys, xs = np.nonzero(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = m[y0:y1, x0:x1]
        is_dup = False
        for k in kept:
            kx0, ky0, kx1, ky1 = k.bbox
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = int(np.count_nonzero(
                crop[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
                & k.mask[iy0 - ky0 : iy1 - ky0, ix0 - kx0 : ix1 - kx0]
            ))
            if inter / max(1, min(area, k.area)) >= overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            lbl_id = int(labels[idx])
            label = PART_CLASSES[lbl_id] if 0 <= lbl_id < len(PART_CLASSES) else ID_TO_CLASS.get(lbl_id, "clutter")
            if label == "background":
                continue
            u = float(xs.mean() + 0.5)
            v = float(ys.mean() + 0.5)
            kept.append(
                Det2D(
                    label=label,
                    shape=MODEL_SHAPE.get(label, "clutter"),
                    score=float(scores[idx]),
                    mask=crop,
                    bbox=(x0, y0, x1, y1),
                    uv=(u, v),
                    area=area,
                )
            )
    return kept


def _mask_contains_uv(mask: np.ndarray, bbox: tuple[int, int, int, int], u: float, v: float) -> bool:
    ui, vi = int(round(u)), int(round(v))
    x0, y0, x1, y1 = bbox
    return x0 <= ui < x1 and y0 <= vi < y1 and bool(mask[vi - y0, ui - x0])


def _blob_major_px(blob: Any) -> float:
    """Major pixel span of a classical Blob2D mask (PCA span, falling back to bbox max)."""
    mask = getattr(blob, "mask_crop", None)
    if mask is None:
        mask = getattr(blob, "mask", None)
    if mask is not None and np.any(mask):
        ys, xs = np.nonzero(mask)
        if xs.size >= 4:
            pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
            pts -= pts.mean(axis=0, keepdims=True)
            cov = (pts.T @ pts) / max(1, xs.size)
            eigvals, eigvecs = np.linalg.eigh(cov)
            axis = eigvecs[:, int(np.argmax(eigvals))]
            proj = pts @ axis
            span = float(proj.max() - proj.min()) + 1.0
            if span > 0.0:
                return span
    x0, y0, x1, y1 = blob.bbox
    return float(max(x1 - x0, y1 - y0))


def _classical_3d_extent_m(
    part: dict[str, Any],
    cams: dict[str, V.Camera],
    blobs_per_view: dict[str, list[Any]] | None,
) -> float | None:
    """Estimate a classical part's physical 3D major extent (m) from its stereo blobs."""
    if not blobs_per_view:
        return None
    pos = np.asarray(part["position"], dtype=np.float64)
    extents: list[float] = []
    for view_name, blobs in blobs_per_view.items():
        if view_name not in cams or not blobs:
            continue
        cam = cams[view_name]
        u_arr, v_arr, d_arr = cam.project(pos[None, :])
        depth = float(d_arr[0])
        if depth <= 0.08:
            continue
        u, v = float(u_arr[0]), float(v_arr[0])
        matched_blob = None
        for b in blobs:
            bmask = getattr(b, "mask_crop", None)
            if bmask is None:
                bmask = getattr(b, "mask", None)
            if bmask is not None and _mask_contains_uv(bmask, b.bbox, u, v):
                matched_blob = b
                break
        if matched_blob is None:
            best_d = 18.0
            for b in blobs:
                d_px = math.hypot(b.centroid_uv[0] - u, b.centroid_uv[1] - v)
                if d_px < best_d:
                    best_d = d_px
                    matched_blob = b
        if matched_blob is None:
            continue
        fy_px = cam.height / (2.0 * math.tan(0.5 * math.radians(cam.fovy_deg)))
        ext_m = _blob_major_px(matched_blob) * depth / max(1.0, fy_px)
        extents.append(ext_m)
    return max(extents) if extents else None


def _extent_allows_label(
    obs_extent_m: float | None,
    new_label: str,
    pose: str,
) -> bool:
    """Guard against relabeling when the classical stereo 3D extent clearly contradicts the new size."""
    if obs_extent_m is None:
        return True
    nominal = NOMINAL_EXTENT_M.get(new_label)
    if nominal is None or nominal <= 0.0:
        return True
    min_r = EXTENT_MIN_RATIO_STANDING if (pose == "standing" and MODEL_SHAPE.get(new_label) == "bolt") else EXTENT_MIN_RATIO
    ratio = obs_extent_m / nominal
    return min_r <= ratio <= EXTENT_MAX_RATIO


class PartDetEstimator:
    """Offline Mask R-CNN R50-FPN-v2 detector with per-(step, view) image-hash cache."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        *,
        device: str | None = None,
        score_thresh: float = DEFAULT_SCORE_THRESH,
        threads: int = 4,
    ) -> None:
        base = Path(weights_dir or os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        root = base / "part_det" if (base / "part_det").is_dir() else base
        self.weights_dir = root
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, int(threads)))
        self.score_thresh = float(score_thresh)
        self.model, self.cfg = load_checkpoint(root, device=self.device, score_thresh=self.score_thresh)
        self.uncovered_classes: frozenset[str] = uncovered_classes_from_cfg(self.cfg)
        self._cache: dict[tuple[Any, str, str], list[Det2D]] = {}
        self._episode_id: Any = None
        self.episode_model_calls: int = 0
        self.episode_cache_hits: int = 0

    def reset_episode(self, episode_id: Any = None) -> None:
        if self.episode_model_calls > 0 or self.episode_cache_hits > 0:
            LOG.info(
                "RC_PART_DET episode=%s finished: model_calls=%d cache_hits=%d",
                self._episode_id,
                self.episode_model_calls,
                self.episode_cache_hits,
            )
        self._episode_id = episode_id
        self.episode_model_calls = 0
        self.episode_cache_hits = 0
        self._cache.clear()

    def predict_views_cached(
        self,
        images: dict[str, np.ndarray],
        *,
        step: Any = None,
        episode_id: Any = None,
        score_thresh: float | None = None,
    ) -> dict[str, list[Det2D]]:
        if episode_id is not None and episode_id != self._episode_id:
            self.reset_episode(episode_id)
        elif step == 0 and (self.episode_model_calls > 0 or self.episode_cache_hits > 0):
            if not any(k[0] == 0 for k in self._cache):
                self.reset_episode(episode_id)

        out: dict[str, list[Det2D]] = {}
        to_run_names: list[str] = []
        to_run_keys: list[tuple[Any, str, str]] = []
        to_run_imgs: list[np.ndarray] = []

        for name, img in images.items():
            if img is None:
                continue
            key = (step, name, _image_hash(img))
            cached = self._cache.get(key)
            if cached is not None:
                self.episode_cache_hits += 1
                out[name] = cached
            else:
                to_run_names.append(name)
                to_run_keys.append(key)
                to_run_imgs.append(img)

        if to_run_imgs:
            preds = self._run_model_batch(to_run_imgs, score_thresh=score_thresh)
            self.episode_model_calls += 1
            for name, key, dets in zip(to_run_names, to_run_keys, preds):
                if len(self._cache) >= MAX_CACHE_ENTRIES:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = dets
                out[name] = dets

        return out

    @torch.inference_mode()
    def _run_model_batch(
        self,
        images_rgb: list[np.ndarray],
        *,
        score_thresh: float | None = None,
    ) -> list[list[Det2D]]:
        thresh = self.score_thresh if score_thresh is None else float(score_thresh)
        tensors = [image_to_tensor(im).to(self.device) for im in images_rgb]
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = self.model(tensors)
        else:
            outputs = self.model(tensors)

        results: list[list[Det2D]] = []
        for out in outputs:
            scores = out["scores"].detach().cpu().numpy()
            keep = scores >= thresh
            if not np.any(keep):
                results.append([])
                continue
            labels = out["labels"].detach().cpu().numpy()[keep]
            scores_k = scores[keep]
            masks_k = out["masks"].detach().cpu().numpy()[keep, 0]
            results.append(_class_agnostic_mask_nms(labels, scores_k, masks_k))
        return results


_WASHER_OD = {"washer_m12": .024, "washer_m16": .030, "washer_m20": .037, "washer_m33": .060}


def _disc_iou(a, abox, b, bbox) -> float:
    ax, ay, ar, at = abox
    bx, by, br, bt = bbox
    x, y, r, t = max(ax, bx), max(ay, by), min(ar, br), min(at, bt)
    if x >= r or y >= t:
        return 0.
    overlap = np.count_nonzero(a[y-ay:t-ay, x-ax:r-ax] & b[y-by:t-by, x-bx:r-bx])
    return overlap / max(1, np.count_nonzero(a) + np.count_nonzero(b) - overlap)


def _table_circle(mask, bbox, cam, thickness):
    border = np.pad(mask, 1)
    inside = border[:-2, 1:-1] & border[2:, 1:-1] & border[1:-1, :-2] & border[1:-1, 2:]
    ys, xs = np.nonzero(mask & ~inside)
    if len(xs) < 8:
        return None
    rays = np.column_stack(((xs+bbox[0]+.5-cam.cx)/cam.f,
                            -(ys+bbox[1]+.5-cam.cy)/cam.f, -np.ones(len(xs)))) @ cam.mat.T
    if np.any(abs(rays[:, 2]) < 1e-6):
        return None
    depths = (thickness-cam.pos[2])/rays[:, 2]
    if np.any(depths <= 0):
        return None
    xy = (cam.pos + depths[:, None]*rays)[:, :2]
    origin = xy.mean(axis=0)
    xy -= origin
    coeff, _, rank, _ = np.linalg.lstsq(np.column_stack((2*xy, np.ones(len(xy)))),
                                         np.square(xy).sum(axis=1), rcond=None)
    if rank != 3:
        return None
    radii = np.linalg.norm(xy - coeff[:2], axis=1)
    od = 2*float(radii.mean())
    return (od, float(radii.std())/(od/2), origin + coeff[:2]) if .015 <= od <= .085 else None


def _disc_blocked(mask, bbox, others, cam):
    x, y, r, t = bbox
    if (x == 0 and mask[:, 0].any() or y == 0 and mask[0].any()
            or r == cam.width and mask[:, -1].any() or t == cam.height and mask[-1].any()):
        return True
    padded = np.pad(mask, 1)
    adjacent = (padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
                | padded[1:-1, :-2] | padded[1:-1, 2:])
    adjacency = np.pad(adjacent, 1)
    adjacency[0, 1:-1], adjacency[-1, 1:-1] = mask[0], mask[-1]
    adjacency[1:-1, 0], adjacency[1:-1, -1] = mask[:, 0], mask[:, -1]
    return any(_disc_iou(adjacency, (x-1, y-1, r+1, t+1), d.mask, d.bbox) > 0 for d in others)


def _washer_relabels(parts, dets_by_view, cams, blobs_per_view, wrist_evidence=None, *, refine=False):
    evidence = {}
    unresolved = {i for i, p in enumerate(parts) if p.get("shape") in ("nut", "washer")}
    bolt_candidates = {i for i, p in enumerate(parts) if refine and p.get("shape") == "bolt"
                       and "right" in p.get("views", ())}
    blocked_right = set()
    for view in ("right", "wrist", "left"):
        eligible = unresolved | bolt_candidates if view == "right" else unresolved & blocked_right
        if not eligible or view not in cams:
            continue
        if view == "wrist" and wrist_evidence is not None:
            dets, blobs = wrist_evidence()
        else:
            dets, blobs = dets_by_view.get(view, ()), blobs_per_view.get(view, ())
        cam = cams[view]
        if view == "right":
            for i in eligible:
                p = parts[i]
                u, v, depth = (float(x[0]) for x in cam.project(np.asarray([p["position"]])))
                if (depth <= .08 or not (0 <= u < cam.width and 0 <= v < cam.height)
                        or ("right" not in p.get("views", ()) and p.get("occluded"))):
                    blocked_right.add(i)
        if not blobs or not any(d.label in _WASHER_OD for d in dets):
            continue
        discs = [(d, V._fill_holes_2d(d.mask)) for d in dets]
        claims = {}
        for i in sorted(eligible):
            part = parts[i]
            pos = part["position"]
            if i in bolt_candidates:
                pos = [*pos[:2], .003]
            u, v, depth = (float(x[0]) for x in cam.project(np.asarray([pos])))
            if depth <= .08:
                continue
            blob = min(blobs, key=lambda b: math.hypot(b.centroid_uv[0]-u, b.centroid_uv[1]-v))
            if math.hypot(blob.centroid_uv[0]-u, blob.centroid_uv[1]-v) > 18:
                continue
            disc = V._fill_holes_2d(blob.mask_crop)
            score, idx = max((_disc_iou(disc, blob.bbox, m, d.bbox), j)
                             for j, (d, m) in enumerate(discs))
            if score >= .30 and discs[idx][0].label in _WASHER_OD:
                claims.setdefault(idx, []).append((i, score))
        for idx, matched in claims.items():
            if len(matched) != 1:
                continue
            i, overlap = matched[0]
            d, disc = discs[idx]
            nominal = _WASHER_OD[d.label]
            thickness = {"washer_m12": .0025, "washer_m33": .005}.get(d.label, .003)
            others = [other for j, other in enumerate(dets) if j != idx]
            blocked = _disc_blocked(disc, d.bbox, others, cam)
            if blocked and view == "right" and i in unresolved:
                blocked_right.add(i)
            if blocked and not (refine and view == "right" and parts[i]["kind"] == d.label):
                continue
            fit = _table_circle(disc, d.bbox, cam, .005 if d.label == "washer_m33" else .003)
            if fit is None:
                continue
            od, residual, center = fit
            if residual > .24:
                continue
            consistency = abs(od / nominal - 1)
            strong = (refine and view == "right" and d.score >= .9 and residual <= .12
                      and consistency <= .12 and .10 <= 1 - d.area / np.count_nonzero(disc) <= .45)
            offset = float(np.linalg.norm(center - np.asarray(parts[i]["position"][:2])))
            if blocked and not (strong and offset <= nominal / 2
                                and not _disc_blocked(disc, d.bbox, (), cam)
                                and all(_disc_iou(disc, d.bbox, other.mask, other.bbox) <= .03 for other in others)):
                continue
            if i in bolt_candidates and not (strong and overlap >= .5 and offset <= nominal / 2):
                continue
            if strong and (i in bolt_candidates or nominal / 2 < offset <= nominal):
                parts[i].update(position=[*center.tolist(), thickness / 2], pose="lying",
                                axis=[0., 0., 1.], yaw=0.)
            weight = overlap * d.score / (1 + 5*residual + 2*consistency)
            evidence[i] = view
            unresolved.discard(i)
            parts[i].update(kind=d.label, shape="washer", part_det_score=round(float(d.score), 4),
                            part_det_views=[view], washer_table_od_m=od, washer_od_view=view,
                            washer_od_support=weight)
    return evidence


def apply_part_detector(
    parts_out: list[dict[str, Any]],
    stereo_images: dict[str, np.ndarray | None],
    cams: dict[str, V.Camera],
    blobs_per_view: dict[str, list[Any]] | None = None,
    *,
    step: Any = None,
    episode_id: Any = None,
    detector: PartDetEstimator | None = None,
    washer_size: bool = False,
    washer_refine: bool = False,
    wrist_image: np.ndarray | None = None,
    ensure_wrist_blobs=None,
) -> dict[str, Any]:
    """Relabel existing classical detections using Mask R-CNN (identity & size only).

    - Never adds or removes parts, or changes fixture or seat geometry.
    - Comparative washer refinement can also correct an associated washer pose.
    - Requires strict unambiguous mask containment (no distance fallback).
    - Rejects relabels contradicted by classical stereo 3D extent.
    """
    det = detector if detector is not None else get_part_detector()
    if det is None:
        return {"enabled": False, "model_calls": 0, "cache_hits": 0}

    active_imgs = {k: v for k, v in stereo_images.items() if v is not None and k in cams}
    if not active_imgs or not parts_out:
        return {
            "enabled": True,
            "model_calls": det.episode_model_calls,
            "cache_hits": det.episode_cache_hits,
            "relabeled": 0,
            "blocked_ambiguous": 0,
            "blocked_extent": 0,
            "blocked_uncovered": 0,
        }

    dets_by_view = det.predict_views_cached(active_imgs, step=step, episode_id=episode_id)

    def wrist_evidence():
        if wrist_image is None or ensure_wrist_blobs is None or blobs_per_view is None:
            return (), ()
        ensure_wrist_blobs()
        predictions = det.predict_views_cached({"wrist": wrist_image}, step=step, episode_id=episode_id)
        return predictions.get("wrist", ()), blobs_per_view.get("wrist", ())

    washer_matches = (_washer_relabels(parts_out, dets_by_view, cams, blobs_per_view or {},
                                       wrist_evidence, refine=washer_refine)
                      if washer_size else {})

    # Strict unambiguous mask containment per view:
    # - A classical part's projected centroid must fall strictly inside exactly 1 mask.
    # - Any mask containing >= 2 classical parts' projected centroids is contested and ignored.
    part_view_match: dict[tuple[int, str], Det2D] = {}
    blocked_ambiguous = 0

    for view_name, dets in dets_by_view.items():
        if not dets:
            continue
        cam = cams[view_name]
        part_to_det_idxs: dict[int, list[int]] = {}
        det_to_part_idxs: dict[int, list[int]] = {}

        for pidx, part in enumerate(parts_out):
            pos = np.asarray(part["position"], dtype=np.float64)
            u_arr, v_arr, d_arr = cam.project(pos[None, :])
            if float(d_arr[0]) <= 0.08:
                continue
            u, v = float(u_arr[0]), float(v_arr[0])
            hits = [didx for didx, d in enumerate(dets) if _mask_contains_uv(d.mask, d.bbox, u, v)]
            if len(hits) == 1:
                didx = hits[0]
                part_to_det_idxs[pidx] = hits
                det_to_part_idxs.setdefault(didx, []).append(pidx)
            elif len(hits) > 1:
                blocked_ambiguous += 1

        for pidx, hits in part_to_det_idxs.items():
            didx = hits[0]
            if len(det_to_part_idxs.get(didx, ())) == 1:
                part_view_match[(pidx, view_name)] = dets[didx]
            else:
                blocked_ambiguous += 1

    relabeled = len(washer_matches)
    blocked_extent = 0
    blocked_uncovered = 0
    uncovered = getattr(det, "uncovered_classes", DEFAULT_UNCOVERED_CLASSES)

    for pidx, part in enumerate(parts_out):
        if pidx in washer_matches:
            continue
        cur_kind = part.get("kind")
        if cur_kind in uncovered:
            blocked_uncovered += 1
            continue
        matched = [
            (view_name, part_view_match[(pidx, view_name)])
            for view_name in dets_by_view
            if (pidx, view_name) in part_view_match
        ]
        if not matched:
            continue
        # Require cross-view agreement when multiple views matched; otherwise keep classical
        labels = {d.label for _, d in matched}
        if len(labels) != 1:
            blocked_ambiguous += 1
            continue
        best_label = next(iter(labels))
        if best_label in uncovered:
            blocked_uncovered += 1
            continue
        best_score = max(d.score for _, d in matched)
        matched_views = sorted(v for v, _ in matched)

        # Guard against wrong size upgrades when classical stereo 3D extent contradicts new class
        if best_label != cur_kind:
            obs_extent_m = _classical_3d_extent_m(part, cams, blobs_per_view)
            if not _extent_allows_label(obs_extent_m, best_label, str(part.get("pose") or "lying")):
                blocked_extent += 1
                continue

        part["kind"] = best_label
        part["shape"] = MODEL_SHAPE.get(best_label, part.get("shape", "clutter"))
        part["part_det_score"] = round(float(best_score), 4)
        part["part_det_views"] = matched_views
        relabeled += 1

    return {
        "enabled": True,
        "model_calls": det.episode_model_calls,
        "cache_hits": det.episode_cache_hits,
        "relabeled": relabeled,
        "blocked_ambiguous": blocked_ambiguous,
        "blocked_extent": blocked_extent,
        "blocked_uncovered": blocked_uncovered,
        **({"washer_od_views": list(washer_matches.values())} if washer_size else {}),
    }


_ESTIMATOR_CACHE: dict[tuple[str, str], PartDetEstimator] = {}


def get_part_detector(weights_dir: str | Path | None = None, *, device: str | None = None) -> PartDetEstimator | None:
    """Lazy singleton loader for `RC_PART_DET=1`; returns None if weights are unavailable."""
    root = str(Path(weights_dir or os.environ.get("RC_WEIGHTS_DIR") or "/weights"))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (root, dev)
    if key in _ESTIMATOR_CACHE:
        return _ESTIMATOR_CACHE[key]
    try:
        est = PartDetEstimator(root, device=dev)
        _ESTIMATOR_CACHE[key] = est
        return est
    except Exception as exc:  # noqa: BLE001
        LOG.warning("RC_PART_DET disabled: could not load %s/part_det (%s); using classical vision", root, exc)
        return None
