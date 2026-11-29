"""Learned 13-class fastener detector and instance segmenter (torchvision Mask R-CNN).

Pure PyTorch/torchvision, zero network access at inference, loads weights from
`<weights_dir>/part_det/model.safetensors` (or `.pt`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.models.detection.rpn import AnchorGenerator

# Canonical 13 fastener models from engine/rc_engine/assets/fasteners/manifest.json
# Index 0 is reserved for background in torchvision Mask R-CNN.
PART_CLASSES: tuple[str, ...] = (
    "background",
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m12",
    "nut_m16",
    "nut_m20",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m12",
    "washer_m16",
    "washer_m20",
    "washer_m33",
)
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(PART_CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(PART_CLASSES)}

KIT_MODELS: frozenset[str] = frozenset({
    "bolt_m16x50",
    "bolt_m24x70",
    "bolt_m30x100",
    "nut_m24",
    "nut_m30",
    "nut_m36",
    "washer_m33",
})

MODEL_SHAPE: dict[str, str] = {
    "bolt_m16x50": "bolt",
    "bolt_m24x70": "bolt",
    "bolt_m30x100": "bolt",
    "nut_m12": "nut",
    "nut_m16": "nut",
    "nut_m20": "nut",
    "nut_m24": "nut",
    "nut_m30": "nut",
    "nut_m36": "nut",
    "washer_m12": "washer",
    "washer_m16": "washer",
    "washer_m20": "washer",
    "washer_m33": "washer",
}

DEFAULT_ANCHOR_SIZES = ((16,), (32,), (64,), (128,), (256,))
DEFAULT_ASPECT_RATIOS = ((0.5, 1.0, 2.0),) * 5


def build_part_detector(
    *,
    num_classes: int = len(PART_CLASSES),
    pretrained: bool = False,
    min_size: int = 360,
    max_size: int = 640,
    box_score_thresh: float = 0.25,
    box_nms_thresh: float = 0.45,
    rpn_pre_nms_top_n_test: int = 300,
    rpn_post_nms_top_n_test: int = 150,
    box_detections_per_img: int = 30,
) -> torch.nn.Module:
    """Build Mask R-CNN ResNet50-FPN v2 configured for native 640x360 fastener scenes."""
    anchor_generator = AnchorGenerator(
        sizes=DEFAULT_ANCHOR_SIZES,
        aspect_ratios=DEFAULT_ASPECT_RATIOS,
    )
    if pretrained:
        model = maskrcnn_resnet50_fpn_v2(
            weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            rpn_pre_nms_top_n_test=rpn_pre_nms_top_n_test,
            rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
            box_detections_per_img=box_detections_per_img,
        )
        # Swap anchor scales to match 360x640 while keeping 3 anchors/loc (pretrained RPN head)
        model.rpn.anchor_generator = anchor_generator
    else:
        model = maskrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            min_size=min_size,
            max_size=max_size,
            box_score_thresh=box_score_thresh,
            box_nms_thresh=box_nms_thresh,
            rpn_pre_nms_top_n_test=rpn_pre_nms_top_n_test,
            rpn_post_nms_top_n_test=rpn_post_nms_top_n_test,
            box_detections_per_img=box_detections_per_img,
        )
        model.rpn.anchor_generator = anchor_generator
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def save_checkpoint(
    model: torch.nn.Module,
    out_dir: str | Path,
    *,
    meta: dict[str, Any] | None = None,
    fp16: bool = True,
) -> Path:
    """Save weights as safetensors (fp16 by default) + config.json."""
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu().contiguous()
        if fp16 and t.is_floating_point():
            t = t.half()
        state[k] = t
    weights_path = out / "model.safetensors"
    save_file(state, str(weights_path))
    cfg = {
        "architecture": "maskrcnn_resnet50_fpn_v2",
        "classes": list(PART_CLASSES),
        "min_size": 360,
        "max_size": 640,
        "anchor_sizes": [list(s) for s in DEFAULT_ANCHOR_SIZES],
        "fp16_storage": fp16,
        **(meta or {}),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    return weights_path


def load_checkpoint(
    weights_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    score_thresh: float | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load offline weights from `<weights_dir>/model.safetensors` (or `.pt`)."""
    root = Path(weights_dir)
    cfg_path = root / "config.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    thresh = float(score_thresh if score_thresh is not None else cfg.get("score_thresh", 0.35))
    model = build_part_detector(
        num_classes=len(cfg.get("classes", PART_CLASSES)),
        pretrained=False,
        min_size=int(cfg.get("min_size", 360)),
        max_size=int(cfg.get("max_size", 640)),
        box_score_thresh=thresh,
        box_nms_thresh=float(cfg.get("nms_thresh", 0.45)),
    )
    st_path = root / "model.safetensors"
    pt_path = root / "model.pt"
    if st_path.is_file():
        from safetensors.torch import load_file
        raw = load_file(str(st_path), device="cpu")
        state = {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}
    elif pt_path.is_file():
        raw = torch.load(pt_path, map_location="cpu", weights_only=True)
        state = {k: v.float() if v.is_floating_point() else v for k, v in raw.items()}
    else:
        raise FileNotFoundError(f"No model.safetensors or model.pt in {root}")
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, cfg


def image_to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """Convert HxWx3 uint8 RGB numpy array to 3xHxW float32 tensor in [0, 1]."""
    arr = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8).copy()
    return torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
