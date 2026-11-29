"""Pure-Python policy-side MuJoCo twin model builder (zero rc_engine imports).

Derived from the public Reality Check contestant pack (`engine/rc_engine/embodiment.py`
and `engine/rc_engine/tasks/fixture.py`), as permitted by `docs/api.md` ("Robot model
notes for your own IK"). Loads public UR12e, Robotiq 2F-140, wrist mount, fixture, and
fastener meshes exclusively from `/weights/twin_assets/` (or `RC_WEIGHTS_DIR/twin_assets`
/ `RC_TWIN_ASSETS_DIR`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import mujoco

from . import kinematics as K
from . import v13_cell as V13

TOOL_BODY = "tool0"
TOOL_MOUNT = "tool_mount"
TOOL_MOUNT_YAW = 7.0 * math.pi / 8.0
TOOL_MOUNT_QUAT = (math.cos(TOOL_MOUNT_YAW / 2.0), 0.0, 0.0, math.sin(TOOL_MOUNT_YAW / 2.0))

GRIPPER_PREFIX = "gripper/"
GRIPPER_JOINT = "gripper/right_driver_joint"
GRIPPERFRAME = "gripperframe"
GRIPPERFRAME_POS = (0.0, 0.0, 0.100)
GRIPPERFRAME_QUAT = (0.7071, 0.0, 0.0, -0.7071)

BRACKET_FLANGE_Z_MM = 6.4
GRIPPER_SPACER_M = 0.0244

WRIST_CAMERA = "wrist"
WRIST_CAMERA_POS = (0.0140, 0.1103, 0.0649)
WRIST_CAMERA_XYAXES = (-1.0, 0.0, 0.0, 0.0, 0.92388, 0.38268)
WRIST_CAMERA_FOVY = float(V13.WRIST_CAMERA_FOVY)

_PLATE_NORMAL = (0.0, -0.38268, 0.92388)
_PLATE_CENTRE = (0.00027, 0.12209, 0.04292 - BRACKET_FLANGE_Z_MM / 1000.0)
CAMERA_HOUSING_HALF = (0.04475, 0.0125, 0.01535)
CAMERA_HOUSING_POS = tuple(
    c + n * CAMERA_HOUSING_HALF[2] for c, n in zip(_PLATE_CENTRE, _PLATE_NORMAL)
)
CAMERA_HOUSING_QUAT = (0.9807853, 0.1950903, 0.0, 0.0)

FIXTURE_BODY = "fixture"
FIXTURE_ORIGIN = (float(V13.FIXTURE_ORIGIN_XY[0]), float(V13.FIXTURE_ORIGIN_XY[1]), 0.0)
FIXTURE_NOMINAL_YAW = float(V13.FIXTURE_NOMINAL_YAW)
MM = 0.001


def _has_required_assets(d: Path) -> bool:
    return (
        (d / "ur12e" / "ur12e.xml").is_file()
        and (d / "robotiq_2f140" / "2f140.xml").is_file()
        and (d / "wrist_mount" / "Bracket_G336_M3.stl").is_file()
        and (d / "fixture" / "fixture_body.stl").is_file()
        and (d / "fasteners").is_dir()
    )


def find_twin_assets_dir() -> Path:
    """Locate `/weights/twin_assets` without ever importing `rc_engine`."""
    candidates: list[Path] = []
    env_dir = os.environ.get("RC_TWIN_ASSETS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    weights_dir = os.environ.get("RC_WEIGHTS_DIR", "").strip()
    if weights_dir:
        candidates.append(Path(weights_dir) / "twin_assets")
    here = Path(__file__).resolve()
    candidates.extend([
        Path("/weights/twin_assets"),
        Path("/mnt/rc-shared/weights/twin_assets"),
        Path("/tmp/twin_assets"),
        here.parents[2] / "weights" / "twin_assets",
        here.parents[3] / "weights" / "twin_assets",
    ])
    for cand in candidates:
        if _has_required_assets(cand):
            return cand
    raise FileNotFoundError(
        "twin_assets directory not found; expected ur12e/, robotiq_2f140/, wrist_mount/, "
        "fixture/fixture_body.stl, and fasteners/ under /weights/twin_assets "
        f"(checked: {[str(c) for c in candidates[:5]]})"
    )


def robot_spec(assets_dir: Path, embodiment: K.Embodiment | None = None) -> mujoco.MjSpec:
    """Build kinematic UR12e + 2F-140 + wrist bracket/camera MjSpec from `assets_dir`.

    Reads tool mount yaw, wrist camera parent/pose, and gripperframe orientation from
    the active `kinematics.Embodiment` (`OLD` or `NEW`).
    """
    emb = K.active_embodiment.get() if embodiment is None else embodiment
    ur12e_xml = assets_dir / "ur12e" / "ur12e.xml"
    gripper_xml = assets_dir / "robotiq_2f140" / "2f140.xml"
    bracket_stl = assets_dir / "wrist_mount" / "Bracket_G336_M3.stl"

    spec = mujoco.MjSpec.from_file(str(ur12e_xml))
    gripper = mujoco.MjSpec.from_file(str(gripper_xml))

    spacer = float(os.environ.get("RC_GRIPPER_SPACER_M", str(GRIPPER_SPACER_M)))
    mount_quat = [math.cos(emb.mount_yaw / 2.0), 0.0, 0.0, math.sin(emb.mount_yaw / 2.0)]
    mount = spec.body(TOOL_BODY).add_frame(name=TOOL_MOUNT, quat=mount_quat)
    frame = mount.add_frame(name="gripper_mount", pos=[0.0, 0.0, spacer])

    spec.option.cone = int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    spec.option.impratio = 10
    spec.attach(gripper, prefix=GRIPPER_PREFIX, frame=frame)
    spec.body(f"{GRIPPER_PREFIX}base_mount").add_site(
        name=GRIPPERFRAME, pos=list(GRIPPERFRAME_POS), quat=list(emb.gripperframe_quat)
    )

    wrist_parent = mount if emb.wrist_parent == TOOL_MOUNT else spec.body(emb.wrist_parent)
    spec.add_mesh(name="wrist_mount", file=str(bracket_stl), scale=[MM, MM, MM])
    wrist_parent.add_geom(
        name="wrist_mount_visual",
        type=int(mujoco.mjtGeom.mjGEOM_MESH),
        meshname="wrist_mount",
        pos=[0.0, 0.0, -BRACKET_FLANGE_Z_MM / 1000.0],
        rgba=[0.15, 0.15, 0.17, 1.0],
        contype=0,
        conaffinity=0,
        density=0,
        group=1,
    )
    wrist_parent.add_geom(
        name="wrist_camera_visual",
        type=int(mujoco.mjtGeom.mjGEOM_BOX),
        pos=list(emb.housing_pos),
        quat=list(CAMERA_HOUSING_QUAT),
        size=list(CAMERA_HOUSING_HALF),
        rgba=[0.08, 0.08, 0.09, 1.0],
        contype=0,
        conaffinity=0,
        density=0,
        group=1,
    )
    wrist_parent.add_camera(
        name=WRIST_CAMERA,
        pos=list(emb.wrist_pos),
        xyaxes=list(emb.wrist_xyaxes),
        fovy=float(emb.wrist_fovy),
    )
    return spec


def add_fixture_visual(spec: mujoco.MjSpec, assets_dir: Path) -> None:
    """Attach the visual fixture mesh as a mocap body for twin segmentation rendering."""
    body_mesh = assets_dir / "fixture" / "fixture_body.stl"
    quat = [math.cos(0.5 * FIXTURE_NOMINAL_YAW), 0.0, 0.0, math.sin(0.5 * FIXTURE_NOMINAL_YAW)]
    wb = spec.worldbody.add_body(
        name=FIXTURE_BODY,
        mocap=True,
        pos=list(FIXTURE_ORIGIN),
        quat=quat,
    )
    spec.add_mesh(name="fixture_body", file=str(body_mesh), scale=[MM, MM, MM])
    wb.add_geom(
        name="fixture_body_visual",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="fixture_body",
        pos=[0.0, 0.0, 0.0],
        rgba=[0.20, 0.65, 0.72, 1.0],
        contype=0,
        conaffinity=0,
        density=0,
    )
