"""Small, dependency-free CAD mesh utilities for opt-in pose refinement."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CADMesh:
    vertices: np.ndarray
    faces: np.ndarray
    center_of_mass: np.ndarray


@lru_cache(maxsize=32)
def load_cad_mesh(part_id: str, engine_path: str | None = None) -> CADMesh | None:
    root = engine_path or os.environ.get("RC_ENGINE_PATH")
    if not root:
        return None
    path = Path(root) / "rc_engine" / "assets" / "fasteners" / f"{part_id}.obj"
    if not path.is_file():
        return None
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v" and len(fields) >= 4:
            vertices.append([float(value) for value in fields[1:4]])
        elif fields[0] == "f" and len(fields) >= 4:
            indices = []
            for token in fields[1:]:
                index = int(token.split("/", 1)[0])
                indices.append(index - 1 if index > 0 else len(vertices) + index)
            for index in range(1, len(indices) - 1):
                faces.append([indices[0], indices[index], indices[index + 1]])
    if not vertices or not faces:
        return None
    vertex_array = np.asarray(vertices, dtype=float)
    face_array = np.asarray(faces, dtype=np.int32)
    triangles = vertex_array[face_array]
    volume6 = np.einsum(
        "ij,ij->i",
        triangles[:, 0],
        np.cross(triangles[:, 1], triangles[:, 2]),
    )
    total_volume6 = float(volume6.sum())
    if abs(total_volume6) < 1e-12:
        center = vertex_array.mean(axis=0)
    else:
        center = (
            volume6[:, None] * triangles.sum(axis=1) / 4.0
        ).sum(axis=0) / total_volume6
    return CADMesh(vertex_array, face_array, center)


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    ordered = sorted(set((float(x), float(y)) for x, y in points))
    if len(ordered) < 3:
        return np.asarray(ordered, dtype=float)

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-12:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-12:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _contains_point(polygon: np.ndarray, point: np.ndarray, tolerance: float) -> bool:
    if len(polygon) < 3:
        return False
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = point[None, :] - polygon
    cross = edges[:, 0] * rel[:, 1] - edges[:, 1] * rel[:, 0]
    return bool(np.all(cross >= -tolerance) or np.all(cross <= tolerance))


def _rotation_from_to(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = source / max(float(np.linalg.norm(source)), 1e-12)
    b = target / max(float(np.linalg.norm(target)), 1e-12)
    cross = np.cross(a, b)
    cosine = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cosine < -0.999999:
        reference = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(a, reference))) > 0.9:
            reference = np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, reference)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    skew = np.array([
        [0.0, -cross[2], cross[1]],
        [cross[2], 0.0, -cross[0]],
        [-cross[1], cross[0], 0.0],
    ])
    return np.eye(3) + skew + (skew @ skew) / max(1.0 + cosine, 1e-12)


def stable_support_orientations(
    mesh: CADMesh,
    *,
    distance_tolerance: float = 1e-5,
    inside_tolerance: float = 1e-8,
) -> list[np.ndarray]:
    """Return body-to-table rotations for support facets containing the COM projection."""
    triangles = mesh.vertices[mesh.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-12
    normals = normals[valid] / lengths[valid, None]
    directions = np.unique(np.round(np.concatenate((normals, -normals)), decimals=5), axis=0)
    rotations: list[np.ndarray] = []
    target = np.array([0.0, 0.0, -1.0])
    for direction in directions:
        norm = float(np.linalg.norm(direction))
        if norm < 0.9:
            continue
        normal = direction / norm
        projections = mesh.vertices @ normal
        support = float(projections.max())
        on_face = np.abs(projections - support) <= distance_tolerance
        if int(on_face.sum()) < 3:
            continue
        reference = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u_axis = np.cross(normal, reference)
        u_axis /= max(float(np.linalg.norm(u_axis)), 1e-12)
        v_axis = np.cross(normal, u_axis)
        support_points = mesh.vertices[on_face]
        polygon = _convex_hull_2d(np.column_stack((support_points @ u_axis, support_points @ v_axis)))
        com_projection = mesh.center_of_mass + (
            support - float(np.dot(mesh.center_of_mass, normal))
        ) * normal
        com_2d = np.array([np.dot(com_projection, u_axis), np.dot(com_projection, v_axis)])
        if not _contains_point(polygon, com_2d, inside_tolerance):
            continue
        rotation = _rotation_from_to(normal, target)
        if not any(np.allclose(rotation, previous, atol=1e-4) for previous in rotations):
            rotations.append(rotation)
    return rotations


@lru_cache(maxsize=32)
def stable_cad_poses(part_id: str, engine_path: str | None = None) -> tuple[np.ndarray, ...]:
    mesh = load_cad_mesh(part_id, engine_path)
    if mesh is None:
        return ()
    return tuple(stable_support_orientations(mesh))


def stable_pose_origin_z(mesh: CADMesh, body_to_table: np.ndarray) -> float:
    """Height of the mesh body origin when its lowest vertex rests on table z=0."""
    return -float(np.min(mesh.vertices @ body_to_table[2, :]))


def rotate_about_table(yaw: float) -> np.ndarray:
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cosine, -sine, 0.0],
        [sine, cosine, 0.0],
        [0.0, 0.0, 1.0],
    ])
