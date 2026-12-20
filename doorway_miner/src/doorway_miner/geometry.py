"""Small, dependency-light geometry helpers for doorway mining."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2
from typing import Iterable

import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError("cannot normalize a zero-length vector")
    return vector / norm


def polygon_area(polygon: np.ndarray) -> float:
    polygon = np.asarray(polygon, dtype=np.float64)
    if len(polygon) < 3:
        return 0.0
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def polygon_centroid(polygon: np.ndarray) -> np.ndarray:
    polygon = np.asarray(polygon, dtype=np.float64)
    area = polygon_area(polygon)
    if abs(area) < 1e-9:
        return polygon.mean(axis=0)
    x, y = polygon[:, 0], polygon[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    return np.array(
        [
            np.sum((x + np.roll(x, -1)) * cross) / (6.0 * area),
            np.sum((y + np.roll(y, -1)) * cross) / (6.0 * area),
        ],
        dtype=np.float64,
    )


def point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    """Ray-crossing test with boundary inclusion."""
    px, py = np.asarray(point, dtype=np.float64)[:2]
    polygon = np.asarray(polygon, dtype=np.float64)
    inside = False
    for index in range(len(polygon)):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % len(polygon)]
        segment = np.array([x2 - x1, y2 - y1])
        rel = np.array([px - x1, py - y1])
        cross = abs(float(segment[0] * rel[1] - segment[1] * rel[0]))
        if cross <= 1e-6 and min(x1, x2) - 1e-6 <= px <= max(x1, x2) + 1e-6 and min(y1, y2) - 1e-6 <= py <= max(y1, y2) + 1e-6:
            return True
        crosses = (y1 > py) != (y2 > py)
        if crosses:
            x_at_y = (x2 - x1) * (py - y1) / (y2 - y1) + x1
            if px < x_at_y:
                inside = not inside
    return inside


def point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    point = np.asarray(point, dtype=np.float64)[:2]
    start = np.asarray(start, dtype=np.float64)[:2]
    end = np.asarray(end, dtype=np.float64)[:2]
    direction = end - start
    denom = float(direction @ direction)
    if denom < 1e-12:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(((point - start) @ direction) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * direction)))


def point_polygon_boundary_distance(point: np.ndarray, polygon: np.ndarray) -> float:
    return min(
        point_segment_distance(point, polygon[index], polygon[(index + 1) % len(polygon)])
        for index in range(len(polygon))
    )


def order_floor_boundary(edges: Iterable[tuple[int, int]], junction_xy: dict[int, np.ndarray]) -> tuple[np.ndarray, str]:
    """Order an incidence-derived floor boundary, retaining the largest cycle."""
    clean_edges = {tuple(sorted(edge)) for edge in edges if edge[0] != edge[1]}
    adjacency: dict[int, set[int]] = {}
    for left, right in clean_edges:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)

    cycles: list[list[int]] = []
    visited_edges: set[tuple[int, int]] = set()
    for initial_edge in sorted(clean_edges):
        if initial_edge in visited_edges:
            continue
        start, current = initial_edge
        sequence = [start, current]
        visited_edges.add(initial_edge)
        previous = start
        for _ in range(len(clean_edges) + 2):
            candidates = sorted(adjacency.get(current, set()) - {previous})
            if not candidates:
                break
            next_node = start if start in candidates else candidates[0]
            edge = tuple(sorted((current, next_node)))
            if edge in visited_edges and next_node != start:
                break
            visited_edges.add(edge)
            if next_node == start:
                cycles.append(sequence)
                break
            sequence.append(next_node)
            previous, current = current, next_node

    valid_cycles = [cycle for cycle in cycles if len(cycle) >= 3]
    if valid_cycles:
        polygons = [np.asarray([junction_xy[node] for node in cycle], dtype=np.float64) for cycle in valid_cycles]
        best = max(polygons, key=lambda polygon: abs(polygon_area(polygon)))
        return best, "incidence_cycle"

    node_ids = sorted({node for edge in clean_edges for node in edge})
    if len(node_ids) < 3:
        raise ValueError("floor plane has fewer than three boundary junctions")
    points = np.asarray([junction_xy[node] for node in node_ids], dtype=np.float64)
    center = points.mean(axis=0)
    order = sorted(range(len(points)), key=lambda index: atan2(points[index, 1] - center[1], points[index, 0] - center[0]))
    return points[order], "angular_fallback"


@dataclass(frozen=True)
class PerspectiveCamera:
    eye_mm: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    half_fov_x: float
    half_fov_y: float
    width: int
    height: int

    @classmethod
    def from_pose(cls, values: Iterable[float], width: int, height: int) -> "PerspectiveCamera":
        pose = np.asarray(list(values), dtype=np.float64)
        if pose.size < 11:
            raise ValueError(f"expected at least 11 camera values, got {pose.size}")
        forward = normalize(pose[3:6])
        up_seed = normalize(pose[6:9])
        right = normalize(np.cross(forward, up_seed))
        up = normalize(np.cross(right, forward))
        return cls(
            eye_mm=pose[:3],
            forward=forward,
            up=up,
            half_fov_x=float(pose[9]),
            half_fov_y=float(pose[10]),
            width=width,
            height=height,
        )

    @property
    def right(self) -> np.ndarray:
        return normalize(np.cross(self.forward, self.up))

    @property
    def intrinsics(self) -> np.ndarray:
        fx = self.width / (2.0 * np.tan(self.half_fov_x))
        fy = self.height / (2.0 * np.tan(self.half_fov_y))
        return np.array([[fx, 0.0, self.width / 2.0], [0.0, fy, self.height / 2.0], [0.0, 0.0, 1.0]])

    def project(self, points_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        points = np.atleast_2d(np.asarray(points_mm, dtype=np.float64))
        rel = points - self.eye_mm
        x = rel @ self.right
        y = rel @ self.up
        z = rel @ self.forward
        fx, fy = self.intrinsics[0, 0], self.intrinsics[1, 1]
        safe_z = np.where(z > 1e-6, z, 1.0)
        pixels = np.column_stack(
            [self.width / 2.0 + fx * x / safe_z, self.height / 2.0 - fy * y / safe_z]
        )
        return pixels, z


def clipped_bbox(points_px: np.ndarray, width: int, height: int) -> tuple[int, int, int, int] | None:
    points = np.asarray(points_px, dtype=np.float64)
    if points.size == 0 or not np.isfinite(points).all():
        return None
    x0 = max(0, int(np.floor(points[:, 0].min())))
    y0 = max(0, int(np.floor(points[:, 1].min())))
    x1 = min(width, int(np.ceil(points[:, 0].max())) + 1)
    y1 = min(height, int(np.ceil(points[:, 1].max())) + 1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def obb_corners(box: dict) -> np.ndarray:
    center = np.asarray(box["centroid"], dtype=np.float64)
    basis = np.asarray(box["basis"], dtype=np.float64)
    coeffs = np.asarray(box["coeffs"], dtype=np.float64)
    return np.asarray(
        [
            center + s0 * coeffs[0] * basis[0] + s1 * coeffs[1] * basis[1] + s2 * coeffs[2] * basis[2]
            for s0 in (-1.0, 1.0)
            for s1 in (-1.0, 1.0)
            for s2 in (-1.0, 1.0)
        ]
    )

