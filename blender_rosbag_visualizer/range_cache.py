# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Turns LaserScan and depth Image topics into point-cloud scans, cached in the same .npz layout as PointCloud2 topics so
the animated point cloud object (import_point_clouds.py) and its effects work on them unchanged. No bpy here."""
import logging
from pathlib import Path

import numpy as np

from .point_cloud_cache import CachedPointCloudTopic
from .time_alignment import TimeAlignment

logger = logging.getLogger(__name__)

LASERSCAN_MSGTYPE = "sensor_msgs/msg/LaserScan"
DEPTH_ENCODINGS = {"16UC1": (np.uint16, 1e-3), "32FC1": (np.float32, 1.0)}  # dtype, scale to metres
MAX_DEPTH_POINTS = 60000


def laserscan_to_xyz(msg) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) points in the scan's frame (x forward, z = 0) and their intensities, dropping invalid returns."""
    ranges = np.asarray(msg.ranges, dtype=np.float32)
    angles = msg.angle_min + np.arange(len(ranges), dtype=np.float32) * msg.angle_increment
    valid = np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)
    xyz = np.stack([ranges * np.cos(angles), ranges * np.sin(angles), np.zeros_like(ranges)], axis=1)[valid]
    intensity = np.asarray(msg.intensities, dtype=np.float32) if len(msg.intensities) == len(ranges) else ranges
    return xyz.astype(np.float32), intensity[valid].astype(np.float32)


def depth_to_xyz(msg, k: tuple[float, float, float, float], max_points: int = MAX_DEPTH_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) points in the camera's optical frame (x right, y down, z forward) from a depth image and (fx, fy, cx, cy)."""
    if msg.encoding not in DEPTH_ENCODINGS:
        raise ValueError(f"unsupported depth encoding {msg.encoding}")
    dtype, scale = DEPTH_ENCODINGS[msg.encoding]
    depth = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, -1)[:, : msg.width].astype(np.float32) * scale
    fx, fy, cx, cy = k
    step = max(1, int(np.ceil(np.sqrt(depth.size / max_points))))
    v, u = np.mgrid[0 : msg.height : step, 0 : msg.width : step]
    z = depth[::step, ::step]
    valid = np.isfinite(z) & (z > 0.05)
    xyz = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)[valid]
    return xyz.astype(np.float32), z[valid].astype(np.float32)


def polar_to_xyz(msg, bin_m: float = 0.04, min_range_m: float = 1.0, threshold: int = 30,
                 max_points: int = MAX_DEPTH_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) points from a polar radar image: rows are azimuth spokes (0..2pi around the sensor), columns are range
    bins of `bin_m` metres, pixel value is return power. Weak returns and the near field (radome clutter) are dropped."""
    power = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, -1)[:, : msg.width]
    rows, cols = np.nonzero((power > threshold) & (np.arange(power.shape[1]) * bin_m >= min_range_m)[None, :])
    if len(rows) > max_points:
        keep = np.random.default_rng(0).choice(len(rows), max_points, replace=False)
        rows, cols = rows[keep], cols[keep]
    azimuth = rows.astype(np.float32) / power.shape[0] * 2.0 * np.pi
    rng = cols.astype(np.float32) * bin_m
    xyz = np.stack([rng * np.cos(azimuth), rng * np.sin(azimuth), np.zeros_like(rng)], axis=1)
    return xyz.astype(np.float32), power[rows, cols].astype(np.float32)


def _camera_k(bag_reader, image_topic: str) -> tuple[float, float, float, float] | None:
    from .image_planes import camera_info_topic

    topic = camera_info_topic(image_topic)
    if topic not in bag_reader.topics():
        return None
    for bag_msg in bag_reader.messages(topics=[topic]):
        k = getattr(bag_msg.msg, "k", None)
        k = k if k is not None else getattr(bag_msg.msg, "K", None)
        return (float(k[0]), float(k[4]), float(k[2]), float(k[5])) if k is not None else None
    return None


def cache_range_topic(bag_reader, topic: str, cache_dir: Path, align: TimeAlignment, stride: int = 1,
                      default_hfov_deg: float = 90.0) -> CachedPointCloudTopic:
    """Caches a LaserScan, depth or polar radar Image topic as point-cloud scans (the field "intensity" / "depth" / "power"
    holds the colour value)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    k = None
    frame_to_path: dict[int, Path] = {}
    frame_id = None
    lo, hi, field = np.inf, -np.inf, "intensity"
    for i, bag_msg in enumerate(bag_reader.messages(topics=[topic])):
        if i % stride:
            continue
        msg = bag_msg.msg
        frame_id = msg.header.frame_id
        if bag_msg.msgtype == LASERSCAN_MSGTYPE:
            xyz, values = laserscan_to_xyz(msg)
        elif msg.encoding == "mono8":
            field = "power"
            xyz, values = polar_to_xyz(msg)
        else:
            field = "depth"
            k = k or _camera_k(bag_reader, topic)
            if k is None:
                fx = 0.5 * msg.width / np.tan(np.radians(default_hfov_deg) / 2)
                logger.warning("%s: no CameraInfo, assuming a %.0f degree horizontal field of view", topic, default_hfov_deg)
                k = (fx, fx, msg.width / 2, msg.height / 2)
            xyz, values = depth_to_xyz(msg, k)
        if values.size:
            lo, hi = min(lo, float(np.percentile(values, 2))), max(hi, float(np.percentile(values, 98)))
        path = cache_dir / f"scan_{i:06d}.npz"
        np.savez(path, xyz=xyz, **{f"field_{field}": values})
        frame_to_path[align.frame_of(bag_msg.timestamp_ns)] = path
    ranges = {field: (lo, hi)} if np.isfinite(lo) and hi > lo else {}
    return CachedPointCloudTopic(frame_to_path=dict(sorted(frame_to_path.items())), frame_id=frame_id,
                                 has_real_rgb=False, field_ranges=ranges)
