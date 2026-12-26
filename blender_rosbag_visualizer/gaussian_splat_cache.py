# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Decodes a Gaussian splat topic and caches each message to disk as a .npz, keyed by Blender frame (like point_cloud_cache.py).
Splat maps are large (a map can hold a million Gaussians per message), so this stores the compact arrays of
gaussian_splat_decode.py and the animation layer loads one message at a time."""
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gaussian_splat_decode import decode_splats, is_splat_cloud
from .time_alignment import TimeAlignment

logger = logging.getLogger(__name__)

POINTCLOUD2_MSGTYPE = "sensor_msgs/msg/PointCloud2"


@dataclass
class CachedSplatTopic:
    frame_to_path: dict  # Blender frame number -> .npz path, sorted by frame
    frame_id: str | None
    splat_counts: list  # splats kept in each cached message, in frame order


def cache_splat_topic(bag_reader, topic: str, cache_dir: Path, align: TimeAlignment, max_splats: int = 200000,
                      min_opacity: float = 0.05, stride: int = 1) -> CachedSplatTopic:
    """Caches every `stride`-th message of `topic`; raises ValueError if it does not carry Gaussians."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame_to_path, counts, frame_ids = {}, {}, {}
    for i, bag_msg in enumerate(bag_reader.messages(topics=[topic])):
        if bag_msg.msgtype != POINTCLOUD2_MSGTYPE or i % stride != 0:
            continue
        msg = bag_msg.msg
        if not is_splat_cloud(f.name for f in msg.fields):
            raise ValueError(f"{topic} has no Gaussian splat fields (needs x y z scale_0-2 rot_0-3 opacity)")
        frame_ids[msg.header.frame_id] = frame_ids.get(msg.header.frame_id, 0) + 1
        splats = decode_splats(msg, max_splats=max_splats, min_opacity=min_opacity)
        frame = align.frame_of(bag_msg.timestamp_ns)
        path = cache_dir / f"splats_{i:06d}.npz"
        np.savez(path, xyz=splats.xyz, scale=splats.scale, euler=splats.euler, rgba=splats.rgba)
        frame_to_path[frame] = path
        counts[frame] = len(splats.xyz)
    ordered = sorted(frame_to_path)
    frame_id = max(frame_ids, key=frame_ids.get) if frame_ids else None
    return CachedSplatTopic({f: frame_to_path[f] for f in ordered}, frame_id, [counts[f] for f in ordered])
