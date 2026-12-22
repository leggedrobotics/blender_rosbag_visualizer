# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""nav_msgs/OccupancyGrid (maps and costmaps) as RGBA pictures plus their placement (numpy, no bpy), cached as one
.npz per message keyed by Blender frame - same approach as grid_map_cache.py."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .time_alignment import TimeAlignment

if TYPE_CHECKING:
    from .bag_reader import BagReader

logger = logging.getLogger(__name__)

OCCUPANCY_MSGTYPE = "nav_msgs/msg/OccupancyGrid"
_FREE, _OCCUPIED = np.array([0.01, 0.03, 0.05]), np.array([0.25, 0.85, 1.0])  # cost 0 and cost 100
_MID = np.array([0.05, 0.30, 0.55])


@dataclass
class CachedOccupancy:
    frame_to_path: dict[int, Path]  # Blender frame -> .npz with "rgba" (h, w, 4) uint8 and "meta"
    frame_id: str | None


def colorize(data: np.ndarray) -> np.ndarray:
    """(h, w) int8 cells (-1 unknown, 0 free ... 100 occupied) -> (h, w, 4) uint8. Unknown is transparent, free is dark
    and faint, occupied is bright and opaque, with the costs between blended, so a costmap's inflation reads as a glow."""
    cost = np.clip(data.astype(np.float32), 0, 100) / 100.0
    known = data >= 0
    rgb = np.where(cost[..., None] < 0.5, _FREE + (_MID - _FREE) * (cost[..., None] * 2), _MID + (_OCCUPIED - _MID) * ((cost[..., None] - 0.5) * 2))
    rgb = np.where((data >= 65)[..., None], _OCCUPIED, rgb)
    alpha = np.where(known, 0.22 + 0.78 * np.minimum(cost * 1.6, 1.0), 0.0)
    return (np.concatenate([rgb, alpha[..., None]], axis=-1) * 255).astype(np.uint8)


def cache_occupancy_topic(bag_reader: "BagReader", topic: str, cache_dir: Path, align: TimeAlignment,
                          stride: int = 1) -> CachedOccupancy:
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame_to_path: dict[int, Path] = {}
    frame_ids: dict[str, int] = {}
    for i, bag_msg in enumerate(bag_reader.messages(topics=[topic])):
        if bag_msg.msgtype != OCCUPANCY_MSGTYPE or i % stride != 0:
            continue
        msg = bag_msg.msg
        w, h = int(msg.info.width), int(msg.info.height)
        if w * h == 0 or len(msg.data) != w * h:
            continue
        o = msg.info.origin
        meta = np.array([msg.info.resolution, o.position.x, o.position.y, o.position.z, o.orientation.x, o.orientation.y,
                         o.orientation.z, o.orientation.w], dtype=np.float64)
        rgba = colorize(np.asarray(msg.data, dtype=np.int8).reshape(h, w))
        path = cache_dir / f"occupancy_{i:06d}.npz"
        np.savez_compressed(path, rgba=rgba, meta=meta)
        frame_to_path[align.frame_of(bag_msg.timestamp_ns)] = path
        frame_ids[msg.header.frame_id] = frame_ids.get(msg.header.frame_id, 0) + 1
    frame_id = max(frame_ids, key=frame_ids.get) if frame_ids else None
    return CachedOccupancy(frame_to_path=dict(sorted(frame_to_path.items())), frame_id=frame_id)


def load_cached_occupancy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["rgba"], data["meta"]
