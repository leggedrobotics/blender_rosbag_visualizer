# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Decodes Marker / MarkerArray topics and caches the scene state after each message as a .npz, keyed by Blender
frame - same approach as grid_map_cache.py. A marker stays until it is replaced (same ns + id), deleted, cleared by
DELETEALL, or its lifetime has run out at the next message."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .marker_geometry import SUPPORTED, build_soup, build_text
from .time_alignment import TimeAlignment

if TYPE_CHECKING:
    from .bag_reader import BagReader

logger = logging.getLogger(__name__)

MARKER_MSGTYPES = ("visualization_msgs/msg/Marker", "visualization_msgs/msg/MarkerArray")
ACTION_DELETE, ACTION_DELETEALL = 2, 3


@dataclass
class CachedMarkerTopic:
    frame_to_path: dict[int, Path]  # Blender frame -> .npz of the whole scene at that message
    frame_id: str | None  # most common header.frame_id (the markers' own frame; for TF parenting)


def _decode_marker(msg) -> dict:
    """One Marker message as plain numpy/python values."""
    points = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=np.float64).reshape(-1, 3)
    colors = np.array([(c.r, c.g, c.b, c.a) for c in msg.colors], dtype=np.float32).reshape(-1, 4) if len(msg.colors) else None
    pose, c, s = msg.pose, msg.color, msg.scale
    life = getattr(msg.lifetime, "sec", 0) * 1_000_000_000 + getattr(msg.lifetime, "nanosec", getattr(msg.lifetime, "nsec", 0))
    return {
        "key": (msg.ns, msg.id), "type": int(msg.type), "action": int(msg.action), "frame_id": msg.header.frame_id,
        "position": (pose.position.x, pose.position.y, pose.position.z),
        "orientation": (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w),
        "scale": (s.x, s.y, s.z), "color": (c.r, c.g, c.b, c.a), "points": points, "point_colors": colors, "lifetime_ns": life,
        "text": msg.text, "mesh_resource": msg.mesh_resource,
    }


def cache_marker_topic(bag_reader: "BagReader", topic: str, cache_dir: Path, align: TimeAlignment,
                       stride: int = 1) -> CachedMarkerTopic:
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame_to_path: dict[int, Path] = {}
    frame_ids: dict[str, int] = {}
    state: dict[tuple, tuple] = {}  # (ns, id) -> (decoded marker, expiry in ns or None)
    warned: set = set()

    for i, bag_msg in enumerate(bag_reader.messages(topics=[topic])):
        if bag_msg.msgtype not in MARKER_MSGTYPES:
            continue
        if i % stride != 0:
            continue
        msg = bag_msg.msg
        incoming = list(msg.markers) if bag_msg.msgtype.endswith("MarkerArray") else [msg]
        now = bag_msg.timestamp_ns
        state = {k: v for k, v in state.items() if v[1] is None or v[1] > now}
        for raw in incoming:
            marker = _decode_marker(raw)
            frame_ids[marker["frame_id"]] = frame_ids.get(marker["frame_id"], 0) + 1
            if marker["action"] == ACTION_DELETEALL:
                state.clear()
            elif marker["action"] == ACTION_DELETE:
                state.pop(marker["key"], None)
            elif marker["type"] == 10 and "mesh" not in warned:
                logger.warning("%s: mesh markers are drawn as a box of their scale (%s is not loaded)", topic, marker["mesh_resource"])
                warned.add("mesh")
                state[marker["key"]] = (marker, now + marker["lifetime_ns"] if marker["lifetime_ns"] > 0 else None)
            elif marker["type"] not in SUPPORTED:
                if marker["type"] not in warned:
                    logger.warning("%s: marker type %d is not drawn (it is skipped)", topic, marker["type"])
                    warned.add(marker["type"])
            else:
                life = marker["lifetime_ns"]
                state[marker["key"]] = (marker, now + life if life > 0 else None)

        path = cache_dir / f"markers_{i:06d}.npz"
        live = [m for m, _ in state.values()]
        np.savez(path, **build_soup(live), **build_text(live))
        frame_to_path[align.frame_of(now)] = path

    if len(frame_ids) > 1:
        logger.warning("Topic %s has markers in several frames %s; all are drawn in the most common one", topic, frame_ids)
    frame_id = max(frame_ids, key=frame_ids.get) if frame_ids else None
    return CachedMarkerTopic(frame_to_path=dict(sorted(frame_to_path.items())), frame_id=frame_id)


def load_cached_markers(path: Path) -> dict:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}
