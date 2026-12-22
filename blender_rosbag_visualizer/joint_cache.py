# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""sensor_msgs/JointState + a URDF -> a joint skeleton drawn as markers, and each link's pose relative to its URDF parent per
frame (numpy, no bpy). The skeleton is in the URDF's root link frame; the per-link poses can drive TF-style empties for
links the bag's TF does not publish."""
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .marker_cache import CachedMarkerTopic
from .marker_geometry import LINE_LIST, SPHERE, build_soup
from .signal_cache import _marker
from .time_alignment import TimeAlignment
from .urdf_fk import Urdf, forward_kinematics

if TYPE_CHECKING:
    from .bag_reader import BagReader

logger = logging.getLogger(__name__)

JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
LEG_COLORS = {"LF": (1.0, 0.45, 0.40, 1), "RF": (0.30, 0.90, 0.50, 1), "LH": (0.25, 0.70, 1.0, 1), "RH": (0.95, 0.75, 0.25, 1)}
DEFAULT_COLOR = (0.9, 0.9, 0.92, 1)


@dataclass
class CachedJoints:
    skeleton: CachedMarkerTopic
    frames: list[int]
    poses: dict[str, np.ndarray]  # link -> (len(frames), 4, 4) pose in its URDF parent link


def _color_for(name: str) -> tuple:
    return LEG_COLORS.get(name[:2], DEFAULT_COLOR)


def _links_with_moving_chain(urdf: Urdf) -> set:
    """Links that are, or lead to, a link below a moving joint (so fixed joints to sensors can be left out of the skeleton)."""
    moving: set = set()
    for j in reversed(urdf.joints):
        if j.kind != "fixed" or j.child in moving:
            moving.add(j.child)
            moving.add(j.parent)
    return moving


def skeleton_markers(urdf: Urdf, in_root: dict) -> list:
    """Bones from each link origin to its child's, and a ball on every link that has a moving joint."""
    markers, segments, colors = [], [], []
    moving = _links_with_moving_chain(urdf)
    for j in urdf.joints:
        a, b = in_root[j.parent][:3, 3], in_root[j.child][:3, 3]
        if j.kind == "fixed" and j.child not in moving:
            continue  # a sensor or other fixed attachment: no bone
        if np.linalg.norm(b - a) > 1e-4:
            segments += [a, b]
            colors.append(_color_for(j.child))
        if j.kind != "fixed":
            big = j.kind == "continuous"
            r = 0.09 if big else 0.04
            markers.append(_marker(SPHERE, position=b, scale=(r, r, r), color=_color_for(j.child), key=j.name))
    if segments:
        bones = _marker(LINE_LIST, scale=(0.018, 0, 0), color=DEFAULT_COLOR, points=segments, key="bones")
        seg_colors = np.array(colors, dtype=np.float32)
        bones["point_colors"] = np.concatenate([seg_colors, seg_colors])  # marker_geometry reads the first N of its 2N point colors for N segments
        markers.append(bones)
    return markers


def cache_joint_topic(bag_reader: "BagReader", topic: str, cache_dir: Path, align: TimeAlignment, urdf: Urdf) -> CachedJoints:
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_frame: dict[int, dict[str, float]] = {}
    state: dict[str, float] = {}
    for bag_msg in bag_reader.messages(topics=[topic]):
        if bag_msg.msgtype != JOINT_STATE_TYPE:
            continue
        msg = bag_msg.msg
        state.update({n: float(p) for n, p in zip(msg.name, msg.position)})
        per_frame[align.frame_of(bag_msg.timestamp_ns)] = dict(state)
    frames = sorted(per_frame)
    poses: dict[str, list] = {link: [] for link in urdf.link_names()[1:]}
    frame_to_path: dict[int, Path] = {}
    for n, f in enumerate(frames):
        in_root, in_parent = forward_kinematics(urdf, per_frame[f])
        path = cache_dir / f"skeleton_{n:06d}.npz"
        np.savez(path, **build_soup(skeleton_markers(urdf, in_root)), text_pos=np.zeros((0, 3), np.float32), text_size=np.zeros(0, np.float32),
                 text_color=np.zeros((0, 4), np.float32), text_str=np.array([], dtype=str))
        frame_to_path[f] = path
        for link, mat in in_parent.items():
            poses[link].append(mat)
    return CachedJoints(CachedMarkerTopic(frame_to_path=frame_to_path, frame_id=urdf.root), frames,
                        {k: np.array(v) for k, v in poses.items() if v})
