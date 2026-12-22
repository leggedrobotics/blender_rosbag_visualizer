# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Poses, points, twists, wrenches, IMU samples and camera frustums as synthetic markers (numpy, no bpy). Each message is
turned into the same marker dicts a visualization_msgs/Marker would give, so marker_geometry.build_soup draws them and
import_markers.py animates them. One snapshot per Blender frame (the latest message in it), cached as .npz like markers."""
import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .marker_cache import CachedMarkerTopic
from .marker_geometry import ARROW, LINE_LIST, LINE_STRIP, SPHERE, TEXT, build_soup, build_text
from .time_alignment import TimeAlignment

if TYPE_CHECKING:
    from .bag_reader import BagReader

logger = logging.getLogger(__name__)

POSE_TYPES = ("geometry_msgs/msg/PoseStamped", "geometry_msgs/msg/PoseWithCovarianceStamped")
POINT_TYPES = ("geometry_msgs/msg/PointStamped",)
VECTOR_TYPES = ("geometry_msgs/msg/Vector3Stamped", "geometry_msgs/msg/Twist", "geometry_msgs/msg/TwistStamped",
                "geometry_msgs/msg/TwistWithCovarianceStamped", "geometry_msgs/msg/Wrench", "geometry_msgs/msg/WrenchStamped",
                "sensor_msgs/msg/Imu")
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"
SIGNAL_MSGTYPES = POSE_TYPES + POINT_TYPES + VECTOR_TYPES + (CAMERA_INFO_TYPE,)

AXIS_COLORS = ((1.0, 0.22, 0.20, 1), (0.25, 0.85, 0.30, 1), (0.22, 0.45, 1.0, 1))
LINEAR_COLOR, ANGULAR_COLOR, TRAIL_COLOR, TEXT_COLOR = (0.15, 0.75, 0.95, 1), (1.0, 0.50, 0.30, 1), (0.55, 0.85, 1.0, 1), (0.95, 0.95, 0.95, 1)
# (height above the frame's origin, linear color, angular color, arrow length in m for the 95th percentile magnitude)
STYLES = {"Twist": (0.95, LINEAR_COLOR, ANGULAR_COLOR, 0.8), "Imu": (0.35, (0.72, 0.52, 1.0, 1), (1.0, 0.85, 0.30, 1), 0.5),
          "Wrench": (0.6, (0.35, 0.95, 0.55, 1), (1.0, 0.45, 0.65, 1), 0.7), "Vector": (0.6, LINEAR_COLOR, ANGULAR_COLOR, 0.8)}
HISTORY_S = 6.0  # length of the trail behind a pose or point


@dataclass
class Sample:
    """What one message says, independent of its type: a pose, a point, or labeled linear/angular vectors."""
    frame_id: str | None
    pose: tuple | None = None  # (position, quaternion xyzw, 6x6 covariance or None)
    point: tuple | None = None
    vectors: tuple | None = None  # (linear xyz, angular xyz or None, linear label, angular label, linear unit, angular unit)
    style: str = "Vector"
    camera: tuple | None = None  # (fx, fy, cx, cy, width, height)


def _xyz(v) -> tuple:
    return (float(v.x), float(v.y), float(v.z))


def _frame(msg) -> str | None:
    header = getattr(msg, "header", None)
    return header.frame_id if header is not None else None


def decode_sample(msgtype: str, msg) -> Sample | None:
    """One message as a Sample, or None for a type this module does not draw."""
    name = msgtype.split("/")[-1]
    if name == "PoseStamped":
        p, o = msg.pose.position, msg.pose.orientation
        return Sample(_frame(msg), pose=(_xyz(p), (o.x, o.y, o.z, o.w), None))
    if name == "PoseWithCovarianceStamped":
        p, o = msg.pose.pose.position, msg.pose.pose.orientation
        return Sample(_frame(msg), pose=(_xyz(p), (o.x, o.y, o.z, o.w), np.asarray(msg.pose.covariance, dtype=float).reshape(6, 6)))
    if name == "PointStamped":
        return Sample(_frame(msg), point=_xyz(msg.point))
    if name == "Vector3Stamped":
        return Sample(_frame(msg), vectors=(_xyz(msg.vector), None, "vector", "", "", ""))
    if name in ("Twist", "TwistStamped", "TwistWithCovarianceStamped"):
        twist = msg.twist.twist if name == "TwistWithCovarianceStamped" else (msg.twist if name == "TwistStamped" else msg)
        return Sample(_frame(msg), vectors=(_xyz(twist.linear), _xyz(twist.angular), "v", "w", "m/s", "rad/s"), style="Twist")
    if name in ("Wrench", "WrenchStamped"):
        wrench = msg.wrench if name == "WrenchStamped" else msg
        return Sample(_frame(msg), vectors=(_xyz(wrench.force), _xyz(wrench.torque), "F", "T", "N", "Nm"), style="Wrench")
    if name == "Imu":
        return Sample(_frame(msg), vectors=(_xyz(msg.linear_acceleration), _xyz(msg.angular_velocity), "a", "w", "m/s2", "rad/s"), style="Imu")
    if name == "CameraInfo":
        k = getattr(msg, "k", None)
        k = k if k is not None else msg.K
        return Sample(_frame(msg), camera=(float(k[0]), float(k[4]), float(k[2]), float(k[5]), int(msg.width), int(msg.height)))
    return None


def _marker(kind: int, position=(0, 0, 0), scale=(1, 1, 1), color=(1, 1, 1, 1), points=None, text="", key=0) -> dict:
    return {"key": ("sig", key), "type": kind, "action": 0, "frame_id": "", "position": tuple(position), "orientation": (0, 0, 0, 1),
            "scale": tuple(scale), "color": tuple(color), "points": np.asarray(points if points is not None else [], dtype=np.float64).reshape(-1, 3),
            "point_colors": None, "lifetime_ns": 0, "text": text, "mesh_resource": ""}


def _arrow(start, end, color, shaft=0.014) -> dict:
    return _marker(ARROW, scale=(shaft, shaft * 2.6, shaft * 4.0), color=color, points=[start, end])


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 1e-12 else 0.0
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def _trail(history: list, color=TRAIL_COLOR) -> list:
    return [_marker(LINE_STRIP, scale=(0.012, 0, 0), color=color, points=history, key="trail")] if len(history) >= 2 else []


def _pose_markers(pose: tuple, history: list, length: float = 0.3) -> list:
    pos, quat, cov = pose
    rot, p = _quat_matrix(quat), np.asarray(pos)
    markers = [_arrow(p, p + rot[:, i] * length, AXIS_COLORS[i], 0.012) for i in range(3)]
    if cov is not None:
        sigma = np.sqrt(np.maximum(np.diag(cov)[:3], 0.0))
        if sigma.max() > 1e-3:  # a 2-sigma ellipsoid; below a millimeter it would only add noise
            markers.append(_marker(SPHERE, position=pos, scale=np.maximum(4 * sigma, 0.02), color=(1.0, 0.9, 0.55, 0.4), key="cov"))
    return markers + _trail(history)


def _arc(axis: np.ndarray, sweep: float, center: np.ndarray, color: tuple, radius: float = 0.25) -> list:
    """A circular arc around `axis`, `sweep` radians long (sign follows the right-hand rule), ending in an arrowhead."""
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0, sweep, 28)
    pts = center + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
    head = _arrow(pts[-3], pts[-1] + (pts[-1] - pts[-3]) * 0.6, color, 0.016)
    return [_marker(LINE_STRIP, scale=(0.014, 0, 0), color=color, points=pts[:-2], key="arc"), head]


def _vector_markers(sample: Sample, gains: tuple) -> list:
    lin, ang, lin_label, ang_label, lin_unit, ang_unit = sample.vectors
    gain_lin, gain_ang = gains
    anchor_z, lin_color, ang_color, _ = STYLES[sample.style]
    anchor = np.array([0.0, 0.0, anchor_z])
    markers = []
    lin_v = np.asarray(lin)
    mag = float(np.linalg.norm(lin_v))
    if mag * gain_lin > 0.02:
        markers.append(_arrow(anchor, anchor + lin_v * gain_lin, lin_color))
    text = f"{lin_label} {mag:.2f} {lin_unit}".strip()
    if ang is not None:
        ang_v = np.asarray(ang)
        w = float(np.linalg.norm(ang_v))
        if w * gain_ang > 0.08:
            markers += _arc(ang_v, min(w * gain_ang, 5.5), anchor, ang_color)
        text += f"   {ang_label} {w:.2f} {ang_unit}"
    markers.append(_marker(TEXT, position=anchor + np.array([0, 0, 0.4]), scale=(0, 0, 0.11), color=TEXT_COLOR, text=text, key="label"))
    return markers


def _frustum_markers(camera: tuple, distance: float = 0.5) -> list:
    fx, fy, cx, cy, width, height = camera
    corners = np.array([((u - cx) / fx * distance, (v - cy) / fy * distance, distance) for u, v in ((0, 0), (width, 0), (width, height), (0, height))])
    origin = np.zeros(3)
    segments = [origin, corners[0], origin, corners[1], origin, corners[2], origin, corners[3]]
    for i in range(4):
        segments += [corners[i], corners[(i + 1) % 4]]
    label = _marker(TEXT, position=(0, 0, distance * 1.08), scale=(0, 0, 0.05), color=TEXT_COLOR, text=f"fx {fx:.0f} px  {width}x{height}", key="label")
    return [_marker(LINE_LIST, scale=(0.006, 0, 0), color=(0.9, 0.95, 1.0, 1), points=segments, key="frustum"), label]


def _percentile_gains(samples: list) -> tuple:
    """Gains that map the 95th percentile of the linear magnitude to the style's arrow length (and the angular one to 2 rad of arc)."""
    vecs = [s.vectors for s in samples if s.vectors is not None]
    if not vecs:
        return 1.0, 1.0
    target = STYLES[next(s.style for s in samples if s.vectors is not None)][3]
    lin = np.array([np.linalg.norm(v[0]) for v in vecs])
    ang = np.array([np.linalg.norm(v[1]) for v in vecs if v[1] is not None] or [0.0])
    gain = lambda arr, t: t / max(float(np.percentile(arr, 95)), 1e-6)
    return gain(lin, target), gain(ang, 2.0)


def cache_signal_topic(bag_reader: "BagReader", topic: str, cache_dir: Path, align: TimeAlignment,
                       default_frame: str | None = None, history_s: float = HISTORY_S) -> CachedMarkerTopic:
    """Snapshots (one per Blender frame with a message) of the topic drawn as markers, plus the frame they are in."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_frame: dict[int, Sample] = {}
    frame_ids: dict[str, int] = {}
    for bag_msg in bag_reader.messages(topics=[topic]):
        if bag_msg.msgtype not in SIGNAL_MSGTYPES:
            continue
        sample = decode_sample(bag_msg.msgtype, bag_msg.msg)
        if sample is None:
            continue
        per_frame[align.frame_of(bag_msg.timestamp_ns)] = sample
        if sample.frame_id:
            frame_ids[sample.frame_id] = frame_ids.get(sample.frame_id, 0) + 1
    frames = sorted(per_frame)
    gains = _percentile_gains([per_frame[f] for f in frames])
    history: deque = deque()
    keep = max(2, int(history_s * align.fps))
    frame_to_path: dict[int, Path] = {}
    for n, f in enumerate(frames):
        s = per_frame[f]
        marker_pos = s.pose[0] if s.pose else s.point
        if marker_pos is not None:
            history.append(marker_pos)
            while len(history) > keep:
                history.popleft()
        if s.camera is not None:
            markers = _frustum_markers(s.camera)
        elif s.vectors is not None:
            markers = _vector_markers(s, gains)
        elif s.pose is not None:
            markers = _pose_markers(s.pose, list(history))
        else:
            markers = [_marker(SPHERE, position=s.point, scale=(0.16, 0.16, 0.16), color=(1.0, 0.82, 0.55, 1))] + _trail(list(history))
        path = cache_dir / f"signal_{n:06d}.npz"
        np.savez(path, **build_soup(markers), **build_text(markers))
        frame_to_path[f] = path
    frame_id = max(frame_ids, key=frame_ids.get) if frame_ids else default_frame
    if frame_id is None:
        frame_id = default_frame
    if not frame_ids and default_frame is not None:
        logger.info("%s has no frame_id; drawn in %s", topic, default_frame)
    return CachedMarkerTopic(frame_to_path=frame_to_path, frame_id=frame_id)
