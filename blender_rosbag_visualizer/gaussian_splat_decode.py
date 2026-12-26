# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Gaussian splats stored as sensor_msgs/PointCloud2 -> numpy arrays ready for Blender (no bpy).

The layout is the usual 3D Gaussian Splatting one, as written by the reference trainer's PLY export: one float per field,
`x y z`, log-scales `scale_0..2`, a unit quaternion `rot_0..3` (w first; `rot_w rot_x rot_y rot_z` also works), a logit
`opacity` and zeroth-order spherical harmonics `f_dc_0..2`. Extra fields (normals, raster settings) are ignored. Higher
SH bands (`f_rest_*`) are ignored too: Blender shades the splats itself, so only the base color is kept.

Everything is converted once at import so the per-frame playback is just a copy: scales are exponentiated, opacity is
passed through a sigmoid, SH0 becomes RGB, and the quaternion becomes the XYZ Euler angles Geometry Nodes instancing wants.
"""
from dataclasses import dataclass

import numpy as np

from .pointcloud2_decode import structured_dtype

SH_C0 = 0.28209479177387814  # the constant of the zeroth spherical harmonic
_SCALE = ("scale_0", "scale_1", "scale_2")
_QUAT_NAMES = (("rot_0", "rot_1", "rot_2", "rot_3"), ("rot_w", "rot_x", "rot_y", "rot_z"))
_SH0 = ("f_dc_0", "f_dc_1", "f_dc_2")
_HASH = np.uint64(2654435761)  # Knuth's multiplicative hash, for a subsample that does not depend on the message


@dataclass
class DecodedSplats:
    xyz: np.ndarray  # (N, 3) float32, metres in the message frame
    scale: np.ndarray  # (N, 3) float16, one standard deviation along each axis in metres
    euler: np.ndarray  # (N, 3) float16, XYZ Euler angles of the splat's rotation
    rgba: np.ndarray  # (N, 4) uint8, base color and opacity


def _quat_field_names(field_names: set) -> tuple | None:
    return next((names for names in _QUAT_NAMES if set(names) <= field_names), None)


def is_splat_cloud(field_names) -> bool:
    """True when a PointCloud2's fields spell out Gaussians: position, scale, rotation and opacity."""
    names = set(field_names)
    return {"x", "y", "z", "opacity", *_SCALE} <= names and _quat_field_names(names) is not None


def quat_to_euler_xyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Vectorised unit quaternions (w, x, y, z) -> Blender's XYZ Euler angles (R = Rz Ry Rx), radians, shape (N, 3)."""
    q = quat_wxyz / np.maximum(np.linalg.norm(quat_wxyz, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    r00, r01 = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z)
    r10, r11 = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z)
    r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    pitch = -np.arcsin(np.clip(r20, -1.0, 1.0))
    gimbal = np.abs(r20) > 1 - 1e-6  # looking straight along an axis: roll and yaw are the same turn, give it all to yaw
    roll = np.where(gimbal, 0.0, np.arctan2(r21, r22))
    yaw = np.where(gimbal, np.arctan2(-r01, r11), np.arctan2(r10, r00))
    return np.stack([roll, pitch, yaw], axis=1)


def _stable_subsample(count: int, keep_fraction: float) -> np.ndarray:
    """Boolean mask keeping about `keep_fraction` of `count` splats, chosen by index so a map that grows keeps the same ones."""
    if keep_fraction >= 1.0:
        return np.ones(count, dtype=bool)
    hashed = (np.arange(count, dtype=np.uint64) * _HASH) % np.uint64(2 ** 32)
    return hashed < np.uint64(keep_fraction * 2 ** 32)


def decode_splats(msg, max_splats: int = 0, min_opacity: float = 0.0) -> DecodedSplats:
    """Decodes one splat message. `min_opacity` drops nearly transparent splats (0-1); `max_splats` (0 = all) then thins the
    rest evenly, by index, so successive messages of a growing map keep showing the same splats."""
    raw = np.frombuffer(bytes(msg.data), dtype=structured_dtype(msg), count=msg.width * msg.height)
    names = {f.name for f in msg.fields}
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)
    alpha = 1.0 / (1.0 + np.exp(-raw["opacity"].astype(np.float64)))
    keep = np.isfinite(xyz).all(axis=1) & (alpha >= min_opacity)
    if max_splats and keep.sum() > max_splats:
        keep &= _stable_subsample(len(keep), max_splats / keep.sum())
    raw, xyz, alpha = raw[keep], xyz[keep], alpha[keep]

    scale = np.exp(np.stack([raw[n] for n in _SCALE], axis=1).astype(np.float32))
    quat = np.stack([raw[n] for n in _quat_field_names(names)], axis=1).astype(np.float32)
    if _SH0[0] in names:
        rgb = 0.5 + SH_C0 * np.stack([raw[n] for n in _SH0], axis=1).astype(np.float32)
    else:
        rgb = np.full((len(xyz), 3), 0.8, dtype=np.float32)
    rgba = np.concatenate([np.clip(rgb, 0, 1), alpha[:, None]], axis=1)
    return DecodedSplats(xyz=xyz, scale=scale.astype(np.float16), euler=quat_to_euler_xyz(quat).astype(np.float16),
                         rgba=(rgba * 255 + 0.5).astype(np.uint8))
