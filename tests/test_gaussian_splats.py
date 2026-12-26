# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Pure-python checks for decoding Gaussian splats stored as PointCloud2 (no bpy, no bag)."""
from types import SimpleNamespace as NS

import numpy as np

from blender_rosbag_visualizer.gaussian_splat_decode import SH_C0, _stable_subsample, decode_splats, is_splat_cloud, quat_to_euler_xyz

FIELDS = ["x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]


def _message(rows: np.ndarray):
    fields = [NS(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate(FIELDS)]
    return NS(fields=fields, point_step=4 * len(FIELDS), width=len(rows), height=1, data=rows.astype(np.float32).tobytes())


def _rotation_matrix(euler: np.ndarray) -> np.ndarray:
    """Blender's XYZ Euler order: R = Rz Ry Rx."""
    a, b, c = euler
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _quat_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def test_quaternion_to_euler_round_trips_including_gimbal():
    rng = np.random.default_rng(1)
    quats = np.concatenate([rng.normal(size=(200, 4)), [[0.7071068, 0, 0.7071068, 0], [1, 0, 0, 0]]])
    for q, e in zip(quats, quat_to_euler_xyz(quats)):
        assert np.allclose(_rotation_matrix(e), _quat_matrix(q), atol=1e-5)


def test_detects_splat_fields():
    assert is_splat_cloud(FIELDS)
    assert is_splat_cloud([n for n in FIELDS if not n.startswith("rot_")] + ["rot_w", "rot_x", "rot_y", "rot_z"])
    assert not is_splat_cloud(["x", "y", "z", "intensity"])


def test_decode_converts_log_scale_logit_opacity_and_sh0():
    row = [1, 2, 3, np.log(0.1), np.log(0.2), np.log(0.3), 1, 0, 0, 0, 1.0, 0.0, -1.0, 0.0]
    splats = decode_splats(_message(np.array([row])))
    assert np.allclose(splats.xyz, [[1, 2, 3]])
    assert np.allclose(splats.scale.astype(np.float32), [[0.1, 0.2, 0.3]], atol=1e-3)
    assert np.allclose(splats.euler.astype(np.float32), 0.0)
    expected = np.clip(0.5 + SH_C0 * np.array([1.0, 0.0, -1.0]), 0, 1)
    assert np.allclose(splats.rgba[0, :3] / 255.0, expected, atol=1 / 255)
    assert splats.rgba[0, 3] == 128  # sigmoid(0) = 0.5


def test_opacity_filter_and_stable_subsample():
    rows = np.zeros((1000, len(FIELDS)))
    rows[:, 6] = 1
    rows[:, 0] = np.arange(1000)
    rows[:, 13] = 5.0
    rows[:100, 13] = -9.0  # nearly transparent
    msg = _message(rows)
    assert len(decode_splats(msg, min_opacity=0.05).xyz) == 900
    thinned = decode_splats(msg, max_splats=300, min_opacity=0.05).xyz[:, 0]
    assert 200 < len(thinned) < 400
    assert np.array_equal(_stable_subsample(1000, 0.3), _stable_subsample(2000, 0.3)[:1000])  # a growing map keeps the same splats
