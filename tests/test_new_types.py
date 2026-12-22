# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Pure-python checks for the pose/vector/IMU/CameraInfo drawings, OccupancyGrid colors and URDF kinematics (no bpy, no bag)."""
import math
from types import SimpleNamespace as NS

import numpy as np

from blender_rosbag_visualizer import signal_cache as sc
from blender_rosbag_visualizer.marker_geometry import build_soup, build_text
from blender_rosbag_visualizer.occupancy_cache import colorize
from blender_rosbag_visualizer.urdf_fk import forward_kinematics, parse_urdf

URDF = """<robot name="t"><link name="base"/><link name="a"/><link name="b"/>
<joint name="j1" type="revolute"><parent link="base"/><child link="a"/><origin xyz="1 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/></joint>
<joint name="j2" type="prismatic"><parent link="a"/><child link="b"/><origin xyz="0 1 0" rpy="0 0 0"/><axis xyz="1 0 0"/></joint></robot>"""


def _v(x, y, z):
    return NS(x=x, y=y, z=z)


def test_urdf_fk_revolute_then_prismatic():
    urdf = parse_urdf(URDF)
    assert urdf.root == "base" and [j.child for j in urdf.joints] == ["a", "b"]
    in_root, in_parent = forward_kinematics(urdf, {"j1": math.pi / 2, "j2": 0.5})
    assert np.allclose(in_root["a"][:3, 3], [1, 0, 0])
    # j2's origin (0,1,0) and 0.5 m along its axis (x), both turned a quarter turn about z by j1
    assert np.allclose(in_root["b"][:3, 3], [1, 0, 0] + np.array([-1.0, 0.5, 0.0]), atol=1e-9)
    assert np.allclose(in_parent["b"][:3, 3], [0.5, 1, 0])


def test_twist_draws_arrow_arc_and_label():
    msg = NS(linear=_v(1.0, 0, 0), angular=_v(0, 0, 1.0))
    sample = sc.decode_sample("geometry_msgs/msg/Twist", msg)
    assert sample.frame_id is None and sample.style == "Twist"
    markers = sc._vector_markers(sample, (0.8, 2.0))
    soup = build_soup(markers)
    assert len(soup["verts"]) > 100 and "v 1.00 m/s" in str(build_text(markers)["text_str"][0])


def test_imu_uses_its_own_style_and_skips_tiny_vectors():
    msg = NS(header=NS(frame_id="imu_link"), linear_acceleration=_v(0, 0, 9.81), angular_velocity=_v(0, 0, 0))
    sample = sc.decode_sample("sensor_msgs/msg/Imu", msg)
    assert sample.frame_id == "imu_link" and sample.style == "Imu"
    assert len(sc._vector_markers(sample, (0.05, 1.0))) == 2  # one arrow (no arc for zero rotation) and the label


def test_pose_with_covariance_adds_an_ellipsoid():
    cov = np.zeros((6, 6)); cov[0, 0] = cov[1, 1] = 0.04
    pose = ((1, 2, 3), (0, 0, 0, 1), cov)
    kinds = [m["key"][1] for m in sc._pose_markers(pose, [(0, 0, 0), (1, 2, 3)])]
    assert "cov" in kinds and "trail" in kinds
    assert len([k for k in kinds if k == 0]) == 3  # the three axis arrows share key 0


def test_camera_frustum_corners():
    markers = sc._frustum_markers((500.0, 500.0, 320.0, 240.0, 640, 480), distance=1.0)
    pts = markers[0]["points"]
    assert len(pts) == 16 and np.allclose(pts[1], [-0.64, -0.48, 1.0])  # top-left corner of the picture at 1 m


def test_occupancy_colors():
    rgba = colorize(np.array([[-1, 0, 100]], dtype=np.int8))
    assert rgba[0, 0, 3] == 0 and 0 < rgba[0, 1, 3] < rgba[0, 2, 3] == 255  # unknown clear, free faint, occupied opaque
    assert rgba[0, 2, 2] > rgba[0, 1, 2]


def test_depth_image_is_colorized():
    from types import SimpleNamespace
    import numpy as np
    from blender_rosbag_visualizer.image_decode import decode_raw_image
    depth = np.array([[0.5, 5.0], [np.nan, 0.0]], dtype=np.float32)
    msg = SimpleNamespace(encoding="32FC1", height=2, width=2, data=depth.tobytes())
    rgb = decode_raw_image(msg)
    assert rgb.shape == (2, 2, 3) and rgb.dtype == np.uint8
    assert rgb[1].sum() == 0 and rgb[0, 0].sum() > 0 and tuple(rgb[0, 0]) != tuple(rgb[0, 1])
