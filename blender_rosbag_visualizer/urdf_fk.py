# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""URDF forward kinematics from sensor_msgs/JointState (numpy only, no bpy). Parses the joint tree of a URDF string and
gives each link's pose in the root link for a set of joint positions - used to draw a joint skeleton and to drive the
frames a bag's TF does not publish."""
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Joint:
    name: str
    kind: str  # revolute, continuous, prismatic, fixed, ...
    parent: str
    child: str
    origin: np.ndarray  # 4x4, child frame in the parent link frame at zero position
    axis: np.ndarray  # unit vector in the joint frame


@dataclass
class Urdf:
    root: str
    joints: list[Joint] = field(default_factory=list)

    def link_names(self) -> list[str]:
        return [self.root] + [j.child for j in self.joints]


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin_matrix(element) -> np.ndarray:
    mat = np.eye(4)
    if element is not None:
        xyz = [float(v) for v in element.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in element.get("rpy", "0 0 0").split()]
        mat[:3, :3], mat[:3, 3] = _rpy_matrix(*rpy), xyz
    return mat


def parse_urdf(text: str) -> Urdf:
    """Joint tree of a URDF document, joints ordered so every parent comes before its children."""
    robot = ET.fromstring(text)
    raw = []
    for j in robot.findall("joint"):
        axis = j.find("axis")
        vec = np.array([float(v) for v in axis.get("xyz", "1 0 0").split()]) if axis is not None else np.array([1.0, 0, 0])
        raw.append(Joint(j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                         _origin_matrix(j.find("origin")), vec / max(np.linalg.norm(vec), 1e-9)))
    children = {j.child for j in raw}
    roots = [l.get("name") for l in robot.findall("link") if l.get("name") not in children]
    if not roots:
        raise ValueError("URDF has no root link")
    urdf, known, pending = Urdf(root=roots[0]), {roots[0]}, raw
    while pending:
        ready = [j for j in pending if j.parent in known]
        if not ready:
            break
        for j in ready:
            urdf.joints.append(j)
            known.add(j.child)
        pending = [j for j in pending if j not in ready]
    return urdf


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def joint_transform(joint: Joint, position: float) -> np.ndarray:
    """Child link pose in the parent link for the joint at `position` (rad or m)."""
    motion = np.eye(4)
    if joint.kind in ("revolute", "continuous"):
        motion[:3, :3] = _axis_angle(joint.axis, position)
    elif joint.kind == "prismatic":
        motion[:3, 3] = joint.axis * position
    return joint.origin @ motion


def forward_kinematics(urdf: Urdf, positions: dict[str, float]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(link -> 4x4 in the root link, link -> 4x4 in its parent link). Joints missing from `positions` stay at zero."""
    in_root, in_parent = {urdf.root: np.eye(4)}, {}
    for j in urdf.joints:
        local = joint_transform(j, positions.get(j.name, 0.0))
        in_parent[j.child] = local
        in_root[j.child] = in_root[j.parent] @ local
    return in_root, in_parent
