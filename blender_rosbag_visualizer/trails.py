# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Glowing motion trails: a curve that draws itself along a path as the timeline plays. Built from the recorded motion
of a TF empty, or from Odometry / Path / PoseArray topics (pose lists in the message's own frame)."""
import bisect
import logging

import bpy
import numpy as np
from mathutils import Vector

logger = logging.getLogger(__name__)

PATH_MSGTYPES = {"nav_msgs/msg/Odometry", "nav_msgs/msg/Path", "geometry_msgs/msg/PoseArray"}
MAX_SAMPLES = 400


def _trail_material(color=(0.25, 0.85, 1.0, 1.0), strength: float = 6.0) -> bpy.types.Material:
    material = bpy.data.materials.get("ROSBag Trail") or bpy.data.materials.new("ROSBag Trail")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    emission, out = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = strength
    material.node_tree.links.new(emission.outputs[0], out.inputs[0])
    return material


def create_trail(name: str, points: np.ndarray, frames: np.ndarray, collection: bpy.types.Collection,
                 parent: bpy.types.Object | None = None, radius: float = 0.03, tail_frames: int = 0) -> bpy.types.Object:
    """A bevelled curve through `points` (N, 3) that grows as the timeline passes `frames` (N, ascending).
    With `tail_frames` > 0 the old end shrinks away so only the last stretch glows."""
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth, curve.bevel_resolution, curve.use_fill_caps = radius, 2, True
    curve.bevel_factor_mapping_start = curve.bevel_factor_mapping_end = "SPLINE"
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for p, xyz in zip(spline.points, points):
        p.co = (*map(float, xyz), 1.0)
    curve.materials.append(_trail_material())
    obj = bpy.data.objects.new(name, curve)
    collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    arc = arc / arc[-1] if arc[-1] > 0 else np.linspace(0, 1, len(points))
    for f, a in zip(frames, arc):
        curve.bevel_factor_end = float(a)
        curve.keyframe_insert("bevel_factor_end", frame=int(f))
        if tail_frames:
            curve.bevel_factor_start = float(np.interp(f - tail_frames, frames, arc, left=0.0))
            curve.keyframe_insert("bevel_factor_start", frame=int(f))
    return obj


def _positions(msg, msgtype: str) -> np.ndarray:
    if msgtype.endswith("Odometry"):
        p = msg.pose.pose.position
        return np.array([[p.x, p.y, p.z]])
    poses = msg.poses
    if msgtype.endswith("Path"):
        return np.array([[s.pose.position.x, s.pose.position.y, s.pose.position.z] for s in poses])
    return np.array([[p.position.x, p.position.y, p.position.z] for p in poses])


def import_path_topic(bag_reader, topic: str, align, empties: dict, collection: bpy.types.Collection) -> bpy.types.Object | None:
    """Odometry messages are accumulated into one trail; the last Path / PoseArray message is the whole trail, revealed
    evenly over the bag. Parented to the message's frame (usually odom / map)."""
    pts, frames, frame_id, last = [], [], None, None
    for bag_msg in bag_reader.messages(topics=[topic]):
        frame_id = bag_msg.msg.header.frame_id
        if bag_msg.msgtype.endswith("Odometry"):
            pts.append(_positions(bag_msg.msg, bag_msg.msgtype)[0])
            frames.append(align.frame_of(bag_msg.timestamp_ns))
        else:
            last = bag_msg
    if last is not None:
        pts = list(_positions(last.msg, last.msgtype))
        frames = list(np.linspace(0, align.frame_of(bag_reader.end_time_ns([topic])), len(pts)).astype(int))
    if len(pts) < 2:
        logger.warning("%s: fewer than two poses, no trail", topic)
        return None
    keep = np.unique(np.linspace(0, len(pts) - 1, min(len(pts), MAX_SAMPLES)).astype(int))
    pts, frames = np.array(pts)[keep], np.array(frames)[keep]
    keep_f = np.concatenate([[True], np.diff(frames) > 0])  # keyframes need strictly rising frames
    return create_trail(f"trail_{topic.strip('/').replace('/', '_')}", pts[keep_f], frames[keep_f], collection,
                        parent=empties.get(frame_id))


def trail_from_empty(empty: bpy.types.Object, scene: bpy.types.Scene, collection: bpy.types.Collection,
                     tail_s: float = 0.0, radius: float = 0.03) -> bpy.types.Object:
    """Samples where `empty` is in the world over the whole timeline and draws it as a trail."""
    start, end = scene.frame_start, scene.frame_end
    step = max(1, (end - start) // MAX_SAMPLES)
    frames, pts = [], []
    current = scene.frame_current
    for f in range(start, end + 1, step):
        scene.frame_set(f)
        frames.append(f)
        pts.append(empty.matrix_world.translation.copy())
    scene.frame_set(current)
    pts = np.array([[v.x, v.y, v.z] for v in pts])
    fps = scene.render.fps / scene.render.fps_base
    return create_trail(f"trail_{empty.name}", pts, np.array(frames), collection, radius=radius,
                        tail_frames=int(tail_s * fps))


class ROSBAG_OT_add_trail(bpy.types.Operator):
    """Draw a glowing motion trail behind each selected object (e.g. tf_base)"""
    bl_idname = "rosbag.add_trail"
    bl_label = "Add Motion Trail"
    bl_options = {"UNDO"}

    tail_s: bpy.props.FloatProperty(name="Tail (s)", description="Seconds of trail kept; 0 keeps all", default=0.0, min=0.0)
    radius: bpy.props.FloatProperty(name="Radius", default=0.03, min=0.001, unit="LENGTH")

    def execute(self, context):
        if not context.selected_objects:
            self.report({"WARNING"}, "Select a TF empty such as tf_base")
            return {"CANCELLED"}
        for obj in list(context.selected_objects):
            collection = obj.users_collection[0] if obj.users_collection else context.scene.collection
            trail_from_empty(obj, context.scene, collection, self.tail_s, self.radius)
        return {"FINISHED"}


CLASSES = (ROSBAG_OT_add_trail,)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
