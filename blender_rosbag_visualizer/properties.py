# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""RosbagTopicEntry: one row of the per-file topic checklist shown by the import
operator (blender_rosbag_visualizer.operators.IMPORT_OT_rosbag). A PropertyGroup
rather than flat Scene attributes (unlike articulated_splats/blender_plugin.py's
INPUT_PROPERTIES list) since the topic list is dynamic - populated fresh each time
the user picks a bag file - and lives on the operator itself, not the Scene, so it
never goes stale between imports of different bags.
"""
import bpy

TOPIC_KIND_ITEMS = [
    ("POINTCLOUD", "Point Cloud", "Import as native Blender point cloud objects"),
    ("GRIDMAP", "Grid Map", "Import as an animated elevation-map heightfield mesh"),
    ("MARKER", "Markers", "Import visualization_msgs markers as an animated mesh"),
    ("RANGE", "Laser Scan / Depth", "Unproject a LaserScan or depth image into an animated point cloud"),
    ("PATH", "Trail", "Draw Odometry, Path or PoseArray as a glowing trail that grows with the timeline"),
    ("SIGNAL", "Pose / Vector", "Poses, points, twists, wrenches, IMU and camera frustums as arrows, triads and trails"),
    ("OCCUPANCY", "Occupancy Grid", "Draw a map or costmap as an animated textured plane"),
    ("JOINTS", "Joint States", "Draw a URDF joint skeleton from JointState and drive links the TF does not publish"),
    ("SPLAT", "Gaussian Splats", "Advanced: draw 3D Gaussian splats stored as PointCloud2 as ellipsoids or points"),
    ("IMAGE", "Image Sequence", "Import as a Blender image sequence"),
    ("SKIP", "Skip", "Do not import this topic"),
]

_MSGTYPE_TO_DEFAULT_KIND = {
    "sensor_msgs/msg/PointCloud2": "POINTCLOUD",
    "grid_map_msgs/msg/GridMap": "GRIDMAP",
    "visualization_msgs/msg/Marker": "MARKER",
    "visualization_msgs/msg/MarkerArray": "MARKER",
    "sensor_msgs/msg/LaserScan": "RANGE",
    "nav_msgs/msg/Odometry": "PATH",
    "nav_msgs/msg/Path": "PATH",
    "geometry_msgs/msg/PoseArray": "PATH",
    "geometry_msgs/msg/PoseStamped": "SIGNAL",
    "geometry_msgs/msg/PoseWithCovarianceStamped": "SIGNAL",
    "geometry_msgs/msg/PointStamped": "SIGNAL",
    "geometry_msgs/msg/Vector3Stamped": "SIGNAL",
    "geometry_msgs/msg/Twist": "SIGNAL",
    "geometry_msgs/msg/TwistStamped": "SIGNAL",
    "geometry_msgs/msg/TwistWithCovarianceStamped": "SIGNAL",
    "geometry_msgs/msg/Wrench": "SIGNAL",
    "geometry_msgs/msg/WrenchStamped": "SIGNAL",
    "sensor_msgs/msg/Imu": "SIGNAL",
    "sensor_msgs/msg/CameraInfo": "SIGNAL",
    "nav_msgs/msg/OccupancyGrid": "OCCUPANCY",
    "sensor_msgs/msg/JointState": "JOINTS",
    "sensor_msgs/msg/Image": "IMAGE",
    "sensor_msgs/msg/CompressedImage": "IMAGE",
}


class RosbagTopicEntry(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Topic")
    msgtype: bpy.props.StringProperty(name="Type")
    count: bpy.props.IntProperty(name="Messages")
    selected: bpy.props.BoolProperty(name="Import", default=False)
    kind: bpy.props.EnumProperty(name="Import As", items=TOPIC_KIND_ITEMS, default="SKIP")


# Importable but noisy or redundant by default (several IMUs, a CameraInfo per camera): listed, not ticked.
DEFAULT_OFF = ("sensor_msgs/msg/Imu", "sensor_msgs/msg/CameraInfo")


def default_kind_for(msgtype: str, topic: str = "") -> str:
    if msgtype == "sensor_msgs/msg/Image" and any(word in topic.lower() for word in ("depth", "radar")):
        return "RANGE"
    return _MSGTYPE_TO_DEFAULT_KIND.get(msgtype, "SKIP")


CLASSES = (RosbagTopicEntry,)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
