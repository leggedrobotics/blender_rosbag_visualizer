# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Place an image topic's Image Empty as that camera's view: parented to the TF frame its messages are stamped in
(``header.frame_id``, a ROS optical frame: x right, y down, z forward), set ``distance`` metres out along the optical
axis, upright, and as wide as the camera's field of view is at that distance (from the topic's CameraInfo, else a 90
degree default). Scrubbing then shows each frame where the camera was looking.
"""
import logging
import math
from pathlib import Path

import bpy

logger = logging.getLogger(__name__)

DEFAULT_HFOV_DEG = 90.0  # without a CameraInfo topic


def camera_info_topic(image_topic: str) -> str:
    """The conventional CameraInfo topic beside an image topic: /ns/image_raw[/compressed] -> /ns/camera_info."""
    base = image_topic.removesuffix("/compressed").removesuffix("/theora")
    return base.rsplit("/", 1)[0] + "/camera_info"


def read_intrinsics(bag_reader, image_topic: str) -> tuple[float, float, float] | None:
    """(width px, height px, fx px) from the first CameraInfo message beside ``image_topic``, or None."""
    topic = camera_info_topic(image_topic)
    if topic not in bag_reader.topics():
        return None
    for bag_msg in bag_reader.messages(topics=[topic]):
        msg = bag_msg.msg
        k = getattr(msg, "k", None)
        k = k if k is not None else getattr(msg, "K", None)
        if k is None or not msg.width or not k[0]:
            return None
        return float(msg.width), float(msg.height), float(k[0])
    return None


def _image_size(image: bpy.types.Image | None, empty: bpy.types.Object) -> tuple[int, int]:
    """The picture's pixel size. An image sequence reports 0 x 0 until a frame has been shown, which would collapse
    the plane to the minimum display size, so read the first file of the sequence instead."""
    if image is None:
        return 1, 1
    width, height = image.size
    if width and height:
        return width, height
    files = Path(bpy.path.abspath(empty.get("rosbag_files", "")))
    first = next(iter(sorted(files.glob("*.*"))), None) if files.is_dir() else None
    if first is None:
        return 1, 1
    probe = bpy.data.images.load(str(first), check_existing=False)
    size = tuple(probe.size)
    bpy.data.images.remove(probe)
    return size if all(size) else (1, 1)


def place_in_front(empty: bpy.types.Object, camera_empty: bpy.types.Object, image: bpy.types.Image,
                   intrinsics: tuple[float, float, float] | None, distance: float) -> None:
    """Parent ``empty`` (an Image Empty) to ``camera_empty`` and put it on the optical axis at ``distance``."""
    if intrinsics is not None:
        width_px, _, fx = intrinsics
        plane_width = distance * width_px / fx
    else:
        plane_width = 2.0 * distance * math.tan(math.radians(DEFAULT_HFOV_DEG) / 2.0)
        logger.info("%s: no CameraInfo, assuming a %.0f degree field of view", empty.name, DEFAULT_HFOV_DEG)
    empty.parent = camera_empty
    empty.matrix_parent_inverse.identity()
    empty.rotation_mode = "XYZ"
    # an Image Empty shows its image in its XY plane with +Y up; the optical frame's y points down, so a half turn
    # about x keeps the picture upright and faces it back toward the camera
    empty.rotation_euler = (math.pi, 0.0, 0.0)
    empty.location = (0.0, 0.0, distance)
    width, height = _image_size(image, empty)
    # the display size is the image's larger side: scale it so the plane spans the field of view horizontally
    empty.empty_display_size = plane_width * max(width, height) / max(width, 1)
    empty.empty_image_offset = (-0.5, -0.5)


def add_window(empty: bpy.types.Object, image: bpy.types.Image) -> bpy.types.Object:
    """A textured plane child of the Image Empty that shows the same feed in renders (an Image Empty is viewport-only).
    Emission, so the picture is not re-lit; viewport-hidden so it does not double the empty's own display. The frame
    follows the feed through import_images.update_feeds."""
    width, height = _image_size(image, empty)
    half_w = empty.empty_display_size * width / max(width, height) / 2
    half_h = empty.empty_display_size * height / max(width, height) / 2
    mesh = bpy.data.meshes.new(f"{empty.name}_window")
    mesh.from_pydata([(-half_w, -half_h, 0), (half_w, -half_h, 0), (half_w, half_h, 0), (-half_w, half_h, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.new(name="UVMap")
    for loop, coord in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = coord
    plane = bpy.data.objects.new(f"{empty.name}_window", mesh)
    for collection in empty.users_collection:
        collection.objects.link(plane)
    plane.parent = empty  # the empty already sits on its camera's optical axis, picture upright
    plane["rosbag_window_of"] = empty.name
    plane.visible_shadow = False
    plane.hide_viewport = True
    material = bpy.data.materials.new(f"{empty.name}_window")
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    texture, emission, out = nodes.new("ShaderNodeTexImage"), nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
    texture.name = "feed"
    texture.image = image
    user = texture.image_user
    user.frame_start, user.use_cyclic, user.use_auto_refresh = 1, False, True
    user.frame_duration = empty.image_user.frame_duration
    links.new(texture.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], out.inputs["Surface"])
    mesh.materials.append(material)
    return plane
