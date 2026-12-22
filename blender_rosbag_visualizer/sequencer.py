# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Synced streams in the Video Sequencer: a separate "<bag> Streams" scene whose sequencer holds the imported 3D
scene (seen through its active camera) and one image strip per camera topic, every strip on the bag's shared time
alignment, so rendering that scene writes a video of all streams in sync. The compositor applies to it as usual.

An image strip has one element per scene frame, each the file of the latest message at or before that frame (the
same hold-last rule the Image Empties use), so irregular camera rates stay in sync without retiming.
"""
import logging
from pathlib import Path

import bpy

from .frame_bracket import bracket

logger = logging.getLogger(__name__)

FRAMES_KEY = "rosbag_frames"  # on an Image Empty: the Blender frame of every extracted file, in file order
FILES_KEY = "rosbag_files"  # on an Image Empty: the extracted files' folder
SIDE_FRACTION = 0.34  # share of the frame width the camera column takes


def _strips(sed):
    """The sequencer's strip collection: ``strips`` from Blender 5.0, ``sequences`` before."""
    return sed.strips if hasattr(sed, "strips") else sed.sequences


def image_feeds(scene) -> list[bpy.types.Object]:
    """Image Empties the importer made, in name order."""
    return sorted((o for o in scene.objects if o.type == "EMPTY" and FRAMES_KEY in o and FILES_KEY in o),
                  key=lambda o: o.name)  # fmt: skip


def _held_files(feed, frame_start: int, frame_end: int) -> list[str]:
    files = sorted(p.name for p in Path(feed[FILES_KEY]).glob("frame_*"))
    frames = list(feed[FRAMES_KEY])[: len(files)]
    out = []
    for f in range(frame_start, frame_end + 1):
        idx, _ = bracket(frames, f)
        out.append(files[max(idx, 0)])
    return out


def build_streams_scene(source: bpy.types.Scene, width: int = 1920, height: int = 1080) -> bpy.types.Scene:
    """A new scene for the Video Sequencer: ``source`` through its camera on the left, the camera feeds stacked
    on the right. Render it (Render > Render Animation) for a synced video."""
    if source.camera is None:
        raise ValueError(f"{source.name} has no active camera to show the 3D view through")
    streams = bpy.data.scenes.new(f"{source.name} Streams")
    streams.frame_start, streams.frame_end = source.frame_start, source.frame_end
    streams.render.fps = source.render.fps
    streams.render.resolution_x, streams.render.resolution_y = width, height
    streams.render.use_sequencer = True
    streams.render.use_compositing = True
    sed = streams.sequence_editor_create()
    strips = _strips(sed)
    side_w = int(width * SIDE_FRACTION)
    main_w = width - side_w

    view = strips.new_scene(name="3D view", scene=source, channel=1, frame_start=source.frame_start)
    view.scene_input = "CAMERA"
    view.transform.scale_x = view.transform.scale_y = main_w / width
    view.transform.offset_x = -side_w / 2

    feeds = image_feeds(source)
    for i, feed in enumerate(feeds):
        files = _held_files(feed, source.frame_start, source.frame_end)
        if not files:
            continue
        folder = Path(feed[FILES_KEY])
        strip = strips.new_image(name=feed.name, filepath=str(folder / files[0]), channel=2 + i,
                                 frame_start=source.frame_start, fit_method="FIT")  # fmt: skip
        for name in files[1:]:
            strip.elements.append(name)
        cell_h = height / max(len(feeds), 1)
        scale = min(side_w / width, cell_h / height)  # FIT fills the frame; shrink it into its cell
        strip.transform.scale_x = strip.transform.scale_y = scale
        strip.transform.offset_x = width / 2 - side_w / 2
        strip.transform.offset_y = height / 2 - cell_h * (i + 0.5)
    logger.info("%s: 3D view + %d camera strips over frames %d-%d", streams.name, len(feeds),
                streams.frame_start, streams.frame_end)  # fmt: skip
    return streams


class ROSBAG_OT_build_streams(bpy.types.Operator):
    """Lay the imported 3D scene (through its camera) and every camera feed side by side in the Video Sequencer of
    a new scene, in sync, ready to render as one video"""

    bl_idname = "rosbag_visualizer.build_streams"
    bl_label = "Build Synced Streams"
    bl_options = {"REGISTER", "UNDO"}

    width: bpy.props.IntProperty(name="Width", default=1920, min=64)
    height: bpy.props.IntProperty(name="Height", default=1080, min=64)

    @classmethod
    def poll(cls, context):
        return context.scene is not None and bool(image_feeds(context.scene))

    def execute(self, context):
        try:
            streams = build_streams_scene(context.scene, self.width, self.height)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if context.window is not None:
            context.window.scene = streams
        self.report({"INFO"}, f"{streams.name}: render it for a synced video of the 3D view and the camera feeds")
        return {"FINISHED"}


def menu_func(self, context) -> None:
    self.layout.operator(ROSBAG_OT_build_streams.bl_idname, icon="SEQUENCE")


def register() -> None:
    bpy.utils.register_class(ROSBAG_OT_build_streams)
    bpy.types.SEQUENCER_MT_add.append(menu_func)
    bpy.types.TOPBAR_MT_file_import.append(menu_func)


def unregister() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(menu_func)
    bpy.types.SEQUENCER_MT_add.remove(menu_func)
    bpy.utils.unregister_class(ROSBAG_OT_build_streams)
