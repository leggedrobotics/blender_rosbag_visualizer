# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Builds a ready-to-play scene for one effect from a small synthetic bag (made on first use). Run it in Blender 4.2+ with the add-on
installed and enabled:
    blender --python samples/effects_demo.py -- RADAR_PULSE            # opens the scene in the GUI, press Space to play
    blender -b --python samples/effects_demo.py -- RIPPLE --save ripple.blend
Effects: RADAR_PULSE, RIPPLE, RADAR_SWEEP, VOXELS, HEIGHT_SCAN, BURST (on the lidar) and CONTOURS (on the elevation map).
The same effects work on your own data: select an imported point cloud or grid map object and run the operator
`rosbag.add_effect` (F3 search: "Add Effect"), or call it from a script with `kind="RADAR_PULSE"` etc."""
import math
import runpy
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).parent
BAG = HERE / "demo" / "demo.mcap"
EFFECTS = ("RADAR_PULSE", "RIPPLE", "RADAR_SWEEP", "VOXELS", "CONTOURS", "HEIGHT_SCAN", "BURST")


def _args() -> tuple[str, str | None]:
    """The effect name and optional --save path from the arguments after `--`."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    kind = next((a for a in argv if a in EFFECTS), EFFECTS[0])
    save = argv[argv.index("--save") + 1] if "--save" in argv else None
    return kind, save


def _make_bag() -> None:
    """Writes the demo bag if it is missing (needs `rosbags`, which the add-on installs with its zip)."""
    if not BAG.exists():
        old_argv, sys.argv = sys.argv, ["make_demo_bag.py", str(BAG.parent)]
        try:
            runpy.run_path(str(HERE / "make_demo_bag.py"), run_name="__main__")
        finally:
            sys.argv = old_argv


def _look(scene: bpy.types.Scene) -> None:
    """Dark world, two suns and a slowly orbiting camera."""
    world = bpy.data.worlds.new("demo_world")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.012, 0.017, 0.024, 1)
    bg.inputs["Strength"].default_value = 3.0
    scene.world = world
    for i, (euler, energy) in enumerate((((50, 0, 130), 5.0), ((55, 0, -60), 2.5))):
        sun = bpy.data.objects.new(f"sun{i}", bpy.data.lights.new(f"sun{i}", "SUN"))
        sun.data.energy, sun.rotation_euler = energy, tuple(math.radians(a) for a in euler)
        scene.collection.objects.link(sun)
    cam = bpy.data.objects.new("demo_cam", bpy.data.cameras.new("demo_cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 30
    for frame in range(scene.frame_start, scene.frame_end + 1, 5):
        angle = math.radians(-60 + 120 * (frame - scene.frame_start) / max(1, scene.frame_end - scene.frame_start))
        cam.location = Vector((11 * math.cos(angle), 11 * math.sin(angle), 6.5))
        cam.rotation_euler = (Vector((0, 0, 1.0)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)


def main() -> None:
    kind, save = _args()
    _make_bag()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.import_scene.rosbag(filepath=str(BAG), fps=10.0, render_feeds=False)
    scene = bpy.context.scene
    if kind == "CONTOURS":
        target = next(o for o in scene.objects if o.type == "MESH" and o.name.startswith("elevation"))
    else:
        target = next(o for o in scene.objects if o.type == "POINTCLOUD")
    for obj in scene.objects:
        obj.select_set(obj is target)
    bpy.context.view_layer.objects.active = target
    bpy.ops.rosbag.add_effect(kind=kind)
    if kind != "CONTOURS":  # the elevation map is only the subject of the contour demo
        for obj in scene.objects:
            if obj.type == "MESH" and obj.name.startswith("elevation"):
                obj.hide_viewport = obj.hide_render = True
    _look(scene)
    scene.frame_set(scene.frame_start)
    if save:
        bpy.ops.wm.save_as_mainfile(filepath=save)
    print(f"[effects_demo] {kind} ready on '{target.name}'")


if __name__ == "__main__":
    main()
