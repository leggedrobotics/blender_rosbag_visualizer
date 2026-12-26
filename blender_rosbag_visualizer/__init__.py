# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
bl_info = {
    "name": "Blender ROS Bag Visualizer",
    "description": "Import point clouds, TF motion, and image sequences from ROS bags",
    "author": "Maximum Wilder-Smith",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "File > Import > ROS Bag",
    "category": "Import-Export",
}

import sys
from pathlib import Path

_VENDOR_DIR = Path(__file__).parent / "vendor"
if _VENDOR_DIR.exists() and str(_VENDOR_DIR) not in sys.path:
    sys.path.append(str(_VENDOR_DIR))

try:
    import bpy  # noqa: F401
    _HAS_BPY = True
except ImportError:
    # Imported as a plain python package outside Blender (e.g. the pure-python tests
    # importing a sibling module) - skip the bpy-dependent addon machinery entirely
    # rather than crashing the whole package import.
    _HAS_BPY = False

if _HAS_BPY:
    from . import preferences

    _DEPENDENCIES_AVAILABLE = preferences.dependencies_available()

    if _DEPENDENCIES_AVAILABLE:
        from . import camera_effects, effects, import_gaussian_splats, import_grid_map, import_images, import_markers, import_occupancy, import_point_clouds, operators, persist, properties, sequencer, trails, ui_list
        _MODULES = (properties, persist, ui_list, import_point_clouds, import_gaussian_splats, import_grid_map, import_images, import_markers, import_occupancy, operators, sequencer, effects, trails, camera_effects)
    else:
        _MODULES = ()

    def register() -> None:
        preferences.register()
        for module in _MODULES:
            module.register()
        if not _DEPENDENCIES_AVAILABLE:
            print("[rosbag_visualizer] rosbags not installed - install it from "
                  "Edit > Preferences > Add-ons > Blender ROS Bag Visualizer")

    def unregister() -> None:
        for module in reversed(_MODULES):
            module.unregister()
        preferences.unregister()

else:
    def register() -> None:
        raise RuntimeError("blender_rosbag_visualizer.register() requires running inside Blender")

    def unregister() -> None:
        raise RuntimeError("blender_rosbag_visualizer.unregister() requires running inside Blender")


if __name__ == "__main__":
    register()
