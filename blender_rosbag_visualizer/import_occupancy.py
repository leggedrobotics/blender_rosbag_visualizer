# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""bpy layer: one animated textured plane per OccupancyGrid topic. The map picture is rewritten whenever the timeline
passes a new message, and the plane is placed from the grid's origin pose, resolution and size, parented to the map's
TF frame. Free space is faint, unknown is transparent, occupied is bright (see occupancy_cache.colorize)."""
import logging
from pathlib import Path

import bpy
import numpy as np

from . import persist
from .frame_bracket import bracket
from .occupancy_cache import CachedOccupancy, load_cached_occupancy

logger = logging.getLogger(__name__)

_active_handlers: list = []
LIFT = 0.01  # metres above the frame's plane, so the map does not z-fight with a floor at the same height


def _material(image: bpy.types.Image, name: str) -> bpy.types.Material:
    """Emission of the picture where it is opaque, transparent elsewhere (works in EEVEE and Cycles)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    tex, emit, clear, mix, out = (nodes.new(t) for t in ("ShaderNodeTexImage", "ShaderNodeEmission", "ShaderNodeBsdfTransparent",
                                                         "ShaderNodeMixShader", "ShaderNodeOutputMaterial"))
    tex.image, tex.interpolation = image, "Closest"
    emit.inputs["Strength"].default_value = 1.0
    links.new(tex.outputs["Color"], emit.inputs["Color"])
    links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    links.new(clear.outputs[0], mix.inputs[1])
    links.new(emit.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], out.inputs["Surface"])
    return mat


def _set_quad(mesh: bpy.types.Mesh, width_m: float, height_m: float) -> None:
    mesh.clear_geometry()
    mesh.from_pydata([(0, 0, 0), (width_m, 0, 0), (width_m, height_m, 0), (0, height_m, 0)], [], [(0, 1, 2, 3)])
    uv = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    for loop, coord in zip(uv.data, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop.uv = coord


def _apply(obj: bpy.types.Object, image: bpy.types.Image, rgba: np.ndarray, meta: np.ndarray) -> None:
    """Shows one snapshot: picture, plane size and origin pose."""
    h, w = rgba.shape[:2]
    res = float(meta[0])
    if tuple(image.size) != (w, h):
        image.scale(w, h)
    image.pixels.foreach_set((rgba.astype(np.float32) / 255.0).ravel())
    image.update()
    if obj.get("rosbag_grid_size") != [w, h, res]:
        _set_quad(obj.data, w * res, h * res)
        obj["rosbag_grid_size"] = [w, h, res]
    obj.rotation_mode = "QUATERNION"
    obj.location = (float(meta[1]), float(meta[2]), float(meta[3]) + LIFT)
    obj.rotation_quaternion = (float(meta[7]), float(meta[4]), float(meta[5]), float(meta[6]))


def _bind(obj: bpy.types.Object, record: dict) -> None:
    """Hooks the per-frame map update for `obj` (also used to restore it when a saved file is opened)."""
    name = f"{obj.name}_picture"
    image = bpy.data.images.get(name)
    if image is None:
        image = bpy.data.images.new(name, 4, 4, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "STRAIGHT"
    if not obj.data.materials:
        obj.data.materials.append(_material(image, name))
    frames = record["frames"]
    paths = [Path(p) for p in record["paths"]]
    state = {"last_index": -1}

    def update(scene: bpy.types.Scene) -> None:
        idx, _ = bracket(frames, scene.frame_current)
        if idx == state["last_index"]:
            return
        state["last_index"] = idx
        rgba, meta = load_cached_occupancy(paths[idx])
        _apply(obj, image, rgba, meta)

    bpy.app.handlers.frame_change_pre.append(update)
    _active_handlers.append(update)
    update(bpy.context.scene)


def create_animated_occupancy(topic: str, cache: CachedOccupancy, empties: dict, collection: bpy.types.Collection) -> bpy.types.Object | None:
    if not cache.frame_to_path:
        logger.warning("No occupancy grid messages for %s - skipping", topic)
        return None
    mesh = bpy.data.meshes.new(topic.strip("/").replace("/", "_"))
    obj = bpy.data.objects.new(mesh.name, mesh)
    collection.objects.link(obj)
    parent = empties.get(cache.frame_id) if cache.frame_id else None
    if parent is not None:
        obj.parent = parent
    else:
        logger.warning("No TF empty found for %s's frame_id '%s'", topic, cache.frame_id)
    obj.visible_shadow = False
    frames = sorted(cache.frame_to_path)
    record = {"frames": frames, "paths": [str(cache.frame_to_path[f]) for f in frames]}
    persist.store(obj, "occupancy", **record)
    _bind(obj, record)
    return obj


def _clear() -> None:
    for handler in _active_handlers:
        if handler in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(handler)
    _active_handlers.clear()


def register() -> None:
    persist.register_kind("occupancy", _bind, _clear)


def unregister() -> None:
    _clear()
