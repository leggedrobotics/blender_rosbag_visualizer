# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""bpy layer for Gaussian splat topics: one Point Cloud object whose points are the splats of the message at the current
frame. Playback is a frame_change_pre handler that rewrites the points and their attributes when a new message is
reached (messages are a growing or moving map, so unlike lidar scans they are held rather than crossfaded); how they are
drawn is gaussian_splat_nodes.py's modifier. Saved files restore the handler through persist.py."""
import logging
from pathlib import Path

import bpy
import numpy as np

from . import gaussian_splat_nodes, persist
from .frame_bracket import bracket
from .gaussian_splat_cache import CachedSplatTopic
from .gaussian_splat_decode import SH_C0

logger = logging.getLogger(__name__)

_active_handlers: list = []


def _set_attr(pc_data: bpy.types.PointCloud, name: str, data_type: str, field: str, values: np.ndarray) -> None:
    attr = pc_data.attributes.get(name) or pc_data.attributes.new(name, data_type, "POINT")
    attr.data.foreach_set(field, np.ascontiguousarray(values, dtype=np.float32).ravel())


def _apply(pc_data: bpy.types.PointCloud, path: Path) -> None:
    """Replaces the object's splats with the ones cached at `path`."""
    with np.load(path) as data:
        xyz, scale, euler, rgba = data["xyz"], data["scale"], data["euler"], data["rgba"]
    pc_data.resize(len(xyz))
    pc_data.attributes["position"].data.foreach_set("vector", xyz.astype(np.float32).ravel())
    _set_attr(pc_data, "_splat_scale", "FLOAT_VECTOR", "vector", scale)
    _set_attr(pc_data, "_splat_euler", "FLOAT_VECTOR", "vector", euler)
    _set_attr(pc_data, "Color", "FLOAT_COLOR", "color", rgba.astype(np.float32) / 255.0)
    _set_attr(pc_data, "_splat_fade", "FLOAT", "value", np.ones(len(xyz)))
    if gaussian_splat_nodes.native_supported():
        # Blender's splat renderer reads the raw SH0 color, not a display color
        base = np.concatenate([(rgba[:, :3] / 255.0 - 0.5) / SH_C0, rgba[:, 3:] / 255.0], axis=1)
        _set_attr(pc_data, "radiance:base", "FLOAT4", "vector", base)
        # the modifier fills these in; the cloud's type (set above) is what makes Blender render it as splats
        pc_data.type = "GAUSSIAN_SPLAT"
        _set_attr(pc_data, "scale", "FLOAT_VECTOR", "vector", scale)
        if "rotation" not in pc_data.attributes:
            pc_data.attributes.new("rotation", "QUATERNION", "POINT")
    pc_data.update_tag()


def _bind(obj: bpy.types.Object, record: dict) -> None:
    """Hooks the per-frame splat update for `obj` (also used to restore it when a saved file is opened)."""
    frames, paths = record["frames"], [Path(p) for p in record["paths"]]
    state = {"index": -1}

    def update(scene: bpy.types.Scene) -> None:
        idx, _ = bracket(frames, scene.frame_current)
        if idx != state["index"]:
            state["index"] = idx
            _apply(obj.data, paths[idx])

    bpy.app.handlers.frame_change_pre.append(update)
    _active_handlers.append(update)
    update(bpy.context.scene)


def create_animated_splats(topic: str, cache: CachedSplatTopic, empties: dict, collection: bpy.types.Collection,
                           ellipsoids: bool = True) -> bpy.types.Object | None:
    """One Point Cloud object that shows the splat message of the current frame."""
    if not cache.frame_to_path:
        logger.warning("No cached splat messages for %s - skipping", topic)
        return None
    name = topic.strip("/").replace("/", "_")
    obj = bpy.data.objects.new(name, bpy.data.pointclouds.new(name))
    collection.objects.link(obj)
    gaussian_splat_nodes.ensure_splat_modifier(obj, ellipsoids)
    if cache.frame_id in empties:
        obj.parent = empties[cache.frame_id]
    frames = sorted(cache.frame_to_path)
    paths = [str(cache.frame_to_path[f]) for f in frames]
    persist.store(obj, "gaussian_splats", frames=frames, paths=paths)
    _bind(obj, {"frames": frames, "paths": paths})
    return obj


def _clear() -> None:
    for handler in _active_handlers:
        if handler in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(handler)
    _active_handlers.clear()


def register() -> None:
    persist.register_kind("gaussian_splats", _bind, _clear)


def unregister() -> None:
    _clear()
