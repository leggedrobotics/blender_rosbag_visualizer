# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""bpy layer: one animated Mesh object per Marker / MarkerArray topic. The faces of every marker in the scene are
written into that one mesh (with a per-vertex "Color") whenever the timeline passes a new message, so a whole voxel map
or a set of lines is a single cheap object. Parented to the markers' TF frame, like point clouds and grid maps."""
import logging
from pathlib import Path

import bpy
import numpy as np

from .frame_bracket import bracket
from . import persist
from .marker_cache import CachedMarkerTopic, load_cached_markers

logger = logging.getLogger(__name__)

_active_handlers: list = []


def _write_mesh(mesh: bpy.types.Mesh, arrays: dict) -> None:
    """Replaces the mesh geometry with one snapshot's polygon soup."""
    verts, colors, loops, sizes = arrays["verts"], arrays["colors"], arrays["loops"], arrays["sizes"]
    mesh.clear_geometry()
    if len(verts) == 0:
        return
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", (np.cumsum(sizes) - sizes).astype(np.int32))
    mesh.update(calc_edges=True)
    mesh.validate()
    attr = mesh.attributes.new("Color", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", colors.astype(np.float32).ravel())


def _write_texts(texts: list, arrays: dict, parent, collection: bpy.types.Collection, scene, prefix: str) -> None:
    """Shows the snapshot's text markers on a pool of Text objects that always face the scene camera."""
    strings = [str(s) for s in arrays.get("text_str", [])]
    for i, string in enumerate(strings):
        if i == len(texts):
            curve = bpy.data.curves.new(f"{prefix}{i}", "FONT")
            curve.align_x, curve.align_y = "CENTER", "BOTTOM"
            obj = bpy.data.objects.new(curve.name, curve)
            if parent is not None:
                obj.parent = parent
            collection.objects.link(obj)
            if scene.camera is not None:
                con = obj.constraints.new("COPY_ROTATION")
                con.target, con.target_space, con.owner_space = scene.camera, "WORLD", "WORLD"
            obj.data.materials.append(_text_material())
            obj.visible_shadow = False  # glyph shadows only add clutter on the floor
            texts.append(obj)
        obj = texts[i]
        if scene.camera is not None and not obj.constraints:  # the camera may be added after the import
            con = obj.constraints.new("COPY_ROTATION")
            con.target, con.target_space, con.owner_space = scene.camera, "WORLD", "WORLD"
        obj.hide_viewport = obj.hide_render = False
        obj.data.body = string
        obj.data.size = max(float(arrays["text_size"][i]), 1e-3)
        obj.location = tuple(float(v) for v in arrays["text_pos"][i])
        obj.color = tuple(float(v) for v in arrays["text_color"][i])
    for obj in texts[len(strings):]:
        obj.hide_viewport = obj.hide_render = True


def _text_material() -> bpy.types.Material:
    """Emission in the object's color, so a text marker keeps its marker color."""
    mat = bpy.data.materials.get("ROSBag Marker Text")
    if mat is None:
        mat = bpy.data.materials.new("ROSBag Marker Text")
        mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        nodes.clear()
        color, emission, out = nodes.new("ShaderNodeObjectInfo"), nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeOutputMaterial")
        links.new(color.outputs["Color"], emission.inputs["Color"])
        links.new(emission.outputs[0], out.inputs["Surface"])
    return mat


def _bind(obj: bpy.types.Object, record: dict) -> None:
    """Hooks the per-frame marker update for `obj` (also used to restore it when a saved file is opened)."""
    mesh, parent = obj.data, obj.parent
    collection = obj.users_collection[0]
    frames = record["frames"]
    paths = [Path(p) for p in record["paths"]]
    state = {"last_index": -1}
    prefix = f"marker_text_{obj.name}_"
    texts: list = sorted((o for o in bpy.data.objects if o.name.startswith(prefix) and o.parent == parent),
                         key=lambda o: o.name)  # per topic: two marker topics on one frame must not share (and hide) each other's labels

    def update(scene: bpy.types.Scene) -> None:
        idx, _ = bracket(frames, scene.frame_current)
        if idx == state["last_index"]:
            return
        state["last_index"] = idx
        arrays = load_cached_markers(paths[idx])
        _write_mesh(mesh, arrays)
        _write_texts(texts, arrays, parent, collection, scene, prefix)

    bpy.app.handlers.frame_change_pre.append(update)
    _active_handlers.append(update)
    update(bpy.context.scene)


def create_animated_markers(topic: str, cache: CachedMarkerTopic, empties: dict, collection: bpy.types.Collection,
                            material: bpy.types.Material) -> bpy.types.Object | None:
    """A single Mesh object whose geometry is rewritten in place as the timeline scrubs."""
    if not cache.frame_to_path:
        logger.warning("No marker messages for %s - skipping", topic)
        return None
    mesh = bpy.data.meshes.new(topic.strip("/").replace("/", "_"))
    mesh.materials.append(material)
    obj = bpy.data.objects.new(mesh.name, mesh)
    collection.objects.link(obj)
    parent = empties.get(cache.frame_id) if cache.frame_id else None
    if parent is not None:
        obj.parent = parent
    else:
        logger.warning("No TF empty found for %s's frame_id '%s'", topic, cache.frame_id)

    frames = sorted(cache.frame_to_path)
    record = {"frames": frames, "paths": [str(cache.frame_to_path[f]) for f in frames]}
    persist.store(obj, "marker", **record)
    _bind(obj, record)
    return obj


def _clear() -> None:
    for handler in _active_handlers:
        if handler in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(handler)
    _active_handlers.clear()


def register() -> None:
    persist.register_kind("marker", _bind, _clear)


def unregister() -> None:
    _clear()
