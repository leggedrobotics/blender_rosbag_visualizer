"""bpy layer: one animated Mesh object per Marker / MarkerArray topic. The faces of every marker in the scene are
written into that one mesh (with a per-vertex "Color") whenever the timeline passes a new message, so a whole voxel map
or a set of lines is a single cheap object. Parented to the markers' TF frame, like point clouds and grid maps."""
import logging

import bpy
import numpy as np

from .frame_bracket import bracket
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
    paths = [cache.frame_to_path[f] for f in frames]
    state = {"last_index": -1}

    def update(scene: bpy.types.Scene) -> None:
        idx, _ = bracket(frames, scene.frame_current)
        if idx == state["last_index"]:
            return
        state["last_index"] = idx
        _write_mesh(mesh, load_cached_markers(paths[idx]))

    bpy.app.handlers.frame_change_pre.append(update)
    _active_handlers.append(update)
    update(bpy.context.scene)
    return obj


def register() -> None:
    pass


def unregister() -> None:
    for handler in _active_handlers:
        if handler in bpy.app.handlers.frame_change_pre:
            bpy.app.handlers.frame_change_pre.remove(handler)
    _active_handlers.clear()
