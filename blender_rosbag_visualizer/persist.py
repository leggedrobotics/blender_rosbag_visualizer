# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Keeps the animated geometry alive across save and reopen. The point cloud, grid map and marker objects are rewritten
by frame-change handlers that only exist in memory, so each object stores a small record (which cache files hold which
frames) and this load handler rebinds the handlers when a .blend is opened."""
import json
import logging

import bpy
from bpy.app.handlers import persistent

logger = logging.getLogger(__name__)

KEY = "rosbag_anim"
_BINDERS: dict = {}  # kind -> (bind(obj, record), clear())


def register_kind(kind: str, bind, clear) -> None:
    """Called by each importer module at registration."""
    _BINDERS[kind] = (bind, clear)


def store(obj: bpy.types.Object, kind: str, **data) -> None:
    """Remembers how to re-create `obj`'s update handler; paths are written as strings."""
    obj[KEY] = json.dumps({"kind": kind, **data})


@persistent
def rebind_all(_dummy=None) -> None:
    """Re-creates the update handlers of every animated object in the current file."""
    for _bind, clear in _BINDERS.values():
        clear()
    for obj in bpy.data.objects:
        raw = obj.get(KEY)
        if not raw:
            continue
        record = json.loads(raw)
        binder = _BINDERS.get(record["kind"])
        if binder is None:
            continue
        try:
            binder[0](obj, record)
        except Exception:
            logger.exception("Could not restore the animation of %s", obj.name)


def register() -> None:
    if rebind_all not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(rebind_all)


def unregister() -> None:
    if rebind_all in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(rebind_all)
