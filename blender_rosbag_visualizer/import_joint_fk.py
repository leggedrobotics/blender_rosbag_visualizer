# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""bpy layer: TF-style empties for URDF links that the bag's TF does not publish, keyframed from JointState forward
kinematics. They are named like the TF empties (tf_<link>) and parented to their URDF parent, so a robot model or any
other attachment finds them the same way."""
import logging

import bpy
import mathutils

from .joint_cache import CachedJoints
from .urdf_fk import Urdf

logger = logging.getLogger(__name__)


def create_fk_empties(cache: CachedJoints, urdf: Urdf, empties: dict, collection: bpy.types.Collection, empty_size: float = 0.05) -> list[str]:
    """Adds an empty per URDF link missing from `empties` (updating the dict); returns the new link names."""
    if urdf.root not in empties:
        logger.info("URDF root link '%s' has no TF empty (it is the TF root, or unpublished); its links hang from the origin", urdf.root)
    created = []
    for joint in urdf.joints:
        link = joint.child
        if link in empties or link not in cache.poses:
            continue
        empty = bpy.data.objects.new(f"tf_{link}", None)
        empty.empty_display_type, empty.empty_display_size, empty.rotation_mode = "ARROWS", empty_size, "QUATERNION"
        collection.objects.link(empty)
        empty.parent = empties.get(joint.parent)
        for frame, mat in zip(cache.frames, cache.poses[link]):
            loc, rot, _scale = mathutils.Matrix(mat.tolist()).decompose()
            empty.location, empty.rotation_quaternion = loc, rot
            empty.keyframe_insert("location", frame=frame)
            empty.keyframe_insert("rotation_quaternion", frame=frame)
        empties[link] = empty
        created.append(link)
    return created
