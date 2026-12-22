# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Robot models that follow the bag's TF: a USD (or glTF) file whose link names are TF frame names.

Every mesh is parented to the TF empty of the link it hangs under, keeping its pose relative to that link, so the model
replays the recorded motion. Omniverse (MDL) materials do not survive Blender's USD import; where the file ships baked
base-color textures (``<link>_baked.jpg`` or ``<link>.jpg`` in a ``materials`` folder) they are rebuilt as Principled
materials, everything else gets a neutral metal.
"""
import logging
import re
from pathlib import Path

import bpy

logger = logging.getLogger(__name__)

_NAME_SUFFIX = re.compile(r"\.\d+$")
_TEXTURE_DIRS = ("Props/materials", "materials", "textures")
_METALLIC = ("drive", "base", "foot", "velodyne", "lidar", "guard")  # parts that read as metal rather than plastic


def _texture_index(model_dir: Path) -> dict[str, Path]:
    """Lower-case material key -> texture file, for the baked textures next to the model."""
    index = {}
    for sub in _TEXTURE_DIRS:
        for path in (model_dir / sub).glob("*.jpg") if (model_dir / sub).is_dir() else []:
            index.setdefault(path.stem.lower().replace("_baked", ""), path)
        for path in (model_dir / sub).glob("*.png") if (model_dir / sub).is_dir() else []:
            index.setdefault(path.stem.lower().replace("_baked", ""), path)
    return index


def _material_key(name: str) -> str:
    return _NAME_SUFFIX.sub("", name).lower().replace("material_", "").replace("_baked", "")


# Untextured USD materials keep only their auto-generated names, so a few known ones get a hand-picked look (colour,
# roughness, metallic); everything else falls back to neutral metal. Keyed by the name's last "_" part (Unitree B2W).
_FALLBACK_LOOKS = {
    "033": ((0.82, 0.84, 0.86), 0.35, 0.15),  # light shell
    "009": ((0.06, 0.06, 0.07), 0.45, 0.4),   # dark joints
    "031": ((0.09, 0.09, 0.1), 0.4, 0.5),     # dark lower leg
    "041": ((0.03, 0.03, 0.035), 0.5, 0.2),   # black body panels
    "044": ((0.7, 0.72, 0.75), 0.35, 0.2),
    "019": ((0.9, 0.9, 0.92), 0.5, 0.0),      # logo
    "": ((0.02, 0.02, 0.02), 0.85, 0.0),      # wheel rubber
}


def _rebuild_material(name: str, textures: dict[str, Path], cache: dict) -> bpy.types.Material:
    key = _material_key(name)
    if key in cache:
        return cache[key]
    mat = bpy.data.materials.new(f"robot_{key}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    if key in textures:
        image = mat.node_tree.nodes.new("ShaderNodeTexImage")
        image.image = bpy.data.images.load(str(textures[key]))
        mat.node_tree.links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.45
        bsdf.inputs["Metallic"].default_value = 0.35 if any(m in key for m in _METALLIC) else 0.0
    else:
        color, roughness, metallic = _FALLBACK_LOOKS.get(name.rsplit("_", 1)[-1], ((0.55, 0.57, 0.6), 0.35, 0.7))
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    cache[key] = mat
    return mat


def _is_visual(obj: bpy.types.Object) -> bool:
    """False for collision geometry, which robot descriptions keep next to the visual meshes."""
    node = obj
    while node is not None:
        if "collision" in node.name.lower():
            return False
        node = node.parent
    return True


_LEG_SWAP = {"FL": "LF", "FR": "RF", "RL": "LH", "RR": "LH"}
_LEG_SWAP["RR"] = "RH"


def _frame_names(name: str) -> list[str]:
    """TF frame names a robot-description link may go by: the name itself, without a _link suffix, and with the
    FL/FR/RL/RR leg prefixes and foot/wheel naming of the other common quadruped conventions."""
    base = _NAME_SUFFIX.sub("", name)
    names = [base, re.sub(r"_[Ll]ink$", "", base), re.sub(r"_(Link|link)$", "", base).lower()]
    for current in list(names):
        prefix = current[:2]
        if prefix in _LEG_SWAP and current[2:3] == "_":
            names += [_LEG_SWAP[prefix] + current[2:], (_LEG_SWAP[prefix] + current[2:]).replace("_foot", "_wheel")]
    return names


def _link_for(obj: bpy.types.Object, frames: dict):
    """The nearest ancestor of `obj` named like a TF frame, as (ancestor, tf empty), or (None, None)."""
    node = obj.parent
    while node is not None:
        for candidate in _frame_names(node.name):
            empty = frames.get(candidate)
            if empty is not None:
                return node, empty
        node = node.parent
    return None, None


def _hide_prototypes(layer_collection) -> None:
    """USD instancing keeps the shared meshes in a 'prototypes' collection; instances still draw with it excluded."""
    for child in layer_collection.children:
        if child.name.lower().startswith("prototypes"):
            child.exclude = True
        else:
            _hide_prototypes(child)


def attach_robot(model: Path, empties: dict, collection: bpy.types.Collection) -> int:
    """Imports `model` and parents its meshes to the TF empties in `empties` (frame name -> empty). Returns how many
    meshes follow a TF frame."""
    before = set(bpy.data.objects)
    suffix = model.suffix.lower()
    if suffix in (".usd", ".usda", ".usdc", ".usdz"):
        bpy.ops.wm.usd_import(filepath=str(model), import_materials=True)
    elif suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(model))
    else:
        raise ValueError(f"Unsupported robot model format {suffix!r} (use USD or glTF)")
    imported = [o for o in bpy.data.objects if o not in before]
    bpy.context.view_layer.update()

    names = [o.name for o in imported]

    def live() -> list:
        return [bpy.data.objects[n] for n in names if n in bpy.data.objects]

    textures, cache = _texture_index(model.parent), {}
    for obj in [o for o in live() if o.type == "MESH"]:  # prototype meshes: only their materials need work
        for slot in obj.material_slots:
            has_nodes = slot.material is not None and slot.material.node_tree and len(slot.material.node_tree.nodes) > 0
            if slot.material is None or not has_nodes or not any(n.type == "TEX_IMAGE" for n in slot.material.node_tree.nodes):
                slot.material = _rebuild_material(slot.material.name if slot.material else "none", textures, cache)

    base = empties.get("base") or next(iter(empties.values()), None)
    followed = 0
    # USD keeps visuals as instances of shared prototype collections, parented under their link; glTF meshes hang
    # under their link directly.
    for obj in [o for o in live() if o.instance_collection is not None or (o.type == "MESH" and o.parent is not None)]:
        if not _is_visual(obj):
            bpy.data.objects.remove(obj)
            continue
        link, empty = _link_for(obj, empties)
        if empty is not None:
            relative = link.matrix_world.inverted() @ obj.matrix_world
            followed += 1
        else:
            empty, relative = base, obj.matrix_world.copy()
        if empty is None:
            continue
        obj.parent = empty
        obj.matrix_parent_inverse.identity()
        obj.matrix_basis = relative
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        collection.objects.link(obj)
    for obj in live():  # the model's own link frames and material containers: the TF empties replace them
        if obj.type == "EMPTY" and obj.instance_collection is None and obj.parent is None or obj.type == "EMPTY" and obj.instance_collection is None and obj.parent not in empties.values() and not obj.children:
            bpy.data.objects.remove(obj)
    _hide_prototypes(bpy.context.view_layer.layer_collection)
    logger.info("Robot model %s: %d meshes follow TF", model.name, followed)
    return followed
