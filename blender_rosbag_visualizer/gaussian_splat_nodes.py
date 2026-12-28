# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Geometry Nodes modifier that draws imported Gaussian splats, and its materials.

Blender 5.3+ renders Gaussian splats natively (Workbench, EEVEE and Cycles) from point attributes named "scale", "rotation"
and "radiance:base"; on those versions the modifier ends by writing them (Native, default), so the real splat renderer
draws the cloud. Older versions have no splat renderer, so each Gaussian is drawn as a small shape the render engines
already understand:

- Ellipsoids: one icosphere per splat, stretched by the splat's three scales, turned by its rotation and
  colored and made see-through by its color and opacity. Closest to what the splats mean, but one mesh per splat.
- Points: a plain Blender point (a sphere) of the average size. Far lighter for the viewport, and fine for a preview.

The importer stores the per-splat data as point attributes: "Color" (RGB plus opacity as alpha), "_splat_scale" and
"_splat_euler". Inputs: Size (how many standard deviations the drawn shape reaches), Opacity (a multiplier on every
splat's alpha), Opacity Cutoff (hides fainter splats), Max Scale (hides splats wider than this many metres, 0 = off: the huge
background Gaussians trained splats often carry), Native (use Blender's splat renderer where it exists) and Ellipsoids
(the fallback's switch above).
"""
import bpy

from .effects import _Builder
from .point_cloud_nodes import _iface_id, _new_input, set_modifier_input

NODE_GROUP_NAME = "ROSBag Gaussian Splats"
MODIFIER_NAME = "ROSBag Gaussian Splats"
POINT_MATERIAL, ELLIPSOID_MATERIAL = "ROSBag Splat Points", "ROSBag Splat Ellipsoids"


def _ensure_material(name: str, attribute_type: str) -> bpy.types.Material:
    """Emissive material whose color and alpha come from the "Color" attribute (read from the instancer for ellipsoids)."""
    existing = bpy.data.materials.get(name)
    if existing is not None:
        return existing
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name, attr.attribute_type = "Color", attribute_type
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.new("ShaderNodeOutputMaterial")
    attr.location, bsdf.location, out.location = (-300, 0), (0, 0), (300, 0)
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Emission Strength"].default_value = 1.0
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(attr.outputs["Color"], bsdf.inputs["Emission Color"])
    links.new(attr.outputs["Alpha"], bsdf.inputs["Alpha"])
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.surface_render_method = "DITHERED"
    return mat


def native_supported() -> bool:
    """True when this Blender renders splats itself (5.3+): its attribute types include the 4-float one splats use."""
    return "FLOAT4" in bpy.types.GeometryNodeStoreNamedAttribute.bl_rna.properties["data_type"].enum_items.keys()


def _native_branch(b: _Builder, shown, raw_scale, euler_attr, size, opacity):
    """Writes "scale" and "rotation" for Blender's own splat renderer (the importer writes "radiance:base", the SH0 color + opacity).

    Geometry Nodes cannot write the fourth float of that attribute, so a fade (the effects' alpha factor, the Opacity input)
    shrinks the splat instead of making it see-through."""
    tree = b.tree
    fade = b.math("MULTIPLY", b.attr("_splat_fade", "FLOAT"), opacity, clamp=True)
    scale = b.vector("SCALE", raw_scale, b.math("MULTIPLY", b.math("DIVIDE", size, 2.0), b.math("SQRT", fade)))
    geo = b.store("scale", shown, scale, "FLOAT_VECTOR")
    euler = b.node("FunctionNodeEulerToRotation")
    tree.links.new(euler_attr, euler.inputs[0])
    return b.store("rotation", geo, euler.outputs[0], "QUATERNION")


def _build_node_group() -> bpy.types.GeometryNodeTree:
    tree = bpy.data.node_groups.new(NODE_GROUP_NAME, "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _new_input(tree, "Native", "NodeSocketBool", default=True)
    _new_input(tree, "Ellipsoids", "NodeSocketBool", default=True)
    _new_input(tree, "Size", "NodeSocketFloat", default=2.0, min_value=0.0)
    _new_input(tree, "Opacity", "NodeSocketFloat", default=1.0, min_value=0.0, max_value=1.0)
    _new_input(tree, "Opacity Cutoff", "NodeSocketFloat", default=0.0, min_value=0.0, max_value=1.0)
    _new_input(tree, "Max Scale", "NodeSocketFloat", default=0.15, min_value=0.0)
    b = _Builder(tree)
    gi, go = b.node("NodeGroupInput"), b.node("NodeGroupOutput")

    # opacity: scale the alpha of the stored color, then hide splats under the cutoff
    color = b.node("FunctionNodeSeparateColor")
    tree.links.new(b.attr("Color"), color.inputs[0])
    alpha = b.math("MULTIPLY", color.outputs["Alpha"], gi.outputs["Opacity"])
    combine = b.node("FunctionNodeCombineColor")
    for name, socket in zip(("Red", "Green", "Blue"), (color.outputs["Red"], color.outputs["Green"], color.outputs["Blue"])):
        tree.links.new(socket, combine.inputs[name])
    tree.links.new(alpha, combine.inputs["Alpha"])
    stored = b.store_color(gi.outputs["Geometry"], combine.outputs[0])
    delete = b.node("GeometryNodeDeleteGeometry", domain="POINT")
    tree.links.new(stored, delete.inputs["Geometry"])
    raw = b.attr("_splat_scale", "FLOAT_VECTOR")
    rx, ry, rz = b.xyz(raw)
    biggest = b.math("MAXIMUM", b.math("MAXIMUM", rx, ry), rz)
    too_big = b.math("MULTIPLY", b.math("GREATER_THAN", biggest, gi.outputs["Max Scale"]), b.math("GREATER_THAN", gi.outputs["Max Scale"], 0.0))
    hidden = b.math("ADD", b.math("LESS_THAN", alpha, gi.outputs["Opacity Cutoff"]), too_big, clamp=True)
    tree.links.new(hidden, delete.inputs["Selection"])
    shown = delete.outputs["Geometry"]

    scale = b.vector("SCALE", raw, gi.outputs["Size"])

    # points: one sphere per splat, as big as the average of its three scales
    sx, sy, sz = b.xyz(scale)
    mean = b.math("DIVIDE", b.math("ADD", b.math("ADD", sx, sy), sz), 3.0)
    points = b.set_radius(shown, mean)
    point_mat = b.node("GeometryNodeSetMaterial")
    point_mat.inputs["Material"].default_value = _ensure_material(POINT_MATERIAL, "GEOMETRY")
    tree.links.new(points, point_mat.inputs["Geometry"])

    # ellipsoids: an icosphere instanced on every splat, stretched and turned like the Gaussian
    ico = b.node("GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value, ico.inputs["Subdivisions"].default_value = 1.0, 1
    inst = b.node("GeometryNodeInstanceOnPoints")
    tree.links.new(shown, inst.inputs["Points"])
    tree.links.new(ico.outputs["Mesh"], inst.inputs["Instance"])
    euler = b.node("FunctionNodeEulerToRotation")
    tree.links.new(b.attr("_splat_euler", "FLOAT_VECTOR"), euler.inputs[0])
    tree.links.new(euler.outputs[0], inst.inputs["Rotation"])
    tree.links.new(scale, inst.inputs["Scale"])
    ellipsoid_mat = b.node("GeometryNodeSetMaterial")
    ellipsoid_mat.inputs["Material"].default_value = _ensure_material(ELLIPSOID_MATERIAL, "INSTANCER")
    tree.links.new(inst.outputs["Instances"], ellipsoid_mat.inputs["Geometry"])

    switch = b.node("GeometryNodeSwitch", input_type="GEOMETRY")
    tree.links.new(gi.outputs["Ellipsoids"], switch.inputs["Switch"])
    tree.links.new(point_mat.outputs["Geometry"], switch.inputs["False"])
    tree.links.new(ellipsoid_mat.outputs["Geometry"], switch.inputs["True"])
    fallback = switch.outputs[0]
    if native_supported():
        native = _native_branch(b, shown, raw, b.attr("_splat_euler", "FLOAT_VECTOR"), gi.outputs["Size"], gi.outputs["Opacity"])
        choose = b.node("GeometryNodeSwitch", input_type="GEOMETRY")
        tree.links.new(gi.outputs["Native"], choose.inputs["Switch"])
        tree.links.new(fallback, choose.inputs["False"])
        tree.links.new(native, choose.inputs["True"])
        fallback = choose.outputs[0]
    tree.links.new(fallback, go.inputs["Geometry"])
    return tree


def ensure_splat_modifier(obj: bpy.types.Object, ellipsoids: bool = True) -> bpy.types.NodesModifier:
    """Adds the splat modifier to `obj` (once), building the shared node group on first use."""
    existing = obj.modifiers.get(MODIFIER_NAME)
    if existing is not None:
        return existing
    tree = bpy.data.node_groups.get(NODE_GROUP_NAME) or _build_node_group()
    mod = obj.modifiers.new(MODIFIER_NAME, "NODES")
    mod.node_group = tree
    set_modifier_input(mod, _iface_id(tree, "Ellipsoids"), ellipsoids)
    return mod
