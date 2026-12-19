"""Ready-made Geometry Nodes effects for imported point clouds, grid maps and markers.

Each effect is a node group built on first use and added as one extra modifier after the importer's own. They all drive
themselves from the scene time and from where a point sits relative to the object origin (the sensor, for a lidar
cloud), read and write the shared "Color" attribute, and expose their settings as modifier inputs:

- Radar Pulse: a ring of light expands from the sensor, points glow as it passes and fade behind it.
- Ripple: a damped wave runs outward and lifts the points as it passes.
- Radar Sweep: a beam rotates around the sensor and leaves an afterglow, like a radar screen.
- Voxels: points snap to a grid and become cubes.
- Contour Lines: height lines drawn over the color, for elevation maps and terrain.
"""
import bpy

from . import materials
from .point_cloud_nodes import _iface_id, _new_input, set_modifier_input

EFFECTS = {
    "RADAR_PULSE": "Radar Pulse",
    "RIPPLE": "Ripple",
    "RADAR_SWEEP": "Radar Sweep",
    "VOXELS": "Voxels",
    "CONTOURS": "Contour Lines",
}
_PREFIX = "ROSBag Effect: "


class _Builder:
    """Just enough of a node-graph DSL to write the effects as formulas."""

    def __init__(self, tree: bpy.types.GeometryNodeTree) -> None:
        self.tree, self.nodes, self.links = tree, tree.nodes, tree.links
        self.x = 0

    def _put(self, node, value, socket) -> None:
        """Connects `value` (an output socket) to `socket`, or sets it as a constant."""
        if isinstance(value, bpy.types.NodeSocket):
            self.links.new(value, socket)
        elif value is not None:
            socket.default_value = value

    def node(self, idname: str, **props):
        node = self.nodes.new(idname)
        for key, value in props.items():
            setattr(node, key, value)
        self.x += 200
        node.location = (self.x % 2400, -(self.x // 2400) * 400)
        return node

    def math(self, op: str, a, b=None, c=None, clamp: bool = False):
        node = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, value in enumerate((a, b, c)):
            self._put(node, value, node.inputs[i])
        return node.outputs[0]

    def vector(self, op: str, a, b=None):
        node = self.node("ShaderNodeVectorMath", operation=op)
        self._put(node, a, node.inputs[0])
        self._put(node, b, node.inputs[1])
        return node.outputs["Value"] if op in ("LENGTH", "DOT_PRODUCT", "DISTANCE") else node.outputs["Vector"]

    def mix(self, fac, a, b):
        """Linear blend of two colors."""
        node = self.node("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
        self._put(node, fac, node.inputs[0])
        self._put(node, a, node.inputs[6])
        self._put(node, b, node.inputs[7])
        return node.outputs[2]

    def attr(self, name: str, data_type: str = "FLOAT_COLOR"):
        node = self.node("GeometryNodeInputNamedAttribute", data_type=data_type)
        node.inputs["Name"].default_value = name
        return node.outputs["Attribute"]

    def xyz(self, vec):
        node = self.node("ShaderNodeSeparateXYZ")
        self.links.new(vec, node.inputs[0])
        return node.outputs["X"], node.outputs["Y"], node.outputs["Z"]

    def combine(self, x, y, z):
        node = self.node("ShaderNodeCombineXYZ")
        for socket, value in zip(node.inputs, (x, y, z)):
            self._put(node, value, socket)
        return node.outputs[0]

    def store_color(self, geometry, color):
        node = self.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT_COLOR", domain="POINT")
        node.inputs["Name"].default_value = "Color"
        self.links.new(geometry, node.inputs["Geometry"])
        self.links.new(color, node.inputs["Value"])
        return node.outputs["Geometry"]

    def set_radius(self, geometry, radius):
        node = self.node("GeometryNodeSetPointRadius")
        self.links.new(geometry, node.inputs["Points"])
        self.links.new(radius, node.inputs["Radius"])
        return node.outputs["Points"]

    def set_position(self, geometry, offset):
        node = self.node("GeometryNodeSetPosition")
        self.links.new(geometry, node.inputs["Geometry"])
        self.links.new(offset, node.inputs["Offset"])
        return node.outputs["Geometry"]


def _new_tree(kind: str) -> tuple:
    tree = bpy.data.node_groups.new(_PREFIX + EFFECTS[kind], "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    b = _Builder(tree)
    group_in = b.node("NodeGroupInput")
    group_out = b.node("NodeGroupOutput")
    return tree, b, group_in, group_out


def _inputs(tree, group_in, spec: list) -> dict:
    """Adds the modifier inputs listed in `spec` ((name, socket type, default, min)) and returns their output sockets."""
    out = {}
    for name, socket_type, default, minimum in spec:
        _new_input(tree, name, socket_type, default=default, min_value=minimum)
        out[name] = group_in.outputs[name]
    return out


def _shared(b: _Builder, group_in):
    """Scene time in seconds, the distance of every point from the origin, and its position and color."""
    t = b.node("GeometryNodeInputSceneTime").outputs["Seconds"]
    pos = b.node("GeometryNodeInputPosition").outputs[0]
    return t, pos, b.vector("LENGTH", pos), b.attr("Color")


def _build_radar_pulse():
    tree, b, gi, go = _new_tree("RADAR_PULSE")
    p = _inputs(tree, gi, [("Speed", "NodeSocketFloat", 4.0, 0.0), ("Period", "NodeSocketFloat", 2.5, 0.1),
                           ("Width", "NodeSocketFloat", 0.4, 0.01), ("Trail", "NodeSocketFloat", 2.0, 0.01),
                           ("Glow Color", "NodeSocketColor", (0.55, 0.95, 1.0, 1.0), None),
                           ("Dim", "NodeSocketFloat", 0.3, 0.0), ("Size Boost", "NodeSocketFloat", 2.5, 0.0)])
    t, pos, dist, color = _shared(b, gi)
    radius = b.math("MULTIPLY", p["Speed"], b.math("FLOORED_MODULO", t, p["Period"]))
    behind = b.math("SUBTRACT", radius, dist)  # > 0 where the ring has already passed
    ring = b.math("EXPONENT", b.math("MULTIPLY", b.math("MULTIPLY", b.math("DIVIDE", behind, p["Width"]), b.math("DIVIDE", behind, p["Width"])), -1.0))
    trail = b.math("MULTIPLY", b.math("GREATER_THAN", behind, 0.0), b.math("MULTIPLY", b.math("EXPONENT", b.math("MULTIPLY", b.math("DIVIDE", behind, p["Trail"]), -1.0)), 0.5))
    glow = b.math("ADD", ring, trail, clamp=True)
    dimmed = b.mix(b.math("SUBTRACT", 1.0, p["Dim"]), color, (0, 0, 0, 1))
    out_color = b.mix(glow, dimmed, p["Glow Color"])
    geo = b.store_color(gi.outputs["Geometry"], out_color)
    base = b.node("GeometryNodeInputRadius").outputs[0]
    geo = b.set_radius(geo, b.math("MULTIPLY", base, b.math("ADD", 1.0, b.math("MULTIPLY", ring, p["Size Boost"]))))
    tree.links.new(geo, go.inputs["Geometry"])
    return tree


def _build_ripple():
    tree, b, gi, go = _new_tree("RIPPLE")
    p = _inputs(tree, gi, [("Amplitude", "NodeSocketFloat", 0.25, 0.0), ("Wavelength", "NodeSocketFloat", 2.0, 0.05),
                           ("Speed", "NodeSocketFloat", 2.5, 0.0), ("Decay", "NodeSocketFloat", 8.0, 0.1),
                           ("Highlight", "NodeSocketFloat", 0.5, 0.0)])
    t, pos, dist, color = _shared(b, gi)
    phase = b.math("MULTIPLY", b.math("DIVIDE", b.math("SUBTRACT", dist, b.math("MULTIPLY", p["Speed"], t)), p["Wavelength"]), 6.2831853)
    fade = b.math("EXPONENT", b.math("MULTIPLY", b.math("DIVIDE", dist, p["Decay"]), -1.0))
    wave = b.math("MULTIPLY", b.math("SINE", phase), b.math("MULTIPLY", p["Amplitude"], fade))
    lift = b.math("MULTIPLY", b.math("MAXIMUM", b.math("SINE", phase), 0.0), b.math("MULTIPLY", p["Highlight"], fade))
    out_color = b.mix(b.math("MINIMUM", lift, 1.0), color, (1, 1, 1, 1))
    geo = b.store_color(b.set_position(gi.outputs["Geometry"], b.combine(0.0, 0.0, wave)), out_color)
    tree.links.new(geo, go.inputs["Geometry"])
    return tree


def _build_radar_sweep():
    tree, b, gi, go = _new_tree("RADAR_SWEEP")
    p = _inputs(tree, gi, [("Rate", "NodeSocketFloat", 0.4, 0.0), ("Afterglow", "NodeSocketFloat", 4.0, 0.1),
                           ("Glow Color", "NodeSocketColor", (0.45, 1.0, 0.6, 1.0), None), ("Dim", "NodeSocketFloat", 0.12, 0.0)])
    t, pos, dist, color = _shared(b, gi)
    x, y, _z = b.xyz(pos)
    turns = b.math("DIVIDE", b.math("ARCTAN2", y, x), 6.2831853)
    age = b.math("FRACT", b.math("SUBTRACT", b.math("MULTIPLY", p["Rate"], t), turns))  # 0 right behind the beam
    glow = b.math("EXPONENT", b.math("MULTIPLY", b.math("MULTIPLY", age, p["Afterglow"]), -1.0))
    dimmed = b.mix(b.math("SUBTRACT", 1.0, p["Dim"]), color, (0, 0, 0, 1))
    geo = b.store_color(gi.outputs["Geometry"], b.mix(glow, dimmed, p["Glow Color"]))
    base = b.node("GeometryNodeInputRadius").outputs[0]
    geo = b.set_radius(geo, b.math("MULTIPLY", base, b.math("ADD", 0.6, glow)))
    tree.links.new(geo, go.inputs["Geometry"])
    return tree


def _build_voxels():
    tree, b, gi, go = _new_tree("VOXELS")
    p = _inputs(tree, gi, [("Voxel Size", "NodeSocketFloat", 0.15, 0.01), ("Fill", "NodeSocketFloat", 0.92, 0.1)])
    pos = b.node("GeometryNodeInputPosition").outputs[0]
    snapped = b.vector("SNAP", pos, b.combine(p["Voxel Size"], p["Voxel Size"], p["Voxel Size"]))
    geo = b.set_position(gi.outputs["Geometry"], b.vector("SUBTRACT", snapped, pos))
    merge = b.node("GeometryNodeMergeByDistance")
    merge.inputs["Distance"].default_value = 0.001
    tree.links.new(geo, merge.inputs["Geometry"])
    cube = b.node("GeometryNodeMeshCube")
    side = b.math("MULTIPLY", p["Voxel Size"], p["Fill"])
    tree.links.new(b.combine(side, side, side), cube.inputs["Size"])
    inst = b.node("GeometryNodeInstanceOnPoints")
    tree.links.new(merge.outputs["Geometry"], inst.inputs["Points"])
    tree.links.new(cube.outputs["Mesh"], inst.inputs["Instance"])
    real = b.node("GeometryNodeRealizeInstances")
    tree.links.new(inst.outputs["Instances"], real.inputs["Geometry"])
    mat = b.node("GeometryNodeSetMaterial")
    mat.inputs["Material"].default_value = materials.ensure_point_cloud_material()
    tree.links.new(real.outputs["Geometry"], mat.inputs["Geometry"])
    tree.links.new(mat.outputs["Geometry"], go.inputs["Geometry"])
    return tree


def _build_contours():
    tree, b, gi, go = _new_tree("CONTOURS")
    p = _inputs(tree, gi, [("Spacing", "NodeSocketFloat", 0.1, 0.005), ("Line Width", "NodeSocketFloat", 0.12, 0.0),
                           ("Line Color", "NodeSocketColor", (0.04, 0.05, 0.07, 1.0), None)])
    pos = b.node("GeometryNodeInputPosition").outputs[0]
    _x, _y, z = b.xyz(pos)
    cell = b.math("FRACT", b.math("DIVIDE", z, p["Spacing"]))
    line = b.math("LESS_THAN", cell, p["Line Width"])
    geo = b.store_color(gi.outputs["Geometry"], b.mix(line, b.attr("Color"), p["Line Color"]))
    tree.links.new(geo, go.inputs["Geometry"])
    return tree


_BUILDERS = {"RADAR_PULSE": _build_radar_pulse, "RIPPLE": _build_ripple, "RADAR_SWEEP": _build_radar_sweep,
             "VOXELS": _build_voxels, "CONTOURS": _build_contours}


def add_effect(obj: bpy.types.Object, kind: str) -> bpy.types.NodesModifier:
    """Adds effect `kind` to `obj` after its existing modifiers, or returns the one already there."""
    name = EFFECTS[kind]
    existing = obj.modifiers.get(name)
    if existing is not None:
        return existing
    tree = bpy.data.node_groups.get(_PREFIX + name) or _BUILDERS[kind]()
    mod = obj.modifiers.new(name, "NODES")
    mod.node_group = tree
    return mod


def set_effect_input(mod: bpy.types.NodesModifier, name: str, value) -> None:
    """Sets one input of an effect modifier by its name."""
    set_modifier_input(mod, _iface_id(mod.node_group, name), value)


class ROSBAG_OT_add_effect(bpy.types.Operator):
    """Add a point cloud effect to the selected objects"""
    bl_idname = "rosbag.add_effect"
    bl_label = "Add Effect"
    bl_options = {"UNDO"}

    kind: bpy.props.EnumProperty(items=[(k, v, "") for k, v in EFFECTS.items()])
    remove: bpy.props.BoolProperty(default=False, options={"HIDDEN"})

    def execute(self, context):
        targets = [o for o in context.selected_objects if o.type in {"POINTCLOUD", "MESH"}]
        if not targets:
            self.report({"WARNING"}, "Select an imported point cloud, grid map or marker object")
            return {"CANCELLED"}
        for obj in targets:
            if self.remove:
                mod = obj.modifiers.get(EFFECTS[self.kind])
                if mod is not None:
                    obj.modifiers.remove(mod)
            else:
                add_effect(obj, self.kind)
        return {"FINISHED"}


class ROSBAG_PT_effects(bpy.types.Panel):
    bl_label = "ROS Bag Effects"
    bl_idname = "ROSBAG_PT_effects"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "ROS Bag"

    def draw(self, context):
        col = self.layout.column(align=True)
        for kind, label in EFFECTS.items():
            row = col.row(align=True)
            row.operator(ROSBAG_OT_add_effect.bl_idname, text=label).kind = kind
            op = row.operator(ROSBAG_OT_add_effect.bl_idname, text="", icon="X")
            op.kind, op.remove = kind, True
        self.layout.label(text="Applies to the selected objects")


CLASSES = (ROSBAG_OT_add_effect, ROSBAG_PT_effects)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
