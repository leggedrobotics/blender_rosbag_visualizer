"""Camera-based looks, added from the ROS Bag sidebar tab:

- Camera Color: the lidar (or any point cloud) takes its color from a camera feed, by projecting every point into the
  camera image with the pinhole intrinsics; points outside the picture keep their own color.
- Camera Frustum: glowing edges from the camera to the corners of its feed plane.
- Scanlines: a retro monitor look (scanlines, vignette, a bright band sweeping down) on the feed's render plane.
"""
import math

import bpy
from bpy.app.handlers import persistent

from .effects import _Builder, _PREFIX, _new_tree
from .frame_bracket import bracket
from .image_planes import _image_size
from .point_cloud_nodes import _iface_id, _new_input, set_modifier_input
from .trails import _trail_material

COLOR_MOD = "Camera Color"
FEED_KEY = "rosbag_camera_feed"


def _feeds(context=None) -> list:
    return [o for o in bpy.data.objects if o.type == "EMPTY" and "rosbag_files" in o]


def _feed_items(self, context):
    return [(o.name, o.name, "") for o in _feeds()] or [("", "No camera feeds imported", "")]


def feed_focal_px(feed: bpy.types.Object) -> tuple[float, float, float]:
    """(fx, width px, height px) recovered from how the feed plane was sized (see image_planes.place_in_front)."""
    width, height = _image_size(feed.data, feed)
    plane_width = feed.empty_display_size * width / max(width, height)
    return feed.location.z * width / plane_width, float(width), float(height)


def _build_camera_color():
    tree, b, gi, go = _new_tree("RADAR_PULSE")  # name replaced below
    tree.name = _PREFIX + COLOR_MOD
    for name, typ, default in (("Camera", "NodeSocketObject", None), ("Image", "NodeSocketImage", None),
                               ("Focal", "NodeSocketFloat", 500.0), ("Width", "NodeSocketFloat", 640.0),
                               ("Height", "NodeSocketFloat", 480.0), ("Frame", "NodeSocketFloat", 1.0),
                               ("Strength", "NodeSocketFloat", 1.0)):
        _new_input(tree, name, typ, default=default)
    p = {n: gi.outputs[n] for n in ("Camera", "Image", "Focal", "Width", "Height", "Frame", "Strength")}
    cam = b.node("GeometryNodeObjectInfo"); tree.links.new(p["Camera"], cam.inputs["Object"])
    me = b.node("GeometryNodeObjectInfo"); tree.links.new(b.node("GeometryNodeSelfObject").outputs[0], me.inputs["Object"])
    inv = b.node("FunctionNodeInvertMatrix"); tree.links.new(cam.outputs["Transform"], inv.inputs[0])
    mul = b.node("FunctionNodeMatrixMultiply"); tree.links.new(inv.outputs[0], mul.inputs[0]); tree.links.new(me.outputs["Transform"], mul.inputs[1])
    pc = b.node("FunctionNodeTransformPoint"); tree.links.new(b.node("GeometryNodeInputPosition").outputs[0], pc.inputs["Vector"]); tree.links.new(mul.outputs[0], pc.inputs["Transform"])
    x, y, z = b.xyz(pc.outputs[0])
    zs = b.math("MAXIMUM", z, 1e-3)
    u = b.math("ADD", b.math("DIVIDE", b.math("MULTIPLY", p["Focal"], x), zs), b.math("MULTIPLY", p["Width"], 0.5))
    v = b.math("ADD", b.math("DIVIDE", b.math("MULTIPLY", p["Focal"], y), zs), b.math("MULTIPLY", p["Height"], 0.5))
    un = b.math("DIVIDE", u, p["Width"])
    vn = b.math("SUBTRACT", 1.0, b.math("DIVIDE", v, p["Height"]))  # image rows run bottom-up
    inside = b.math("MULTIPLY", b.math("MULTIPLY", b.math("GREATER_THAN", z, 0.1), b.math("MULTIPLY", b.math("GREATER_THAN", un, 0.0), b.math("LESS_THAN", un, 1.0))),
                    b.math("MULTIPLY", b.math("GREATER_THAN", vn, 0.0), b.math("LESS_THAN", vn, 1.0)))
    tex = b.node("GeometryNodeImageTexture", interpolation="Linear", extension="CLIP") if False else b.node("GeometryNodeImageTexture")
    tree.links.new(p["Image"], tex.inputs["Image"]); tree.links.new(b.combine(un, vn, 0.0), tex.inputs["Vector"]); tree.links.new(p["Frame"], tex.inputs["Frame"])
    color = b.mix(b.math("MULTIPLY", inside, p["Strength"]), b.attr("Color"), tex.outputs["Color"])
    tree.links.new(b.store_color(gi.outputs["Geometry"], color), go.inputs["Geometry"])
    return tree


def add_camera_color(cloud: bpy.types.Object, feed: bpy.types.Object) -> bpy.types.NodesModifier:
    """Colors `cloud` from `feed` (an Image Empty parented to its camera's optical frame)."""
    mod = cloud.modifiers.get(COLOR_MOD) or cloud.modifiers.new(COLOR_MOD, "NODES")
    mod.node_group = bpy.data.node_groups.get(_PREFIX + COLOR_MOD) or _build_camera_color()
    fx, width, height = feed_focal_px(feed)
    for name, value in (("Camera", feed.parent), ("Image", feed.data), ("Focal", fx), ("Width", width), ("Height", height)):
        set_modifier_input(mod, _iface_id(mod.node_group, name), value)
    cloud[FEED_KEY] = feed.name
    update_camera_frames(bpy.context.scene)
    return mod


@persistent
def update_camera_frames(scene: bpy.types.Scene) -> None:
    """Moves each Camera Color modifier to the file of its feed that matches the current frame."""
    for obj in scene.objects:
        feed = bpy.data.objects.get(obj.get(FEED_KEY, ""))
        mod = obj.modifiers.get(COLOR_MOD)
        if feed is None or mod is None or "rosbag_frames" not in feed:
            continue
        idx, _ = bracket(list(feed["rosbag_frames"]), scene.frame_current)
        set_modifier_input(mod, _iface_id(mod.node_group, "Frame"), float(idx + 1))


def add_frustum(feed: bpy.types.Object, radius: float = 0.012) -> bpy.types.Object:
    """Glowing edges from the camera origin to the four corners of the feed plane, plus the plane outline."""
    fx, width, height = feed_focal_px(feed)
    d = feed.location.z
    hw, hh = d * width / fx / 2, d * height / fx / 2
    corners = [(-hw, -hh, d), (hw, -hh, d), (hw, hh, d), (-hw, hh, d)]
    curve = bpy.data.curves.new(f"{feed.name}_frustum", "CURVE")
    curve.dimensions, curve.bevel_depth = "3D", radius
    curve.materials.append(_trail_material((0.5, 0.9, 1.0, 1.0), 4.0))
    segments = [((0, 0, 0), c) for c in corners] + [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    for a, c in segments:
        spline = curve.splines.new("POLY")
        spline.points.add(1)
        spline.points[0].co, spline.points[1].co = (*a, 1.0), (*c, 1.0)
    obj = bpy.data.objects.new(curve.name, curve)
    (feed.users_collection[0] if feed.users_collection else bpy.context.scene.collection).objects.link(obj)
    obj.parent = feed.parent
    return obj


def add_scanlines(feed: bpy.types.Object, lines: float = 240.0) -> None:
    """Scanline, vignette and sweeping-band look on the feed's render window."""
    for child in feed.children:
        for slot in child.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None or mat.node_tree.nodes.get("feed") is None or mat.node_tree.nodes.get("scanlines"):
                continue
            nodes, links = mat.node_tree.nodes, mat.node_tree.links
            emission = next(n for n in nodes if n.type == "EMISSION")
            tex = nodes["feed"]
            uv = nodes.new("ShaderNodeTexCoord")
            sep = nodes.new("ShaderNodeSeparateXYZ"); links.new(uv.outputs["UV"], sep.inputs[0])
            sine = nodes.new("ShaderNodeMath"); sine.operation = "SINE"
            mul = nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = lines * math.pi * 2
            links.new(sep.outputs["Y"], mul.inputs[0]); links.new(mul.outputs[0], sine.inputs[0])
            line = nodes.new("ShaderNodeMath"); line.operation = "MULTIPLY_ADD"; line.name = "scanlines"
            line.inputs[1].default_value, line.inputs[2].default_value = 0.12, 0.88
            links.new(sine.outputs[0], line.inputs[0])
            frame = nodes.new("ShaderNodeValue"); frame.name = "frame_value"
            driver = frame.outputs[0].driver_add("default_value").driver
            driver.expression = "frame"
            band_pos = nodes.new("ShaderNodeMath"); band_pos.operation = "PINGPONG"; band_pos.inputs[1].default_value = 1.0
            scale = nodes.new("ShaderNodeMath"); scale.operation = "MULTIPLY"; scale.inputs[1].default_value = 0.02
            links.new(frame.outputs[0], scale.inputs[0]); links.new(scale.outputs[0], band_pos.inputs[0])
            dist = nodes.new("ShaderNodeMath"); dist.operation = "SUBTRACT"
            links.new(sep.outputs["Y"], dist.inputs[0]); links.new(band_pos.outputs[0], dist.inputs[1])
            ab = nodes.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; links.new(dist.outputs[0], ab.inputs[0])
            band = nodes.new("ShaderNodeMath"); band.operation = "SUBTRACT"; band.inputs[0].default_value = 1.0
            sc2 = nodes.new("ShaderNodeMath"); sc2.operation = "MULTIPLY"; sc2.inputs[1].default_value = 8.0; links.new(ab.outputs[0], sc2.inputs[0])
            links.new(sc2.outputs[0], band.inputs[1])
            band_c = nodes.new("ShaderNodeMath"); band_c.operation = "MAXIMUM"; band_c.inputs[1].default_value = 0.0; links.new(band.outputs[0], band_c.inputs[0])
            vig_x = nodes.new("ShaderNodeVectorMath"); vig_x.operation = "DISTANCE"; vig_x.inputs[1].default_value = (0.5, 0.5, 0.0); links.new(uv.outputs["UV"], vig_x.inputs[0])
            vig = nodes.new("ShaderNodeMath"); vig.operation = "MULTIPLY_ADD"; vig.inputs[1].default_value = -0.9; vig.inputs[2].default_value = 1.1
            links.new(vig_x.outputs["Value"], vig.inputs[0])
            tint = nodes.new("ShaderNodeMix"); tint.data_type = "RGBA"; tint.blend_type = "MULTIPLY"; tint.inputs[0].default_value = 1.0
            links.new(tex.outputs["Color"], tint.inputs[6]); 
            lm = nodes.new("ShaderNodeMath"); lm.operation = "MULTIPLY"; links.new(line.outputs[0], lm.inputs[0]); links.new(vig.outputs[0], lm.inputs[1])
            glow = nodes.new("ShaderNodeMath"); glow.operation = "MULTIPLY_ADD"; glow.inputs[1].default_value = 0.6; links.new(band_c.outputs[0], glow.inputs[0]); links.new(lm.outputs[0], glow.inputs[2])
            gcol = nodes.new("ShaderNodeCombineColor")
            for i in range(3):
                links.new(glow.outputs[0], gcol.inputs[i])
            links.new(gcol.outputs[0], tint.inputs[7])
            links.new(tint.outputs[2], emission.inputs["Color"])


class _FeedOperator:
    bl_options = {"UNDO"}
    feed: bpy.props.EnumProperty(name="Feed", items=_feed_items)


class ROSBAG_OT_camera_color(_FeedOperator, bpy.types.Operator):
    """Color the selected point clouds from a camera feed"""
    bl_idname = "rosbag.camera_color"
    bl_label = "Camera Color"

    def execute(self, context):
        feed = bpy.data.objects.get(self.feed)
        clouds = [o for o in context.selected_objects if o.type == "POINTCLOUD"]
        if feed is None or feed.parent is None or not clouds:
            self.report({"WARNING"}, "Select a point cloud and pick a camera feed that is attached to a camera frame")
            return {"CANCELLED"}
        for cloud in clouds:
            add_camera_color(cloud, feed)
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class ROSBAG_OT_frustum(_FeedOperator, bpy.types.Operator):
    """Draw the camera's view frustum out to its feed plane"""
    bl_idname = "rosbag.camera_frustum"
    bl_label = "Camera Frustum"

    def execute(self, context):
        feed = bpy.data.objects.get(self.feed)
        if feed is None or feed.parent is None:
            return {"CANCELLED"}
        add_frustum(feed)
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class ROSBAG_OT_scanlines(_FeedOperator, bpy.types.Operator):
    """Give a camera feed's render plane a scanline monitor look"""
    bl_idname = "rosbag.camera_scanlines"
    bl_label = "Scanlines"

    def execute(self, context):
        feed = bpy.data.objects.get(self.feed)
        if feed is None:
            return {"CANCELLED"}
        add_scanlines(feed)
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)


class ROSBAG_PT_camera(bpy.types.Panel):
    bl_label = "ROS Bag Camera"
    bl_idname = "ROSBAG_PT_camera"
    bl_space_type, bl_region_type, bl_category = "VIEW_3D", "UI", "ROS Bag"

    def draw(self, context):
        col = self.layout.column(align=True)
        col.operator(ROSBAG_OT_camera_color.bl_idname, text="Color Points From Camera")
        col.operator(ROSBAG_OT_frustum.bl_idname, text="Camera Frustum")
        col.operator(ROSBAG_OT_scanlines.bl_idname, text="Scanlines Look")
        col.operator("rosbag.add_trail", text="Motion Trail")


CLASSES = (ROSBAG_OT_camera_color, ROSBAG_OT_frustum, ROSBAG_OT_scanlines, ROSBAG_PT_camera)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    if update_camera_frames not in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.append(update_camera_frames)


def unregister() -> None:
    if update_camera_frames in bpy.app.handlers.frame_change_pre:
        bpy.app.handlers.frame_change_pre.remove(update_camera_frames)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
