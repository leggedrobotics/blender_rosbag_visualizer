# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""IMPORT_OT_rosbag: the main import operator.

Standard Blender ImportHelper pattern: invoke() opens a file browser, draw() renders
a per-topic checklist (populated by scanning the chosen bag on each filepath change),
execute() runs the actual import once the user confirms.
"""
import logging
import time
from pathlib import Path

import bpy
from bpy_extras.io_utils import ImportHelper

from . import (grid_map_cache, image_planes, gaussian_splat_cache, import_gaussian_splats, import_grid_map, import_images, import_joint_fk, import_markers, import_occupancy,
               import_point_clouds, import_robot, joint_cache, occupancy_cache, range_cache, signal_cache, trails, urdf_fk,
               marker_cache,
               materials, point_cloud_cache)
from .bag_reader import BagReader
from .gaussian_splat_decode import is_splat_cloud
from .properties import DEFAULT_OFF, RosbagTopicEntry, default_kind_for
from .tf_tree import TFTree
from .time_alignment import TimeAlignment
from .ui_list import ROSBAG_UL_topics

logger = logging.getLogger(__name__)


def _scan_topics(operator: "IMPORT_OT_rosbag", bag_path: Path) -> None:
    operator.topics.clear()
    try:
        reader = BagReader(bag_path)
        topics = reader.topics()
    except Exception as e:
        logger.warning("Could not scan topics from %s: %s", bag_path, e)
        return
    for name, info in sorted(topics.items()):
        entry = operator.topics.add()
        entry.name = name
        entry.msgtype = info.msgtype
        entry.count = info.count
        entry.kind = default_kind_for(info.msgtype, info.name)
        entry.selected = entry.kind != "SKIP" and info.msgtype not in DEFAULT_OFF
        if operator.detect_splats and entry.kind == "POINTCLOUD" and _carries_splats(reader, name):
            entry.kind = "SPLAT"


def _carries_splats(reader: BagReader, topic: str) -> bool:
    """True when the first message of a PointCloud2 topic has Gaussian splat fields (a cheap peek, not a full read)."""
    msg = reader.first_message(topic)
    return msg is not None and is_splat_cloud(f.name for f in msg.fields)


def _on_filepath_update(operator: "IMPORT_OT_rosbag", context: bpy.types.Context) -> None:
    path = Path(operator.filepath)
    if path.exists() and path.is_file():
        _scan_topics(operator, path)


class _Progress:
    """Status bar progress for a blocking import: a bar plus the current topic, redrawn a few times a second so Blender
    does not look frozen. Does nothing without a window (scripts, background mode)."""

    def __init__(self, context: bpy.types.Context) -> None:
        self.wm, self.workspace = context.window_manager, getattr(context, "workspace", None)
        self.enabled = not bpy.app.background
        self.total, self.done, self.label, self.last_draw = 1, 0, "", 0.0

    def start(self, total_messages: int) -> None:
        self.total = max(1, total_messages)
        if self.enabled:
            self.wm.progress_begin(0, 1000)

    def stage(self, label: str) -> None:
        self.label = label
        self._draw(force=True)

    def tick(self) -> None:
        self.done += 1
        if self.done % 32 == 0:
            self._draw()

    def _draw(self, force: bool = False) -> None:
        now = time.monotonic()
        if not self.enabled or (not force and now - self.last_draw < 0.15):
            return
        self.last_draw = now
        fraction = min(0.999, self.done / self.total)
        self.wm.progress_update(int(fraction * 1000))
        if self.workspace is not None:
            filled = int(fraction * 20)
            self.workspace.status_text_set(f"Importing rosbag  {chr(9608) * filled}{chr(9617) * (20 - filled)}  {fraction * 100:.0f}%   {self.label}")
        try:
            bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)  # lets the status bar repaint during a blocking operator
        except RuntimeError:
            pass

    def end(self) -> None:
        if not self.enabled:
            return
        self.wm.progress_end()
        if self.workspace is not None:
            self.workspace.status_text_set(None)


class IMPORT_OT_rosbag(bpy.types.Operator, ImportHelper):
    """Import point clouds, TF motion, and image sequences from a ROS bag"""
    bl_idname = "import_scene.rosbag"
    bl_label = "Import ROS Bag"
    bl_options = {"UNDO"}

    filename_ext = ".bag"
    filter_glob: bpy.props.StringProperty(default="*.bag;*.db3;*.mcap", options={"HIDDEN"})
    filepath: bpy.props.StringProperty(subtype="FILE_PATH", update=_on_filepath_update)

    fps: bpy.props.FloatProperty(
        name="FPS", default=30.0, min=1.0,
        description="Blender frame rate used to convert bag timestamps to frame numbers",
    )
    point_stride: bpy.props.IntProperty(
        name="Point Cloud Stride", default=1, min=1,
        description="Import every Nth point-cloud message",
    )
    max_points_per_scan: bpy.props.IntProperty(
        name="Max Points/Scan", default=200000, min=0,
        description="Decimate each point cloud message to roughly this many points (0 = no limit)",
    )
    image_stride: bpy.props.IntProperty(
        name="Image Stride", default=1, min=1,
        description="Import every Nth image message",
    )
    depth_hfov: bpy.props.FloatProperty(
        name="Depth FOV", description="Horizontal field of view (degrees) assumed for depth images without a CameraInfo",
        default=90.0, min=10.0, max=179.0)
    image_distance: bpy.props.FloatProperty(
        name="Image Distance", default=0.4, min=0.01, unit="LENGTH",
        description="How far in front of its camera frame each image feed is shown",
    )
    render_feeds: bpy.props.BoolProperty(
        name="Render Camera Feeds", default=True,
        description="Add a textured plane in front of each camera so the feeds appear in renders (Image Empties "
                    "only draw in the 3D viewport)",
    )
    robot_model: bpy.props.StringProperty(
        name="Robot Model", subtype="FILE_PATH", default="",
        description="Optional USD or glTF robot whose link names are TF frames; its meshes follow the bag's TF",
    )
    grid_map_stride: bpy.props.IntProperty(
        name="Grid Map Stride", default=1, min=1,
        description="Import every Nth grid map message",
    )
    urdf_file: bpy.props.StringProperty(
        name="URDF", subtype="FILE_PATH", default="",
        description="URDF for Joint States topics (default: the bag's /robot_description topic)",
    )
    show_advanced: bpy.props.BoolProperty(name="Advanced", default=False, description="Show niche import options")
    detect_splats: bpy.props.BoolProperty(
        name="Detect Gaussian Splats", default=False, update=_on_filepath_update,
        description="Look inside PointCloud2 topics and import the ones that hold 3D Gaussian splats (x y z, scale_0-2, "
                    "rot_0-3, opacity, f_dc_0-2) as splats instead of plain points. Reads each topic's first message",
    )
    splat_ellipsoids: bpy.props.BoolProperty(
        name="Splats as Ellipsoids", default=True,
        description="Draw every splat as a stretched, rotated ellipsoid (off: a plain point of the average size, much lighter)",
    )
    splat_stride: bpy.props.IntProperty(
        name="Splat Stride", default=5, min=1,
        description="Import every Nth splat message (maps can be a million splats per message)",
    )
    splat_max: bpy.props.IntProperty(
        name="Max Splats/Message", default=200000, min=0,
        description="Thin each splat message to roughly this many splats (0 = all). The same splats stay in a growing map",
    )
    splat_min_opacity: bpy.props.FloatProperty(
        name="Min Splat Opacity", default=0.05, min=0.0, max=1.0,
        description="Drop splats more transparent than this when importing",
    )
    topic_filter: bpy.props.StringProperty(
        name="Topics", default="", options={"HIDDEN"},
        description="Comma-separated topic names to import instead of the checklist (for scripts)",
    )
    topics: bpy.props.CollectionProperty(type=RosbagTopicEntry)
    topics_active_index: bpy.props.IntProperty()

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.prop(self, "fps")
        col = layout.column(align=True)
        col.prop(self, "point_stride")
        col.prop(self, "max_points_per_scan")
        col.prop(self, "image_stride")
        col.prop(self, "image_distance")
        col.prop(self, "depth_hfov")
        col.prop(self, "render_feeds")
        col.prop(self, "grid_map_stride")
        col.prop(self, "robot_model")
        col.prop(self, "urdf_file")

        layout.prop(self, "show_advanced", icon="TRIA_DOWN" if self.show_advanced else "TRIA_RIGHT", emboss=False)
        if self.show_advanced:
            box = layout.box()
            box.label(text="Gaussian splats (PointCloud2)")
            box.prop(self, "detect_splats")
            col = box.column(align=True)
            col.prop(self, "splat_ellipsoids")
            col.prop(self, "splat_stride")
            col.prop(self, "splat_max")
            col.prop(self, "splat_min_opacity")

        layout.label(text="Topics:")
        if not self.topics:
            layout.label(text="(choose a bag file to see its topics)", icon="INFO")
            return
        layout.template_list("ROSBAG_UL_topics", "", self, "topics",
                              self, "topics_active_index", rows=min(8, len(self.topics)))

    def execute(self, context: bpy.types.Context) -> set:
        progress = _Progress(context)
        try:
            return self._execute(context, progress)
        finally:
            progress.end()

    def _execute(self, context: bpy.types.Context, progress: "_Progress") -> set:
        bag_path = Path(self.filepath)
        if not bag_path.exists():
            self.report({"ERROR"}, f"{bag_path} does not exist")
            return {"CANCELLED"}
        if not self.topics:
            _scan_topics(self, bag_path)

        if self.topic_filter:
            wanted = {name.strip() for name in self.topic_filter.split(",")}
            for t in self.topics:
                t.selected = t.name in wanted
        selected = [t for t in self.topics if t.selected and t.kind != "SKIP"]
        if not selected:
            self.report({"ERROR"}, "No topics selected for import")
            return {"CANCELLED"}

        reader = BagReader(bag_path)
        selected_names = [t.name for t in selected]
        counts = {name: info.count for name, info in reader.topics().items()}
        progress.start(sum(counts.get(n, 0) for n in selected_names + ["/tf", "/tf_static"]))
        reader.on_message = progress.tick
        try:
            start_time_ns = reader.start_time_ns(selected_names)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        align = TimeAlignment.starting_at_zero(start_time_ns, fps=self.fps)
        end_time_ns = reader.end_time_ns(selected_names)
        context.scene.frame_start = 0
        context.scene.frame_end = max(1, align.frame_of(end_time_ns))
        context.scene.render.fps = round(self.fps)

        collection = bpy.data.collections.new(bag_path.stem)
        context.scene.collection.children.link(collection)

        progress.stage("TF tree")
        tf_tree = TFTree.from_bag(reader)
        empties = import_point_clouds.create_tf_empties(tf_tree, align, collection)
        self.report({"INFO"}, f"Created {len(empties)} TF empties")

        tf_roots = _tf_roots(tf_tree)
        progress.stage("joint states")
        joint_caches = self._import_joint_states(selected, reader, align, empties, collection, bag_path.parent / f"{bag_path.stem}_frames", tf_roots)

        if self.robot_model:
            progress.stage("robot model")
            frame_range = (context.scene.frame_start, context.scene.frame_end)
            followed = import_robot.attach_robot(Path(bpy.path.abspath(self.robot_model)), empties, collection)
            context.scene.frame_start, context.scene.frame_end = frame_range  # the USD import resets the range to its own (0 to 0)
            self.report({"INFO"}, f"Robot model: {followed} meshes follow TF")

        max_points = self.max_points_per_scan or None
        frames_dir = bag_path.parent / f"{bag_path.stem}_frames"
        point_cloud_material = None
        grid_map_material = None
        marker_material = None

        for topic in selected:
            progress.stage(topic.name)
            if topic.kind == "POINTCLOUD":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                cache = point_cloud_cache.cache_point_cloud_topic(
                    reader, topic.name, cache_dir, align,
                    max_points_per_scan=max_points, stride=self.point_stride,
                )
                if point_cloud_material is None:
                    point_cloud_material = materials.ensure_point_cloud_material()
                import_point_clouds.create_animated_point_cloud(
                    topic.name, cache, empties, collection, point_cloud_material,
                )
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} point cloud scans (animated)")
            elif topic.kind == "SPLAT":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                try:
                    cache = gaussian_splat_cache.cache_splat_topic(
                        reader, topic.name, cache_dir, align, max_splats=self.splat_max,
                        min_opacity=self.splat_min_opacity, stride=self.splat_stride)
                except ValueError as e:
                    self.report({"WARNING"}, str(e))
                    continue
                cache.frame_id = _resolve_frame(cache.frame_id, empties, tf_roots)
                import_gaussian_splats.create_animated_splats(topic.name, cache, empties, collection, self.splat_ellipsoids)
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} splat messages, up to {max(cache.splat_counts)} splats (animated)")
            elif topic.kind == "GRIDMAP":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                cache = grid_map_cache.cache_grid_map_topic(
                    reader, topic.name, cache_dir, align, stride=self.grid_map_stride,
                )
                if grid_map_material is None:
                    grid_map_material = materials.ensure_grid_map_material()
                import_grid_map.create_animated_grid_map(
                    topic.name, cache, empties, collection, grid_map_material,
                )
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} grid map scans (animated)")
            elif topic.kind == "RANGE":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                try:
                    cache = range_cache.cache_range_topic(reader, topic.name, cache_dir, align, stride=self.point_stride,
                                                           default_hfov_deg=self.depth_hfov)
                except ValueError as e:
                    self.report({"WARNING"}, str(e))
                    continue
                if point_cloud_material is None:
                    point_cloud_material = materials.ensure_point_cloud_material()
                if cache.frame_id not in empties and f"{cache.frame_id}_link" in empties:
                    cache.frame_id = f"{cache.frame_id}_link"  # e.g. a radar publishing in "radar" while TF has "radar_link"
                import_point_clouds.create_animated_point_cloud(topic.name, cache, empties, collection, point_cloud_material)
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} range scans (animated)")
            elif topic.kind == "SIGNAL":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                cache = signal_cache.cache_signal_topic(reader, topic.name, cache_dir, align, default_frame=_default_frame(empties))
                cache.frame_id = _resolve_frame(cache.frame_id, empties, tf_roots)
                marker_material = marker_material or materials.ensure_marker_material()
                import_markers.create_animated_markers(topic.name, cache, empties, collection, marker_material)
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} samples drawn (animated)")
            elif topic.kind == "OCCUPANCY":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                cache = occupancy_cache.cache_occupancy_topic(reader, topic.name, cache_dir, align, stride=self.grid_map_stride)
                import_occupancy.create_animated_occupancy(topic.name, cache, empties, collection)
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} occupancy grids (animated)")
            elif topic.kind == "PATH":
                if trails.import_path_topic(reader, topic.name, align, empties, collection) is not None:
                    self.report({"INFO"}, f"{topic.name}: trail added")
            elif topic.kind == "MARKER":
                cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
                cache = marker_cache.cache_marker_topic(reader, topic.name, cache_dir, align, stride=1)
                marker_material = marker_material or materials.ensure_marker_material()
                import_markers.create_animated_markers(topic.name, cache, empties, collection, marker_material)
                self.report({"INFO"}, f"{topic.name}: {len(cache.frame_to_path)} marker snapshots (animated)")
            elif topic.kind == "IMAGE":
                out_dir = frames_dir / topic.name.strip("/").replace("/", "_")
                sequence = import_images.extract_image_sequence(
                    reader, topic.name, out_dir, align, stride=self.image_stride,
                )
                image = import_images.load_image_sequence(sequence, name=topic.name.strip("/"))
                if image is not None:
                    empty = import_images.create_image_empty(
                        image, sequence, collection, name=f"img_{topic.name.strip('/')}",
                    )
                    # The frame the messages are stamped in (an optical frame); else, best effort, a
                    # published frame whose name starts like the topic's namespace.
                    camera_frame = sequence.frame_id if sequence.frame_id in empties else _guess_camera_frame(topic.name, empties)
                    if camera_frame is not None:
                        image_planes.place_in_front(empty, empties[camera_frame], image,
                                                    image_planes.read_intrinsics(reader, topic.name), self.image_distance)
                    if self.render_feeds:
                        image_planes.add_window(empty, image)
                        import_images.update_feeds(bpy.context.scene)
                self.report({"INFO"}, f"{topic.name}: {len(sequence.paths)} image frames (animated)")

        return {"FINISHED"}


    def _import_joint_states(self, selected, reader, align, empties, collection, frames_dir, tf_roots) -> list:
        """Joint skeletons, plus empties for URDF links missing from TF; runs before the robot model is attached."""
        joint_topics = [t for t in selected if t.kind == "JOINTS"]
        if not joint_topics:
            return []
        text = _urdf_text(reader, self.urdf_file)
        if text is None:
            self.report({"WARNING"}, "Joint States need a URDF: set the URDF option or record /robot_description")
            return []
        urdf = urdf_fk.parse_urdf(text)
        caches = []
        material = materials.ensure_marker_material()
        for topic in joint_topics:
            cache_dir = frames_dir / f"{topic.name.strip('/').replace('/', '_')}_cache"
            cache = joint_cache.cache_joint_topic(reader, topic.name, cache_dir, align, urdf)
            created = import_joint_fk.create_fk_empties(cache, urdf, empties, collection)
            skeleton_frame = _resolve_frame(urdf.root, empties, tf_roots)
            cache.skeleton.frame_id = skeleton_frame
            skeleton = import_markers.create_animated_markers(f"{topic.name}_skeleton", cache.skeleton, empties, collection, material)
            if skeleton is not None:
                skeleton.show_in_front = True  # drawn through the robot's meshes in the viewport
            self.report({"INFO"}, f"{topic.name}: joint skeleton, {len(created)} frames driven from joint states")
            caches.append(cache)
        return caches


def _urdf_text(reader: BagReader, urdf_file: str) -> str | None:
    if urdf_file:
        return Path(bpy.path.abspath(urdf_file)).read_text()
    msg = reader.first_message("/robot_description")
    return getattr(msg, "data", None) if msg is not None else None


def _tf_roots(tf_tree: TFTree) -> set:
    """Frames that are parents but never children: the TF root has no empty, it is the world origin."""
    return {f.parent_frame_id for f in tf_tree.frames.values()} - set(tf_tree.frames)


def _resolve_frame(frame_id: str | None, empties: dict, roots: set) -> str | None:
    """The TF empty for a message frame: itself, else the same name with/without `_link` (an IMU stamped imu_link when the TF
    says imu), else the base. A TF root frame resolves to None (the world origin), which is where its empty-less frame is."""
    for candidate in (frame_id, (frame_id or "").removesuffix("_link"), f"{frame_id}_link"):
        if candidate and candidate in empties:
            return candidate
        if candidate and candidate in roots:
            return None
    return _default_frame(empties)


def _default_frame(empties: dict) -> str | None:
    """The frame for unstamped messages (a Twist on /cmd_vel): the robot base if the TF has one."""
    return next((name for name in ("base", "base_link", "base_footprint") if name in empties), None)


def _guess_camera_frame(topic: str, empties: dict) -> str | None:
    prefix = topic.strip("/").split("/")[0]
    for name in empties:
        if name.startswith(prefix):
            return name
    return None


CLASSES = (IMPORT_OT_rosbag,)


def menu_func_import(self, context: bpy.types.Context) -> None:
    self.layout.operator(IMPORT_OT_rosbag.bl_idname, text="ROS Bag (.bag/.db3/.mcap)")


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)


def unregister() -> None:
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
