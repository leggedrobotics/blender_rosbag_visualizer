# Blender ROS Bag Visualizer

Blender add-on that imports ROS bags (ROS 1 `.bag`, ROS 2 `.db3`/`.mcap`) as animated scenes for renders and figures.
Project page with demo clips: https://rffr.leggedrobotics.com/works/blender/

| Topic type | Becomes |
|---|---|
| `tf2_msgs/TFMessage` | keyframed empties, one per frame, parented as the TF tree |
| `sensor_msgs/PointCloud2` | one point cloud per topic, colored by any per-point field (auto color range, Turbo ramp), crossfaded between scans |
| `sensor_msgs/Image`, `CompressedImage` | image sequence on a plane in front of the camera frame (shows in renders) |
| `grid_map_msgs/GridMap` | animated heightfield mesh, colored by elevation or a packed color layer |
| `sensor_msgs/LaserScan`, depth `Image` | animated point cloud (depth images need a `camera_info` beside them), so every point cloud effect works on them |
| `nav_msgs/Odometry`, `Path`, `geometry_msgs/PoseArray` | glowing trail that grows with the timeline |
| `geometry_msgs/PoseStamped`, `PoseWithCovarianceStamped`, `PointStamped` | axis triad (or ball) with a 6 s trail, plus a 2-sigma ellipsoid for covariances |
| `geometry_msgs/Twist`, `TwistStamped`, `Wrench`, `Vector3Stamped`, `sensor_msgs/Imu` | a linear arrow, a rotation arc and a value label above the frame; arrow lengths are scaled to the 95th percentile of the topic |
| `sensor_msgs/CameraInfo` | the camera frustum drawn from its real intrinsics |
| `nav_msgs/OccupancyGrid` | animated map plane (unknown clear, free faint, occupied bright, costs blended), placed from the grid's origin pose |
| `sensor_msgs/JointState` | joint skeleton from the URDF (`/robot_description` in the bag, or the *URDF* option); links the TF does not publish get frames driven by the joint states |
| `visualization_msgs/Marker`, `MarkerArray` | one animated mesh per topic: cubes, spheres, cylinders, voxel/sphere lists, points, lines, arrows, triangles, text (mesh files are drawn as boxes) |

Everything is attached to its `header.frame_id` empty and shares one timeline, so frame N is the same bag time for every topic.
Geometry is rewritten in place as the timeline scrubs, so long bags stay light.

## Install

Blender 4.2 or newer (Windows, Linux, macOS). Download the zip for your platform from the
[latest release](https://github.com/leggedrobotics/blender_rosbag_visualizer/releases/latest) and drag it onto a Blender window,
or run `blender --command extension install-file --enable <zip>`. Then use File > Import > ROS Bag.
The zips bundle `rosbags` for Blender's Python 3.11 and 3.13; build them yourself with `python build.py`.

## Use

Pick a bag, tick the topics (IMU and CameraInfo topics are listed but not ticked, since bags often have several) to import and override "Import As" per row if needed. The stride and `Max Points/Scan` options keep
large bags tractable. Point cloud color source, range and point size are inputs of the "ROSBag Crossfade" modifier.

- **Effects:** the sidebar tab ROS Bag > ROS Bag Effects adds Geometry Nodes looks to a point cloud or grid map: radar pulse,
  ripples, radar sweep, voxels, contour lines.
- **Camera looks:** the ROS Bag Camera panel colors a point cloud from a camera feed, draws the camera frustum, gives a feed a
  scanline look, and adds a motion trail behind any TF frame.
- **Robot model:** set *Robot Model* in the import dialog to a `.usd`/`.glb` file. Links are matched to the `tf_<link>` empties
  by name, so the model follows the recorded TF. Baked textures next to the USD (`Props/materials/*_baked.jpg`) become PBR materials.

## Code

The inner `blender_rosbag_visualizer/` package is the add-on. Decoding and caching modules (`*_decode.py`, `*_cache.py`,
`marker_geometry.py`, `tf_tree.py`, `time_alignment.py`, `frame_bracket.py`) never import `bpy`; the `import_*.py` modules build
the Blender objects.

## License

MIT, see [LICENSE](LICENSE).
