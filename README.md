<div align="center">

# Blender ROS Bag Visualizer

**Turn ROS bags into animated Blender scenes for renders and figures.**

[![Project page](https://img.shields.io/badge/project%20page-rffr.leggedrobotics.com-A8DADC?style=flat-square)](https://rffr.leggedrobotics.com/works/blender/)
[![Release](https://img.shields.io/github/v/release/leggedrobotics/blender_rosbag_visualizer?style=flat-square&color=B7E4C7)](https://github.com/leggedrobotics/blender_rosbag_visualizer/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-CDE7F0?style=flat-square)](LICENSE)
![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-F4C7C3?style=flat-square&logo=blender&logoColor=white)
![ROS 1 and ROS 2](https://img.shields.io/badge/ROS-1%20%7C%202-A8DADC?style=flat-square&logo=ros&logoColor=white)
![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-B7E4C7?style=flat-square)

**Project page:** [https://rffr.leggedrobotics.com/works/blender/](https://rffr.leggedrobotics.com/works/blender/)

[Install](#install) · [Supported topics](#supported-topics) · [Use](#use) · [Samples](samples) · [Code](#code)

| Camera feeds | Poses, twists and IMU |
|:---:|:---:|
| <img src="docs/cameras.gif" width="400"> | <img src="docs/signals.gif" width="400"> |
| **Joint states** | **Occupancy grids** |
| <img src="docs/joints.gif" width="400"> | <img src="docs/occupancy.gif" width="400"> |

</div>

Imports ROS 1 `.bag` and ROS 2 `.db3`/`.mcap` bags (TF, point clouds, images, maps, markers, poses, IMU, joint states and more)
as one animated scene, with Geometry Nodes effects, camera looks and robot model import. See the
[project page](https://rffr.leggedrobotics.com/works/blender/) for demo clips of every topic type.

## Supported topics

| Topic type | Becomes |
|---|---|
| `tf2_msgs/TFMessage` | keyframed empties, one per frame, parented as the TF tree |
| `sensor_msgs/PointCloud2` | one point cloud per topic, colored by any per-point field (auto color range, Turbo ramp), crossfaded between scans |
| `sensor_msgs/Image`, `CompressedImage` | image sequence on a plane in front of the camera frame (shows in renders) |
| `grid_map_msgs/GridMap` | animated heightfield mesh, colored by elevation or a packed color layer |
| `sensor_msgs/PointCloud2` with Gaussian splat fields (advanced, off by default) | 3D Gaussian splats (`scale_0-2`, `rot_0-3`, `opacity`, `f_dc_0-2`) drawn as ellipsoids or points; see below |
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
[GitHub Releases page](https://github.com/leggedrobotics/blender_rosbag_visualizer/releases) and drag it onto a Blender window,
or run `blender --command extension install-file --enable <zip>`. Then use File > Import > ROS Bag.
The zips bundle `rosbags` for Blender's Python 3.11 and 3.13; build them yourself with `python build.py`.

## Use

Pick a bag, tick the topics (IMU and CameraInfo topics are listed but not ticked, since bags often have several) to import and override "Import As" per row if needed. The stride and `Max Points/Scan` options keep
large bags tractable. A progress bar in the status bar shows the import while Blender is busy. Point cloud color source, range and point size are inputs of the "ROSBag Crossfade" modifier.

- **Gaussian splats (advanced):** some bags carry 3D Gaussian splats as `PointCloud2` (one float per field: `x y z`, log
  `scale_0-2`, a quaternion `rot_0-3`, a logit `opacity` and SH0 color `f_dc_0-2`). Open *Advanced* in the import dialog and tick
  *Detect Gaussian Splats* (or set a topic's kind to *Gaussian Splats* by hand). Maps can hold a million splats per message, so the
  importer imports every 5th message (*Splat Stride*), keeps up to 200,000 splats per message (*Max Splats/Message*, thinned by
  index so a growing map keeps the same ones) and drops splats under 5% opacity. On Blender 5.3 or newer the map becomes a native Gaussian splat cloud, drawn by Blender's own splat renderer
  (EEVEE, Cycles, viewport); older versions draw each splat as an icosphere stretched by its scales (or, with *Splats as Ellipsoids* off,
  as a plain point). The "ROSBag Gaussian Splats" modifier has *Native*, *Size*, *Opacity*, *Opacity Cutoff*, *Max Scale* (hides the huge
  background Gaussians trained splats carry) and the ellipsoid/point switch. Only the base color is kept (no view-dependent SH shading).
  Two effects work on splats: *Splat Dissolve* (the map crumbles to dust and blows away, then drifts back) and *Splat Materialize* (splats
  grow in from a center point).

  | Splat Dissolve | Splat Materialize |
  |---|---|
  | ![Splat Dissolve](docs/splat_dissolve.gif) | ![Splat Materialize](docs/splat_materialize.gif) |
- **Effects:** Geometry Nodes looks for a point cloud or grid map (radar pulse, ripples, radar sweep, voxels, contour lines, height scan, burst, and the two splat effects above) live in
  [`samples/`](samples), not in the UI. `blender --python samples/effects_demo.py -- RADAR_PULSE` builds a ready-to-play scene from a
  small synthetic bag (see the file header for all seven). On your own data, select an imported point cloud or grid map and run the
  operator `rosbag.add_effect` (F3 search: Add Effect), or call `bpy.ops.rosbag.add_effect(kind="RADAR_PULSE")` from a script.
- **Camera looks:** F3 search finds *Color Points From Camera*, *Camera Frustum*, *Scanlines Look* and *Motion Trail*: they color a
  point cloud from a camera feed, draw the camera frustum, give a feed a scanline look, and add a trail behind any TF frame.
- **Robot model:** set *Robot Model* in the import dialog to a `.usd`/`.glb` file. Links are matched to the `tf_<link>` empties
  by name, so the model follows the recorded TF. Baked textures next to the USD (`Props/materials/*_baked.jpg`) become PBR materials.

## Code

The inner `blender_rosbag_visualizer/` package is the add-on. Decoding and caching modules (`*_decode.py`, `*_cache.py`,
`marker_geometry.py`, `tf_tree.py`, `time_alignment.py`, `frame_bracket.py`) never import `bpy`; the `import_*.py` modules build
the Blender objects.

## License

©2026 ETH Zurich, Maximum Wilder-Smith. Created by: Maximum Wilder-Smith. MIT, see [LICENSE](LICENSE), [AUTHORS](AUTHORS) and [NOTICE](NOTICE) (bundled third-party wheels, data and models not covered).
