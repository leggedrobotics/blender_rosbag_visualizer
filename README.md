# Blender ROS Bag Importer

Blender add-on that imports ROS bags (ROS 1 `.bag`, ROS 2 `.db3`/`.mcap`) as animated scenes for renders and figures.
Project page with demo clips: https://rffr.leggedrobotics.com/works/blender/

| Topic type | Becomes |
|---|---|
| `tf2_msgs/TFMessage` | keyframed empties, one per frame, parented as the TF tree |
| `sensor_msgs/PointCloud2` | one point cloud per topic, colored by any per-point field (auto color range, Turbo ramp), crossfaded between scans |
| `sensor_msgs/Image`, `CompressedImage` | image sequence on a plane in front of the camera frame (shows in renders) |
| `grid_map_msgs/GridMap` | animated heightfield mesh, colored by elevation or a packed color layer |
| `visualization_msgs/Marker`, `MarkerArray` | one animated mesh per topic: cubes, spheres, cylinders, voxel/sphere lists, points, lines, arrows, triangles, text (mesh files are drawn as boxes) |

Everything is attached to its `header.frame_id` empty and shares one timeline, so frame N is the same bag time for every topic.
Geometry is rewritten in place as the timeline scrubs, so long bags stay light.

## Install

Blender 4.2 or newer. Build the extension zips with `python build.py` (one per platform and Python version, with
`rosbags` bundled), drag the matching zip onto a Blender window, then use File > Import > ROS Bag. Without the bundled
wheels, open the add-on preferences and click **Install Dependencies**.

## Use

Pick a bag, tick the topics to import and override "Import As" per row if needed. The stride and `Max Points/Scan` options keep
large bags tractable. Point cloud color source, range and point size are inputs of the "ROSBag Crossfade" modifier.

## Code

The inner `blender_rosbag_importer/` package is the add-on. Decoding and caching modules (`*_decode.py`, `*_cache.py`,
`marker_geometry.py`, `tf_tree.py`, `time_alignment.py`, `frame_bracket.py`) never import `bpy`; the `import_*.py` modules build
the Blender objects. Design notes, known limitations and how to verify in Blender are in [docs/design_notes.md](docs/design_notes.md).
