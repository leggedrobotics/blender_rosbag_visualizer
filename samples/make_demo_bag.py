# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Writes a small synthetic ROS 2 bag (demo.mcap) for trying the effects: a robot circling a box room with pillars, a 3D lidar
on it (`/lidar/points`) and a rippling elevation map (`/elevation`, grid_map_msgs/GridMap), with TF.
usage: python make_demo_bag.py [out_dir]   (needs `pip install rosbags numpy`)"""
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

DURATION_S, LIDAR_HZ, MAP_HZ = 20.0, 10.0, 5.0
ROOM = (8.0, 6.0, 3.0)  # half extents x, y and height (m)
PILLARS = ((3.0, 2.0), (-3.0, 2.0), (0.0, -3.5))  # centers, radius PILLAR_R
PILLAR_R, RADIUS, SENSOR_Z = 0.4, 2.5, 0.6
AZIMUTHS = np.radians(np.arange(0, 360, 2.0))
ELEVATIONS = np.radians(np.linspace(-20, 12, 12))
MAP_SIZE, MAP_RES = 6.0, 0.1

GRID_MAP_MSGS = {
    "grid_map_msgs/msg/GridMapInfo": "float64 resolution\nfloat64 length_x\nfloat64 length_y\ngeometry_msgs/Pose pose",
    "grid_map_msgs/msg/GridMap": ("std_msgs/Header header\ngrid_map_msgs/GridMapInfo info\nstring[] layers\nstring[] basic_layers\n"
                                  "std_msgs/Float32MultiArray[] data\nuint16 outer_start_index\nuint16 inner_start_index"),
}


def _ray_distance(origin: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Horizontal distance from `origin` to the room walls or the nearest pillar, per azimuth."""
    d = np.stack([np.cos(azimuth), np.sin(azimuth)], axis=1)
    hit = np.full(len(azimuth), np.inf)
    for axis, half in ((0, ROOM[0]), (1, ROOM[1])):
        for sign in (1, -1):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (sign * half - origin[axis]) / d[:, axis]
            hit = np.where(t > 0, np.minimum(hit, t), hit)
    for cx, cy in PILLARS:
        oc = origin - np.array([cx, cy])
        b = d @ oc
        disc = b * b - (oc @ oc - PILLAR_R ** 2)
        t = -b - np.sqrt(np.maximum(disc, 0))
        hit = np.where((disc > 0) & (t > 0), np.minimum(hit, t), hit)
    return hit


def _scan(position: np.ndarray, yaw: float) -> np.ndarray:
    """Lidar points (N, 4: x, y, z, intensity) in the lidar frame for a robot at `position` heading `yaw`."""
    az = AZIMUTHS + yaw
    wall = _ray_distance(position, az)
    points = []
    for el in ELEVATIONS:
        floor_range = SENSOR_Z / -np.tan(el) if el < 0 else np.inf
        r_h = np.minimum(wall, floor_range)
        z = SENSOR_Z + r_h * np.tan(el)
        keep = (z <= ROOM[2]) & np.isfinite(r_h)
        x, y = r_h * np.cos(AZIMUTHS), r_h * np.sin(AZIMUTHS)  # in the sensor frame (already rotated by -yaw)
        intensity = np.where(r_h < wall - 1e-6, 0.15, 0.5 + 0.5 * np.cos(az * 2) ** 2)
        points.append(np.stack([x, y, z - SENSOR_Z, intensity], axis=1)[keep])
    return np.concatenate(points).astype(np.float32)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "demo"
    store = get_typestore(Stores.ROS2_HUMBLE)
    for name, text in GRID_MAP_MSGS.items():
        store.register(get_types_from_msg(text, name))
    T, H, V3, Q = (store.types[n] for n in ("builtin_interfaces/msg/Time", "std_msgs/msg/Header", "geometry_msgs/msg/Vector3", "geometry_msgs/msg/Quaternion"))
    TF, TS, TR = (store.types[n] for n in ("tf2_msgs/msg/TFMessage", "geometry_msgs/msg/TransformStamped", "geometry_msgs/msg/Transform"))
    PC2, PF = store.types["sensor_msgs/msg/PointCloud2"], store.types["sensor_msgs/msg/PointField"]
    GM, GMI, POSE, PT = (store.types[n] for n in ("grid_map_msgs/msg/GridMap", "grid_map_msgs/msg/GridMapInfo", "geometry_msgs/msg/Pose", "geometry_msgs/msg/Point"))
    F32A, MAD = store.types["std_msgs/msg/Float32MultiArray"], store.types["std_msgs/msg/MultiArrayDimension"]
    LAYOUT = store.types["std_msgs/msg/MultiArrayLayout"]

    def header(t_ns: int, frame: str):
        return H(stamp=T(sec=t_ns // 10**9, nanosec=t_ns % 10**9), frame_id=frame)

    def transform(t_ns: int, parent: str, child: str, xyz, yaw: float = 0.0):
        q = Q(x=0.0, y=0.0, z=float(np.sin(yaw / 2)), w=float(np.cos(yaw / 2)))
        return TS(header=header(t_ns, parent), child_frame_id=child, transform=TR(translation=V3(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])), rotation=q))

    if out_dir.exists():
        for p in out_dir.glob("*"):
            p.unlink()
        out_dir.rmdir()
    t0 = 1_700_000_000 * 10**9
    fields = [PF(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate(("x", "y", "z", "intensity"))]
    n_cells = int(MAP_SIZE / MAP_RES)
    with Writer(out_dir, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        c_tf, c_static = (w.add_connection(t, "tf2_msgs/msg/TFMessage", typestore=store) for t in ("/tf", "/tf_static"))
        c_lidar = w.add_connection("/lidar/points", "sensor_msgs/msg/PointCloud2", typestore=store)
        c_map = w.add_connection("/elevation", "grid_map_msgs/msg/GridMap", typestore=store)
        w.write(c_static, t0, store.serialize_cdr(TF(transforms=[transform(t0, "base", "lidar", (0.0, 0.0, SENSOR_Z))]), "tf2_msgs/msg/TFMessage"))
        events = [(t0 + int(i * 1e9 / 50), "tf") for i in range(int(DURATION_S * 50))]
        events += [(t0 + int(i * 1e9 / LIDAR_HZ), "lidar") for i in range(int(DURATION_S * LIDAR_HZ))]
        events += [(t0 + int(i * 1e9 / MAP_HZ), "map") for i in range(int(DURATION_S * MAP_HZ))]
        for t_ns, kind in sorted(events):
            s = (t_ns - t0) / 1e9
            phase = 2 * np.pi * s / DURATION_S
            position = np.array([RADIUS * np.cos(phase), RADIUS * np.sin(phase)])
            yaw = phase + np.pi / 2
            if kind == "tf":
                w.write(c_tf, t_ns, store.serialize_cdr(TF(transforms=[transform(t_ns, "odom", "base", (*position, 0.0), yaw)]), "tf2_msgs/msg/TFMessage"))
            elif kind == "lidar":
                pts = _scan(position, yaw)
                msg = PC2(header=header(t_ns, "lidar"), height=1, width=len(pts), fields=fields, is_bigendian=False, point_step=16,
                          row_step=16 * len(pts), data=np.frombuffer(pts.tobytes(), dtype=np.uint8), is_dense=True)
                w.write(c_lidar, t_ns, store.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2"))
            else:
                x = MAP_SIZE / 2 - (np.arange(n_cells) + 0.5) * MAP_RES  # logical row 0 is the max-x edge, column 0 the max-y edge
                gx, gy = np.meshgrid(x, x, indexing="ij")
                r = np.hypot(gx, gy)
                z = (0.25 * np.sin(2 * np.pi * (r / 2.0 - s / 3.0)) * np.exp(-r / 4.0)).astype(np.float32)
                layout = LAYOUT(dim=[MAD(label="column_index", size=n_cells, stride=n_cells * n_cells), MAD(label="row_index", size=n_cells, stride=n_cells)], data_offset=0)
                info = GMI(resolution=MAP_RES, length_x=MAP_SIZE, length_y=MAP_SIZE,
                           pose=POSE(position=PT(x=0.0, y=0.0, z=0.0), orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0)))
                msg = GM(header=header(t_ns, "odom"), info=info, layers=["elevation"], basic_layers=[],
                         data=[F32A(layout=layout, data=z.ravel())], outer_start_index=0, inner_start_index=0)
                w.write(c_map, t_ns, store.serialize_cdr(msg, "grid_map_msgs/msg/GridMap"))
    print(f"[make_demo_bag] wrote {out_dir}")


if __name__ == "__main__":
    main()
