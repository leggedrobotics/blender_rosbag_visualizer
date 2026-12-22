# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""visualization_msgs/Marker -> polygon soup (numpy, no bpy): one vertex/loop/face array set per scene snapshot.

Every marker becomes plain faces with a per-vertex RGBA, so one mesh per topic can show a whole MarkerArray. Supported:
CUBE, SPHERE, CYLINDER, CUBE_LIST, SPHERE_LIST, POINTS (small cubes), LINE_STRIP, LINE_LIST (square prisms), ARROW (shaft
and cone head, from a pose and scale or from two points), TRIANGLE_LIST and MESH_RESOURCE (drawn as a placeholder box, the
referenced file is not loaded). TEXT_VIEW_FACING is not geometry: build_text() lists the strings for import_markers.py.
"""
from dataclasses import dataclass, field

import numpy as np

ARROW, CUBE, SPHERE, CYLINDER, LINE_STRIP, LINE_LIST, CUBE_LIST, SPHERE_LIST, POINTS, TEXT, MESH, TRIANGLE_LIST = range(12)
SUPPORTED = (ARROW, CUBE, SPHERE, CYLINDER, LINE_STRIP, LINE_LIST, CUBE_LIST, SPHERE_LIST, POINTS, TEXT, MESH, TRIANGLE_LIST)

_CUBE_V = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], dtype=np.float32)  # i = 4x + 2y + z
_CUBE_F = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def _sphere_template(segments: int = 8) -> tuple[np.ndarray, list]:
    """A low-poly sphere of diameter 1: two poles and two rings."""
    ang = np.arange(segments) * 2 * np.pi / segments
    ring = lambda polar: [(.5 * np.sin(polar) * np.cos(a), .5 * np.sin(polar) * np.sin(a), .5 * np.cos(polar)) for a in ang]
    verts = [(0, 0, .5)] + ring(np.pi / 3) + ring(2 * np.pi / 3) + [(0, 0, -.5)]
    top, mid, low, bottom = 0, 1, 1 + segments, 1 + 2 * segments
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [(top, mid + i, mid + j), (mid + i, low + i, low + j, mid + j), (bottom, low + j, low + i)]
    return np.array(verts, dtype=np.float32), faces


def _cylinder_template(segments: int = 8) -> tuple[np.ndarray, list]:
    """An octagonal prism of diameter 1 and height 1 along z."""
    ang = np.arange(segments) * 2 * np.pi / segments
    verts = [(.5 * np.cos(a), .5 * np.sin(a), z) for z in (-.5, .5) for a in ang]
    faces = [(i, (i + 1) % segments, segments + (i + 1) % segments, segments + i) for i in range(segments)]
    faces += [tuple(reversed(range(segments))), tuple(range(segments, 2 * segments))]
    return np.array(verts, dtype=np.float32), faces


def _cone_template(segments: int = 8) -> tuple[np.ndarray, list]:
    """A cone of base diameter 1 and height 1, base at z=0, tip at z=1."""
    ang = np.arange(segments) * 2 * np.pi / segments
    verts = [(.5 * np.cos(a), .5 * np.sin(a), 0.0) for a in ang] + [(0, 0, 1.0)]
    faces = [(i, (i + 1) % segments, segments) for i in range(segments)] + [tuple(reversed(range(segments)))]
    return np.array(verts, dtype=np.float32), faces


_SPHERE_V, _SPHERE_F = _sphere_template()
_CONE_V, _CONE_F = _cone_template()
_CYL_V, _CYL_F = _cylinder_template()


@dataclass
class Soup:
    """Accumulated polygon soup: vertices, per-vertex colors, and faces as flat loops plus sizes."""
    verts: list = field(default_factory=list)
    colors: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    sizes: list = field(default_factory=list)
    n_verts: int = 0

    def add(self, verts: np.ndarray, colors: np.ndarray, loops: np.ndarray, sizes: np.ndarray) -> None:
        self.verts.append(verts.astype(np.float32))
        self.colors.append(colors.astype(np.float32))
        self.loops.append(loops + self.n_verts)
        self.sizes.append(sizes)
        self.n_verts += len(verts)

    def arrays(self) -> dict:
        if not self.verts:
            return {"verts": np.zeros((0, 3), np.float32), "colors": np.zeros((0, 4), np.float32),
                    "loops": np.zeros(0, np.int32), "sizes": np.zeros(0, np.int32)}
        return {"verts": np.concatenate(self.verts), "colors": np.concatenate(self.colors),
                "loops": np.concatenate(self.loops).astype(np.int32), "sizes": np.concatenate(self.sizes).astype(np.int32)}


def _template_loops(faces: list) -> tuple[np.ndarray, np.ndarray]:
    return np.array([i for f in faces for i in f], dtype=np.int64), np.array([len(f) for f in faces], dtype=np.int64)


def _instances(soup: Soup, template_v: np.ndarray, faces: list, verts: np.ndarray, colors: np.ndarray) -> None:
    """Adds k copies of a template; `verts` is (k, nv, 3) already placed, `colors` (k, 4)."""
    k, nv = verts.shape[0], template_v.shape[0]
    loops, sizes = _template_loops(faces)
    all_loops = (loops[None, :] + (np.arange(k) * nv)[:, None]).ravel()
    soup.add(verts.reshape(-1, 3), np.repeat(colors, nv, axis=0), all_loops, np.tile(sizes, k))


def _rotation(q: tuple) -> np.ndarray:
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def _point_colors(marker: dict, count: int) -> np.ndarray:
    colors = marker["point_colors"]
    if colors is not None and len(colors) == count:
        return colors
    return np.tile(np.asarray(marker["color"], dtype=np.float32), (count, 1))


def _segment_prisms(p0: np.ndarray, p1: np.ndarray, width: float) -> np.ndarray:
    """(k, 8, 3) cube-ordered vertices of square prisms from p0 to p1."""
    d = p1 - p0
    length = np.linalg.norm(d, axis=1, keepdims=True)
    axis = d / np.maximum(length, 1e-9)
    helper = np.where(np.abs(axis[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    u = np.cross(axis, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    v = np.cross(axis, u)
    out = np.empty((len(p0), 8, 3))
    for i, (sx, sy, sz) in enumerate((x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1)):
        out[:, i] = (p1 if sz else p0) + sx * width * u + sy * width * v
    return out


def build_soup(markers: list[dict]) -> dict:
    """Polygon soup (see module docstring) for a list of decoded markers, in the markers' own frame."""
    soup = Soup()
    for m in markers:
        kind, scale = m["type"], np.asarray(m["scale"], dtype=np.float64)
        rot, pos = _rotation(m["orientation"]), np.asarray(m["position"], dtype=np.float64)
        points = m["points"]
        rgba = np.asarray(m["color"], dtype=np.float32)[None, :]

        def place(local: np.ndarray) -> np.ndarray:
            return local @ rot.T + pos

        if kind in (CUBE, SPHERE, CYLINDER):
            tv, tf = {CUBE: (_CUBE_V, _CUBE_F), SPHERE: (_SPHERE_V, _SPHERE_F), CYLINDER: (_CYL_V, _CYL_F)}[kind]
            _instances(soup, tv, tf, place(tv.astype(np.float64) * scale)[None], rgba)
        elif kind in (CUBE_LIST, SPHERE_LIST, POINTS):
            if len(points) == 0:
                continue
            tv, tf = (_SPHERE_V, _SPHERE_F) if kind == SPHERE_LIST else (_CUBE_V, _CUBE_F)
            size = scale if kind != POINTS else np.array([scale[0], scale[1] or scale[0], scale[0]])
            local = points[:, None, :] + tv[None].astype(np.float64) * size
            _instances(soup, tv, tf, place(local.reshape(-1, 3)).reshape(local.shape), _point_colors(m, len(points)))
        elif kind in (LINE_STRIP, LINE_LIST):
            if len(points) < 2:
                continue
            p0, p1 = (points[:-1], points[1:]) if kind == LINE_STRIP else (points[0:len(points) // 2 * 2:2], points[1:len(points) // 2 * 2:2])
            prisms = _segment_prisms(place(p0), place(p1), max(scale[0], 1e-4))
            colors = _point_colors(m, len(points))
            _instances(soup, _CUBE_V, _CUBE_F, prisms, colors[:len(p0)])
        elif kind == ARROW:
            if len(points) >= 2:  # start and end point: scale = shaft diameter, head diameter, head length
                p0, p1 = place(points[:1]), place(points[1:2])
                shaft, head_d, head_len = scale[0], scale[1] or scale[0] * 2, scale[2] or scale[0] * 3
            else:  # pose along +x: scale = length, width, height
                p0, p1 = place(np.zeros((1, 3))), place(np.array([[scale[0], 0.0, 0.0]]))
                shaft, head_d, head_len = scale[1], scale[2] or scale[1] * 2, scale[0] * 0.3
            length = float(np.linalg.norm(p1 - p0))
            head_len = min(head_len, length * 0.9)
            axis = (p1 - p0) / max(length, 1e-9)
            neck = p1 - axis * head_len
            _instances(soup, _CUBE_V, _CUBE_F, _segment_prisms(p0, neck, max(shaft, 1e-4)), rgba)
            z = axis[0]
            helper = np.array([1.0, 0, 0]) if abs(z[2]) > 0.9 else np.array([0, 0, 1.0])
            x = np.cross(helper, z); x /= np.linalg.norm(x)
            basis = np.stack([x, np.cross(z, x), z])  # rows: local x, y, z in the marker frame
            cone = (_CONE_V * np.array([head_d, head_d, head_len])) @ basis + neck[0]
            _instances(soup, _CONE_V, _CONE_F, cone[None], rgba)
        elif kind == MESH:  # the mesh file is not loaded: a box of the marker's scale stands in for it
            _instances(soup, _CUBE_V, _CUBE_F, place(_CUBE_V.astype(np.float64) * scale)[None], rgba)
        elif kind == TRIANGLE_LIST:
            n = len(points) // 3 * 3
            if n == 0:
                continue
            v = place(points[:n])
            colors = _point_colors(m, len(points))[:n]
            soup.add(v, colors, np.arange(n), np.full(n // 3, 3))
    return soup.arrays()


def build_text(markers: list[dict]) -> dict:
    """Text markers as arrays: positions (n, 3) in the markers' frame, heights, colors and the strings."""
    texts = [m for m in markers if m["type"] == TEXT and m["text"]]
    return {
        "text_pos": np.array([m["position"] for m in texts], dtype=np.float32).reshape(-1, 3),
        "text_size": np.array([m["scale"][2] for m in texts], dtype=np.float32),
        "text_color": np.array([m["color"] for m in texts], dtype=np.float32).reshape(-1, 4),
        "text_str": np.array([m["text"] for m in texts], dtype=str),
    }
