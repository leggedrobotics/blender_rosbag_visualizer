# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Shared Color Ramp helper: the Turbo rainbow (dark blue -> cyan -> green -> yellow -> red) used
by both point_cloud_nodes.py (per-point scalar field coloring) and grid_map_nodes.py
(elevation coloring), so the two features read as one visual language instead of
each rolling a similar-but-different gradient. Approximates (not claimed
pixel-identical) RViz's default low-to-high rainbow coloring - an explicit 5-stop
RGB ramp is used rather than relying on a ColorRamp's HSV hue-interpolation
direction settings, which couldn't be verified against a live Blender session.
"""
import bpy

def _linear(hex_srgb: str) -> tuple[float, float, float, float]:
    """An sRGB hex colour as the scene-linear RGBA a Color Ramp element stores."""
    c = [int(hex_srgb[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


# Turbo (Google's perceptual rainbow, RViz-like but smoother): dark blue for low values through cyan, green and
# yellow to red, with no muddy band in the middle.
RAINBOW_STOPS = tuple((pos, _linear(hex_srgb)) for pos, hex_srgb in (
    (0.0, "#30123b"), (0.15, "#4662d7"), (0.3, "#36aaf9"), (0.45, "#1ae4b6"), (0.6, "#72fe5e"),
    (0.75, "#c8ef34"), (0.85, "#faba39"), (0.93, "#f66b19"), (1.0, "#7a0403"),
))


def build_rainbow_ramp(ramp_node: bpy.types.ShaderNodeValToRGB) -> None:
    """Configures a freshly-created Color Ramp node's stops in place to the 5-stop
    rainbow above. A fresh ColorRamp starts with exactly 2 elements (positions 0 and
    1); those are reused for the first/last stops and the rest are added.
    """
    ramp = ramp_node.color_ramp
    ramp.color_mode = "RGB"
    elements = ramp.elements
    elements[0].position, elements[0].color = RAINBOW_STOPS[0]
    elements[-1].position, elements[-1].color = RAINBOW_STOPS[-1]
    for position, color in RAINBOW_STOPS[1:-1]:
        element = elements.new(position)
        element.color = color
