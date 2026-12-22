# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Pure-python sensor_msgs/Image and sensor_msgs/CompressedImage -> numpy/bytes decoding.

CompressedImage already contains ready-to-write JPEG/PNG bytes, so that path needs no
decoding at all. Raw Image messages carry a handful of common ROS encodings (depth images, 32FC1 and 16UC1, are colorized); anything
else is rejected explicitly (a bag's encodings are an external boundary - unrecognized
values should fail loudly rather than silently produce garbage pixels).
"""
import numpy as np

_RAW_ENCODINGS_TO_CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1, "mono16": 1}
_DEPTH_ENCODINGS = {"32FC1": (np.float32, 1.0), "16UC1": (np.uint16, 0.001)}  # dtype, scale to meters
DEPTH_RANGE_M = (0.2, 6.0)  # fixed, so the colors do not flicker with each frame's min and max
_TURBO_STOPS = np.array([(0.0, 48, 18, 59), (0.15, 70, 107, 227), (0.3, 40, 188, 235), (0.45, 50, 243, 148),
                         (0.6, 164, 252, 60), (0.75, 237, 208, 58), (0.9, 251, 99, 20), (1.0, 122, 4, 3)], dtype=np.float32)


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """(H, W) depth in meters -> (H, W, 3) uint8 turbo colors, near = warm; missing or non-finite values are black."""
    near, far = DEPTH_RANGE_M
    t = 1.0 - np.clip((depth_m - near) / (far - near), 0.0, 1.0)
    rgb = np.stack([np.interp(t, _TURBO_STOPS[:, 0], _TURBO_STOPS[:, c]) for c in (1, 2, 3)], axis=-1)
    rgb[~(np.isfinite(depth_m) & (depth_m > 0))] = 0
    return rgb.astype(np.uint8)


def decode_raw_image(msg) -> np.ndarray:
    """Returns an (H, W, 3) uint8 RGB array for a sensor_msgs/Image."""
    encoding = msg.encoding
    if encoding in _DEPTH_ENCODINGS:
        dtype, scale = _DEPTH_ENCODINGS[encoding]
        depth = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.width).astype(np.float32) * scale
        return np.ascontiguousarray(colorize_depth(depth))
    if encoding not in _RAW_ENCODINGS_TO_CHANNELS:
        raise ValueError(f"Unsupported Image encoding '{encoding}'")

    channels = _RAW_ENCODINGS_TO_CHANNELS[encoding]
    dtype = np.uint16 if encoding == "mono16" else np.uint8
    arr = np.frombuffer(bytes(msg.data), dtype=dtype).reshape(msg.height, msg.width, channels)

    if encoding == "bgr8":
        arr = arr[:, :, ::-1]
    if encoding == "mono16":
        arr = (arr.astype(np.float32) / arr.max() * 255).astype(np.uint8) if arr.max() > 0 else arr.astype(np.uint8)
    if channels == 1:
        arr = np.repeat(arr[:, :, :1].astype(np.uint8), 3, axis=2)

    return np.ascontiguousarray(arr)


def compressed_image_bytes(msg) -> tuple[bytes, str]:
    """Returns (raw file bytes, file extension) for a sensor_msgs/CompressedImage."""
    fmt = msg.format.lower()
    ext = "png" if "png" in fmt else "jpg"
    return bytes(msg.data), ext
