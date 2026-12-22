# Copyright (c) 2026 ETH Zurich, Maximum Wilder-Smith
# SPDX-License-Identifier: MIT
"""Build one drag-and-drop Blender extension zip per platform, with rosbags' wheels for Python 3.11 and 3.13 bundled."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parent
ADDON_DIR = ROOT / "blender_rosbag_visualizer"
DIST_DIR = ROOT / "dist"
BLENDER_PYTHONS = ("3.11", "3.13")  # Blender 4.2-5.0 ship 3.11, 5.1+ ship 3.13; wheels only load on their own version
# blender platform name -> pip platform tags to download wheels for
PLATFORMS = {
    "windows-x64": ["win_amd64"],
    "linux-x64": ["manylinux2014_x86_64", "manylinux_2_28_x86_64"],
    "macos-arm64": ["macosx_11_0_arm64"],
    "macos-x64": ["macosx_10_13_x86_64"],
}
# Blender already ships numpy, and it must match Blender's own build
SKIP_WHEELS = ("numpy",)
# rosbags requires these only on older pythons; pip evaluates the markers against the
# *host* interpreter, not --python-version, so they have to be requested explicitly
EXTRA_REQUIREMENTS = ("backports.zstd", "typing_extensions")


def _download_wheels(pip_platforms: list[str], dest: Path, python: str) -> list[Path]:
    """Download rosbags + deps as wheels for one target platform."""
    platform_args = [arg for tag in pip_platforms for arg in ("--platform", tag)]
    subprocess.run(
        [sys.executable, "-m", "pip", "download", "rosbags", *EXTRA_REQUIREMENTS, "--only-binary=:all:",
         "--python-version", python, "--implementation", "cp", "-d", str(dest), *platform_args],
        check=True,
    )
    return sorted(w for w in dest.glob("*.whl") if not w.name.lower().startswith(SKIP_WHEELS))


def _build_one(blender_platform: str, pip_platforms: list[str]) -> Path:
    """Stage the add-on with wheels for every Blender Python; Blender skips wheels that do not match its own."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "addon"
        shutil.copytree(ADDON_DIR, stage, ignore=shutil.ignore_patterns("__pycache__", "vendor", "wheels"))
        (stage / "wheels").mkdir()
        names: dict[str, None] = {}
        for python in BLENDER_PYTHONS:
            for wheel in _download_wheels(pip_platforms, Path(tmp) / f"dl{python}", python):
                shutil.copy(wheel, stage / "wheels" / wheel.name)
                names[wheel.name] = None

        wheel_lines = "".join(f'  "./wheels/{name}",\n' for name in sorted(names))
        with open(stage / "blender_manifest.toml", "a") as f:
            f.write(f'platforms = ["{blender_platform}"]\nwheels = [\n{wheel_lines}]\n')

        DIST_DIR.mkdir(exist_ok=True)
        return Path(shutil.make_archive(str(DIST_DIR / f"blender_rosbag_visualizer-{blender_platform}"), "zip", stage))


def main() -> None:
    for blender_platform, pip_platforms in PLATFORMS.items():
        print(f"[build] {blender_platform}")
        print(f"[build]   -> {_build_one(blender_platform, pip_platforms)}")


if __name__ == "__main__":
    main()
