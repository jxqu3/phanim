"""Parity helpers for the gradual Rust engine port.

CPU helpers compare arrays and rendered frames. Scene helpers run the current
Python CLI or build a scene in-process for frame capture. Tests that need a GPU
skip when no adapter is available.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image


def array_report(expected, actual, *, rtol=1e-9, atol=1e-9) -> dict:
    """Compare two arrays and return absolute and relative difference details."""
    left = np.asarray(expected)
    right = np.asarray(actual)
    report = {
        "shapes_match": left.shape == right.shape,
        "expected_shape": list(left.shape),
        "actual_shape": list(right.shape),
    }
    if left.shape != right.shape:
        report.update(
            {
                "close": False,
                "max_abs_diff": float("inf"),
                "max_rel_diff": float("inf"),
                "mismatched": None,
            }
        )
        return report
    if not (np.issubdtype(left.dtype, np.number) and np.issubdtype(right.dtype, np.number)):
        report.update({"close": bool(np.array_equal(left, right)), "max_abs_diff": None})
        return report
    left64 = left.astype(np.float64)
    right64 = right.astype(np.float64)
    diff = np.abs(left64 - right64)
    finite = np.isfinite(left64) & np.isfinite(right64)
    abs_diff = float(diff[finite].max()) if finite.any() else 0.0
    scale = np.maximum(np.abs(left64), np.abs(right64))
    relative = np.zeros_like(diff)
    np.divide(diff, scale, out=relative, where=(scale > 0) & finite)
    rel_diff = float(relative[finite].max()) if finite.any() else 0.0
    close = bool(
        np.allclose(left64, right64, rtol=rtol, atol=atol, equal_nan=True)
    )
    mismatched = int((~np.isclose(left64, right64, rtol=rtol, atol=atol, equal_nan=True)).sum())
    report.update(
        {
            "close": close,
            "max_abs_diff": abs_diff,
            "max_rel_diff": rel_diff,
            "mismatched": mismatched,
        }
    )
    return report


def arrays_close(expected, actual, *, rtol=1e-9, atol=1e-9) -> bool:
    """True when two arrays agree within the given tolerances."""
    return array_report(expected, actual, rtol=rtol, atol=atol)["close"]


def frame_metrics(expected, actual, *, threshold=2 / 255.0) -> dict:
    """Compare two RGB/RGBA frames with mean, max and bad-pixel fraction."""
    left = np.asarray(expected, dtype=np.int16)
    right = np.asarray(actual, dtype=np.int16)
    report = {
        "shapes_match": left.shape == right.shape,
        "expected_shape": list(left.shape),
        "actual_shape": list(right.shape),
    }
    if left.shape != right.shape:
        report.update(
            {
                "mean_abs_diff": float("inf"),
                "max_abs_diff": float("inf"),
                "fraction_over_threshold": float("inf"),
                "threshold": threshold,
            }
        )
        return report
    # Ignore alpha when both frames carry it; compare RGB channels like the renderer.
    if left.ndim == 3 and left.shape[2] == 4:
        left = left[:, :, :3]
        right = right[:, :, :3]
    left = left.astype(np.float64) / 255.0
    right = right.astype(np.float64) / 255.0
    diff = np.abs(left - right)
    per_pixel = diff.max(axis=2) if diff.ndim == 3 else diff
    mean_abs = float(diff.mean())
    max_abs = float(diff.max())
    fraction = float((per_pixel > threshold).mean())
    report.update(
        {
            "mean_abs_diff": mean_abs,
            "max_abs_diff": max_abs,
            "fraction_over_threshold": fraction,
            "threshold": threshold,
        }
    )
    return report


def frames_close(
    expected,
    actual,
    *,
    mean_tolerance=4 / 255.0,
    max_tolerance=24 / 255.0,
    bad_fraction=0.01,
    threshold=8 / 255.0,
) -> tuple[bool, dict]:
    """Compare frames with the tolerances used by golden-image checks."""
    report = frame_metrics(expected, actual, threshold=threshold)
    if not report["shapes_match"]:
        return False, report
    ok = (
        report["mean_abs_diff"] <= mean_tolerance
        and report["max_abs_diff"] <= max_tolerance
        and report["fraction_over_threshold"] <= bad_fraction
    )
    return ok, report


def load_image(path) -> np.ndarray:
    """Load an image as an RGB uint8 array."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


@cache
def gpu_available() -> bool:
    """Best-effort check for a usable renderer, without creating a window."""
    try:
        from phanimlib import Camera

        camera = Camera(resolution=(8, 8))
        camera.capture()
        return len(camera.get_frame_bytes()) == 8 * 8 * 4
    except Exception:
        return False


def render_scene(
    scene_file,
    scene_name: str,
    output_dir,
    *,
    still: bool = True,
    quality: str = "l",
    extra_args=(),
    timeout: float | None = None,
) -> Path | None:
    """Render a scene through the current CLI and return the written file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    quality_flags = {"l": "-l", "m": "-m", "hd": "--hd", "uhd": "--uhd"}
    command = [
        sys.executable,
        "-m",
        "phanimlib",
        str(scene_file),
        scene_name,
        "-w",
        quality_flags[quality],
        "--video_dir",
        str(output_dir),
    ]
    if still:
        command.append("-s")
    command.extend(extra_args)
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    written = sorted(
        path
        for path in output_dir.glob(f"{scene_name}.*")
        if path.suffix.lower() in (".png", ".mp4", ".mov", ".gif")
    )
    if not written:
        raise RuntimeError(
            f"Scene {scene_name} wrote no file (exit {result.returncode}).\n"
            f"stdout:\n{result.stdout[-1500:]}\nstderr:\n{result.stderr[-1500:]}"
        )
    return written[0]


def run_scene(scene_file, scene_name: str, *extra_args, timeout: float | None = None):
    """Run the CLI for a scene and return the completed process."""
    return subprocess.run(
        [sys.executable, "-m", "phanimlib", str(scene_file), scene_name, *extra_args],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@contextmanager
def python_reference():
    """Run the math and geometry wrappers on their Python code, without Rust.

    Use it for the expected side of a Rust-vs-Python comparison. The old
    ``PHANIM_ENGINE`` variable is ignored, so setting it compares Rust to Rust.
    """
    from phanimlib import _engine
    from phanimlib.utils import bezier, color, space_ops

    with patch.object(_engine, "core", return_value=None), \
            patch.object(bezier, "_core", return_value=None), \
            patch.object(color, "_core", return_value=None), \
            patch.object(space_ops, "_core", return_value=None):
        yield


@contextmanager
def shared_renderer():
    """Give new cameras the same native renderer, reset for each one.

    Compiling pipelines takes most of a second per camera, and scenes in a
    preview window share a renderer the same way. Only the newest camera may
    capture, because creating the next one resets the renderer's drawing state.
    Cameras whose renderer is built differently (``bundle_draws``, the window or
    ``PHANIM_GPU_TIER``) do not share one. Build a camera inside
    ``fresh_renderer`` to compare against a newly built renderer.
    """
    from phanimlib import _phanim

    create = _phanim.RustRenderer
    natives = {}

    def reuse(*args):
        key = (args, os.environ.get("PHANIM_GPU_TIER"))
        if key in natives:
            natives[key].new_generation()
        else:
            natives[key] = create(*args)
        return natives[key]

    reuse.create = create
    with patch.object(_phanim, "RustRenderer", reuse):
        yield


@contextmanager
def fresh_renderer():
    """Give new cameras a renderer of their own inside ``shared_renderer``."""
    from phanimlib import _phanim

    create = getattr(_phanim.RustRenderer, "create", _phanim.RustRenderer)
    with patch.object(_phanim, "RustRenderer", create):
        yield


def member_state(mob) -> tuple:
    """A plain copy of what one mobject draws with and of its simple attributes."""
    from phanimlib.mobject.mobject import _SNAPSHOT_SKIP_ATTRS

    attributes = {"depth_test": bool(mob.depth_test)}
    for name, value in mob.__dict__.items():
        if name in _SNAPSHOT_SKIP_ATTRS:
            continue
        if isinstance(value, np.ndarray):
            attributes[name] = value.copy()
        elif value is None or isinstance(value, (str, int, float, bool)):
            attributes[name] = value
    return (
        type(mob).__name__,
        mob.data.array.copy(),
        mob.uniforms.array.copy(),
        attributes,
    )


def scene_state(scene) -> dict:
    """A plain copy of everything a frame of the scene shows, sharing nothing with it."""
    roots = [scene.camera.frame, *scene.mobjects]
    return {
        "time": float(scene.time),
        # Its values are frozen copies already
        "render_state": dict(scene.camera.render_state.snapshot()),
        "members": [member_state(mob) for root in roots for mob in root.get_family()],
    }


def member_differences(expected: tuple, actual: tuple) -> dict[str, float]:
    """What differs between two ``member_state`` results, and by how much.

    Arrays are compared byte by byte. The size of a difference is infinite where
    it cannot be expressed as a number.
    """
    if expected[0] != actual[0]:
        return {"type": float("inf")}
    differences = {}

    def compare(name, left, right):
        arrays = isinstance(left, np.ndarray) + isinstance(right, np.ndarray)
        if arrays == 1:
            differences[name] = float("inf")
            return
        if arrays == 0:
            if left == right or left != left and right != right:
                return
            numbers = isinstance(left, (int, float)) and isinstance(right, (int, float))
            differences[name] = abs(left - right) if numbers else float("inf")
            return
        if left.dtype != right.dtype or left.shape != right.shape:
            differences[name] = float("inf")
        elif left.dtype.names:
            for field in left.dtype.names:
                compare(f"{name}.{field}", left[field], right[field])
        elif left.tobytes() != right.tobytes():
            report = array_report(left, right)
            differences[name] = report["max_abs_diff"] or 0.0

    compare("data", expected[1], actual[1])
    compare("uniforms", expected[2], actual[2])
    for name in sorted(expected[3].keys() | actual[3].keys()):
        compare(name, expected[3].get(name), actual[3].get(name))
    return differences


def scene_differences(expected: dict, actual: dict) -> list[str]:
    """Describe what differs between two ``scene_state`` results, one line each."""
    lines = []
    if expected["time"] != actual["time"]:
        lines.append(f"time: {expected['time']} != {actual['time']}")
    settings, found = expected["render_state"], actual["render_state"]
    lines.extend(
        f"render state {name}: {settings[name]!r} != {found[name]!r}"
        for name in settings if settings[name] != found[name]
    )
    left, right = expected["members"], actual["members"]
    if [member[0] for member in left] != [member[0] for member in right]:
        names = [[member[0] for member in side] for side in (left, right)]
        return [*lines, f"members: {names[0]} != {names[1]}"]
    for index, pair in enumerate(zip(left, right)):
        lines.extend(
            f"member {index} ({pair[0][0]}) {name}: off by {size:g}"
            for name, size in member_differences(*pair).items()
        )
    return lines


def record_with_truth(scene_class, *, fps: int = 10, **kwargs) -> tuple:
    """Run a scene without drawing and return it with the state of every video frame.

    The states are copied at the moment the frame would be written, so they do not
    depend on the timeline. They are keyed by time, rounded to a nanosecond.
    """
    truth = {}
    scene = scene_class(
        camera_config={"fps": fps},
        file_writer_config={"write_to_movie": False, "quiet": True},
        **kwargs,
    )
    scene.draw_frame = lambda *args, **kwargs: None
    scene.emit_frame = lambda: truth.update({round(scene.time, 9): scene_state(scene)})
    scene.setup()
    scene.timeline.begin_recording()
    scene.construct()
    scene._finish_background_animations()
    scene.timeline.finish_recording()
    return scene, truth
