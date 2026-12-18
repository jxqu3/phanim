"""Phase 2D geometry kernel wrappers with Python fallbacks.

Each helper returns ``None`` when the Rust core is not active or the input is
outside the fast-path dtype/shape, so callers keep the original Python
implementation as the reference path.
"""

from __future__ import annotations

import numpy as np


def enabled() -> bool:
    from phanimlib import _engine
    return _engine.core_enabled()


def _core():
    if not enabled():
        return None
    try:
        from phanimlib import _phanim
    except ImportError:
        return None
    return _phanim


def _as_f64_2d(values):
    if not isinstance(values, np.ndarray):
        return None
    if values.dtype not in (np.float64, np.float32) or values.ndim != 2:
        return None
    return np.ascontiguousarray(values, dtype=np.float64)


def transform_points(points, matrix, offset, about=None):
    """Apply an affine map in Rust; return None to fall back to Python."""
    core = _core()
    if core is None:
        return None
    if not isinstance(points, np.ndarray) or points.ndim != 2:
        return None
    input_dtype = points.dtype
    if input_dtype not in (np.float64, np.float32):
        return None
    arr = np.ascontiguousarray(points, dtype=np.float64)
    matrix = _as_f64_2d(matrix)
    offset = np.ascontiguousarray(offset, dtype=np.float64)
    if matrix is None or offset.ndim != 1:
        return None
    if about is not None:
        about = np.ascontiguousarray(about, dtype=np.float64)
        if about.ndim != 1:
            return None
    try:
        flat = core.geometry_transform_points(arr, matrix, offset, about)
        result = np.asarray(flat, dtype=np.float64).reshape((arr.shape[0], matrix.shape[0]))
        return result.astype(input_dtype, copy=False)
    except Exception:
        return None


def bounds(points):
    """Return ``(mins, maxs)`` for an (N, D) float array, or None."""
    core = _core()
    if core is None:
        return None
    arr = _as_f64_2d(points)
    if arr is None or arr.shape[0] == 0:
        return None
    try:
        values = np.asarray(core.geometry_bounds(arr), dtype=np.float64)
        dim = arr.shape[1]
        return values[:dim], values[dim:]
    except Exception:
        return None


def arrays_equal_f32(left, right):
    """Return True/False for flat float32 arrays, or None to use NumPy."""
    core = _core()
    if core is None:
        return None
    if (not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray)
            or left.dtype != np.float32 or right.dtype != np.float32):
        return None
    try:
        return bool(core.geometry_arrays_equal_f32(
            np.ascontiguousarray(left).ravel(),
            np.ascontiguousarray(right).ravel(),
        ))
    except Exception:
        return None


def blend_f32_into(left, right, alpha, out):
    """Blend flat float32 arrays into ``out``; return True when handled."""
    core = _core()
    if core is None:
        return False
    if (not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray)
            or not isinstance(out, np.ndarray)
            or left.dtype != np.float32 or right.dtype != np.float32
            or out.dtype != np.float32):
        return False
    if out.ndim != 1 or not out.flags.writeable:
        return False
    try:
        core.geometry_blend_f32(
            np.ascontiguousarray(left).ravel(),
            np.ascontiguousarray(right).ravel(),
            float(alpha),
            out,
        )
        return True
    except Exception:
        return False


def resize_with_interpolation(array, length):
    """Rust 2D float64 resize-by-interpolation, or None for fallback."""
    core = _core()
    if core is None:
        return None
    arr = _as_f64_2d(array)
    if arr is None or length < 0:
        return None
    if len(arr) == length:
        return array
    if len(arr) == 0:
        return None
    try:
        flat = core.geometry_resize_with_interpolation(arr, int(length))
        return np.asarray(flat, dtype=np.float64).reshape((int(length), arr.shape[1]))
    except Exception:
        return None


def corner_handles(anchors):
    """Midpoint handles for corner anchors, or None for fallback."""
    core = _core()
    if core is None:
        return None
    if not isinstance(anchors, np.ndarray) or anchors.ndim != 2:
        return None
    input_dtype = anchors.dtype
    if input_dtype not in (np.float64, np.float32):
        return None
    arr = np.ascontiguousarray(anchors, dtype=np.float64)
    try:
        flat = core.geometry_corner_handles(arr)
        result = np.asarray(flat, dtype=np.float64).reshape((max(len(arr) - 1, 0), arr.shape[1]))
        return result.astype(input_dtype, copy=False)
    except Exception:
        return None


def path_contains(points, queries):
    """Nonzero fill test for VMobject points against query points, or None."""
    core = _core()
    if core is None:
        return None
    path = _as_f64_2d(points)
    queries = _as_f64_2d(queries)
    if path is None or queries is None or path.shape[1] != 3 or queries.shape[1] != 2:
        return None
    try:
        return np.asarray(core.geometry_path_contains(path, queries), dtype=bool)
    except Exception:
        return None


__all__ = [
    "arrays_equal_f32",
    "blend_f32_into",
    "bounds",
    "corner_handles",
    "enabled",
    "path_contains",
    "resize_with_interpolation",
    "transform_points",
]
