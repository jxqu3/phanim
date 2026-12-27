from __future__ import annotations

import math

import numpy as np

from phanimlib import _phanim
from phanimlib.constants import OUT
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.space_ops import get_norm
from phanimlib.utils.space_ops import rotation_matrix_transpose

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from phanimlib.typing import Vect3, Vect3Array


STRAIGHT_PATH_THRESHOLD = 0.01


def straight_path(
    start_points: np.ndarray,
    end_points: np.ndarray,
    alpha: float
) -> np.ndarray:
    """
    Same function as interpolate, but renamed to reflect
    intent of being used to determine how a set of points move
    to another set.  For instance, it should be a specific case
    of path_along_arc
    """
    return interpolate(start_points, end_points, alpha)


def is_affine_path(path_func: Callable) -> bool:
    """
    Whether moving the images of a mesh along the path is the same as moving it by a
    blended matrix. A path function of your own may set `affine = True` to say so.
    """
    return path_func is straight_path or getattr(path_func, "affine", False)


class _ArcPath:
    """Moves points to others along circular arcs, see path_along_arc."""

    def __init__(self, angles: np.ndarray, axis: Vect3):
        # Animations blend whole arrays with this one, see StructuredArray.interpolate
        self.native = _phanim.ArcPath(angles, axis)
        # A single angle turns every point alike
        self.affine = np.size(angles) == 1

    def __call__(
        self, start_points: Vect3Array, end_points: Vect3Array, alpha: float
    ) -> Vect3Array:
        start, end = (
            np.ascontiguousarray(points, dtype=np.float64).ravel()
            for points in (start_points, end_points)
        )
        return self.native.points(start, end, float(alpha)).reshape(np.shape(start_points))

    def __deepcopy__(self, memo) -> _ArcPath:
        # It never changes, and animations are copied with their path
        return self


def path_along_arc(
    arc_angle: float | Tuple[float, float] | np.ndarray,
    axis: Vect3 = OUT
) -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    """
    arc_angle can be a single angle, or a pair of angles, in which case
    the range of all angles between that pair will be used.

    If vect is vector from start to end, [vect[:,1], -vect[:,0]] is
    perpendicular to vect in the left direction.
    """
    if np.ndim(arc_angle) == 0 and abs(arc_angle) < STRAIGHT_PATH_THRESHOLD:
        return straight_path
    if get_norm(axis) == 0:
        axis = OUT
    return _ArcPath(np.atleast_1d(np.asarray(arc_angle, dtype=np.float64)), axis)


def clockwise_path() -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    return path_along_arc(-np.pi)


def counterclockwise_path() -> Callable[[Vect3Array, Vect3Array, float], Vect3Array]:
    return path_along_arc(np.pi)
