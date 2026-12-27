"""The 3x4 matrix which places a mesh in the world, see Mobject.get_transform.

Its rows are the x, y and z of the result, and its last column the translation. The
shaders read it the same way round, see world_point in inserts/surface_mesh.wgsl,
as does Rust, see phanim-core/src/transform.rs.
"""

from __future__ import annotations

import numpy as np

IDENTITY = np.eye(3, 4, dtype=np.float32)
IDENTITY.flags.writeable = False


def is_identity(model: np.ndarray) -> bool:
    return bool((model == IDENTITY).all())


def place(points: np.ndarray, model: np.ndarray) -> np.ndarray:
    """Where the points of a mesh are in the world."""
    model = np.asarray(model, dtype=np.float64)
    placed = np.asarray(points, dtype=np.float64) @ model[:, :3].T + model[:, 3]
    return placed.astype(np.float32)


def place_normals(normals: np.ndarray, model: np.ndarray) -> np.ndarray:
    """
    Unit normals of a mesh as they are in the world. This is the inverse transpose of the
    linear part, written as cofactors so that a flat matrix still gives a direction.
    """
    first, second, third = np.asarray(model, dtype=np.float64)[:, :3].T
    cofactors = np.column_stack([
        np.cross(second, third), np.cross(third, first), np.cross(first, second),
    ])
    if np.dot(first, cofactors[:, 0]) < 0:
        cofactors = -cofactors
    placed = np.asarray(normals, dtype=np.float64) @ cofactors.T
    lengths = np.linalg.norm(placed, axis=1, keepdims=True)
    return (placed / np.where(lengths > 0, lengths, 1.0)).astype(np.float32)


def compose(
    matrix: np.ndarray,
    offset: np.ndarray,
    about_point: np.ndarray | None,
    model: np.ndarray,
) -> np.ndarray:
    """The matrix of `model`, followed by a linear map about a point and then a shift."""
    model = np.asarray(model, dtype=np.float64)
    about = np.zeros(3) if about_point is None else about_point
    result = np.empty((3, 4))
    result[:, :3] = matrix @ model[:, :3]
    result[:, 3] = matrix @ (model[:, 3] - about) + about + offset
    return result


def blend_along(path_func, first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    """
    The matrix part of the way from one to another, where points go along an affine path:
    that of the images of the origin and the unit vectors.
    """
    def images(model):
        model = np.asarray(model, dtype=np.float64)
        return np.vstack([model[:, 3], (model[:, :3] + model[:, 3:]).T])

    origin, *ends = path_func(images(first), images(second), alpha)
    return np.column_stack([*(end - origin for end in ends), origin])
