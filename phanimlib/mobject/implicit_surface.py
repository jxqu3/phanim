from __future__ import annotations

from collections import OrderedDict

import numpy as np

from phanimlib.constants import BLUE
from phanimlib.mobject.types.surface import Surface

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Self, Tuple

    from phanimlib.typing import ManimColor


__all__ = ["ImplicitSurface"]


class ImplicitSurface(Surface):
    """
    The surface where a function of three variables equals a level:
    f(x, y, z) = level.

    The function is sampled over a box made of grid cells. Every cell the surface
    passes through gets its piece of the surface from the Rust marching-cubes
    kernel, as a list of triangles. Pass any callable which takes x, y and z as
    arrays and returns the field values at those points:

        def torus(x, y, z):
            return (np.sqrt(x**2 + y**2) - 2)**2 + z**2 - 0.5**2

        surface = ImplicitSurface(torus, x_range=(-3, 3), y_range=(-3, 3), z_range=(-1, 1))

    The mesh is stored on the mobject like any other surface, so it can be moved,
    scaled, rotated and faded. Changing the function's parameters with `set_level`,
    `set_func`, `set_bounds` or `set_grid_resolution` rebuilds it in place, which
    makes it usable from an updater for animation. Meshes are kept in a small
    in-memory cache keyed by the sampled values and the sampling box, so building
    the same surface again does not extract it again.

    A Surface normally holds a grid of points which the shader turns into a mesh.
    This one instead holds triangles directly, which is what a shader resolution of
    zero tells it to read, so its `get_resolution()` is always `(0, 0)` and its
    sampling resolution is kept separately, see `get_grid_resolution`.
    """

    # One record per corner of a triangle, as the triangle list of a resolution zero
    # surface is read, see inserts/surface_mesh.wgsl and TexturedGeometry
    verts_per_record: int = 1

    _cache: "OrderedDict[bytes, np.ndarray]" = OrderedDict()
    _cache_limit: int = 24
    _cache_hits: int = 0
    _cache_misses: int = 0

    def __init__(
        self,
        func: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        x_range: Tuple[float, float] = (-1.0, 1.0),
        y_range: Tuple[float, float] = (-1.0, 1.0),
        z_range: Tuple[float, float] = (-1.0, 1.0),
        resolution: int | Tuple[int, int, int] = 40,
        level: float = 0.0,
        color: ManimColor = BLUE,
        **kwargs,
    ):
        if not callable(func):
            raise TypeError("ImplicitSurface needs a callable func(x, y, z)")
        self.func = func
        self.x_range = tuple(float(value) for value in x_range)
        self.y_range = tuple(float(value) for value in y_range)
        self.z_range = tuple(float(value) for value in z_range)
        self.grid_resolution = self._normalize_resolution(resolution)
        self.level = float(level)
        self._lowered_for = None
        self._lowered_program = None
        super().__init__(
            color=color,
            u_range=(0.0, 1.0),
            v_range=(0.0, 1.0),
            closed_axes=(False, False),
            # Zero says the records are a list of triangles rather than a grid,
            # see Surface.has_grid and inserts/surface_mesh.wgsl
            resolution=(0, 0),
            **kwargs,
        )

    @staticmethod
    def _normalize_resolution(resolution: int | Tuple[int, int, int]) -> Tuple[int, int, int]:
        if isinstance(resolution, (int, np.integer)):
            result = (int(resolution),) * 3
        else:
            result = tuple(int(value) for value in resolution)
        if len(result) != 3:
            raise ValueError("resolution must be an int or a tuple of three ints")
        if min(result) < 2:
            raise ValueError("resolution must be at least 2 along each axis")
        return result

    def init_points(self) -> None:
        self.rebuild()

    def get_level(self) -> float:
        return self.level

    def set_level(self, level: float) -> Self:
        level = float(level)
        if level != self.level:
            self.level = level
            self.rebuild()
        return self

    def get_func(self) -> Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        return self.func

    def set_func(self, func: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> Self:
        if not callable(func):
            raise TypeError("ImplicitSurface needs a callable func(x, y, z)")
        self.func = func
        self._lowered_for = None
        self._lowered_program = None
        return self.rebuild()

    def set_bounds(
        self,
        x_range: Tuple[float, float] | None = None,
        y_range: Tuple[float, float] | None = None,
        z_range: Tuple[float, float] | None = None,
    ) -> Self:
        if x_range is not None:
            self.x_range = tuple(float(value) for value in x_range)
        if y_range is not None:
            self.y_range = tuple(float(value) for value in y_range)
        if z_range is not None:
            self.z_range = tuple(float(value) for value in z_range)
        return self.rebuild()

    def get_grid_resolution(self) -> Tuple[int, int, int]:
        return self.grid_resolution

    def set_grid_resolution(self, resolution: int | Tuple[int, int, int]) -> Self:
        resolution = self._normalize_resolution(resolution)
        if resolution != self.grid_resolution:
            self.grid_resolution = resolution
            self.rebuild()
        return self

    def get_num_triangles(self) -> int:
        return len(self.data) // 3

    def rebuild(self) -> Self:
        """Sample the function on the grid and replace the mesh with the new surface."""
        from phanimlib import _phanim

        if self._lowered_for is not self.func:
            from phanimlib._engine.expr import try_lower_function

            self._lowered_for = self.func
            self._lowered_program = try_lower_function(self.func, expected_arity=3)

        if self._lowered_program is not None:
            lowered = self._lowered_program
            bindings = lowered.evaluate_bindings()
            field_flat, key = _phanim.implicit_sample_compiled(
                lowered.program,
                bindings,
                self.x_range,
                self.y_range,
                self.z_range,
                self.grid_resolution,
                self.level,
            )
            key = bytes(key)
        else:
            nx, ny, nz = self.grid_resolution
            xs = np.linspace(self.x_range[0], self.x_range[1], nx)
            ys = np.linspace(self.y_range[0], self.y_range[1], ny)
            zs = np.linspace(self.z_range[0], self.z_range[1], nz)
            X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
            values = np.asarray(self.func(X, Y, Z), dtype=np.float64)
            try:
                values = np.broadcast_to(values, X.shape)
            except ValueError as error:
                raise ValueError(
                    "ImplicitSurface func must return values broadcastable to the "
                    f"sampling grid {X.shape}, got shape {values.shape}"
                ) from error
            field_flat = np.ascontiguousarray(values - self.level, dtype=np.float64).reshape(-1)
            key = bytes(
                _phanim.implicit_mesh_key(
                    field_flat,
                    self.x_range,
                    self.y_range,
                    self.z_range,
                    self.grid_resolution,
                )
            )

        def build_points() -> np.ndarray:
            points_flat = _phanim.implicit_mesh_only(
                field_flat,
                self.x_range,
                self.y_range,
                self.z_range,
                self.grid_resolution,
            )
            return np.asarray(points_flat, dtype=np.float32).reshape(-1, 3)

        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            ImplicitSurface._cache_hits += 1
            points = cached
        else:
            points = build_points()
            ImplicitSurface._cache_misses += 1
            self._cache[key] = points
            while len(self._cache) > self._cache_limit:
                self._cache.popitem(last=False)

        # A new mesh goes where the old one was moved to
        transform = self.get_transform()
        self.set_points(points)
        return self.set_transform(transform)

    @classmethod
    def clear_cache(cls) -> None:
        """Forget every mesh kept from earlier builds."""
        cls._cache.clear()
        cls._cache_hits = 0
        cls._cache_misses = 0

    @classmethod
    def cache_info(cls) -> dict[str, int]:
        """How many meshes are kept, how many may be, and how many requests hit or missed."""
        return {
            "size": len(cls._cache),
            "limit": cls._cache_limit,
            "hits": cls._cache_hits,
            "misses": cls._cache_misses,
        }
