# Implicit surfaces

`ImplicitSurface` draws the surface where a function of three variables equals a
level, `f(x, y, z) = level`. It uses marching cubes inside a sampling box and
needs only NumPy. The function must accept NumPy arrays and return the field
values:

```python
import numpy as np
from phanimlib import *

class GyroidScene(ThreeDScene):
    def construct(self):
        def gyroid(x, y, z):
            return (
                np.sin(x) * np.cos(y)
                + np.sin(y) * np.cos(z)
                + np.sin(z) * np.cos(x)
            )

        surface = ImplicitSurface(
            gyroid,
            x_range=(-np.pi, np.pi),
            y_range=(-np.pi, np.pi),
            z_range=(-np.pi, np.pi),
            resolution=32,
            level=0.5,
            color=TEAL,
        )
        self.add(surface)
        self.wait(2)
```

Main options:

- `x_range`, `y_range` and `z_range` are the limits of the sampling box.
- `resolution` is the number of samples along each axis, as an int or an
  `(nx, ny, nz)` tuple. More samples give a smoother mesh and take longer. The
  default is 40.
- `level` is the field value to draw. The default is 0, so `f(x, y, z) = 0`.
- `color`, `shading` and `depth_test` work as they do for `Surface`.

`SurfaceMesh(surface)` draws the edges of its triangles. It does the same for a `Cube`, a
`TriangularPrism` and imported meshes, without the edges inside flat faces.

The mobject can be moved, rotated, scaled and faded like any other surface. To
animate the shape, change its parameters from an updater. A `ValueTracker` makes
that animation seekable in the timeline:

```python
tracker = ValueTracker(-0.8)
surface = ImplicitSurface(gyroid, x_range=(-np.pi, np.pi),
                          y_range=(-np.pi, np.pi), z_range=(-np.pi, np.pi),
                          level=-0.8)
surface.add_updater(lambda mob: mob.set_level(tracker.get_value()))
self.add(surface, tracker)
self.play(tracker.animate.set_value(0.8), run_time=4)
```

Other methods are `set_func(func)`,
`set_bounds(x_range=..., y_range=..., z_range=...)`,
`set_grid_resolution(resolution)`, `get_level()` and `get_num_triangles()`.

Extracted meshes are kept in a small in-memory cache, keyed by the sampled field
and the sampling box. Building the same surface again, or returning to a level
already shown, reuses the mesh. `ImplicitSurface.clear_cache()` empties the
cache, and `ImplicitSurface.cache_info()` returns its `size`, `limit`, `hits`
and `misses`.

Run the showcase with:

```powershell
uv run phanim example_scenes/math.py ImplicitSurfaceExample
```
