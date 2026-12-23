# Field lines

`FieldLines` draws curves that follow a vector field, so you can see where a
particle would go. It uses its own deterministic RK4 solver, so the same input
and solver mode always give the same curves. Timeline seeking and repeated
renders stay equal.

The field takes coordinates in the coordinate system, like `VectorField`:

```python
import numpy as np
from phanimlib import *

class DipoleFieldScene(Scene):
    def construct(self):
        axes = Axes(x_range=(-6, 6, 1), y_range=(-4, 4, 1))
        self.add(axes)

        def dipole(coords):
            x = coords[:, 0] - 1
            y = coords[:, 1]
            x2 = coords[:, 0] + 1
            r1 = np.hypot(x, y) ** 3
            r2 = np.hypot(x2, y) ** 3
            return np.stack([
                x / r1 - x2 / r2,
                y / r1 - y / r2,
            ], axis=-1)

        self.play(ShowCreation(FieldLines(
            dipole,
            axes,
            density=1.0,
            color_by_magnitude=True,
            arrow_spacing=1.5,
        )))
```

Main options:

- `seeds` gives the start points as coordinates, one row per curve. Without it,
  a grid over the coordinate ranges is used at `density`. A function with no
  arguments is also accepted; it is called again on each `refresh()`, so the
  seeds can follow a moving field, for example points on a circle around a
  moving charge.
- `seed_filter` keeps a part of the grid. It takes the coordinates and returns
  a bool mask.
- `step_size` is the length of one step in frame units. Smaller values are more
  accurate and slower. `max_steps` caps the work per curve.
- `max_length` caps the arc length of each curve.
- `min_magnitude_ratio` stops a curve where the field is weak, for example at a
  point charge.
- `bidirectional` moves backwards from the seed too, so the curve crosses it.
- `arrow_spacing` adds small arrows along each curve to show the direction.
  `None` draws none.
- `color_by_magnitude` colors a curve by the field strength, with
  `magnitude_range` and `color_map`. Turn it off to use `stroke_color`.
- `quality` chooses the solver: `"auto"` (default), `"fast"` or `"accurate"`.
  `"auto"` uses `"fast"` only in a live preview window that is not writing a
  movie. Final movie renders and headless use select `"accurate"`. The fast
  mode uses adaptive RK4 steps: larger steps on straight parts and smaller
  steps on tight bends. It may stop a curve a little earlier than accurate mode
  near a point charge. Set `quality="accurate"` if the preview must match the
  final video exactly.
- `batched` (default `True`) packs all curves into one mobject and all arrowheads
  into one mobject, so the whole `FieldLines` uses at most two GPU draws.
  `lines` and `arrows` stay `VGroup`s. Set `batched=False` to keep one mobject
  per line slot and per arrow for compatibility.

A curve stops at the edge of the coordinate ranges, so give the system ranges
that are large enough for the picture you want.

## Point charge and point mass templates

`ElectrostaticFieldLines` and `GravitationalFieldLines` build the field function
and the default seeds for you. Give them a list of `(position, strength)` pairs
in coordinate-system coordinates:

```python
from phanimlib import *

axes = Axes(x_range=(-6, 6, 1), y_range=(-4, 4, 1))

# Red + charge on the right, blue - charge on the left
electric = ElectrostaticFieldLines(
    [((-1.5, 0), -1.0), ((1.5, 0), 1.0)],
    axes,
    softening=0.05,
    seeds_per_source=16,
    arrow_spacing=1.4,
    stroke_width=2.0,
)

# Two attracting masses
gravity = GravitationalFieldLines(
    [((-2.0, 0), 1.0), ((2.0, 0), 0.6)],
    axes,
    arrow_spacing=1.5,
)
```

- `ElectrostaticFieldLines(charges, coordinate_system)` sums
  `charge * (r - position) / |r - position|^3`. Positive charges push lines out,
  to negative charges or infinity.
- `GravitationalFieldLines(masses, coordinate_system)` sums
  `mass * (position - r) / |r - position|^3`. Positive masses pull lines in.
- `softening` keeps the field finite at each source (default `0.05`).
- `seeds_per_source` places that many seeds at equal angles on a circle around
  each source in 2D (or on a sphere in 3D). In 2D one seed lies on the axis
  between two opposite charges, giving a straight line between them. Only the
  pushing sources are seeded when both signs are present; if there are none,
  the pulling sources are seeded. Set `seeds` to override the default seeds.
- `seed_radius` sets the seed circle or sphere radius. `None` picks a radius
  from the coordinate ranges and the distance between sources.
- All other keyword arguments go to `FieldLines`. The generated field function
  lowers to the same fast Rust evaluator as a hand-written field function.
- `set_source_positions(positions)` moves the sources in place, in the same
  order and count. Call `refresh()` after it, for example from an updater, to
  retrace the field. The default seeds follow the moving sources.

```python
offset = ValueTracker(1.5)
electric = ElectrostaticFieldLines(
    [((-1.5, 0), -1.0), ((1.5, 0), 1.0)], axes,
)
electric.add_updater(
    lambda mob: mob.set_source_positions(
        [(-offset.get_value(), 0), (offset.get_value(), 0)]
    ).refresh()
)
```

## Updating field lines in place

When the field changes over time, call `refresh()` from an updater instead of
rebuilding `FieldLines` every frame. It retraces the current field and writes
into the existing line and arrow mobjects:

```python
import numpy as np

offset = ValueTracker(1.5)

def dipole(coords):
    value = offset.get_value()
    x = coords[:, 0] - value
    y = coords[:, 1]
    x2 = coords[:, 0] + value
    r1 = np.hypot(x, y) ** 3 + 1e-6
    r2 = np.hypot(x2, y) ** 3 + 1e-6
    return np.stack([x / r1 - x2 / r2, y / r1 - y / r2], axis=-1)

field_lines = FieldLines(
    dipole,
    axes,
    density=0.5,
    arrow_spacing=1.5,
)
field_lines.add_updater(lambda mob: mob.refresh())
self.add(field_lines, offset)
```

`refresh()` keeps the seed points fixed unless `seeds` is a function, in which
case it is called again on every refresh. For example, seeds on a circle around
the positive charge at equal angles give evenly spaced lines, including one on
the axis between the charges. A change in seed count rebuilds the drawing.
The point count per line, arrow spacing, arrow size and style stay fixed. If you
change those options, `refresh()` rebuilds the drawing once. The arrow pool can grow on the first updates; after it reaches
the largest count it stays fixed and unused arrows are hidden. For lowerable
field functions and Python callbacks alike, `refresh()` retraces, merges,
smooths, colors and writes into the existing buffers in one Rust call.
