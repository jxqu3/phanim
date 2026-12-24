# Style modifiers and themes

`DrawnStyle` adds a jittered second contour, `CartoonStyle` adds a bold
backstroke, and `ColoredPencilStyle` adds clipped pencil hatching to filled
vector shapes. Apply a modifier directly to one object, or use a `Theme` to style
objects added to a scene while that theme is active:

```python
from phanimlib import *

shape = Circle(color=BLUE, fill_opacity=1)
DrawnStyle(roughness=0.02).apply(shape)

class ThemedScene(Scene):
    def construct(self):
        self.set_theme(Theme(
            DrawnStyle(seed=4),
            CartoonStyle(width=7),
        ))
        self.add(Circle(color=YELLOW, fill_opacity=1))
```

`NeonTheme` is a ready-made theme for the neon look: it gives vector shapes
a 2-wide stroke and closed paths a 0.5 fill, text glyphs included. Open paths
such as field lines and plain lines stay unfilled, so they do not gain a
background:

```python
class NeonScene(Scene):
    def construct(self):
        self.set_theme(NeonTheme())
        self.add(Circle(color=TEAL), Square(color=PURPLE, side_length=2))
        self.add(Text("Neon"))
```

Use `NeonStyle` directly for one object, and `theme.neon_style.set_params(...)`
to animate the fill opacity or stroke width.

For a colored-pencil fill, the solid base fill is transparent by default, so
only the pencil marks show. Set `base_fill_opacity` for a light paper tint, and
set `crosshatch=True` to add a second hatch direction:

```python
shape = Square(color="#F2A36B", fill_opacity=1)
ColoredPencilStyle(
    outline_color="#DED9FF",
    hatch_color="#7B3E35",
    spacing=0.045,
    crosshatch=True,
).apply(shape)
```

## Fill, stroke, and vertex shader styles

`ShaderStyle` inserts WGSL into either the `fragment` or `vertex` stage. Fragment
styles target vector fills/strokes and 3D surface fills. They can read `color`,
world-space `point`, `normal`, `frame.time`, and the four values in
`mob.style_params`, then write the resulting `vec4f` to `color`:

```python
water = Rectangle(width=10, height=5, fill_opacity=1)
WaterShader(frequency=4.2, speed=1.3, foam=0.16).apply(water)

sphere = Sphere(radius=1.5)
WaterShader().apply(sphere)
```

`WaterShaderExample` in `test.py` shows an animated water fill. To
write a custom `ShaderStyle`, pass a WGSL snippet and optionally select
`target="fill"` or `target="stroke"` and four numeric `params`. A fragment snippet reads and
writes `color` in linear light: wrap colors written as in a hex code in `srgb_to_linear(...)`, and
use `linear_to_srgb(...)` to go back.

Vertex styles run before projection and can mutate `point` and `normal`. This
lets a style displace geometry over time. Vertex styles work on vector fills,
vector strokes, and 3D surfaces (surface objects have only the fill target):

```python
waves = ShaderStyle(
    "point += normal * (0.22 * sin(point.x * 4.0 + frame.time * 2.0));",
    target="fill",
    stage="vertex",
)
waves.apply(Sphere(radius=2))
```

`VertexShaderStyleExample` in `example_scenes/styles.py` shows the animated surface
displacement:

```powershell
uv run phanim example_scenes/styles.py VertexShaderStyleExample
```

## Animating style parameters

Every style can update its parameters after it has been applied. Use an updater
with a `ValueTracker` to animate them. Seeking in the timeline restores the
style, because the styled mobject data and uniforms are saved in each frame:

```python
water = WaterShader(frequency=4.2, speed=1.3, foam=0.16)
water.apply(shape)
frequency = ValueTracker(4.2)
frequency.add_updater(lambda t: water.set_frequency(t.get_value()))
self.add(shape, frequency)
self.play(frequency.animate.set_value(9.0), run_time=3)
```

`ShaderStyle.set_params((a, b, c, d))` changes the four `mob.style_params`
values on every mobject the style was applied to. `WaterShader` also accepts
named parameters with `set_params(frequency=..., speed=..., foam=...)`, and has
`set_frequency`, `set_speed`, and `set_foam`.

Geometry styles use `set_params(...)` with their constructor names and rebuild
their added decorations:

```python
drawn = DrawnStyle(roughness=0.01)
drawn.apply(shape)
drawn.set_params(roughness=0.06, stroke_width=3.0)

cartoon = CartoonStyle(color=WHITE, width=5)
cartoon.apply(other_shape)
cartoon.set_params(width=12)

pencil = ColoredPencilStyle(spacing=0.08)
pencil.apply(filled_shape)
pencil.set_params(spacing=0.05, crosshatch=True)
```

`CartoonStyle` also has `set_color` and `set_width`. `DrawnStyle` has
`set_roughness`, `set_stroke_width`, `set_opacity`, and `set_color`.
`ColoredPencilStyle` has `set_spacing` and `set_crosshatch`. Geometry styles
rebuild their contour or hatch paths on every change, so animating
`ColoredPencilStyle` costs more than animating a shader style.

Run the water example with:

```powershell
uv run phanim test.py WaterShaderExample
```

`self.set_theme(None)` stops the theme from applying to future objects; styling
already applied stays on those objects. Run the visual showcase with:

Use `ColoredPencilShowcase` to preview both crosshatched and single-direction fills.

```powershell
uv run phanim test.py ColoredPencilShowcase
```
