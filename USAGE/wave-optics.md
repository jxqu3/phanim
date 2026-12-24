# Wave-optics patterns

`SlitPattern`, `AiryPattern` and `WaveSources` draw interference and diffraction
patterns for explaining wave optics.

**They are illustrative.** Each one evaluates a textbook formula per pixel. They
are not a wave simulation, and they are unrelated to
[ray tracing](ray-tracing.md): the ray-traced prism, grating and thin film do not
produce true diffraction, and no object in the scene affects these patterns. Say
so in your video if it matters to your audience; nothing is written on screen for
you.

Run the example with:

```powershell
uv run phanim example_scenes/pbr.py WaveOpticsShowcase
```

## Screens

```python
slits = SlitPattern(
    wavelength=550,      # nm
    slit_width=20,       # micrometres
    separation=100,      # micrometres, center to center
    n_slits=2,           # 1 gives single-slit diffraction
    distance=1,          # metres to the screen
    screen_width=0.1,    # metres the rectangle's width stands for
    width=8, height=2,   # size in the scene
)
airy = AiryPattern(wavelength=550, aperture=100, distance=1, screen_width=0.05)

self.add(slits)
self.play(slits.animate.set_separation(160))
self.play(slits.animate.set_wavelength(650))
```

The formulas are the far-field (Fraunhofer) ones, which assume the screen is far
compared with `aperture ** 2 / wavelength`.

Animatable setters are `set_wavelength`, `set_brightness`, `set_distance`,
`set_slit_width`, `set_separation` and `set_aperture`.

## Point sources

A top view of up to 16 coherent sources, each falling off as `1 / sqrt(r)`:

```python
field = WaveSources(
    sources=[(-1, 0), (1, 0)],   # (x, y[, amplitude[, phase]])
    wavelength=0.5,              # scene units
    display="field",             # or "intensity" for the time average
)
field.start_oscillating(frequency=1)   # periods per second
```

Positions are measured from the rectangle's center. `set_sources`,
`set_display` and `set_phase` change it later; `field.clear_updaters()` stops the
motion.

## Looks

All three take `color` (replaces the wavelength's color; `WaveSources` defaults
to blue), `brightness` and `opacity`. Raise `brightness` to bring out faint outer
fringes: values clip at full intensity, so the center of an Airy disk saturates.
Fringes finer than a pixel fade to their average instead of forming moire.

They are unlit pictures that can be moved, rotated into 3D as a detector screen,
or pinned with `fix_in_frame()`. They do not cast light on other objects.
