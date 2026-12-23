# Planets and stars

## Procedural planets

`Planet` is a `Sphere` with a procedural surface shader. It needs no texture
file. Continents, oceans, polar ice, clouds, night-side city lights, and an
atmosphere rim are generated in the shader:

```python
planet = Planet(
    radius=1.0,
    ocean_color="#1b4f9c",
    land_color="#3f7a3a",
    ice_color="#e8f1f8",
    cloud_color="#f2f4f7",
    atmosphere_color="#6fa8ff",
    cloud_amount=0.45,
    cloud_speed=0.02,
    atmosphere=0.35,
    night_lights=0.35,
    sea_level=0.52,
    sun_direction=(1.0, 0.6, 0.8),
    seed=0.0,
)
self.add(SpaceSkybox(), planet)
```

`sun_direction` is the world-space direction from the planet toward the sun.
It is normalized automatically. The surface pattern is attached to the
sphere's own coordinates, so rotating or moving the planet moves the surface
with it. `cloud_speed` moves the clouds with scene time. `seed` changes the
continent layout. `sea_level` moves the coastline: higher values give less
land. `cloud_amount` controls cloud coverage, `night_lights` controls the
warm city lights on the dark side, and `atmosphere` controls the rim glow.

Change parameters while the scene runs with the setters, for example
`planet.set_sun_direction(...)`, `planet.set_cloud_amount(...)`,
`planet.set_sea_level(...)`, `planet.set_seed(...)`, and
`planet.set_colors(ocean_color=..., land_color=..., ice_color=...,
cloud_color=..., atmosphere_color=...)`. They work with updaters and
`planet.animate.set_cloud_amount(...)`. Color arguments accept the same values
as the constructor, so color animations interpolate smoothly between RGB colors:

```python
self.play(
    planet.animate.set_colors(ocean_color="#1b2a6b", land_color="#a8642d")
    .set_cloud_amount(0.75),
    run_time=3,
)
```

`planet.animate.set_*` animations change only the parameters you name. So a
background seed animation and a foreground color animation can run together
without overwriting each other.

`Planet` also accepts the `Sphere` options, including `resolution`.

## Procedural stars

`Star` is a `Sphere` with a procedural star surface shader. It needs no
texture file. Granulation, sunspots, limb darkening, and a rim glow are
formed in the shader:

```python
star = Star(
    radius=1.0,
    temperature=5778.0,
    forced_color=None,
    granulation=0.6,
    activity=0.35,
    rotation_speed=0.05,
    glow=0.35,
    seed=0.0,
)
self.add(SpaceSkybox(), star)
```

`temperature` is the surface temperature in kelvin. It sets the star color
with a blackbody approximation, so cool stars look red-orange, the Sun-like
default looks white-yellow, and hot stars look blue-white. Pass
`forced_color` (or call `star.set_forced_color(...)`) to override the
temperature color, for example `star.set_forced_color("#3dff6e")` for a green
star. Call `star.clear_forced_color()` to return to the temperature color.

`granulation` controls the contrast of the bright convection cells,
`activity` controls how many dark sunspots appear, `rotation_speed` churns
the surface with scene time, `glow` controls the rim glow, and `seed` changes
the surface pattern. The setters `set_temperature`, `set_forced_color`,
`clear_forced_color`, `set_granulation`, `set_activity`,
`set_rotation_speed`, `set_glow`, and `set_seed` work with updaters and
`star.animate.set_*`:

```python
self.play(
    star.animate.set_temperature(12000.0).set_activity(0.5),
    run_time=3,
)
self.play(star.animate.set_forced_color("#3dff6e"), run_time=2)
```

Like `Planet`, `star.animate.set_*` animations change only the parameters you
name, so several can run together without overwriting each other. `Star`
also accepts the `Sphere` options, including `resolution`.
