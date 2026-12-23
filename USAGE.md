# Using this ManimGL fork

This repository is a local, editable installation of ManimGL. It requires Python 3.12 or newer.

## System requirements

- [FFmpeg](https://ffmpeg.org/) is required to write video files.
- LaTeX is optional and is needed for `Tex` objects.
- Typst is built into the Rust extension and needs no extra Python package.
- Linux users need Pango and its development headers for text rendering (for Debian or Ubuntu: `sudo apt install ffmpeg libpango1.0-dev`).
- The interactive preview needs a working graphics driver. Timeline audio playback uses the system's default audio output device.

## Install

This is a Python project with a Rust extension. Its metadata and dependencies live in `pyproject.toml`, and the exact versions live in `uv.lock`. [`uv`](https://docs.astral.sh/uv/getting-started/installation/) reads both files and builds the environment for you. It needs Python 3.12 or newer, and `uv` can download that Python for you.

Building this checkout needs the Rust stable toolchain (pinned to 1.97.1 in `rust-toolchain.toml`). Install it with [rustup](https://rustup.rs/). End users who install a binary wheel do not need Rust.

From the repository directory, run one command:

```sh
uv sync
```

This makes `.venv`, installs the dependencies at the versions in `uv.lock`, and builds and installs this checkout in editable mode with `maturin`. The first build compiles the Rust extension (`phanimlib._phanim`) and can take a little time. Editable mode means changes to this checkout are used directly by the environment; Rust changes need another `uv sync`.

Run ManimGL through the project environment:

```sh
uv run phanim example_scenes/basics.py OpeningManimExample
```

`uv run phanim` works the same on Windows, macOS and Linux. `uv run python -m phanimlib ...` also works.

To add a package, run `uv add <name>`. It writes the requirement to `pyproject.toml` and updates `uv.lock`. Use `uv remove <name>` to take a package out again.

`pip` works too. In an environment with Python 3.12, run `pip install -e .`. It also needs the Rust toolchain.

Rust checks for development:

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

The engine is implemented in Rust inside the mandatory compiled extension. All subsystems — core math/bezier/color/layout, vectorized geometry, `field_lines`, `implicit_surface`, Typst/LaTeX/SVG import, the renderer, timeline snapshots and the preview window — have only the Rust path. The old `PHANIM_ENGINE` selector is gone; `phanimlib._engine.engine_info()` remains as a diagnostic helper and reports the available Rust capabilities.

The preview window uses the Rust winit host, which presents finished RGBA frames on its own window-thread wgpu device and keeps the same `Window` methods and event handlers. Windows is the supported preview platform; other platforms need a main-thread winit pump before the window can open. The old GLFW/rendercanvas path and the Python `wgpu` dependency were removed. Because the window runs inside the Python process, Windows shows the Python taskbar icon even though the window host is Rust.

Example scenes live in the `example_scenes/` folder, grouped by category (`basics.py`, `math.py`, `text.py`, `animation.py`, `surfaces.py`, `camera.py`, `styles.py`, `physics.py`, `pbr.py`). You can replace `example_scenes/basics.py OpeningManimExample` with the path to your scene file and the scene class name. To see all command-line options, add `--help`. The old `example_scenes.py` path still works as a shim that re-exports every scene.

To render faster at the same output size, pass `--render_scale` with a percentage. Frames are drawn at that percentage of the output resolution, then scaled back up to the full resolution before they are written:

```sh
uv run phanim example_scenes/basics.py OpeningManimExample -w --render_scale 75
```

The value can be a number like `75` or a percentage like `75%`. The camera setting `render_scale` in the config file takes the same value as a fraction (`0.75` is 75%). The preview window also draws at the scaled size and stretches the frame to the window.

## Typst text and math

Use `Typst` for regular Typst markup and `MathTypst` for math. Typst compilation is built into the Rust extension. Both compile to vector shapes and can be animated like
other mobjects:

```python
from phanimlib import *

class TypstExample(Scene):
    def construct(self):
        title = Typst("*Work* = force × distance", font_size=48)
        equation = MathTypst("W = F · d", font_size=60)
        equation.next_to(title, DOWN)
        self.add(title, equation)
        self.wait(2)
```

`MathTypst` accepts Typst math syntax without surrounding dollar signs. For
example, `MathTypst("sum_(k=1)^n k = (n(n + 1)) / 2")`. Existing `Tex` and
`TexText` objects continue to use LaTeX.

## Fonts

The default typography is **Fira Sans** for text and **Fira Math** for math.
Both are shipped in `phanimlib/fonts/` under the SIL Open Font License, so
nothing has to be installed by hand.

- `Text` and other Pango text use `text.font` from `default_config.yml` /
  `custom_config.yml`.
- Typst documents are compiled with Fira Sans and Fira Math set at the top.
  Override them with `typst_preamble`, which is inserted after those defaults:

  ```python
  Typst(text, typst_preamble="#set text(font: \"Inter\")\n#show math.equation: set text(font: \"STIX Two Math\")")
  MathTypst("x^2", typst_preamble="#show math.equation: set text(font: \"Latin Modern Math\")")
  ```

- LaTeX uses the `neon` template from `tex_templates.yml` (xelatex with
  `fontspec` and `unicode-math`, pointing at the bundled font files). Set
  `tex.template` to another template to change it, or pass
  `template="default"` to a `Tex` call to use the classic Computer Modern setup.

The bundled fonts are unmodified copies of the upstream releases, so the OFL
allows shipping them inside the package; the license texts sit next to them.

## Phase 6 breaking changes

- Mobject storage and tree links are engine-owned. `mob.data`/`mob.uniforms`
  are still NumPy structured arrays (with the same fields, views, resize,
  version and interpolation API), but their bytes live in Rust memory. Escaped
  field views keep their allocation alive; `copy()`/`copy.deepcopy()` produce
  independent arrays.
- `mob.submobjects` and `mob.parents` are list-compatible proxies, not exact
  `list` instances; use normal index/slice/list-style operations. `mob.family`
  is a computed property reflecting the Rust-owned family order rather than a
  mutable Python list cache; `get_family()` returns a normal list of mobjects.
  Internal renderer/preview handles are not public API.

- The compiled extension (`phanimlib._phanim`) is required; the pure-Python
  engine fallback is removed.
- Removed internal Python engine modules: `renderer/gpu.py`,
  `renderer/renderer.py`, `renderer/material.py`, `renderer/pipeline.py` and
  `renderer/shared_buffer.py`. `renderer/gpu` exports `Gpu`/`Renderer` are no
  longer available; `CustomQuad`-style mobjects still use drawing descriptors
  from `renderer/drawing.py` and texture sources from `renderer/texture.py`.
- `PHANIM_ENGINE` is ignored; `phanimlib._engine.engine_info()` is diagnostic
  only and reports Rust.
- Dependencies removed: `wgpu`, `rendercanvas`, `svgelements`, and the optional
  Python `typst` extra. Typst compilation is built into the extension.
- `FieldLines` tracing needs an affine coordinate system; the removed Python
  nonlinear integrator fallback no longer exists.
- `ImplicitSurface` uses only the Rust marching-cubes kernel; the Python
  reference table and `_marching_cubes` helper were removed.
- `SVGMobject`/`Typst` import uses only the Rust SVG/Typst importer.

Colors set inside the Typst document with `#text(fill: ...)` are kept by
default. Pass `color=...` (or `fill_color=...`) to replace every fill with one
color. Compiled SVGs and glyph outlines are cached by text and preamble, so
repeated `Typst` and `MathTypst` objects and shared glyphs are much faster.

## Skyboxes

`Skybox("skybox.png")` displays an equirectangular image behind the scene.
For a generated background that needs no image asset, use `SpaceSkybox`:

```python
self.add(SpaceSkybox(
    star_density=1.0,
    nebula_strength=0.9,
    twinkle=0.18,
))
```

`ProceduralSkybox` is the reusable base class. Pass WGSL that defines
`procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) -> vec4f`;
the supplied function can include helper functions. `direction` is a normalized
world-space view ray, and `params` is the four-float block supplied to the
constructor:

```python
gradient_shader = """
fn procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) -> vec4f {
    let blend = smoothstep(-0.8, 0.6, direction.y);
    return vec4f(mix(vec3f(0.01, 0.02, 0.08), vec3f(0.2, 0.45, 0.8), blend), 1.0);
}
"""
self.add(ProceduralSkybox(gradient_shader))
```

`SpaceSkybox` inherits from `ProceduralSkybox` and supplies a star-and-nebula
shader. `SpaceShowcase` demonstrates it with a procedural `Planet` whose orbit
starts with `self.play_bg(...)`, so the title and planet parameter animations
(including color changes) run at the same time:

```powershell
uv run phanim example_scenes/surfaces.py SpaceShowcase
```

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

## PBR materials

3D surfaces can use a physically based shading path instead of the legacy
Phong-style lighting. It is opt-in per mobject:

```python
sphere = Sphere(radius=1.0, resolution=(48, 24))
sphere.set_pbr(metallic=1.0, roughness=0.25)
```

`set_pbr` takes `metallic`, `roughness`, `specular`, `enabled`, `emission`,
`emission_strength`, `transmission` and `ior`. Values are clamped to their
physical ranges; `ior` must be at least 1.0. Giving a material value turns PBR
on; `set_pbr(enabled=False)` returns to the legacy path. `specular=0.5` is the
usual dielectric reflectance, and metals take their reflectance from the
surface color. Emission is added after the reflected light:

```python
lamp.set_pbr(emission=ORANGE, emission_strength=1.0)
```

A `PBRGroup` is a shading scope: every eligible 3D surface inside it uses PBR,
with `default_material` as the fallback. Per-object materials override it
(imported glTF materials count as per-object materials):

```python
gallery = PBRGroup(
    wall, floor, sphere,
    default_material=PBRMaterial(metallic=0.0, roughness=0.85),
)
sphere.set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.15))
self.add(gallery)
```

`PBRMaterial` takes `metallic`, `roughness`, `specular`, `emission`,
`emission_strength`, `base_color`, `transmission` and `ior`. RT options such
as `rt_reflections`, `rt_reflection_samples`, `rt_shadow_samples` and
`rt_ao_samples` are set with `set_pbr` on a mobject or `PBRGroup`. The group stores this fallback in
`group.default_material`. A material applies its values when passed to
`PBRGroup` or `set_pbr_material`; if you change a field on the material later,
call `group.set_material(...)` or `set_pbr_material(...)` again to apply it.
Removing a member from a group restores its uniforms and its color.
`PBRGroup(..., ray_tracing="auto")`
accepts `"auto"`, `"on"` or `"off"`. `"auto"` uses hardware ray queries when
the GPU supports them, `"on"` asks for them explicitly, and `"off"` stays
raster-only. Asking for ray tracing on an unsupported GPU logs one warning and
renders normally, so scenes stay portable. When enabled, eligible opaque 3D
surfaces are gathered into GPU acceleration structures, cached by their data
version and bounded by a triangle/memory budget. Surfaces in an RT group trace
ray-traced shadows from the key, fill and rim lights, replacing the raster
shadow map for those surfaces, and can optionally trace ambient occlusion with
`set_pbr(rt_ao=True)` (or `group.set_pbr(rt_ao=True)` for every eligible member).
AO uses `rt_ao_samples` cosine-weighted hemisphere rays (clamped to 1..32,
default 16) and scales only the ambient term; its fixed per-fragment hash is
seeded by `sample_seed` (`pbr_options.w`), so renders are reproducible.
Ray-traced shadows use `rt_shadow_samples` fixed disk samples over the light's
radius (clamped to 1..32, default 16) and are on by default for RT materials;
`set_pbr(rt_shadows=False)` keeps the RT material but falls back to the raster
key-light shadow. `set_pbr(rt_reflections=True)` enables traced reflections for
metallic and low-roughness surfaces. Rough surfaces average
`rt_reflection_samples` rays (clamped to 1..32, default 16) over a cone sized
by roughness; smooth surfaces use one ray. Each ray returns the hit color or
the studio environment on a miss. Higher sample counts give smoother rough
reflections, shadows and AO at a higher render cost;
`set_pbr(rt_shadow_samples=16, rt_ao_samples=16, rt_reflection_samples=24)`
changes the counts without enabling PBR or reflections by itself. In live
preview those per-pixel ray counts are capped at 4 shadow, 8 AO and 8
reflection samples so a 1080p frame stays interactive; recorded frames use the
configured counts. The RT keywords passed to `PBRGroup.set_pbr` become group
defaults instead of per-member overrides. `RayTracingSettings` is the explicit
form:

```python
gallery = PBRGroup(
    room, mirror, glass,
    ray_tracing="on",
    ray_tracing_settings=RayTracingSettings(
        shadows=True,
        ao=True,
        reflections=True,
        shadow_samples=16,
        ao_samples=12,
        reflection_samples=24,
    ),
)
gallery.set_ray_tracing_settings(ao_samples=20)  # update one field
```

`RayTracingSettings` takes `shadows`, `ao`, `reflections`, `sample_seed`,
`shadow_samples`, `ao_samples` and `reflection_samples` (counts clamped to
1..32), and a group also accepts a plain dict of those fields. Its settings are
applied after the group's default material to every eligible member, including
members added later and members with a per-object `set_pbr_material` override,
and are reverted when a member leaves the group. A field a member sets itself
with `set_pbr` overrides the group default for that member only:
`sphere.set_pbr(rt_ao_samples=24)` keeps 24 while the group's other RT fields
still apply. `sphere.clear_ray_tracing_settings("ao_samples")` (or with no
argument for every field) drops those overrides so the group values apply
again. Ray-traced
glass uses `set_pbr(transmission=1.0, ior=1.5)` or the same fields on
`PBRMaterial`: the primary interface is split deterministically into a
reflection and a refracted path, and the path behind it keeps a stack of the
media it has entered. Each interface uses dielectric Fresnel to weight the
transmitted path and adds the reflected term from the studio environment;
total internal reflection still reflects. A closed mesh enters its medium on a
front face and leaves it on a back face, and each medium attenuates by its
absorption. A path crosses at most 8 interfaces (4 in live preview), takes at
most 3 total-internal-reflection bounces (1 in preview), and stops after a
fixed number of segments whatever the geometry. A flat open surface such as a `Square3D` pane
is a thin interface: transmitted light keeps its direction and enters no
medium. Objects seen in reflections and through glass use each surface's own
vertex color, opacity, emission, thin-film coating, textures and normal maps
from their full material record. Those hits sample the five glTF texture slots
from a shared layered atlas at one mip level with a linear filter and the
material's wrap modes; large textures (including 2048 and above) fit in their
own atlas layers, and a texture that still cannot fit is omitted instead of
adding white emission on that hit. MASK-clipped hits are skipped, and
raster-only texture options are not applied on hits. Ray-traced shadows and
ambient occlusion pass through alpha-transparent and transmissive surfaces
with a tinted transmittance (glass tints by its base color): an opaque hit
blocks the ray, and the traversal stops after 8 hits (4 in live preview).
Spectral dispersion, diffraction gratings and thin-film coatings are
evaluated on the primary surface only; secondary interfaces in a path use the
ordinary dielectric Fresnel term. Without hardware ray tracing or outside an
RT group, transmission and IOR are ignored and the surface stays opaque.
BLEND draw-order sorting is still not applied to glTF surfaces.

Ray-traced glass can also disperse light. Give an Abbe number with
`set_pbr(abbe=...)`; a lower Abbe number means more dispersion, and 0 disables
it. Optional band count and absorption tune the cost and tint:

```python
prism.set_pbr(
    transmission=1.0,
    ior=1.55,
    abbe=25,             # 0 disables spectral refraction
    spectral_samples=8,  # wavelength bands, 1-16 (default 8)
    absorption=0.05,     # attenuation per scene unit of travel
)
```

Each transmitted ray is split into `spectral_samples` wavelength bands spread
over the visible spectrum. Each band refracts with its own Cauchy IOR derived
from the d-line `ior` and the Abbe number, and the band radiances are combined
with weights from the CIE 1931 photopic response and tinted by the spectrum of
the band luminances, so dispersion shows as color without brightening the
surface. `absorption` applies Beer-Lambert attenuation over the distance the
ray travels. One band, or Abbe 0, takes the ordinary achromatic refraction
path. The spectral split is evaluated at the primary interface; the refracted
path behind it is the bounded multi-interface path above. The CIE fit is
analytic rather than a measured lookup table.

Three material presets bundle the optical fields. They are ordinary
`PBRMaterial` subclasses, so they work anywhere a material does:

```python
from phanimlib import DispersionMaterial, GratingMaterial, ThinFilmMaterial

prism.set_pbr_material(DispersionMaterial(ior=1.5, abbe=30, absorption=0.02))
grating.set_pbr_material(GratingMaterial(spacing=900, orders=2, efficiency=0.7))
bubble.set_pbr_material(ThinFilmMaterial(thickness=450, ior=1.33))
```

`DispersionMaterial` is transmissive glass with an Abbe number.
In the live preview window, spectral and grating transmission are capped (at
most 8 wavelength bands and the first two diffraction orders) so the fan-out
of secondary rays per pixel stays fast; recorded frames and saved images use
the full settings.

`ThinFilmMaterial` adds an interference coating: `thickness` is in nanometres
and `ior` is the film's index; it tints the reflected and direct specular
light and replaces the Fresnel weight of transmissive surfaces (including
their direct specular lobe) with the film's average reflectance.
`GratingMaterial` turns transmitted light into diffraction orders: `spacing`
is the groove spacing in nanometres (default 1000), `orders` the highest order per side
(0..3) and `efficiency` the share of light moved out of the zero order (0..1).
Order `m` follows `m * lambda = d * (sin(theta_i) - sin(theta_m))`; orders
which cannot propagate are dropped. The grating takes priority over Abbe
dispersion on the same surface, and the grating and the film are applied to
the surface being viewed, not to objects seen in its reflections. The same
fields are available directly with `set_pbr(grating_spacing=...,
grating_orders=..., grating_efficiency=..., thin_film_thickness=...,
thin_film_ior=...)`. These are approximations for illustration, not
wave-optics simulations.

Ray-traced frames also run an automatic edge-preserving denoise before
post-processing: a deterministic multi-pass bilateral filter (default one
pass, 5x5 taps per pass) weighted by depth, surface normal and color. It
keeps silhouettes and texture/shadow edges sharp and skips non-PBR pixels, and
RT-off output is unchanged. The filter is adjustable in Python: add one
`RTDenoise` effect to the camera to tune it or set `enabled=False` to turn it
off:

```python
from phanimlib import RTDenoise

self.add_post_processing_effect(RTDenoise(
    passes=3,           # 1-4 bilateral passes (default 1)
    radius=2,           # 1-4 pixels per pass (default 2)
    color_sigma=0.15,   # color edge tolerance (default 0.15)
    spatial_sigma=1.3,  # spatial falloff (default 1.3)
    color_floor=0.0,    # minimum color weight; 0 keeps edges sharp
    strength=1.0,       # blend with the raw frame, 0-1
))
```

`RTDenoise` has `set_passes`, `set_radius`, `set_color_sigma`,
`set_spatial_sigma`, `set_color_floor`, `set_strength`, `set_enabled` and
`set_params(...)`; `get_params()` returns all settings as a dictionary. More
passes, or a wider radius or color sigma, smooth more noise at a higher cost
and can soften texture detail; the defaults aim for sharp textures and clean
rough reflections. `RTDenoise` always runs before other post-processing
(including SSGI and bloom), is deterministic (no temporal history), and is
ignored on frames without ray tracing. Its settings serialize for timeline
seeking. Very low sample counts can still look noisy; raise
`rt_reflection_samples`, `rt_shadow_samples` or `rt_ao_samples` to trade speed
for quality. `Light(radius=...)` sets the light radius
in scene units for soft shadows; 0 gives hard shadows. `phanimlib._engine.engine_info()`
reports the capability as `ray_tracing` (`available`, `unavailable`, or
`unknown` before a renderer exists). `clear_pbr_material()` drops a per-object
override and returns the member to the group default, or to the legacy path if
there is no group. Nested or overlapping groups form a stack, with the most
recently applied group winning. `set_pbr` applies to the mobject and its family
but skips fixed-in-frame mobjects, which stay on the legacy path.

PBR applies to 3D surfaces (`Surface` and subclasses such as `Sphere`, `Cube`
faces, `TriangularPrism`, `ImplicitSurface`, `Planet` and `Star`).
`TriangularPrism(width, height, depth)` is a real triangular prism (unlike the
scaled-cube `Prism`) drawn as one triangle-list surface, so it takes glass,
dispersion and ray-traced materials directly. 2D vector mobjects, text,
images and videos keep the legacy lighting, so their appearance does not
change. The path uses the scene's key/fill/rim lights from
`camera.set_lighting(...)` plus ambient, and shades surfaces per fragment.
`example_scenes/pbr.py PBRGallery` is the PBR showcase, and
`example_scenes/pbr.py RayTracingShowcase` shows a mirror and a glass sphere with
ray-traced reflections and refraction:

```sh
uv run phanim example_scenes/pbr.py PBRGallery
uv run phanim example_scenes/pbr.py RayTracingShowcase
```

## glTF / GLB models

Load a glTF 2.0 `.gltf` or `.glb` model through `GLTFModel` or `ThreeDModel`.
`ThreeDModel` picks the glTF loader from the file suffix, so existing OBJ code
keeps working:

```python
model = GLTFModel("robot.glb", height=3)
self.add(model)
```

Each triangle primitive becomes a `TriangleMeshSurface` child shaded with the
PBR path. Nodes inherit their parents' transforms, glTF's Y-up frame is rotated
into Phanim's Z-up frame, then `height` and centering are applied like
`ThreeDModel` (pass `height=None` to keep the file's scale). Material factors map
to `pbr_params`/`pbr_emission` and the per-vertex `rgba` base color factor;
`double_sided` controls back-face drawing, `MASK` alpha cutoffs discard, and
base color, metallic-roughness, normal, emissive and occlusion textures are
supported. `COLOR_0` vertex colors multiply the base color, and a primitive's
UVs come from the `texCoord` set its material uses (a material mixing distinct
sets logs a warning and uses the first set). Missing textures use cached
neutral one-pixel images. Embedded
images are written to `<cache>/gltf_images/` and validated with PIL; external
URIs resolve relative to the model file. `material_override=PBRMaterial(...)`
forces one material over every primitive.

The model is a `Group`, so it can be copied, animated, snapshotted in the
timeline, and placed in a `PBRGroup` like any other surface. A `PBRGroup` is
only a shading scope for glTF surfaces: they keep their imported metallic,
roughness, base color, and emission, so wrapping the model does not flatten
its material. Use `material_override=PBRMaterial(...)` on `GLTFModel` or
`surface.set_pbr_material(...)` to replace the imported material. Parsed files
are cached by path and modification time and cleared on hot reload.

Texture wrap modes (`REPEAT`, `MIRRORED_REPEAT`, `CLAMP_TO_EDGE`) are applied
per material; all five slots share one sampler, so a material that mixes wrap
modes uses its first used texture's wrap and logs a warning. glTF sampler
min/magnification filters are not read; Phanim's linear filtering is used.
Limitations in this version: `BLEND` alpha is drawn opaque, normal mapping
derives its tangent frame from screen-space derivatives (glTF tangents are
ignored), and animation, skinning, morph targets and Draco compression are not
supported.

## Shadows

PBR surfaces can receive raster shadows from the key light. Shadows are off by
default, so existing scenes do not change. Turn them on at the camera:

```python
self.camera.set_lighting(key=Light([-5, -2, 7], color=WHITE, intensity=1.3))
self.camera.enable_shadows(resolution=2048, softness=1.0)
```

`enable_shadows` takes `enabled`, `resolution` (square shadow map size, default
2048, capped to the GPU texture limit) and `softness` (default 1.0; 0 gives one
tap, 1 gives a 3x3 PCF kernel with one-texel spacing, and each further step
adds a ring of taps up to 9x9). `enable_shadows(False)` turns shadows off again.
Every opaque, depth-tested 3D surface casts a shadow, including surfaces
outside a `PBRGroup`; clipped surfaces, vectors, text, images and videos do not
cast shadows. PBR shading applies the shadow to the key light only; fill and
rim stay unshadowed. Timeline snapshots save and restore the camera shadow
settings and the key light's shadow fields.

The key `Light` shapes its shadow map: `shadow=True` (default) lets it cast,
`shadow=False` keeps it lit but unshadowed, `shadow_angle` is the cone
half-angle in degrees (default 60), `shadow_distance` is the far plane in scene
units (default 100), `shadow_bias` is extra compare bias in shadow-map depth
units (default 0), and `shadow_target` is the point the light aims at (default
`ORIGIN`). `radius` is the light's radius in scene units for ray-traced soft
shadows (default 0, a hard point light). This raster shadow tier works on every
GPU; in a `PBRGroup` with ray tracing enabled, ray-traced shadows replace the
shadow-map lookup and shadow all three scene lights.

## HDR rendering

By default frames render into an 8-bit target and PBR surfaces tone map inside
their own shader. `camera.enable_hdr(exposure=1.0)` is an opt-in mode that
switches the scene and post-processing targets to half-float and moves PBR tone
mapping to a final display pass:

```python
self.camera.enable_hdr(exposure=1.2)
# ...
self.camera.set_hdr_exposure(0.8)
self.camera.disable_hdr()   # back to the default 8-bit path
```

In HDR mode PBR surfaces keep linear radiance above 1.0, so bloom, GI and
ray-traced reflections see real highlights before tone mapping. The display
pass applies `exposure`, ACES tone mapping and gamma only to PBR pixels (using
the existing PBR stencil mask). Fixed-in-frame vector overlays (text, HUD
shapes) are composited after tone mapping in their own display colors, so they
do not blend against linear radiance; other legacy draws pass through the mask
unchanged. Those split overlays do not take part in bloom or GI for that HDR
frame. The final output is still RGBA8, so readback, video encoding, the window
and golden tests are unchanged. The exposure must be finite and positive.
Multisampling is supported, and the HDR mode is a camera setting, not a
timeline-animated property. Bloom thresholds and `RTDenoise` color sigma now
see linear radiance rather than tone-mapped colors, so retune them for HDR
scenes (a threshold of 1.0 means "above white").

## Background animations

`self.play_bg(...)` starts an animation and returns at once. Later `play` and
`wait` calls move the background animation forward at the same time as the
foreground animation. It takes the same arguments as `self.play(...)`,
including `run_time`, `rate_func`, and `lag_ratio`:

```python
square = Square()
circle = Circle().shift(UP * 2)
self.add(square, circle)

self.play_bg(square.animate.shift(RIGHT * 4), run_time=4)
self.play(circle.animate.shift(DOWN * 2), run_time=1)
self.wait(3)
```

Each timeline frame records the current state of the background animation, so
seeking shows the same in-between states as a render. If `construct` ends while
an animation is still running, the animation jumps to its final state.

## Slides

Mark each slide with `self.add_slide()`. Pass a zone name to move the camera to
that zone at the start of the slide, without a separate `go_to_zone` call:

```python
class Lesson(Scene):
    def construct(self):
        first = self.add_zone("first", move_camera=False)
        first.add(Text("First slide"))
        second = self.add_zone("second", move_camera=False)
        second.add(Text("Second slide"))

        self.add_slide("first")
        self.wait(1)
        self.add_slide("second", camera_direction=OUT, run_time=1.0)
        self.wait(1)
```

`self.add_slide(zone=None, camera_direction=None, run_time=1.0, animate=True, label=None)`
records a slide boundary at the current scene time. If `zone` is given, the
camera moves to that zone with the same options as `go_to_zone`, and
`camera_direction` sets the viewing direction (`OUT` by default). `direction`
is an alias for `camera_direction`. Content before the first `self.add_slide()`
call is kept as an implicit first slide.

Preview the scene as a slide deck with `--slides`:

```sh
uv run phanim --slides path/to/scenes.py Lesson
```

In slides mode the scene builds its timeline off-screen, then the preview starts
with the first slide and pauses at the end of each slide. It does not play the
whole scene before you can navigate. `right` or `space` advances to the next
slide, `left` goes to the previous slide, `home` and `end` go to the first and
last slide, and `[` and `]` also step between slides. A slide with no animation
is shown as a still.

You can also call `self.next_slide()` and `self.previous_slide()` from code.

## Zones and subzones

A zone is a named region of the scene. `self.add_zone(name)` creates one beside
the previous zone and moves the camera to it. The camera views the zone from
`OUT` by default. Add objects with `zone.add(...)` or animate them with
`zone.play(...)`. `self.go_to_zone(name)` moves the camera back to a zone.

A subzone is a smaller region inside a zone. Call `zone.add_subzone(scale, offset)`
with the apparent zoom factor and an offset from the zone origin:

```python
zone = self.add_zone("lesson")
zone.add(Circle(radius=3, color=BLUE))

detail = zone.add_subzone(2.0, RIGHT * 1.5)
detail.add(Dot(color=YELLOW))

self.go_to_subzone(detail)
self.go_to_subzone(zone, "lesson.subzone0")
self.go_to_subzone("lesson", "lesson.subzone0", camera_direction=OUT)
```

`add_subzone(scale=1.0, offset=ORIGIN, name=None, move_camera=True, run_time=1.0, camera_direction=None, direction=None, animate=True)`
creates a `Subzone` group. `scale=2` makes the subzone look twice as large and
moves the camera closer. The camera views the subzone from `OUT` by default.
Pass `camera_direction` (or `direction`) to view it from another direction, like
zones do.

The subzone scales each object you add with `subzone.add(...)` or
`subzone.play(...)` by `1 / scale`. For `scale=2`, the object becomes half its
size. The camera zoom makes it look like the size you wrote. A subzone can
contain more subzones, and their scales multiply. A child of a nested subzone is
scaled by the product of all the scales above it.

`self.go_to_subzone(...)` takes a subzone object or unique name, or a zone name
and a subzone name. It also accepts `camera_direction` (default `OUT`),
`direction`, `run_time` and `animate`. `zone.go_to_subzone(...)` moves to a
subzone of that zone.
Going back to a zone with `go_to_zone` restores the zoom level that zone had
when it was created.

## Post-processing effects

`PostProcessingEffect` is the base class for full-frame GPU effects. Add effects
to the scene in order; each effect reads the previous stage's texture and writes
to a separate output texture. `Bloom` is one implementation, and
`self.add_bloom(...)` remains a convenient shorthand:

```python
bloom = self.add_bloom(threshold=0.6, intensity=1.5, radius=4)
self.add_post_processing_effect(MyPostProcessingEffect(...))
# Later, remove a particular effect:
self.remove_post_processing_effect(bloom)
```

`ShaderPostProcessingEffect` is the public convenience class for custom
single-pass WGSL effects. Its snippet can read or change `color`, and can also
read `uv`, `resolution`, and a four-float `params` vector. You can pass helper
function definitions separately when the shader needs them:

```python
class Invert(ShaderPostProcessingEffect):
    def __init__(self):
        super().__init__(
            "color = vec4f(vec3f(1.0) - color.rgb, color.a);",
        )

self.add_post_processing_effect(Invert())
```

`set_params(...)` updates the uniform vector, and `set_shader_code(...)`
replaces the WGSL snippet. `Posterize` is itself implemented on top of this
class:

```python
posterize = self.add_post_processing_effect(Posterize(levels=4))
posterize.set_levels(6)
```

Effect settings can change while the scene runs, so a `ValueTracker` and an
updater can animate them. Timeline frames save the effect settings, so seeking
restores them too:

```python
bloom = self.add_bloom(intensity=0.0)
bloom_tracker = ValueTracker(0.0)
bloom_tracker.add_updater(lambda t: bloom.set_intensity(t.get_value()))
self.add(bloom_tracker)
self.play(bloom_tracker.animate.set_value(1.5), run_time=2)

posterize = self.add_post_processing_effect(Posterize(levels=2))
level_tracker = ValueTracker(2.0)
level_tracker.add_updater(
    lambda t: posterize.set_levels(round(t.get_value())),
)
self.add(level_tracker)
self.play(level_tracker.animate.set_value(8.0), run_time=2)
```

`Bloom` has `set_intensity`, `set_threshold`, `set_radius`, and `set_params(...)`
for several settings at once. `ShaderPostProcessingEffect` and `Posterize` use
`set_params(...)`, and `get_params()` returns the current four values.
`Posterize.get_levels()` returns the number of color levels.

### Screen-space global illumination (SSGI and SSAO)

`SSGI` is an opt-in, depth-aware post-processing effect that adds approximate
indirect color bleed and contact darkening to PBR surfaces. It is off by
default, so scenes without it render exactly as before. Add it to a 3D scene
with PBR surfaces (`set_pbr(...)`, a `PBRGroup`, or an imported glTF/GLB model):

```python
from phanimlib import *

class SSGIScene(ThreeDScene):
    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.12,
            key=Light([-3, -2, 8], color=WHITE, intensity=1.2),
        )
        floor = Square3D(side_length=5, resolution=(4, 4), color=RED)
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=0.8, resolution=(28, 18), color="#f2f2f2")
        sphere.move_to([0, 0, 0.8])
        sphere.set_pbr(metallic=0.0, roughness=0.7)
        self.add(floor, sphere)
        self.frame.reorient(20, 65)
        self.add_post_processing_effect(
            SSGI(radius=1.0, intensity=1.8, sample_count=8,
                 half_resolution=True, denoise_steps=2)
        )
```

`SSGI` settings are `radius` (how far rays search in scene units), `intensity`
(strength of the indirect color), `sample_count` (1-64 rays per pixel, default
8; 8-16 is the recommended range), `half_resolution` (trace and denoise GI at
half size, default `True`), `denoise_steps` (depth-aware bilateral blur passes,
0-8, default 2), and `ao_intensity` (contact darkening strength, 0-1, default
0.65). Use `set_radius`, `set_intensity`, `set_sample_count`,
`set_half_resolution`, `set_denoise_steps`, `set_ao_intensity`, or
`set_params(...)`; `get_params()` returns them as a dictionary. GI effects
always composite before `Bloom`, even if they were added after it, so bounced
light can glow.

`SSAO` is the optional ambient-occlusion-only effect, sharing the same depth and
normal reconstruction, half-resolution path, and depth-aware denoiser:

```python
self.add_post_processing_effect(SSAO(radius=0.75, intensity=0.8))
```

`SSAO` takes `radius`, `intensity`, `sample_count`, `half_resolution`, and
`denoise_steps`. Both effects serialize their settings for timeline seeking.
`SSGI` already applies contact AO (`ao_intensity`) from the same trace, so add
`SSAO` only when you want occlusion without color bleed; enabling both repeats
the tracing work.

SSGI reads scene color and depth after the main pass, reconstructs position and
normals from depth, and marches cosine-weighted rays in screen space with a
deterministic per-pixel hash seeded by the frame time (there is no temporal
accumulation). Non-fixed 3D surfaces (the PBR-eligible set, whether or not a PBR
material is actually applied) write a stencil mask bit, so vectors, images, and
2D overlays are not tinted by GI; they still write depth and can block rays.
Other visible draws clear that bit, and fixed-in-frame overlays write no depth
at all, so a HUD title does not cast a GI shadow. MSAA scenes resolve depth
(nearest sample) into a single-sample buffer after the main pass before tracing.

Known v1 limits: without a G-buffer the pass uses normalized lit color as an
albedo proxy, so very bright or very dark materials can over- or under-receive
bounce light, and there are no off-screen light sources or reflections. These
are expected approximations for the non-RT GI tier.

Run the showcase with:

```powershell
uv run phanim example_scenes/surfaces.py PosterizeExample
```

For multi-pass effects or custom GPU layouts, subclass `PostProcessingEffect`
and implement `apply(self, camera, source_texture, output_texture)`. Use the
camera's GPU device and queue to render the source into the output. The
framework uses ping-pong textures between effects, so a pass never samples from
the texture it is currently rendering into.

## Style modifiers and themes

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

### Fill, stroke, and vertex shader styles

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
`target="fill"` or `target="stroke"` and four numeric `params`.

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

### Animating style parameters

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

## Field lines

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

### Point charge and point mass templates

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

### Updating field lines in place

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

## Physics mobjects

`Particle`, `ThreeDParticle`, `BohrAtom` and `ThreeDAtom` build common physics
visuals:

```python
from phanimlib import *

# A 2D circle with a centered label
electron = Particle("-", color=BLUE, radius=0.26)
positron = Particle("+", color=RED, radius=0.26)

# A 3D sphere with a centered label
proton3d = ThreeDParticle("+", color=RED, radius=0.5)

# Carbon-12: 6 protons, 6 neutrons and electron counts per shell
atom = BohrAtom(protons=6, neutrons=6, orbitals=[2, 4])

# The same atom in 3D, with a ball-shaped nucleus and spherical shells
atom3d = ThreeDAtom(protons=6, neutrons=6, orbitals=[2, 4])
```

- `Particle(label="+", color=RED, radius=0.26)` draws a circle with the label
  centered on it. Set `label=None` or `""` for no label. Other options are
  `font_size`, `label_color`, `fill_opacity` and `stroke_width`. The circle is
  `particle.circle` and the label mobject is `particle.label_mobject`.
- `ThreeDParticle(label="+", color=RED, radius=0.4)` is the same in 3D with a
  `Sphere`. Options include `resolution`, `font_size` and `label_color`. The
  sphere is `particle.sphere`.
- `BohrAtom(protons=1, neutrons=0, orbitals=None)` stores `protons`, `neutrons`
  and `orbitals`. `orbitals` is a list of electron counts per shell, for
  example `[2, 8, 1]`. When it is `None`, the protons fill shells with the
  2, 8, 18, 32 pattern. The parts are `atom.nucleus`, `atom.shells` and
  `atom.electrons`. Use `proton_color`, `neutron_color`, `electron_color`,
  `shell_color`, `nucleon_radius`, `electron_radius`, `shell_radius`,
  `shell_spacing` and `shell_stroke_width` to change the look.
- `ThreeDAtom` takes the same arguments as `BohrAtom` plus a few 3D ones. The
  nucleus packs `ThreeDParticle` nucleons into a ball, electrons sit on
  spherical shells drawn as wireframes (`SurfaceMesh` of a `Sphere`), and the
  parts are again `atom3d.nucleus`, `atom3d.shells` and `atom3d.electrons`.
  `particle_resolution` sets the sphere resolution of the nucleons and
  electrons, while `shell_resolution` sets how many meridians and latitudes
  each shell wireframe draws.

Run the still showcase with:

```sh
uv run phanim example_scenes/physics.py PhysicsMobjectsShowcase
```

## Implicit surfaces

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

## Camera keyframes

`camera_keyframe` sets the camera pose at a time on the scene clock. The camera
moves between the poses on a smooth curve. You do not need a `play` call: the
camera moves during any `wait` or animation that covers that time.

```python
class OrbitScene(ThreeDScene):
    def construct(self):
        self.add(SpaceSkybox())
        self.add(Sphere(radius=1.5, color=BLUE))

        height = self.frame.get_height()
        self.camera_keyframe(0.0, theta=-30, phi=70, height=height)
        self.camera_keyframe(3.0, theta=90, phi=45, height=height * 0.7)
        self.camera_keyframe(6.0, theta=210, phi=75, height=height)
        self.wait(6)
```

The arguments:

- `time` is a time in seconds on the scene clock. `None` means the current time.
- `theta`, `phi` and `gamma` are the Euler angles in degrees, as in
  `frame.reorient`. `phi` is the polar angle.
- `center` moves the point the camera looks at. `height` changes the zoom.
- Give only the parts that this keyframe must hold. A part that is not given
  keeps the value of the keyframes around it. A part that no keyframe gives is
  never touched by the track.

How it behaves:

- The pose depends on the scene time alone. A seek in the timeline shows the
  same camera as a render, and a hot reload keeps the same camera.
- Each part is held at its first keyframe value before that time, and at its
  last value after it. The camera does not move before the first keyframe.
- Turns take the shorter way around. To turn a full circle, add a keyframe at
  the half turn, for example 0, 180 and 360 degrees.
- Keyframes can be given in any order. Two keyframes cannot share a time.
- The track moves the camera on every frame, so do not move the frame by hand
  or with `add_ambient_rotation` in the same stretch of time. Use
  `clear_camera_keyframes()` to stop the track.

## Camera follow

`camera_follow` moves the camera to a mobject and keeps it centered on that
mobject while the mobject moves. It returns a handle. Call `stop()` on the
handle, or `stop_camera_follow()`, to stop following:

```python
planet = Planet(radius=1.0)
self.add(SpaceSkybox(), planet)
follow = self.camera_follow(planet, distance=4.0, run_time=1.5)
self.play(planet.animate.shift(RIGHT * 3), run_time=3)
follow.stop()
self.play(planet.animate.shift(LEFT * 3), run_time=2)
```

The arguments:

- `target` is the mobject to follow.
- `distance` is the distance from the target to the camera. The zoom is set to
  match it. When None, the current zoom is kept.
- `run_time` is the time of the move toward the target. `animate=False` snaps
  the camera there at once.
- `direction` points from the target toward the camera, as in `camera_face`.
  None keeps the current viewing direction.

The approach tracks the target even if the target moves, so the camera does not
snap onto it at the end. Starting a new follow stops the previous one. The
follow is an updater on the camera frame, so timeline snapshots restore it and
seeking keeps the camera on the target.

## Preview and hot reload

Start a scene without `-w` to open the interactive preview:

```sh
uv run phanim path/to/scenes.py MyScene
```

Saving the scene file restarts the preview. The saved code must compile; if it has a syntax error, the current preview stays open until you save a valid edit.

Pass `--fast-reload` to speed up preview reloads on long or complex scenes:

```sh
uv run phanim --fast-reload path/to/scenes.py MyScene
```

The scene still replays from the start, so your edits apply, but the timeline is not recorded (snapshotted) for the part before the old playhead. Recording resumes at the playhead and covers the rest of the scene. Since timeline snapshots are the most expensive part of the replay, this saves most of the reload time when you are deep into a scene. The trade-off: the timeline starts at the playhead, so you cannot seek back before it after the reload.

The preview timeline supports play/pause (`space` or `p`), rewind (`0` or `home`), left/right seek, frame step (`,` and `.`), and segment navigation (`[` and `]`). The transport bar at the bottom of the window is clickable and scrubbable; `tab` shows or hides it, `F11` toggles the FPS counter, and `F12` opens the debug panel. The debug panel shows whether the current scene frame uses ray tracing (`ray tracing  on/off`), which confirms when `PBRGroup(ray_tracing="auto")` is active. Audio added with `self.add_sound(...)` follows timeline playback and seeking.

## Performance notes (phase 6 cleanup)

`benchmarks/final_rust.json` records the Rust engine on the reference machine;
`benchmarks/baseline_python.json` is the pre-rewrite Python baseline. Selected
median timings (milliseconds, lower is better):

| Benchmark | Python baseline | Rust engine | Speedup |
| --- | ---: | ---: | ---: |
| FieldLines trace fast | 20.71 | 0.52 | 39.70x |
| FieldLines build fast | 79.67 | 4.06 | 19.61x |
| FieldLines refresh fast | 28.65 | 0.75 | 37.97x |
| FieldLines trace accurate | 91.07 | 1.04 | 87.61x |
| FieldLines build accurate | 179.41 | 4.79 | 37.47x |
| FieldLines refresh accurate | 105.19 | 1.31 | 80.24x |
| ImplicitSurface gyroid 32 | 11.06 | 3.09 | 3.58x |
| ImplicitSurface gyroid 96 kernel | 177.88 | 36.25 | 4.91x |
| ImplicitSurface trefoil 44 | 96.97 | 22.49 | 4.31x |
| Timeline record state | 2.52 | 1.88 | 1.34x |
| Timeline seek restore | 4.04 | 1.18 | 3.43x |
| Timeline seek end | 4.40 | 1.11 | 3.96x |
| Renderer text-heavy frame | 1.30 | 1.01 | 1.28x |
| Renderer moving-object frame | 0.65 | 0.44 | 1.48x |
| Import Typst object cached | 4.82 | 3.44 | 1.40x |
| Import Typst math cold | 9.67 | 8.01 | 1.21x |
| Import SVG cached | 1.52 | 1.19 | 1.28x |
| Import LaTeX cold | 98.72 | 8.10 | 12.19x |
| Import LaTeX cached | 3.41 | 2.39 | 1.43x |

First-time Typst and SVG imports are slower than the old Python paths (12.66 vs
5.42 ms for Typst cold, 2.81 vs 1.57 ms for SVG cold) because the Rust importer
loads its embedded fonts and records on first use; cached imports are faster.

## Render a video

Pass `-w` to write a movie instead of opening the preview. Quality flags such as `-l` (low) and `-m` (medium) can be added as needed.

```sh
uv run phanim -w path/to/scenes.py MyScene
```

Rendered files are written under the configured output directory (by default, `videos/`).
