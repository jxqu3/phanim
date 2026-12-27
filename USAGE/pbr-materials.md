# PBR materials

3D surfaces can use a physically based shading path instead of the legacy
Phong-style lighting. It is opt-in per mobject:

```python
sphere = Sphere(radius=1.0, resolution=(48, 24))
sphere.set_pbr(metallic=1.0, roughness=0.25)
```

`set_pbr` takes `metallic`, `roughness`, `specular`, `enabled`, `emission`,
`emission_strength`, `transmission` and `ior`, plus the ray tracing and optics
settings below. Values are clamped to their physical ranges; `ior` must be at
least 1.0. `transmission` and `ior` only show in a ray-traced group; without one,
glass stays opaque. Giving a material value turns PBR
on; `set_pbr(enabled=False)` returns to the legacy path. `specular=0.5` is the
usual dielectric reflectance, and metals take their reflectance from the
surface color. The rougher a surface, the wider and dimmer its highlights, but it reflects as much
light in total. Highlights on fine detail are widened to the size of a pixel, so they do not
sparkle in motion. Emission is added after the reflected light:

```python
lamp.set_pbr(emission=ORANGE, emission_strength=1.0)
```

In a ray-traced group the surface also lights the others, see
[light from emissive surfaces](ray-tracing.md#light-from-emissive-surfaces).
Elsewhere it only looks bright. The default material of a `PBRGroup` replaces an emission
set this way before the surface joined. `set_pbr_material(PBRMaterial(emission=...))` keeps it.

Colors may be brighter than one: `rgb_to_color([3, 0, 0])` is a red three times
as bright as `"#ff0000"`. For an emission it is multiplied by
`emission_strength`. Every curve turns anything bright in all three channels
white, as a camera does, so `[3, 1, 1]` times a strength of 3 looks white although
its light is reddish. For a lamp that looks strongly colored, keep the other
channels near zero. Hex codes (and SVG export) hold no more than one and get the
same hue at full brightness.

## Colors and light

Write colors as usual. They are converted to linear light before shading, and the light may go
far above white. A [tone curve](shadows-and-hdr.md#tone-mapping-and-exposure) then fits the
picture to the display, so the class of the scene matters:

- `ThreeDScene` uses `khronos`, which keeps detail in bright highlights and darkens dark grays.
- `Scene` uses `standard`, which cuts everything above white off. Use `ThreeDScene` for PBR, or
  set `tone_mapping` on your scene class.

`pbr_quality = "medium"` on the scene class adds soft shadows and darkens corners, see
[PBR quality](shadows-and-hdr.md#pbr-quality).

If a whole scene is too dark or too bright, change the exposure with
`self.camera.set_exposure(...)` before the lights.

## Reflections of the surroundings

Metals and polished surfaces need something to reflect. A [skybox](skyboxes.md#light-from-the-sky)
in the scene lights them and shows in them by itself. Without one they reflect a plain gray
gradient, which looks dull on metal. On a plain background, use an environment that is not shown:

```python
self.camera.set_environment(StudioSkybox())
```

Other objects show in reflections only in [ray-traced groups](ray-tracing.md).

## PBR groups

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
`emission_strength`, `base_color`, `transmission` and `ior`, and the dispersion,
grating and thin-film fields described in
[ray-tracing.md](ray-tracing.md#spectral-dispersion). The group stores
this fallback in `group.default_material`. A material applies its values when
passed to `PBRGroup` or `set_pbr_material`; if you change a field on the
material later, call `group.set_material(...)` or `set_pbr_material(...)` again
to apply it. Removing a member from a group restores its uniforms and its
color.

Ray-tracing options such as `rt_reflections`, `rt_reflection_samples`,
`rt_shadow_samples` and `rt_ao_samples` are set with `set_pbr` on a mobject or
`PBRGroup`; [ray-tracing.md](ray-tracing.md) explains what each one does.

`clear_pbr_material()` drops a per-object override and returns the member to
the group default, or to the legacy path if there is no group. Nested or
overlapping groups form a stack, with the most recently applied group winning.
`set_pbr` applies to the mobject and its family but skips fixed-in-frame
mobjects, which stay on the legacy path.

## What PBR applies to

PBR applies to 3D surfaces (`Surface` and subclasses such as `Sphere`, `Cube`,
`Prism`, `TriangularPrism`, `ImplicitSurface`, `Planet` and `Star`).
`TriangularPrism(width, height, depth)` is a real triangular prism (unlike the
scaled-cube `Prism`). Each of the three is one closed triangle-list surface, so it takes
glass, dispersion and ray-traced materials directly. 2D vector mobjects, text, images
and videos keep the legacy lighting, so their appearance does not change.
`TexturedSurface` also keeps it unless you set `surface.pbr_eligible = True`. The
path uses the scene's key/fill/rim lights from `camera.set_lighting(...)` plus
ambient light and the light of a skybox, and shades surfaces per fragment.

## Textures

Textures of 3D surfaces, such as those of glTF models and `TexturedSurface`, get
mipmaps by themselves: smaller versions which are read when the surface is far away.
They do not shimmer then, and draw faster. To see the texels as they are, for example
for pixel art, use `surface.set_texture_filter("nearest")`.

## Showcases

`example_scenes/pbr.py PBRGallery` is the PBR showcase, and
`example_scenes/pbr.py RayTracingShowcase` shows a mirror and a glass sphere
with ray-traced reflections and refraction:

```sh
uv run phanim example_scenes/pbr.py PBRGallery
uv run phanim example_scenes/pbr.py RayTracingShowcase
```
