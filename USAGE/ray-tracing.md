# Ray tracing

Ray tracing builds on [PBR materials](pbr-materials.md). `PBRGroup(...,
ray_tracing="auto")` accepts `"auto"`, `"on"` or `"off"`. `"auto"` uses
hardware ray queries when the GPU supports them, `"on"` asks for them
explicitly, and `"off"` stays raster-only. Asking for ray tracing on an
unsupported GPU logs one warning and renders normally, so scenes stay
portable. When enabled, eligible 3D surfaces, transparent ones included, are gathered into GPU
acceleration structures, cached by their data version and bounded by a
triangle/memory budget.

Surfaces in an RT group trace ray-traced shadows from the key, fill and rim
lights, replacing the raster shadow maps for those surfaces, and can optionally
trace ambient occlusion with `set_pbr(rt_ao=True)` (or
`group.set_pbr(rt_ao=True)` for every eligible member). AO uses `rt_ao_samples`
cosine-weighted hemisphere rays (clamped to 1..32, default 16) and scales only
ambient light and the light of a skybox, not traced reflections; its fixed per-pixel pattern is seeded by `sample_seed`
(`pbr_options.w`), so renders are reproducible. Ray-traced shadows use
up to `rt_shadow_samples` samples over the light's radius (clamped to 1..32,
default 16), and stop after 8 where those agree, so raising the count costs
little outside soft shadow edges. They are on by default for RT materials;
`set_pbr(rt_shadows=False)` keeps the RT material but falls back to the
[raster shadows](shadows-and-hdr.md#shadows). `set_pbr(cast_shadows=False)`, or
`PBRMaterial(cast_shadows=False)`, lets light pass through one object: it casts
no shadow and no ambient occlusion, and mirrors and glass still show it.
`set_pbr(rt_reflections=True)` enables traced reflections for
metallic and low-roughness surfaces. Rough surfaces average
`rt_reflection_samples` rays (clamped to 1..32, default 16) over the GGX lobe
for their roughness, the same one the light highlights use; smooth surfaces use one ray. Each ray returns the hit color or
the [skybox](skyboxes.md#light-from-the-sky) on a miss, or a gray gradient if there is none. Higher sample counts give smoother rough
reflections, shadows and AO at a higher render cost;
`set_pbr(rt_shadow_samples=16, rt_ao_samples=16, rt_reflection_samples=24)`
changes the counts without enabling PBR or reflections by itself. In live
preview those per-pixel ray counts are capped at 4 shadow, 8 lamp, 8 AO and 8
reflection samples so a 1080p frame stays interactive; recorded frames use the
configured counts. The RT keywords passed to `PBRGroup.set_pbr` become group
defaults instead of per-member overrides.

## Light from emissive surfaces

In a ray-traced `PBRGroup`, every surface with emission lights the others, with
soft shadows, and mirrors and glass show the lit scene:

```python
lamp.set_pbr_material(PBRMaterial(emission=ORANGE, emission_strength=4))
marker.set_pbr(cast_light=False)        # still glows, but lights nothing
room.set_pbr(rt_emissive_samples=32)    # less noise, more time; 0 turns it off
```

`emission_strength` is the only brightness control. The light falls off with
distance and grows with the lamp's size, as in reality, so a small lamp needs a
higher strength. A lamp that fades in lights up gradually. Set the emission on the
lamp's own material, or after it joined the group: the group's default material
replaces what `set_pbr` set before.

`rt_emissive_samples` (0 to 32, default 16) is how many rays each pixel of a
surface spends on all lamps together. More lamps therefore cost noise rather than
time, though many lamps are not free: a frame with 32 takes about 1.5 times as long as with one. The live preview
uses at most 8 rays, so written frames look smoother. Lamps of many colors in a dark room
show the most noise. The denoiser removes most of it; raise the count if soft blotches
remain. At most 64 lamps light a frame, the strongest ones. With
`rt_shadows=False` their light passes through everything. In mirrors and behind
glass their light has no shadows. glTF surfaces with an emissive texture and the
glow of `Star` light nothing.

## RayTracingSettings

`RayTracingSettings` is the explicit form:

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
1..32) and `emissive_samples` (0..32), and a group also accepts a plain dict of those fields. Its settings are
applied after the group's default material to every eligible member, including
members added later and members with a per-object `set_pbr_material` override,
and are reverted when a member leaves the group. A field a member sets itself
with `set_pbr` overrides the group default for that member only:
`sphere.set_pbr(rt_ao_samples=24)` keeps 24 while the group's other RT fields
still apply. `sphere.clear_ray_tracing_settings("ao_samples")` (or with no
argument for every field) drops those overrides so the group values apply
again.

## Glass, reflections and refraction

Ray-traced glass uses `set_pbr(transmission=1.0, ior=1.5)` or the same fields
on `PBRMaterial`: the primary interface is split deterministically into a
reflection and a refracted path, and the path behind it keeps a stack of the
media it has entered. Each interface uses dielectric Fresnel to weight the
transmitted path and adds the reflected term from the skybox or that gradient;
total internal reflection still reflects. A closed mesh enters its medium on a
front face and leaves it on a back face, and each medium attenuates by its
absorption. A path crosses at most 8 interfaces (4 in live preview), takes at
most 3 total-internal-reflection bounces (1 in preview), and stops after a
fixed number of segments whatever the geometry. A flat open surface such as a
`Square3D` pane is a thin interface: transmitted light keeps its direction and
enters no medium, so `absorption` and `abbe` do nothing there, and `ior` only sets
how much is reflected. Use a closed mesh such as a `Sphere` or a `TriangularPrism`
where glass should bend light. A `Cube` or `Prism` is a group of six open faces, so
it looks like a box of thin panes (B-150 in `BUGS.md`). Objects seen in reflections and through glass use each
surface's own vertex color, opacity, emission, thin-film coating, textures and
normal maps from their full material record. Those hits sample the five glTF
texture slots from a shared layered atlas at one mip level with a linear filter
and the material's wrap modes; large textures (including 2048 and above) fit in
their own atlas layers, and a texture that still cannot fit is omitted instead
of adding white emission on that hit. MASK-clipped hits are skipped, and
raster-only texture options are not applied on hits. Ray-traced shadows and
ambient occlusion pass through alpha-transparent and transmissive surfaces
with a tinted transmittance (glass tints by its base color): an opaque hit
blocks the ray, and the traversal stops after 8 hits (4 in live preview).
Spectral dispersion, diffraction gratings and thin-film coatings are evaluated
on the primary surface only; secondary interfaces in a path use the ordinary
dielectric Fresnel term. Without hardware ray tracing or outside an RT group,
transmission and IOR are ignored and the surface stays opaque. BLEND
draw-order sorting is still not applied to glTF surfaces.

## Spectral dispersion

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

## Optical material presets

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
`direction` is the scene vector the orders spread along (default `RIGHT`), with
the grooves running across it; it is projected onto the surface and does not
turn when the object is rotated. Each order shows its wavelengths' colors, most
clearly for a thin bright source against something dark. More `spectral_samples`
(default 8, up to 16) give a smoother spectrum.
Order `m` follows `m * lambda = d * (sin(theta_i) - sin(theta_m))`; orders
which cannot propagate are dropped. The grating takes priority over Abbe
dispersion on the same surface, and the grating and the film are applied to
the surface being viewed, not to objects seen in its reflections. The same
fields are available directly with `set_pbr(grating_spacing=...,
grating_orders=..., grating_efficiency=..., grating_direction=...,
thin_film_thickness=...,
thin_film_ior=...)`. These are approximations for illustration, not
wave-optics simulations.

## RT denoising

Ray-traced frames also run an automatic denoise before post-processing: a
variance-guided à-trous filter. It knows how much the ray samples of each pixel
disagree and smooths only that much, and it smooths light apart from texture, so
fine texture stays sharp even in soft shadows. It skips non-PBR pixels, and
RT-off output is unchanged. In dark contact shadows with 4 samples or fewer some
grain can remain; raise `noise_sigma` or the samples. Add one `RTDenoise` effect
to the camera to tune it or set `enabled=False` to turn it off:

```python
from phanimlib import RTDenoise

self.add_post_processing_effect(RTDenoise(
    levels=2,             # 1-5; each level doubles the reach
    noise_sigma=3.0,      # higher is smoother, lower keeps more detail
    firefly_clamp=True,   # remove bright specks; may dim noisy highlights
    strength=1.0,         # blend with the raw frame, 0-1
))
```

`RTDenoise` has `set_levels`, `set_noise_sigma`, `set_firefly_clamp`,
`set_strength`, `set_enabled` and `set_params(...)`; `get_params()` returns all
settings as a dictionary. The earlier bilateral filter and its arguments
(`method`, `passes`, `radius`, `color_sigma`, `spatial_sigma`, `color_floor`)
were removed; delete them from older scenes. `RTDenoise` always runs before other
post-processing (including SSGI and bloom), is deterministic (except in the live
preview, see below), and is ignored on frames without ray tracing. Its settings
serialize for timeline seeking. Very low sample counts can still look noisy;
raise `rt_reflection_samples`, `rt_shadow_samples` or `rt_ao_samples` to trade
speed for quality.

### Averaging preview frames

The live preview averages each ray-traced frame with the ones before it. It
traces half the shadow and AO samples, so it runs faster, and a still view gets
cleaner than without it. Moving objects and cameras are followed; a moving view is
slightly noisier than with all samples. Mirrors, glossy metal and glass are drawn
as before, because what they show moves differently from their surface.

```python
self.camera.temporal_history = False   # default True
```

turns this off. Averaging uses the settings of your `RTDenoise` if you added one.
`RTDenoise(enabled=False)` also turns the averaging
off and shows the raw noise. Written frames and saved images never use it.

`Light(radius=...)` sets the light radius in scene units for soft shadows; without
one, or with 0, shadows are hard. `phanimlib._engine.engine_info()` reports the capability as
`ray_tracing` (`available`, `unavailable`, or `unknown` before a renderer
exists).
