# Shadows and HDR rendering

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
cast shadows. `surface.set_pbr(cast_shadows=False)` keeps one surface from
casting, without turning PBR on for it. PBR shading applies the shadow to the key light only; fill and
rim stay unshadowed. Timeline snapshots save and restore the camera shadow
settings and the key light's shadow fields.

The key `Light` shapes its shadow map: `shadow=True` (default) lets it cast,
`shadow=False` keeps it lit but unshadowed, `shadow_angle` is the cone
half-angle in degrees (default 60), `shadow_distance` is the far plane in scene
units (default 100), `shadow_bias` is extra compare bias in shadow-map depth
units (default 0), and `shadow_target` is the point the light aims at (default
`ORIGIN`). `radius` is the light's radius in scene units for ray-traced soft
shadows (default 0, a hard point light). Raster shadows ignore it: their edge
blur comes from `softness` and does not widen away from the caster. This raster shadow tier
works on every GPU; in a `PBRGroup` with ray tracing enabled, ray-traced shadows replace the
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
timeline-animated property. Bloom thresholds now see linear radiance rather than
tone-mapped colors, so retune them for HDR scenes (a threshold of 1.0 means
"above white").
