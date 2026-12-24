# Shadows, tone mapping and exposure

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

## Tone mapping and exposure

Every scene is drawn and blended in linear light, without an upper limit. A tone mapping
curve then brings the whole picture into the range of a display:

```python
self.camera.set_tone_mapping("agx")
self.camera.set_exposure(1.5)   # multiplies the light before the curve

class MyScene(ThreeDScene):
    tone_mapping = "standard"
```

| Name | Look |
| --- | --- |
| `standard` | No curve. Colors come out as written, and light above white is cut off. The default of `Scene` |
| `khronos` | Close to the written colors, with soft highlights. The default of `ThreeDScene` |
| `agx` | Film look, like Blender's AgX. Strong lights fade to white |
| `agx_punchy`, `agx_golden` | AgX with more contrast, or warmer |
| `aces` | Contrasty film look |

`khronos` makes dark grays darker: `#333333` comes out as `#141414`. Use `standard` where the
written colors matter more than highlights. `Camera(tone_mapping=, exposure=)` and the `camera`
section of the configuration file set both too. The curve switches at once, and the exposure can
be animated:

```python
exposure = ValueTracker(1.0)
exposure.add_updater(lambda t: self.camera.set_exposure(t.get_value()))
self.add(exposure)
self.play(exposure.animate.set_value(3.0))
```

Exposure and curve apply to everything in the frame, including text and shapes that are fixed in
frame. White text comes out as `#F0F0F0` under `khronos`, for example.

Translucent objects blend in linear light, so 50% white over black is brighter (188 of 255) than
the average of the two written colors. Fades are corrected for this and look even.
With a transparent background, pictures and videos hold straight alpha.
