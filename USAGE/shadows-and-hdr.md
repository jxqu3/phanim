# Realistic light, shadows, tone mapping and exposure

## PBR quality

One setting gives surfaces with `set_pbr` soft shadows, light that bounces between them and ambient
occlusion, without ray tracing:

```python
class MyScene(ThreeDScene):
    pbr_quality = "medium"

# or, at any time
self.camera.set_pbr_quality("medium")
```

| Level | Shadow maps | Bounced light | Ambient occlusion | For |
| --- | --- | --- | --- | --- |
| `off` | only with `enable_shadows()` | none | none | The default |
| `low` | 1024 pixels | one bounce, coarse | coarse | Integrated GPUs |
| `medium` | 2048 pixels | two bounces, fills shadows in rooms | fine | Most scenes |
| `high` | 2048 pixels, smoothest edges | three bounces, reaches farther | finest | Final renders |

### Bounced light

A red wall tints the floor next to it, also if the wall is outside the picture. Surfaces with
`emission` light what is around them, and what is under a roof gets no light from the sky
and no ambient light.

```python
self.camera.set_pbr_quality("medium", gi_intensity=1.5)          # stronger; gi=False turns it off
self.camera.set_pbr_quality("medium", gi_bounds=(ORIGIN, 10.0))  # the center and size of a cube
```

- Light is found on a grid of small cubes around what the camera looks at. Without `gi_bounds`, the
  grid follows the camera. Give a room its bounds: the grid is finer then, and stays the same while
  the camera moves.
- Ambient light (`ambient_intensity`) comes from everywhere outside, so a closed room gets none. Light
  it with a lamp or an `emission`, or use `gi=False`.
- Walls should be thicker than nothing where it matters: about 2 to 7% of the light in one room
  leaks through a single `Square3D` into the next.
- The strongest lamps near what the camera looks at, 8 on `medium` and 16 on `high`, light surfaces
  exactly and shine on glossy ones. This is automatic for surfaces with `emission` that are shaped
  like a ball, a tube or a flat rectangle. A mesh can hold many of them, if they do not touch.
- All other lamps, and all of them on `low`, light through the grid. That is less even, and gives no
  highlights. The shadows of lamps are soft, and things much smaller than a cell of the grid or right
  next to the lamp may cast none. [Ray tracing](ray-tracing.md) has exact ones.
- Mirrors and metals do not pass light on yet, and vectors, text and images take no part.
- Every opaque 3D surface gives light, but only those with `set_pbr` receive it. See-through ones
  receive it and do not block it.
- `medium` needs about 325 MiB of video memory for it, `high` 435 and `low` 35. A GPU that cannot
  write to memory while it draws has no bounced light, and warns.

### Ambient occlusion

Ambient occlusion darkens corners and the places where things touch. It only takes away ambient
light and light from the sky; the key, fill and rim light have their shadows. It knows only what
the picture shows, so something behind the camera or hidden by another object darkens nothing.

```python
self.camera.set_pbr_quality("high", ao_radius=0.5)  # how far things darken, in scene units
self.camera.set_pbr_quality("high", ao=0.5)         # half as dark; False turns it off
```

The default `ao_radius` is 15% of the frame's height with `gi=False`. With bounced light it is far
shorter, since that already darkens larger corners.

Every call sets all of the settings again.

- With any level but `off`, a light without a `radius` gets one of 2% of its distance to its
  target, so its shadows are soft. `radius=0` keeps them sharp.
- After `enable_shadows(...)`, also `enable_shadows(False)`, that call decides about shadows and
  the size of their maps, not the level.
- See-through surfaces neither darken other things nor count as something in front of them.
- Ray-traced surfaces have their own shadows and occlusion, see [ray-tracing.md](ray-tracing.md).

At 1080p on an RTX 4060 Laptop GPU, frames of small scenes take 2 to 5 ms on every level, 2 to 4 ms
of it for bounced light, soft shadows and ambient occlusion. About a third is saved while nothing
moves. A whole street with 16 lamps, `CyberpunkStreet`, takes 10 ms on `medium` and 16 ms on `high`.
On an integrated GPU, use `low`: small scenes take 4 to 9 ms there, and the street 17 to 23 ms.

On `low` and `medium`, the thinnest shadows are a little softer than on `high`. If a light has a
`radius` of 0, all of them stay sharp, which takes longer.

## Shadows

PBR surfaces can receive raster shadows from the key, fill and rim light. They work on every GPU.
Shadows are off by default, so existing scenes do not change. `pbr_quality` turns them on, or do so
on their own at the camera:

```python
self.camera.set_lighting(key=Light([-5, -2, 7], color=WHITE, intensity=1.3, radius=0.4))
self.camera.enable_shadows()
```

`enable_shadows` takes `enabled`, `resolution` (size of each light's square shadow map, default
2048, capped to the GPU texture limit) and `softness`. `enable_shadows(False)` turns shadows off
again.

### Soft shadows

`Light(radius=...)`, or `light.set_radius(...)`, is the size of the lamp in scene units. A larger
lamp gives softer shadows. They are sharp where an object touches the ground and widen away from
it, as ray-traced ones do.

A light with radius 0, or without a radius while `pbr_quality` is `off`, has shadows with a small,
even blur. `softness` sets
that blur (default 1.0; 0 gives none, and it grows up to a kernel of 9x9 texels at 4). It does
nothing for soft shadows.

Each light with a radius costs about 0.4 ms per frame at 1080p on an RTX 4060 Laptop GPU.

### What casts a shadow

- Every opaque, depth-tested 3D surface, also outside a `PBRGroup`. Clipped parts, vectors, text,
  images and videos cast none.
- A surface that a vertex `ShaderStyle` moves casts the shadow of its moved shape.
- What a glTF `MASK` texture cuts away casts none.
- `surface.set_pbr(cast_shadows=False)` keeps one surface from casting, without turning PBR on for
  it.
- `Light(shadow=False)` keeps a light from casting, for example a weak fill light.

### Tuning a light

The camera of each light's shadow map is aimed at the objects that cast shadows, so there is
usually nothing to set. To choose it yourself, for example to get sharper shadows in one part of a
large scene, set either of the first two:

| `Light` argument | Meaning |
| --- | --- |
| `shadow_angle` | Half-angle of the light's cone in degrees (default 60, which means automatic). No shadows outside it |
| `shadow_target` | The point the light aims at (default `ORIGIN`, which means automatic) |
| `shadow_distance` | How far shadows reach, in scene units (default 100) |
| `shadow_bias` | More distance between a surface and its own shadow, in shadow-map depth units (default 0) |

A scene where a vertex style moves a surface uses the full cone of 60 degrees around `ORIGIN`,
since only the GPU knows where that surface is. Set the cone there if shadows are too coarse or
cut off.

Timeline snapshots save and restore the shadow settings of the camera and its lights. In a
`PBRGroup` with ray tracing, ray-traced shadows replace these.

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
