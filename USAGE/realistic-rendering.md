# Realistic rendering without ray tracing

One setting gives surfaces with `set_pbr` soft shadows, light that bounces between them,
reflections of each other and ambient occlusion. It needs no ray tracing, and has no noise:

```python
class MyScene(ThreeDScene):
    pbr_quality = "medium"

# or, at any time
self.camera.set_pbr_quality("medium")
```

A whole scene:

```python
class Room(ThreeDScene):
    pbr_quality = "medium"

    def construct(self):
        self.camera.set_environment(StudioSkybox())      # something for metals to reflect
        floor = Square3D(side_length=8, color=GREY_B).set_pbr(roughness=0.1)
        ball = Sphere(color=GOLD).shift(LEFT * 1.2 + OUT).set_pbr(metallic=1.0, roughness=0.2)
        lens = Sphere(color=WHITE).shift(RIGHT * 1.2 + OUT).set_pbr(transmission=1.0)
        lamp = Sphere(radius=0.3).move_to([0, -1.8, 0.3]).set_pbr(emission=ORANGE, emission_strength=3)
        self.add(floor, ball, lens, lamp)
```

Some things need no setting and work on every level, also `off`: the
[light and reflections of a sky](skyboxes.md#light-from-the-sky) and
[glass](pbr-materials.md#glass). `example_scenes/pbr.py PBRGallery` shows all of it.

## Levels

| Level | Shadow maps | Bounced light | Ambient occlusion | Reflections | Layers of glass | For |
| --- | --- | --- | --- | --- | --- | --- |
| `off` | only with `enable_shadows()` | none | none | sky | 1 | The default |
| `low` | 1024 pixels | one bounce, coarse | coarse | sky | 1 | Integrated GPUs |
| `medium` | 2048 pixels | two bounces, fills shadows in rooms | fine | sky and objects | 2 | Most scenes |
| `high` | 2048 pixels, smoothest edges | three bounces, reaches farther | finest | sky and objects | 4 | Final renders |

## Bounced light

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
- Mirrors and metals light other surfaces as if they were matte, and vectors, text and images take no part.
- Every opaque 3D surface gives light, but only those with `set_pbr` receive it. See-through ones
  receive it and do not block it.
- `medium` needs about 360 MiB of video memory for it, `high` 480 and `low` 40. A GPU that cannot
  write to memory while it draws has no bounced light, and warns.

## Reflections

On `medium` and `high`, opaque PBR surfaces reflect the objects around them. The smoother a surface, the
sharper it shows them:

```python
floor.set_pbr(metallic=1.0, roughness=0.05)                       # a mirror
self.camera.set_pbr_quality("medium", reflections=False)          # only the sky and lamps
```

- What the picture shows is reflected sharply. Things outside of it, behind others or seen from
  their back come from the grid of the bounced light, so they are blurred. With `gi=False` they are missing.
- Near the edge of the picture, reflections change from one to the other. Leave some room around a mirror
  that matters.
- In a closed room, nothing reflects the sky or ambient light, also on `low`. This needs the bounced light too.
- Surfaces with an opacity below 1 reflect only the sky and lamps. [Glass](pbr-materials.md#glass) also
  reflects what the grid has, and is itself missing in mirrors. Metals that mirror each other
  are followed through the grid twice, so there the picture is blurred, and a little dark in narrow gaps.
- See-through things, such as rain or glass, do not block reflections. What something hides in the picture is
  filled in from what is next to it, which can be wrong.
- Text and flat shapes in front of a mirror stay clean. Those on the screen can show in it, but the grid
  does not have them.
- They need about 190 MiB of video memory at 1080p.
- Frames with [ray tracing](ray-tracing.md) have no such reflections. Use `rt_reflections` there, which are exact.

## Ambient occlusion

Ambient occlusion darkens corners and the places where things touch. It only takes away ambient
light and light from the sky; the key, fill and rim light have their shadows. It knows only what
the picture shows, so something behind the camera or hidden by another object darkens nothing.

```python
self.camera.set_pbr_quality("high", ao_radius=0.5)  # how far things darken, in scene units
self.camera.set_pbr_quality("high", ao=0.5)         # half as dark; False turns it off
```

The default `ao_radius` is 15% of the frame's height with `gi=False`. With bounced light it is far
shorter, since that already darkens larger corners.

## Good to know

- Every call of `set_pbr_quality` sets all of its settings again.
- With any level but `off`, a light without a `radius` gets one of 2% of its distance to its
  target, so its [shadows](shadows-and-hdr.md#shadows) are soft. `radius=0` keeps them sharp.
- After `enable_shadows(...)`, also `enable_shadows(False)`, that call decides about shadows and
  the size of their maps, not the level.
- For ambient occlusion, see-through surfaces neither darken other things nor count as something in front of them.
- Ray-traced surfaces have their own shadows and occlusion, see [ray-tracing.md](ray-tracing.md).

## What it costs

GPU time of a frame at 1080p with something moving, on an RTX 4060 Laptop GPU:

| | `low` | `medium` | `high` |
| --- | --- | --- | --- |
| Small scenes | 1 to 2.5 ms | 2.5 to 5 ms | 4 to 6 ms |
| A street with 16 lamps, `CyberpunkStreet` | 3 to 7 ms | 10 to 14 ms | 16 to 17 ms |

Most of it is for bounced light and reflections. While nothing moves, a fifth to a third is saved on `medium`.
On an integrated GPU, use `low`: small scenes take 5 to 9 ms there, one with glass 13 ms, and the
street 22 ms. See [finding-slow-parts.md](finding-slow-parts.md) if a scene is too slow.

On `low` and `medium`, the thinnest shadows are a little softer than on `high`. If a light has a
`radius` of 0, all of them stay sharp, which takes longer.
