# Post-processing effects

`PostProcessingEffect` is the base class for full-frame GPU effects. Add effects
to the scene in order; each effect reads the previous stage's texture and writes
to a separate output texture. `Bloom` is one implementation, and
`self.add_bloom(...)` remains a convenient shorthand:

```python
bloom = self.add_bloom(threshold=0.3, intensity=1.5, radius=8)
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

The snippet works on the finished picture, with sRGB colors from 0 to 1. With
`space="linear"` it runs before [tone mapping](shadows-and-hdr.md#tone-mapping-and-exposure)
instead, on linear light without an upper limit.

`set_params(...)` updates the uniform vector, and `set_shader_code(...)`
replaces the WGSL snippet. `Posterize` is itself implemented on top of this
class:

```python
posterize = self.add_post_processing_effect(Posterize(levels=4))
posterize.set_levels(6)
```

Effect settings can change while the scene runs, so a `ValueTracker` and an
updater can animate them. Timeline frames save which effects there are and their settings, so seeking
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

`Bloom` adds a glow around bright light:

- `threshold` is in linear light, where white is 1 and half gray about 0.2. What is above it
  glows in proportion, so an emission of 5 glows more and further than one of 2. Above 1, only
  what is brighter than white glows.
- `radius` is relative to the frame height, so it looks the same at every resolution.
- `intensity` scales the glow, and the tone curve takes care of the brightest parts.
- On a transparent background the glow is part of the alpha.

It has `set_intensity`, `set_threshold`, `set_radius`, and `set_params(...)`
for several settings at once. `ShaderPostProcessingEffect` and `Posterize` use
`set_params(...)`, and `get_params()` returns the current four values.
`Posterize.get_levels()` returns the number of color levels.

## Screen-space global illumination (SSGI and SSAO)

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

Small lamps brighter than white give less light than they should, since the few rays that
meet them would leave specks. For lamps that light a scene, use
[ray tracing](ray-tracing.md).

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
