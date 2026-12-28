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

## Bounced light and ambient occlusion

These are no effects, but part of the [PBR quality](shadows-and-hdr.md#pbr-quality):
`self.camera.set_pbr_quality("medium")`. `SSGI` and `SSAO` are removed, and raise an error which
says so.

Run the showcase with:

```powershell
uv run phanim example_scenes/surfaces.py PosterizeExample
```

For multi-pass effects or custom GPU layouts, subclass `PostProcessingEffect`
and implement `apply(self, camera, source_texture, output_texture)`. Use the
camera's GPU device and queue to render the source into the output. The
framework uses ping-pong textures between effects, so a pass never samples from
the texture it is currently rendering into.
