# Skyboxes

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
    let color = mix(vec3f(0.01, 0.02, 0.08), vec3f(0.2, 0.45, 0.8), blend);
    return vec4f(srgb_to_linear(color), 1.0);
}
"""
self.add(ProceduralSkybox(gradient_shader))
```

The function returns linear light, so `srgb_to_linear` converts colors written as in a hex code.

## Light from the sky

A skybox lights [PBR surfaces](pbr-materials.md) and is what they reflect, sharp on polished
metal and blurred on rough one. The first visible skybox counts. There is nothing to turn on:

```python
ball = Sphere().set_pbr(metallic=1.0, roughness=0.1)
self.add(Skybox("beach.hdr"), ball)
```

- **`.hdr` pictures** (Radiance, equirectangular) hold lamps and the sun as bright as they really
  are, so they give the most natural light. A PNG or JPG cannot be brighter than white, which makes
  its reflections duller.
- **`light_strength`**, an argument of every skybox, scales its light without changing the
  background. `sky.set_light_strength(2.0)` changes it later. 0 turns the light off.
- **Fading** a skybox fades its light too: `self.play(sky.animate.set_opacity(0))`.
- **Ambient light:** the sky takes the place of the built-in ambient light on PBR surfaces. One that
  you set with `camera.set_lighting(ambient_intensity=...)` is added to the light of the sky.
- The lights of `set_lighting` still shine. The sky casts no shadows.

To light a scene with a sky that is not shown, for example on a plain background, use
`set_environment`. It wins over a skybox in the scene, and `None` turns it off:

```python
self.camera.set_environment(StudioSkybox())
```

`StudioSkybox` is a dark room with three soft light panels, which give metals and plastics their
shape. `key`, `fill`, `rim` and `background` set the brightness of the panels and of the room.

A sky whose code uses `time`, as that of `SpaceSkybox`, is drawn again for every frame in which time
moves. Its reflections have half the resolution of those of a still sky.

`SpaceSkybox` inherits from `ProceduralSkybox` and supplies a star-and-nebula
shader. `SpaceShowcase` demonstrates it with a procedural `Planet` whose orbit
starts with `self.play_bg(...)`, so the title and planet parameter animations
(including color changes) run at the same time:

```powershell
uv run phanim example_scenes/surfaces.py SpaceShowcase
```
