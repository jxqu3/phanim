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

`SpaceSkybox` inherits from `ProceduralSkybox` and supplies a star-and-nebula
shader. `SpaceShowcase` demonstrates it with a procedural `Planet` whose orbit
starts with `self.play_bg(...)`, so the title and planet parameter animations
(including color changes) run at the same time:

```powershell
uv run phanim example_scenes/surfaces.py SpaceShowcase
```
