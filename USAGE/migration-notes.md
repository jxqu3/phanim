# Migration notes: phase 6 breaking changes

The move to the mandatory Rust engine removed the Python fallback and changed a
few public shapes. Keep this list in mind when porting older scene code.

- Mobject storage and tree links are engine-owned. `mob.data`/`mob.uniforms`
  are still NumPy structured arrays (with the same fields, views, resize,
  version and interpolation API), but their bytes live in Rust memory. Escaped
  field views keep their allocation alive; `copy()`/`copy.deepcopy()` produce
  independent arrays.
- `mob.submobjects` and `mob.parents` are list-compatible proxies, not exact
  `list` instances; use normal index/slice/list-style operations. `mob.family`
  is a computed property reflecting the Rust-owned family order rather than a
  mutable Python list cache; `get_family()` returns a normal list of mobjects.
  Internal renderer/preview handles are not public API.
- The compiled extension (`phanimlib._phanim`) is required; the pure-Python
  engine fallback is removed.
- Removed internal Python engine modules: `renderer/gpu.py`,
  `renderer/renderer.py`, `renderer/material.py`, `renderer/pipeline.py` and
  `renderer/shared_buffer.py`. `renderer/gpu` exports `Gpu`/`Renderer` are no
  longer available; `CustomQuad`-style mobjects still use drawing descriptors
  from `renderer/drawing.py` and texture sources from `renderer/texture.py`.
- `PHANIM_ENGINE` is ignored; `phanimlib._engine.engine_info()` is diagnostic
  only and reports Rust.
- Dependencies removed: `wgpu`, `rendercanvas`, `svgelements`, and the optional
  Python `typst` extra. Typst compilation is built into the extension.
- `FieldLines` tracing needs an affine coordinate system; the removed Python
  nonlinear integrator fallback no longer exists.
- `ImplicitSurface` uses only the Rust marching-cubes kernel; the Python
  reference table and `_marching_cubes` helper were removed.
- `SVGMobject`/`Typst` import uses only the Rust SVG/Typst importer.

# Migration notes: transforms of 3D surfaces

3D surfaces now keep a matrix apart from their mesh, see [transforms.md](transforms.md).

- `get_points()` is read-only for every mobject. Writing into its result fails: use `set_points()`.
- Surfaces rename `data["point"]` to `data["mesh_point"]`, which is in the surface's own
  coordinates, and shaders `DATA_OFFSET_point` to `DATA_OFFSET_mesh_point`.
- A `path_func` of your own applies the matrix to the mesh first, unless it sets `affine = True`.

# Migration notes: solid cubes

`Cube` and `Prism` are one closed surface each instead of a group of six `Square3D` faces, so
that ray-traced glass bends light in them.

- `cube[0]`, `for face in cube` and `cube.submobjects` no longer give the faces. For faces of
  their own, use `Group(*square_to_cube_faces(Square3D()))`, or `VCube` for vector ones.
- See-through cubes are drawn back to front, so their far faces now show through.
- A morph between a grid, such as a `Sphere`, and a cube goes through triangles. After a plain
  `Transform` the mobject stays a list of triangles with flat shading; `ReplacementTransform`
  ends with the target itself.

# Migration notes: glass without ray tracing

Surfaces with `transmission` are see-through in every scene, see [pbr-materials.md](pbr-materials.md#glass).
Before, they were opaque outside of ray-traced groups.

- For the old look, use `transmission=0`.
- glTF surfaces with `alphaMode: BLEND` are see-through too, and no longer log a warning.

# Migration notes: linear light and tone mapping

Everything is drawn and blended in linear light, and one curve brings the finished scene to the
display (see [shadows-and-hdr.md](shadows-and-hdr.md#tone-mapping-and-exposure)).

- `camera.enable_hdr`, `disable_hdr` and `set_hdr_exposure` are removed. Use
  `camera.set_exposure(...)` and `camera.set_tone_mapping(...)`.
- PBR scenes look darker and more saturated, and dark grays most of all. Raise the exposure or the
  lights, or choose `standard` or `aces`.
- Translucent objects look brighter on dark backgrounds. Lower their opacity for the old look.
- Your own WGSL must return linear light. In snippets for `set_color_by_code`, `ShaderStyle` and
  `ProceduralSkybox`, wrap written colors:

  ```wgsl
  color = vec4f(srgb_to_linear(vec3f(0.2, 0.5, 0.9)), color.a);
  ```

  `color` itself is linear when the snippet starts; `linear_to_srgb(color.rgb)` gives the old value.
- A whole custom shader includes `color_space.wgsl` and ends with `written_to_light(color)`, or with
  `bounded_light(color)` if its color is linear already.
- Bloom thresholds are in linear light. Raise an old one to the power of 2.2: 0.5 becomes 0.2, and
  0.75 becomes 0.53. They are no longer limited to 1. The defaults are converted (0.2 for
  `add_bloom`, 0.7 for `Bloom`), and `radius` now looks the same at every resolution.
- Pictures and videos with a transparent background hold straight alpha instead of premultiplied.
  Set your editor to "straight" (or "unmatted") if it asks.
- Exposure and curve also apply to text and shapes that are fixed in frame.
- `ShaderPostProcessingEffect` still works on the finished picture. `space="linear"` runs it before
  the curve. Bloom, GI and other built-in light effects run on linear light.

## Getting close to the old look

```python
class MyScene(ThreeDScene):
    tone_mapping = "standard"
```

With `standard`, written colors come out as written again: flat shapes, text, images and surfaces
without PBR look as before, except where something translucent lies on top. PBR surfaces are
lit in linear light under every curve, so they need their exposure or lights adjusted by eye.

# Migration notes: light from skyboxes

- PBR surfaces in a scene with a skybox are lit by it and reflect it, in place of the built-in
  ambient light and the gray gradient. `Skybox(..., light_strength=0)` brings the old look back.
- Ambient light that the scene sets is kept, and the light of the sky is added to it. Lower it if
  the scene is now too bright.
- `ProceduralSkybox` respects `opacity` now, as `Skybox` does.
- A skybox class with a `shader_file` of its own needs the `skybox_light` and `fs_environment` of
  `procedural_skybox.wgsl` to give light. Without them it warns and is only a background.

# Migration notes: shadows from all lights

- With `enable_shadows()`, the fill and the rim light cast shadows too. `Light(..., shadow=False)`
  keeps one from doing so.
- `Light(radius=...)` gives soft raster shadows. It was only used by ray tracing before. The default
  is `None` instead of 0, which looks the same.
- Shadows are sharper, since each light's shadow map now covers just the objects that cast them.
  Raise `softness` or give the light a radius for softer ones.

# Migration notes: bounced light

- `SSGI` and `SSAO` are removed and raise an error. Use `self.camera.set_pbr_quality("medium")`, or
  `pbr_quality = "medium"` in the scene, instead of adding them. See
  [realistic-rendering.md](realistic-rendering.md).
- With any `pbr_quality` but `off`, light now bounces between surfaces, and ones with `emission`
  light what is around them. `set_pbr_quality(..., gi=False)` brings the old look back.
- Walls and objects now block ambient light where light bounces, so things have soft shadows in it.
  Closed rooms lit by `ambient_intensity` alone turn black: add a lamp, or use `gi=False`.
- Lamps (surfaces with `emission`) light what is around them with their right brightness. They were up to
  seven times too bright, so raise their `emission` if a scene was made to look good with that.
- `medium` bounces light twice and `high` three times, which makes closed rooms brighter.
- A surface shader of your own can have one texture less, 7 on GPUs with the lowest limits.
- The default `ao_radius` is much shorter with bounced light, which darkens larger corners itself.
- With `medium` and `high`, surfaces reflect the objects around them, and on every level but `off` they no
  longer reflect a sky that something hides. Metals inside a room get darker for it. `reflections=False`
  turns off the first.

# Migration notes: fixes which change existing scenes

- `color=` now colors a `Dot`, `Annulus`, `Sector`, `AnnularSector` and `Arrow`. It was ignored.
- `ApplyWave` takes 1 second by default, as its signature says, instead of 3.
- `run_time=0` and `lag_ratio=0` passed to `play()` are respected.
- `ShowIncreasingSubsets`, `MoveAlongPath`, `PhaseFlow` and `ChangingDecimal` follow `time_span`, and the
  last two follow `rate_func`. Numbers still count linearly by default.
- `ShowSubmobjectsOneByOne` shows its last submobject, and `VShowPassingFlash` tapers up to its full width.
- `arrange_in_grid(n_rows=...)` gives that number of rows when the mobjects do not fill the grid.
- An updater like `lambda m, i=i: ...` keeps its own `i`. Name the argument `dt` to be given the time step.
- The `rate_func` of an `AnimationGroup`, `LaggedStart` or `Succession` applies to the group, on top of those
  of its animations, and `play(group, lag_ratio=...)` spreads them.
- `Succession` gives each animation its own `run_time` instead of the same share.
- An animation with `path_arc` reaches a target which also lies along the axis of the arc.
- `Typst`, `MathTypst`, `Tex` and `TexText` respect `height` and `width`, which take the place of `font_size`.
- `BackgroundRectangle` respects `color`. By default it has the color of the background.
- `StreamLines` calls its function with an array of points, as `VectorField` does, not with one point.
- Number line labels respect the `font_size` of `decimal_number_config`, which is 24 by default.
- `camera.light_source` and `camera.key_light` always share one position, also after `set_lighting(key=...)`.
- A copy of a mobject has none of its event listeners.
- `frame.rotate(..., about_point=...)` moves the camera around the point.
- `Lightbulb`, `VideoIcon`, `VideoSeries` and `VectorizedEarth` are removed. Their drawings were never shipped.
