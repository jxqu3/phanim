# Plan: emissive surfaces that light the scene

Status: **phases 0 to 3 done (2026-12-24). Phases 4 and 5 not started.**
Also in this file: **one linear HDR pipeline with selectable tone mapping, phases T-1
to T-7 done** (second plan, below). It comes first: phases 4 and 5 here wait for all of it, see T7.

## 1. Summary

Today emission is only a color added to a surface's own pixels (`pbr_finish`,
`pbr_rt_shade_hit`). Mirrors and glass show it, but no other surface is lit by it, so a
glowing ball sits in its own dark shadow. With this plan, emissive surfaces in a
ray-traced `PBRGroup` are area lights.

### Decisions (2026-12-24)

- On by default. Every surface with emission lights the others unless told not to.
- `cast_light` (default `True`), per object: `False` is today's behavior, a surface
  that looks emissive and lights nothing.
- `cast_shadows` (default `True`), per object: `False` lets light pass through it.
- Emitters are sampled on their real triangles, not as a bounding sphere.
- One ray budget per pixel is shared by all emitters, so more emitters mean more noise
  rather than more time.

### Defaults chosen here, which you can still change

- The budget is `emissive_samples` (0 to 32, default 16) in `RayTracingSettings`, and
  `rt_emissive_samples` in `set_pbr`. 0 means the surface receives no emitted light.
- `cast_shadows` works on every surface, not only emissive ones, and in both the
  ray-traced and the raster shadows. It also removes the object from AO.
- `emission_strength` is the only brightness control. Light falls off with distance and
  size as in reality, unlike the three scene lights, which have no falloff.

```python
lamp.set_pbr(emission=ORANGE, emission_strength=4)      # lights the room
marker.set_pbr(emission=RED, emission_strength=2, cast_light=False)
lamp.set_pbr(cast_shadows=False)
group.set_pbr(rt_emissive_samples=8)                    # faster, noisier
```

## 2. Phases

### Phase 0 - Demo scene

*Goal:* to showcase the emissive materials
Add a new scene to example_scenes\pbr.py called "EmissiveLightsShowcase"
It should be closed room (so no scene light enters it) light from inside only with emissive objects
Add various colored emissive balls and a small mirror ball in the middle
Make the floor a checker pattern and the walls and ceiling white

**Result (2026-12-24):** the scene is in place, with seven balls, six LED strips on
the walls and a slow camera turn inside the room. The scene lights and the ambient light are set to 0, since ambient light
and lights seen in mirrors pass through walls. The room therefore stays almost black
until phase 3, which makes it the before-and-after check. Tune the strengths then.

### Phase 1 — Switches and settings

*Goal:* the API and the data path, with `cast_shadows` working and no new light yet.
*Why first:* it changes the uniform layout everything later reads, and `cast_shadows` is
useful and testable alone.

#### 1.1 — Uniform and Python API

*How:* a new common uniform `pbr_light_options` = (cast_light, cast_shadows,
emissive samples, unused), default (1, 1, 16, 0).
*Why this way:* no existing PBR uniform has three free slots, and uniforms already give
snapshots, copying and seeking for free.

1. Add the field to `COMMON_UNIFORMS` after `pbr_optics_extra`, and update the two
   layout tables in `shader.rs`.
2. `set_pbr(cast_light=, cast_shadows=, rt_emissive_samples=)`. None of them turns PBR on.
3. `PBRMaterial(cast_light=None, cast_shadows=None)`, where `None` leaves the object's
   own setting alone, as `spectral_samples` does.
4. `RayTracingSettings(emissive_samples=16)`, through the same explicit-override and
   group-default path as `ao_samples`. Its range starts at 0, unlike the other counts.
5. Extend `_pbr_capture_state`, `_capture_rt_state` and their restores. The two switches
   belong to the material state and the sample count to the RT state.

#### 1.2 — `cast_shadows`

*How:* TLAS instance masks. Every instance has `0xFF` today; an object that casts no
shadow loses one bit, and shadow, AO and emitter rays test only that bit.
*Why this way:* the hardware skips the object, so it costs nothing per ray, and
reflection and refraction rays still see it.

1. Set the mask in `acceleration.rs`; a changed switch rebuilds the TLAS, as
   `blocks_light` does, and no BLAS.
2. Give `pbr_rt_occlusion` and the shadow walk the shadow mask. The walk shares
   `pbr_rt_trace`, so that takes the mask as an argument.
3. Raster: `build_shadow_batches` skips the surface. The changed caster list must redraw
   the cached shadow map.

**Gate 1:** all existing goldens unchanged; toggling `cast_shadows` removes the shadow
in both tiers while mirrors still show the object.

**Result (2026-12-24):** passed, with no golden re-recorded. `cast_light` and
`emissive_samples` are stored but change nothing until phase 3, so `USAGE/` only
describes `cast_shadows` for now. The shadow bit is `PBR_RT_SHADOW_MASK`; the emitter
rays of phase 3 should test it too. `RtInstanceMaterial.flags[3]` marks an instance that
casts no shadow.

### Phase 2 — Emitter table

*Goal:* the GPU can pick a point on any emitter in constant time.
*How:* the CPU lists the emitters and prepares their triangles whenever they change.
*Why there:* the renderer already expands these meshes on the CPU for ray tracing, and
an unchanged emitter then costs nothing per frame.

#### 2.1 — Building it

*How:* `RtInstanceMaterial` gains the switches, and two storage buffers join bind group 3:
emitters (instance, first triangle, triangle count, area, center, radius, emission) and
one alias-table entry per emitter triangle.
*Why an alias table:* it picks a triangle in proportion to its area with one read. A
running sum needs a search of about 14 reads for a detailed sphere. The triangles
themselves are already in `rt_vertices` and `rt_indices`.

1. New `crates/phanim-render/src/emitters.rs`, pure CPU code with unit tests, called from
   `acceleration.rs`. Why a new file: `acceleration.rs` is over 2,000 lines.
2. An emitter is a surface in the TLAS with PBR on, `cast_light` on and a color times
   strength above 0. Zero-area triangles are left out.
3. Rebuild an alias table when its mesh changes; rewrite only the emitter record when
   its emission changes, so a pulsing lamp stays cheap.
4. Keep at most 64 emitters, the ones with the most power (area times luminance), and
   warn once when some are dropped. Why: each pixel weighs every emitter (3.1), and
   that loop has to stay short.
5. Bind one empty record when there are none, so that the layout never changes.

#### 2.2 — What does not emit in this version

*Why:* each needs its own sampling, and a wrong guess is worse than no light. All keep
looking as they do now, and `BUGS.md` lists them.

1. glTF surfaces with an emissive texture (the helmet). The factor alone would make the
   whole mesh a lamp.
2. `Star`, whose glow is computed in its shader. Its `pbr_emission`, if set, does count.
3. Surfaces outside a ray-traced group, and those skipped by the RT budget.

**Gate 2:** Rust tests show triangles picked in proportion to area, and correct tables
after moving, recoloring, adding and removing an emitter; goldens unchanged.

**Result (2026-12-24):** passed. For phase 3:

- `rt_emitters` (binding 7) ends at the first record with `triangle_count` 0, since the
  buffer may be larger than the list. `rt_emitter_triangles` (binding 8) starts at
  `first_triangle` and its entries, `alias_triangle` too, count within the emitter.
- `emission` is already multiplied by strength and by the mesh's mean opacity, so a lamp
  that fades in lights up gradually. This was not in the plan.
- The table is not read by a shader yet, so the upload itself is untested until gate 3.

### Phase 3 — Lighting surfaces

*Goal:* the visible result.
*How:* each pixel aims its rays at points on the emitters.
*Why this way:* rays sent in random directions, as AO does, mostly miss a small lamp and
give far more noise for the same time.

#### 3.1 — Sampling

*How:* a new `pbr_rt_emissive_light` in `pbr_rt.wgsl`, added to the color beside the three
scene lights. Per pixel:

1. Weigh each emitter by power over squared distance to its center, bounded by its
   radius, and 0 when it is fully below the surface. Why: bright, close emitters get most
   of the rays, which is what makes a shared budget work.
2. For each sample pick an emitter by weight, a triangle by area, and a point on it, from
   `pbr_rt_jitter` with a new stream. Why: the denoiser depends on that pattern.
3. Skip the ray if the surface or the emitter faces away. Closed meshes shine outward
   only, open ones on both sides.
4. Trace with `pbr_rt_shadow_transmittance`, ending just before the emitter so that it
   does not block itself. Why reuse it: glass and transparency then tint this light too.
5. Add BRDF times emission times the geometry term over the probability, through
   `pbr_brdf_terms`. Clamp one sample's share, since the term grows without limit where a
   surface touches an emitter.
6. With no emitters or 0 samples, return before any other work.

#### 3.2 — No light counted twice

*How:* where a pixel traces reflection rays, the emitter adds only diffuse light.
*Why:* those rays already hit the emitter and add its glow; both would double it. Pixels
that trace none get diffuse and specular.

#### 3.3 — Objects seen in mirrors and through glass

*How:* `pbr_rt_shade_hit` adds each emitter as a point light at its center, softened by
its radius, without a shadow ray.
*Why:* otherwise a lit floor would look dark in a mirror. The scene lights are already
unshadowed on hits, and an estimate without noise suits mirrors, which the denoiser
treats as noise free.

**Gate 3:** a floor under a small emissive sphere matches the exact formula (albedo times emission
times (radius / distance) squared times the cosine) within a few percent, averaged over
seeds; two emitters equal the sum of each alone; `cast_light=False` matches today's image
exactly.

**Result (2026-12-24):** passed, no golden changed. The floor is within 2.5% of the formula.
What differs from the plan, and what phase 4 should know:

- With `rt_shadows=False` this light is unshadowed too, like the fill and rim lights.
- Emitter highlights are never sharper than roughness 0.3 (`PBR_RT_EMISSIVE_ROUGHNESS`).
- The limit on one sample counts the geometry term as well as the emitter's weight:
  the weight alone took 18% of the light beside a long strip.
- Noise is not tuned yet. Worst are the floor under a ball, and the wall behind a long or
  dim strip: weighing a strip by the distance to its center gives it too few samples there,
  so its glow is rare bright specks. Weighing by the distance to its nearest part would help.
- Average seeds in linear light when making a reference. Averaging tone-mapped frames
  loses those specks and looks too dark.

### Phase 4 — Noise and live preview

*Goal:* clean at the default count and interactive in the preview.
*How:* feed the new light into the existing denoiser and frame averaging, then measure.
*Why separate:* it is tuned by measurement, which needs phase 3 to be right first.

1. Add this light's variance to `pbr_rt_variance`, or the à-trous filter keeps its noise
   as texture. Add the estimate of 3.3 to `pbr_rt_unshadowed`, which must have no noise.
2. Cap preview samples at 4, and at 2 where frames are averaged, as shadows do.
3. Extend `bench_rt_heavy.py --quality` with an emissive scene: one lamp, then 32 small
   ones. Judge denoised frames against a converged one.
4. If one sphere is still too noisy, the first thing to try is sampling only the side
   facing the pixel: about half of the points on a ball face away and are wasted.
5. Check a moving lamp in averaged previews for trails.

**Gate 4:** at default settings the emissive scene's error is no worse than the soft
shadow scene's, and 32 emitters cost at most 25% more GPU time than one.

### Phase 5 — Tests, docs and scenes

*Goal:* hold the behavior and document it.
*How:* extend the existing tests, pages and scenes.
*Why last:* the golden and the benchmark numbers are only final after phase 4. Tests of
the earlier gates are written in their own phase.

1. Tests, extending existing tables: switches and settings in `test_pbr.py` (copy,
   snapshot, group default against override), gates 1 and 3 in
   `test_renderer_rust.py`, the raster switch in `test_shadows.py`. The naga table covers
   the shader. Update the public API fixture.
2. New `EmissiveLightGolden`: a lamp, a panel, a blocker and a mirror.
3. Review the scenes that will look different: `RayTracingShowcase` (emissive ball) and
   `OpticsShowcase` (softbox and bright bars). In `OpticsShowcase`, use
   `cast_light=False` if the light washes out the dark wall its rainbows need.
4. Add emissive rows to `bench_pbr.py`: 1, 4, 8, 16 and 32 samples, and 1 against 32
   emitters.
5. Docs: `USAGE/ray-tracing.md`, `pbr-materials.md` and `shadows-and-hdr.md`,
   `STRUCTURE.md`, the rule of 3.2 in `crates/phanim-render/AGENTS.md`, the limits of
   2.2 in `BUGS.md`, and tick the item in `ROADMAP.md`.

**Gate:** the whole suite passes, goldens without emitters are unchanged, and you
approve the two showcases by eye.

## 3. Expected cost

Estimated from the shadow benchmark at 1080p on the RTX 4060 Laptop
and to be replaced by measurements: about 2.5 ms at 4 samples and 5.5 ms at 16, for all
emitters together. Ray-traced scenes without emitters should not change measurably.

## 4. Risks

| Risk | Mitigation |
| --- | --- |
| Existing ray-traced scenes with emission change look | Decided; `cast_light=False` restores them, and the docs say so |
| Small bright emitters leave specks | Weighted choice, clamped samples, the denoiser's firefly clamp |
| Many emitters are noisy | Accepted with the fixed budget; raise `rt_emissive_samples` |
| The weighing loop is slow with 64 emitters | Measured at gate 4; lower the cap if needed |
| A hidden emitter still takes rays | Accepted: the weights ignore blockers. Costs noise, not wrong light |

## 5. Not included

Light bouncing more than once, emission in the raster tier (SSGI
approximates it on screen), textured emitters, and a light tree for hundreds of emitters.

## 6. Checks at every gate

A phase starts only after the gate before it passes, and the status above is updated then.

```sh
uv sync --reinstall-package phanimgl
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
uv run python -m unittest discover -s tests
uv run python -m unittest tests.test_golden_renders
```

---

# Plan: one linear HDR pipeline with selectable tone mapping

Status: **phases T-1 to T-7 done (2026-12-24). T-8 is built and waits for you to try it in a
preview window. T-9 not started.** This replaces the
earlier plan, in which only PBR surfaces changed and the denoiser had to undo the curve.

## T1. Summary

Everything (2D, text, images, PBR and non-PBR surfaces) is drawn and blended in linear light
in a float target. The tone curve is applied once, to the whole picture, in a final display
pass. Nothing has to undo a curve any more, so AgX clipping, 8-bit precision near white and
the denoiser risk of the old T-2.2 are gone.

```python
self.camera.set_tone_mapping("agx")     # standard, khronos, agx, agx_punchy, agx_golden, aces
self.camera.set_exposure(1.5)           # a multiplier, can be animated

class MyScene(ThreeDScene):
    default_camera_config = dict(tone_mapping="standard", exposure=1.2)
```

The order of a frame:

1. Scene, in linear light.
2. Denoiser, SSGI/SSAO, bloom and custom effects with `space="linear"`.
3. Exposure and the tone curve.
4. Effects on the finished picture: `Posterize` and custom effects.

### Decisions (2026-12-24)

- **Linear blending** is accepted where it looks different. Goldens may be re-recorded.
- **`standard`** has no curve, only the sRGB encoding, so written colors come out as written.
- **Default:** `khronos` for `ThreeDScene`, `standard` for `Scene`. Khronos turns `#333333`
  into `#141414` and white into `#F0F0F0`, too much for plain 2D scenes. The default belongs
  to the class, so it never jumps when an object is added.
- **No color is passed through an inverse curve.** Under the other curves, colors in the
  world change, and so do backgrounds, images and skyboxes.
- **HDR API:** `enable_hdr`, `disable_hdr` and `set_hdr_exposure` are removed. Exposure is a
  linear multiplier for everything under the curve, whichever curve it is.
- **Fixed-in-frame objects** are part of the scene: exposure, curve, bloom and effects apply to
  them like to everything else. Changed at gate T-4; before, they were to be drawn after the
  curve in their written colors.
- **Text edges, fades and glow dots** are corrected towards today's look, see T-4.6. Chosen from
  the prototype (T-2). Written opacities stay linear.
- **Gradients, colormaps, vertex colors and color animations** mix written colors as today,
  and the result is converted to linear.
- **Non-PBR lighting** keeps its formulas on written colors; its result is converted.
- **WGSL written by users returns linear light:** `set_color_by_code`, `ShaderStyle`,
  `ProceduralSkybox` and whole custom shaders. Existing snippets have to be adapted.
- **`ShaderPostProcessingEffect`** works on the finished picture (sRGB, 0 to 1) by default.
- **Bloom** acts as in Blender: linear threshold, no limit at white, wide blur. The default
  threshold of `add_bloom` is 0.2, about today's 0.5. The blur fixes B-79.
- **Transparent export** writes straight alpha.
- **Bright edges:** MSAA averages plain light. The weighted average was left out after the prototype.
- **B-76 is fixed completely:** seeking restores lights and ambient as well.
- **F12 dropdown:** only changes the preview, survives a hot reload and never changes written
  files. Its first entry, "Scene", follows the Python code.
- **AgX** is the Blender-like version, with the punchy and golden looks.

### Defaults chosen here, which you can still change

- One curve for the whole camera, not per object. It switches at once; exposure can be animated.
- The target is `Rgba16Float`. A smaller format has no alpha, which transparent export needs.
- The exact sRGB curve replaces `pow(1 / 2.2)`, also inside PBR and ray tracing.
- A color above 1 is a color times a brightness, as in `_BrightColor`. Only the color is
  converted, so `2 * white` is twice the light of white.
- Image textures are converted after sampling, as glTF does now. It needs no second texture
  format, and pictures look as today under `standard`.
- Light and ambient colors are converted for PBR only. White lights do not change.
- glTF colors are linear by specification and are not converted again.
- Fixed 3D surfaces stay in the scene and under the curve, since they need its depth.
- A bare `Camera()` uses `standard`.

## T2. What the code does today

Checked in the code. "Measured" means that I also ran it.

| Point | Finding |
| --- | --- |
| Mixed pixels in HDR mode | Wrong, measured. A 30% blue veil over a bright PBR wall gives (255, 255, 255) instead of (176, 232, 252). The veil clears the stencil bit, so the wall's light behind it is never tone mapped |
| Stencil bit | The display pass no longer needs it. GI does, and so does the denoiser (`fs_mask` in `rt_atrous.wgsl`), so the bit stays |
| Overlay order in HDR mode | Changes, measured. A fixed square drawn before a world object covers it. Without HDR it does not |
| Render bundle | HDR frames drop it. At 1080p with 4x MSAA, 800 shapes cost 10.1 ms of CPU against 7.7 ms, twelve lines of text 2.2 against 1.7 ms. The bundle is probably most of that, but it was not measured alone |
| GPU time, same scenes | 0.54 against 0.36 ms and 0.27 against 0.17 ms, measured |
| Color targets, 1080p, 4x MSAA | Calculated: 41 MB without HDR, 124 MB with it. 33 MB of that is a multisampled display target that only overlays need |
| Blending | 50% white on black is 127 today and 188 in linear light, measured. A white 2 px line gets about 70% brighter in total |
| Bloom | The threshold is limited to 0.999, although `USAGE/` recommends 1.0 for HDR. The glow is multiplied by `1 - color`, so nothing at or above white gets any |
| Transparent export | Premultiplied, measured: 50% white is (127, 127, 127, 127), too dark in editors that expect straight alpha |
| Averaged preview frames | Averaged as light in 32 bit, but without HDR through an approximate inverse (`to_light` in `rt_accumulate.wgsl`) |

## T3. Licenses

| Part | Source | License | What we do |
| --- | --- | --- | --- |
| Khronos PBR Neutral | KhronosGroup/ToneMapping, `pbrNeutral.glsl` | Apache-2.0, (c) 2024 The Khronos Group, Inc. | License text, copyright, a note that we changed it. The repository has no NOTICE file |
| AgX | three.js, `tonemapping_pars_fragment.glsl.js` | MIT, (c) 2010-2026 three.js authors | Copyright and MIT text |
| AgX looks | Google Filament, `ToneMapper.cpp` | Apache-2.0, (c) 2021 The Android Open Source Project | As for Khronos |
| AgX contrast curve and looks, which both adapted | Benjamin Wrensch's minimal AgX | MIT, (c) 2024 Missing Deadlines (Benjamin Wrensch) | Copyright and MIT text |
| ACES curve | Krzysztof Narkowicz's fit | CC0 or MIT, his choice of either | Used under CC0, which asks for nothing; credited anyway |

Wrensch's site is offline, but his notice was checked against its archived copy.

One thing is not fully certain: the AgX matrices come from repositories (`sobotka/AgX`,
`EaryChow/AgX_LUT_Gen`) without a license file. They are used as three.js and Filament
publish them, under those licenses. This is common practice but not a grant from the
original authors.

Apache-2.0 code can be shipped in an MIT project, but those files stay Apache-2.0.

## T4. Phases

### Phase T-1 — Curves and licenses

*Goal:* all curves exist as tested WGSL, with their licenses, and nothing uses the new ones.

**Result (2026-12-24):** passed, no golden changed. The curves are in `tonemap_khronos.wgsl`,
`tonemap_agx.wgsl` and `pbr_tonemap.wgsl`, the notices in `LICENSES/` and
`THIRD_PARTY_NOTICES.md`. The tests run the shaders on the GPU
(`crates/phanim-render/tests/tonemap.rs`) and are skipped without one, as in CI.

- The curves, `pbr_encode`, `pbr_decode` and the licenses stay. The inverse curves become dead
  code, and T-5.3 removes them.
- `operator` is a reserved word in WGSL. The parameter is called `tone_mapping`.

### Phase T-2 — Prototype of linear blending

*Goal:* you see linear blending beside today's before the engine changes.
*How:* a throwaway script outside the repository draws each case both ways into one sheet.
*Why first:* a correction would go into the text and stroke shaders, and the choice is one of taste.

#### T-2.1 — The sheet

*How:* today's HDR target with one `ShaderPostProcessingEffect` that applies the sRGB encoding.
Vectors then blend in linear light without any engine change; this was tried and gives the
expected 188 for 50% white.
*Why this way:* it uses the real shaders and MSAA, so the text looks as it later will.

1. Text at three sizes, thin strokes, and Typst formulas, on black, dark gray and white.
2. `FadeIn` in ten steps, fills at 25, 50 and 75% opacity, glow dots, overlapping colors.
3. A very bright edge (light 5 and 20 on black) with 4x MSAA, under `khronos` and `agx`.
4. Input colors are converted in Python, since the shaders do not do that yet.

#### T-2.2 — Candidates for a correction

*How:* the same sheet with each candidate, made by replacing a line of the stroke shader.
*Why these:* they change one place each and are cheap.

1. **Edges:** adjust only the antialiased coverage of strokes by the color's brightness, so that
   text keeps today's weight. Fill edges come from MSAA and cannot be adjusted this way, but
   text fills carry a stroke border.
2. **Fades:** let fade animations follow a curve, so that they look even on black. Written
   opacities stay linear.
3. **Bright edges:** a weighted MSAA average. It costs a pass of its own and dims small
   highlights.

**Result (2026-12-24):** the sheets are drawn, nothing in the engine changed. 50% white on black
is 127 today and 188 in linear light, and opaque colors come out as written.

- **Edges:** the total difference from the background, against today. The correction bends the
  coverage by 2.2, towards today's look on black for light colors and on white for dark ones.

  | Background | Linear | With the correction |
  | --- | --- | --- |
  | Black | +11% | +2% |
  | Dark gray | +8% | 0% |
  | White | -11% | -2% |

- **Fades:** `progress ^ 2.2` restores today's fade on black, but on white it is worse than no
  correction. A curve chosen by the object's brightness, as for edges, restores white on black and
  black on white. Mid-tones such as `BLUE_C` stay near the linear look.
- **Bright edges:** the weighted average smooths surfaces, visibly at light 20. It does little for
  2D shapes, whose edge is shaded once per pixel, and gives warm colors an orange rim under Khronos.
  It was emulated from a 4x larger picture, which matches real MSAA exactly on the ball and in all
  but 0.1% of the pixels to within 16 steps of 255.
- **Glow dots**, not foreseen here: they become wide disks on dark backgrounds. A `glow_factor`
  2.2 times larger brings today's look back there, but makes them small on white.

**Gate T-2:** passed (2026-12-24). You chose the edge correction, the fade curve by the object's
brightness, and the steeper glow. Bright edges get nothing. The three are the steps of T-4.6.

### Phase T-3 — One camera state (B-76, S-27)

*Goal:* one object owns every render setting of the camera, and seeking restores all of it.
*How:* a dataclass that produces the frame uniforms, the snapshot and the restore.
*Why before the pipeline:* the curve and the exposure then have a home from the start, and the
unchanged goldens prove that this refactor changes nothing else.

1. Move ambient, shadows, exposure, the background color, the three lights, and
   `_use_legacy_key_position` with the legacy light's position into the state. Seeking does not
   restore the background today either, by reading the code. `camera.key_light` and the other public
   attributes keep working. The current HDR switch goes in as well, until T-4 removes it.
2. Snapshot values, not references: a `Light` can be changed in place. Restoring writes the
   values into the light the scene used then, so a variable that holds it stays valid.
3. Replace `SceneState.shadow_state` and its positional tuple, including in `__eq__` and
   `_engine/snapshot.py`. Read `phanimlib/scene/AGENTS.md` and `phanimlib/_engine/AGENTS.md` first.
4. An unchanged state is shared between snapshots. Why: one is taken for every frame.

B-78 (moving `key_light` is ignored) stays open: fixing it changes what existing scenes show.

**Gate T-3:** passed (2026-12-24). Seeking back restores all of it, also when a light was changed
in place or replaced (`tests/test_shadows.py`). The goldens pass. Three of them differ by up to 10
of 255 from the stored images, but the old code renders the same pixels. A snapshot of the state
takes 16 µs of the 1.5 ms per recorded frame, and the timeline benchmark shows no difference.

- The state is `RenderState` in `camera/render_state.py`. Every field is snapshotted by itself, so
  T-4.3 only has to add `tone_mapping` and `exposure` there.
- The settings are properties of `Camera` now, which changed `public_api.json`.

### Phase T-4 — The linear pipeline

*Goal:* one path from color to display, with every curve selectable.
*How:* today's HDR path becomes the only one, and every shader outputs linear light.
*Why in one phase:* a frame with half of its objects converted is wrong, so there is no useful
state in between. The subphases are the order of work.

**Before starting**, save the numbers that later gates compare with, since the old paths are
gone afterwards: `bench_renderer.py` with the cases of T-6, and the denoiser errors of
`bench_rt_heavy.py --quality` with and without HDR. The second needs an HDR switch in that script.

#### T-4.1 — Colors become linear

*How:* one helper, `written_to_linear`, applied at the end of each shader. Stored colors,
uniforms and Python stay as they are.
*Why at the end:* gradients, colormaps and non-PBR lighting before it then work as today, and
`get_color` and animations need no change.

1. Put the helper and the sRGB functions in an insert of their own, `color_space.wgsl`. It
   handles brightness above 1 as described in the defaults.
2. `finalize_color` returns linear light, so fractals, dots and textured surfaces follow.
   `add_light` keeps returning written colors, since fills and surfaces run it per vertex.
3. Convert in `fill`, `stroke`, `surface`, `image`, `video`, `skybox`, `planet` and `star`.
   `wave_optics.wgsl` computes linear light already and drops its own encoding.
4. `add_light` clamps to 1. Clamp to the larger of 1 and the object's own color instead, so
   that bright colors survive and can bloom.
5. PBR takes linear colors: convert vertex colors after interpolation, in the callers of
   `pbr_shade` and in `pbr_rt_hit_base_color`, so direct view and mirrors agree. A flag in the hit
   material marks glTF as already linear.
6. Convert `set_pbr(emission=)` in Python, since glTF writes linear values to the same uniform.
   Convert light and ambient colors where the PBR shaders read them.
7. The background is converted in Python before the clear.
8. Bound every output to the half-float range and turn NaN into black, as `pbr_hdr_finish` does.
   One bad pixel would otherwise spread through bloom.

#### T-4.2 — User shaders in linear light

*How:* the conversion moves before the place where a snippet is inserted.
*Why there:* the snippet then reads and writes linear light, and scenes without one pay nothing.

1. Fragment markers (`ShaderStyle`): convert before the marker. On PBR surfaces the color
   is already linear there.
2. The color function (`set_color_by_code`) runs before the lighting, which needs written colors
   on non-PBR surfaces. Convert to linear before the snippet and back after it, only where a
   snippet exists. This is the sRGB encoding, which is exact, not a tone curve.
3. Our own snippets keep their look: `set_color_by_xyz_func` with its colormaps, the built-in
   styles (the water style, for example) and `space_skybox.wgsl` convert their results themselves.
4. Offer `srgb_to_linear` and `linear_to_srgb` to all snippets, and explain in `migration-notes.md`
   how to adapt one: wrap its colors in `srgb_to_linear`.

#### T-4.3 — Display pass and API

*How:* one full-screen pass applies exposure and curve to every pixel, without stencil or depth.
*Why this way:* a pixel that mixes 2D and PBR gets one curve, which removes the bug in T2.

1. Add `TONE_MAPPING_STANDARD`, which only clamps. Rename `pbr_tonemap.wgsl` to `tonemap.wgsl`,
   since materials no longer include it.
2. `Camera(tone_mapping=, exposure=)`, `set_tone_mapping(name)` and `set_exposure(value)`. An
   unknown name raises an error that lists the valid ones. Both are stored in the state of T-3.
3. The scene class gives the default as an attribute, as it does for `samples`. Why not in
   `default_camera_config`: a subclass that replaces that dictionary would lose it. An explicit
   setting there or in the configuration file wins.
4. Remove `enable_hdr`, `disable_hdr`, `set_hdr_exposure`, `MaterialDesc.hdr`, the `hdr`
   arguments, `scene_format` and the second ACES copy (that part of S-30).
5. Output stays RGBA8, so the window, FSR, readback and video do not change.

#### T-4.4 — Overlays (dropped)

It drew fixed-in-frame objects after the curve, in their written colors. It was built and then
removed at the gate: you decided that everything is tone mapped. There is no second pass, no
multisampled display target and no rule for `z_index`.

#### T-4.5 — Picture effects and transparency

*How:* effects are split at the curve by `space`, and keep their order on each side.
*Why this way:* `Invert` and `Posterize` need values from 0 to 1, bloom needs unlimited light.

1. `ShaderPostProcessingEffect(..., space="display")`, or `"linear"`. `Posterize` is `display`.
   Picture effects run on RGBA8, linear ones on the float target.
2. With a transparent background, divide by alpha before the curve and multiply again after it.
   Keep that picture in half-float until a last pass writes straight alpha. Why: dividing
   8-bit colors by a small alpha gives visible steps.

#### T-4.6 — Corrections chosen at gate T-2

*How:* one curve, `mix(1 - (1 - x)^2.2, x^2.2, b)`, where `x` is the coverage or the fade progress
and `b` the brightness of the color: its linear luminance to the power 1 / 2.2, limited to 1.
*Why this way:* light objects then keep today's look on dark backgrounds and dark ones on light
backgrounds. The background itself is unknown, and mid-tones stay near plain linear.

1. Declare the exponent once, in `color_space.wgsl`. Python reads it from there.
2. Edges: apply the curve to the antialiased coverage in `stroke.wgsl`, which also draws the fill
   borders. The color's own alpha stays outside of it.
3. Fades: apply it to the opacity of each family member in `animation/fading.py`, by its fill or
   stroke color. Movement and scale keep the plain progress, and fading out mirrors fading in.
   Check `FadeTransform` and the `VFadeIn` family too, where two objects may cross.
4. Glow: multiply the exponent of the falloff in `true_dot.wgsl` by 2.2, so `glow_factor` keeps its
   value and meaning in Python. Glow on white gets smaller, which is accepted.

**Gate T-4:**

- White on black and black on white: text and strokes within 3% of the old total difference from
  the background, and fades within a few steps of 255 of the old ones.
- Under `standard`, opaque flat 2D objects, gradients, images and non-PBR surfaces match the old
  output within one step of 255, apart from edges.
- Fixed-in-frame objects look like the same object in the world under every curve.
- The veil over the wall from T2 looks right, with and without MSAA.
- A front-lit hex color comes out near the written one with Khronos, its mirror image agrees, and
  the same color as a glTF factor matches.
- 50% white exports as (255, 255, 255, 128) under `standard`.
- You approve the changed goldens. Re-record all but those of T-5 and T-7. One uses AgX.

**Result (2026-12-24):** passed, with one exception for small text. You approved the 13 changed
goldens; `PBRMaterialGolden` uses AgX.

- **Text edges:** within 3% of the old total difference without MSAA, and with 4x MSAA at 1080p
  from `font_size` 24. Smaller text with MSAA differs more: at 540p and size 20, +3.6% in white on
  black and -10% in black on white. MSAA averages the fill edge in linear light, and the curve
  cannot reach that, as T-2 found. Strokes are within 3% everywhere.
- **Fades:** a few steps off, 62, 128 and 193 for the old 64, 127 and 191. Two light objects that
  cross in a `FadeTransform` dip more than before, 167 for the old 191 halfway.
- **Colors:** flat 2D, gradients, images and non-PBR surfaces are within one step. A front-lit
  `#3366AA` gives (20, 92, 165) under Khronos and (51, 102, 170) under `standard`, the same in a mirror
  and as a glTF factor.
- **Alpha:** 50% white exports as (255, 255, 255, 127). The exact value is 127.5.
- **Ambient light** (0.12 by default) brightens flat 2D colors by up to 12%, as before.

Numbers for later gates, from the old engine:

| Scene | CPU, ms | GPU, ms |
| --- | --- | --- |
| `text_1080p_msaa` | 1.8 | 0.171 |
| `shapes_1080p_msaa` | 7.4 to 8.4 | 0.68 to 0.70 |

The new engine takes 1.8 and 0.214 ms, and 7.7 to 7.9 and 0.755 ms. The CPU times vary by a fifth
between runs, so compare both engines in one sitting.

Denoised error (RMS after the curve, recorded / preview / averaged):

| Scene | Old, without HDR | Old, with HDR |
| --- | --- | --- |
| heavy | 0.56 / 0.73 / 0.67 | 0.55 / 0.69 / 0.59 |
| helmet | 1.41 / 1.89 / 1.89 | 1.56 / 2.13 / 2.13 |
| textured_shadow | 0.35 / 0.42 / 0.34 | 0.37 / 0.44 / 0.36 |

Done here instead of later, since the new pipeline left them without a use: `pbr_rt_display_noise`,
`pbr_rt_display_color`, the `hdr` argument of `noise_variant`, the end of `pbr_finish`,
`DISPLAY_LEGACY` and `fs_passthrough` (T-5.3), and the render bundle and the GI mask pass (T-6).
`color_space.wgsl` replaced `pbr_encode` and `pbr_decode`. Not foreseen: the edge curve also shapes the
edges of dots, and a transparent preview window multiplies by alpha when it is drawn.

### Phase T-5 — Denoiser, averaged frames and GI

*Goal:* ray tracing is at least as clean as before, and no code undoes a curve.
*How:* everything reads linear light. A fixed, cheap curve is used only to compare colors.
*Why separate:* it is tuned by measurement, which needs the pipeline to be right first.

#### T-5.1 — The denoiser

*Why it needs work:* the filter was tuned on tone mapped colors. With HDR it compares raw light,
where noise in bright areas counts too much and noise in dark areas too little.

1. Compare colors, and measure their noise, after exposure and a simple curve such as
   `sqrt(x / (1 + x))`. It is only applied forward. It is the same for every `tone_mapping`, so
   switching the curve never changes the denoising.
2. Apply it in `fs_firefly`, `fs_detail`, `fs_atrous` and the noise that `pbr_rt.wgsl` measures. All
   four must use the same curve, or the variance does not match the differences.

#### T-5.2 — Averaged preview frames and GI

1. `rt_accumulate.wgsl` averages the light directly, still in 32 bit. Changing the curve or
   exposure no longer restarts the average, since it holds neither.
2. SSGI reads linear colors from non-PBR objects too, and light above 1. Check its strength, and
   limit single very bright samples if they leave specks.

#### T-5.3 — What to remove

- In the curves: `pbr_tonemap_inverse`, `pbr_aces_inverse`, `khronos_inverse`,
  `KHRONOS_MOST_INVERTIBLE`, `agx_inverse`, `agx_look_inverse`, `agx_contrast_inverse`,
  `AGX_INSET_INVERSE` and `AGX_OUTSET_INVERSE`, and the inverse half of `tests/tonemap.rs`. The file
  headers and `THIRD_PARTY_NOTICES.md` mention the inverses as changes; correct them.
- In the denoiser: `to_light`, `to_color` and the `linear_light` parameter.
- In `rt_accumulate.wgsl`: `to_light`, `from_light` and the `DISPLAY_COLORS` flag, also in `temporal.rs`.
`AGX_TO_REC709` stays, since AgX uses it. The rest of this list was removed in T-4.

**Gate T-5:** the denoised error, measured after the ACES curve, is no worse than the better of
the two old modes on every benchmark scene; averaged previews of moving scenes show no new
trails; a search finds no inverse curve; ray tracing and SSGI goldens approved and re-recorded.

**Result (2026-12-24):** passed. You approved `SSGIGolden`, `RayTracingGolden`, `GlassPathGolden` and
`RTAtrousGolden`, which are re-recorded.

Denoised error (RMS after ACES, recorded / preview / averaged):

| Scene | Better old mode | T-4 | T-5 |
| --- | --- | --- | --- |
| heavy | 0.55 / 0.69 / 0.59 | 0.50 / 0.62 / 0.53 | 0.51 / 0.65 / 0.58 |
| helmet | 1.41 / 1.89 / 1.89 | 1.37 / 1.71 / 1.71 | 1.27 / 1.60 / 1.60 |
| textured_shadow | 0.35 / 0.42 / 0.34 | 0.34 / 0.37 / 0.34 | 0.34 / 0.37 / 0.34 |

- **Comparison curve:** `compared_light` in `color_space.wgsl`. The exposure is now a frame uniform,
  in what was padding, since both the material shader and the denoiser need it.
- **Fireflies** are found on that curve, but limited in light, so nothing has to undo it.
- **Averaged frames:** the margin for small changes was a fixed amount, which in linear light left
  trails in dark scenes. It is a share of the light now, and doubt is judged per channel, or
  a bright channel hides a change in a dark one. Five kinds of motion at three brightnesses, with
  colors that give the old picture: the 99.9th percentile of the error is no higher than in the old
  engine. The denoiser's firefly step uses the exposure, so changing it still alters new frames a
  little, but the average goes on.
- **SSGI:** the strength needed no change. Lamps brighter than white did leave specks, so samples above
  white count less where only a few rays meet them. Light up to white is as before.
- **GPU time** of `make_scene` in `bench_rt_heavy.py` at 1080p, old engine to now: effects 3.6 to 3.7 ms
  recorded and 4.5 to 4.7 ms in the preview; the scene pass 32.8 to 35.0 ms and 12.9 to 14.6 ms. One
  run each. How much of the scene pass is from T-4 was not measured; look at it in T-6.
- `bench_rt_heavy.py` uses ACES now and shares one renderer, since `--quality` ran out of memory.

### Phase T-6 — Speed and memory

*Goal:* 2D scenes are as fast as before the change.
*How:* bring back the render bundle, and create only the targets a frame needs.
*Why here:* the passes have their final form, and bloom does not affect them.

1. The render bundle: done in T-4, for all frames but ray-traced ones.
2. The fill pass that clears the GI mask is drawn only with GI or the denoiser: done in T-4. By
   reading the old code, the denoiser did not request it without HDR, which left filled shapes over
   ray-traced surfaces marked as PBR; test that it does now.
3. The multisampled display target: gone with the overlays. The color targets take 91 MB at 1080p
   with 4x MSAA. Four times as much in 4K.
4. The benchmark cases of `bench_renderer.py`: added in T-4.

What is left is the test of step 2 and the gate.

**Gate T-6:** against the 8-bit path measured before T-4, CPU time per frame is within 5% on
both scenes of T2, and GPU time at 1080p within 0.3 ms. If not, stop and show the numbers.

**Result (2026-12-24):** passed. The old engine is commit `6ae7c09e`, the last one before T-4. Both ran
in turns, 16 runs each for the CPU and 12 for the GPU; the values are medians. "Before" is the new
engine without the fix below.

| Scene | CPU old, ms | CPU before | CPU now | GPU old, ms | GPU now |
| --- | --- | --- | --- | --- | --- |
| `text_1080p_msaa` | 1.79 | +6.2% | 1.77 (-1.3%) | 0.171 | 0.214 |
| `shapes_1080p_msaa` | 7.45 | +1.1% | 7.38 (-1.0%) | 0.676 | 0.729 |
| one moving circle, 360p | 0.31 | +16% | 0.28 (-8%) | | |

- **The fix:** T-4 costs every frame about 0.05 to 0.1 ms, for the display pass, the background's
  conversion and one more uniform. `StructuredArray.update` listed all fields again for each value it
  wrote. It asks once now, which saves more than T-4 added.
- **The PBR mark:** `test_a_fill_lying_on_a_noisy_surface_is_not_denoised`. It fails, by 9 to 12 steps of
  255, if the denoiser does not request the pass that clears the mark. The older overlay test
  does not notice that.
- **Ray-traced scene pass** (asked in T-5; `make_scene` at 1080p, no emitters in it): 32.6 to 34.9 ms
  recorded and 17.4 to 18.9 ms in the preview without averaging. By switching parts off, the code for
  emissive lights takes 0.9 and 0.8 ms, although nothing emits, and the color conversions of T-4 about 0.6
  ms. The rest, 0.7 and 0.2 ms, was not traced. Nothing was changed here. Phase 4 of the emissive plan
  could compile that code only for scenes with emitters.

### Phase T-7 — Bloom

*Goal:* bloom as in Blender: brighter light glows more and further, at any resolution.
*How:* replace the single blur with a chain of smaller images, each blurred while scaling.
*Why this way:* a wide glow costs little on small images. Spacing the taps of one blur apart
gives bands, which `crates/phanim-render/AGENTS.md` forbids.

1. The threshold is linear and unlimited, on the brightest channel as today. What is above it
   glows in proportion: at a threshold of 1, a light of 5 gives four times the glow of 2.
2. Add the glow to the light instead of filling only the room below white. The curve then
   takes care of the brightest parts.
3. Scale down in halves, scale up again and add the levels. Limit single bright pixels in the
   first step only, or small highlights flicker when they move.
4. The radius is relative to the frame height. Match the look of radius 10 at 1080p, so that
   existing values stay useful. This fixes B-79.
5. Set the defaults of `Bloom` and `add_bloom`, and convert the thresholds in our own scenes
   and tests: a display value `t` becomes about `t ^ 2.2`.
6. `resolution_scale` stays as the size of the first image.
7. On a transparent background the glow raises alpha as well, or it would vanish on export.

**Gate T-7:** emission 1, 2 and 5 give a growing glow; its width is the same fraction of the
frame at 360p, 720p and 1080p; no bands at a large radius; GPU time at 1080p is no more than
today's; bloom goldens and `HDRGolden` approved and re-recorded.

**Result (2026-12-24):** passed. You approved `BloomStylesGolden`, `BloomTextGolden` and `HDRGolden`, which are
re-recorded.

- **Passes:** one shader, `bloom.wgsl`, replaces three. Each level is mixed with the smaller ones by a
  weight that follows from the radius and the frame height (`bloom_level_weights`). A width
  between two levels mixes both, so animating the radius is smooth. The largest step of a pixel was 4 of 255
  for a fifth of a radius.
- **Emission** 5 gives 4.0 to 4.1 times the glow of 2 at a threshold of 1. At a threshold of 1 an emission
  of 1 gives almost none, only from the soft start of the threshold.
- **Width:** 0.075 of the frame height at 360p, 720p and 1080p for an emission of 5. Below a radius of
  about 6 at 360p the first level is the limit, and the glow is a little wider than it should be.
- **Bands:** none up to a radius of 60; the glow falls steadily along rows, columns and diagonals.
- **GPU time:** 0.20 ms at 1080p, for 0.26 before.
- **Look:** `GLOW_STRENGTH` keeps the old intensities useful. A white disc at radius 10 and 1080p has a glow of
  76 next to its edge, for 67 in the engine before T-4. The glow now has a faint, wider tail.
- **Single bright pixels:** the limit applies from 16 above the threshold. A stricter one made small lamps
  flicker, by half of their glow for a lamp of one pixel, since moving spreads them over
  several pixels. Glints that MSAA does not smooth still vary.
- **Transparent background:** the alpha of the glow is its display value, not its light. Editors blend display
  colors, so over black the export shows the same glow as an opaque frame.
- **Defaults:** 0.7 for `Bloom`, for 0.84; 0.2 for `add_bloom`, for 0.5.

### Phase T-8 — F12 dropdown

*Goal:* compare curves live.
*How:* a combo box in the debug panel sends `OverlayAction::SetToneMapping`. `Window`
keeps the choice, and the camera uses it for preview frames only. Python sends the names
with the overlay state.
*Why this way:* it is the path of the ray tracing and effects toggles, and the names stay
in one place. The curve is a number in the display pass, so switching compiles nothing.

1. The panel is not clickable today. Make it so, and claim clicks on the open list too, so
   they do not reach the scene.
2. The box gives up keyboard focus, since Space and the arrow keys belong to the scene.
3. It is always enabled, since the curve now applies to every frame.

**Gate T-8:** Rust tests for selection, focus and clicks; a Python test that written frames
ignore it; you try it in a preview window.

**Result (2026-12-24):** built; the automatic part of the gate passes. You still have to try it in
a preview window.

- The `tone curve` list is in the F12 panel. Its first entry, `Scene (...)`, follows the scene
  again, which the plan did not mention: without it a choice could only be undone by reopening
  the window.
- The choice is kept in `Window`, so it survives a hot reload. The names come from the shader
  through `TONE_MAPPINGS`.
- Rust tests choose every entry, check that the panel and the open list claim their clicks, and
  that Space, Tab, Enter and the arrow keys never reach the list. A Python test checks that written
  frames ignore the choice.
- The whole debug panel now takes clicks, so the scene behind it no longer gets them there.

### Phase T-9 — Docs and scenes

*Goal:* the new behavior is documented and our scenes look right.
*How:* edit the existing pages and scenes.
*Why last:* defaults and numbers are final only now.

1. `USAGE/shadows-and-hdr.md`: the curves, what each is good for, exposure
   (written in T-4). `pbr-materials.md`: linear colors. `post-processing.md`: the two effect spaces and
   bloom. `skyboxes.md` and `styles-and-themes.md`: snippets in linear light.
   `preview-and-hot-reload.md`: the dropdown.
2. `USAGE/migration-notes.md`: removed methods, snippets, bloom thresholds, straight alpha, and
   how to get close to the old look.
3. `STRUCTURE.md`, `BUGS.md` (B-79, part of S-30), the bloom line in `README.md`, and the
   public API fixture.
4. `crates/phanim-render/AGENTS.md`: replace the HDR rule. New rules: shaders output linear light,
   only the display pass applies a curve, and the denoiser's comparison curve is applied forward
   only. `phanimlib/scene/AGENTS.md`: the camera state.
5. Retune `example_scenes/` only where a scene became unreadable, with your approval.

**Gate T-9:** the whole suite of section 6 of the emissive plan passes, and you approve the
example scenes.

## T5. Risks

| Risk | Mitigation |
| --- | --- |
| Text and thin strokes look bolder on dark backgrounds | Edge correction, T-4.6 |
| Fades and translucent fills look brighter | Fades are corrected in T-4.6; accepted for fills |
| Bright edges look jagged with MSAA | Accepted after T-2, clearest on surfaces at light 20 |
| Existing 3D scenes get darker, mainly dark grays | Decided. `standard` or `aces` can be chosen; the docs say how |
| PBR in a plain `Scene` clips hard at white | By design of `standard`. The docs recommend `ThreeDScene` or another curve |
| The same object has another color in `Scene` and `ThreeDScene` | Decided; explained in the docs |
| Fixed text changes with exposure and curve | Decided. `standard` keeps its written color |
| User snippets become too bright | Decided; migration note and `srgb_to_linear` |
| 2D scenes get slower | Gate T-6 compares with the old path and stops if it fails |
| The denoiser gets worse without its tuned display colors | Gate T-5 compares with both old modes |
| Phase T-4 is large | It can only be judged as a whole; the `standard` comparison finds mistakes early |

## T6. Not included

Lights that fall off with distance, HDR video or HDR display output, a curve per object,
dithering of the 8-bit output, mipmaps, and B-78.

## T7. Order with the emissive plan

Do this whole plan first, then phases 4 and 5 of the emissive plan. T-5 changes what the
denoiser sees and T-4 the look, so noise tuned or a golden recorded earlier would have to be
redone. Until then, emissive lamps stay as noisy as they are now.

What changes for the emissive plan:

- Phase 4, step 1: variance is measured through the comparison curve of T-5.1, and
  `pbr_rt_unshadowed` holds linear light.
- Phase 4, step 3: record the soft shadow error of gate 4 again after T-5.
- Phase 5: `EmissiveLightGolden` is recorded once, with Khronos and the new bloom. Lamps
  brighter than white glow in scenes with bloom.
- The strengths in `EmissiveLightsShowcase` are tuned after T-7.
