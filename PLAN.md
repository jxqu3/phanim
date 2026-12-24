# Plan: emissive surfaces that light the scene

Status: **phases 0 to 2 done (2026-12-24). Phases 3 to 5 not started.**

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
