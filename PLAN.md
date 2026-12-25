# Plan: emissive surfaces that light the scene

Status: **phases 0 to 5 done (2026-12-25). Gate 5 waits for you to approve the new golden and the
three showcases by eye.** Phases 4 and 5 were revised on
2026-12-24 for the linear pipeline with selectable tone mapping, which they had to wait for. That
plan is finished and no longer in this file; its last version is in commit `1e4659dc`.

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
- Emitters are sampled on their real triangles, not as a bounding sphere. Exception since 4.3: a mesh
  that is a ball is sampled as the ball with the same area.
- One ray budget per pixel is shared by all emitters, so more emitters mean more noise
  rather than more time.

### Defaults chosen here, which you can still change

- The budget is `emissive_samples` (0 to 32, default 16) in `RayTracingSettings`, and
  `rt_emissive_samples` in `set_pbr`. 0 means the surface receives no emitted light.
- `cast_shadows` works on every surface, not only emissive ones, and in both the
  ray-traced and the raster shadows. It also removes the object from AO.
- `emission_strength` is the only brightness control of a lamp. Light falls off with distance and
  size as in reality, unlike the three scene lights, which have no falloff.

```python
lamp.set_pbr(emission=ORANGE, emission_strength=4)      # lights the room
marker.set_pbr(emission=RED, emission_strength=2, cast_light=False)
lamp.set_pbr(cast_shadows=False)
group.set_pbr(rt_emissive_samples=8)                    # faster, noisier
```

### What the linear pipeline means for emission

- `set_pbr(emission=)` takes a written color and stores it as linear light. Everything
  after that, the emitter table included, is linear and may go far above white.
- Materials return linear light. Exposure and the curve are applied once, to the whole picture, in
  `display.wgsl`. Exposure therefore scales a lamp and the light it casts alike, and no
  code here may tone map.
- The curve decides how a lamp looks, not how much it lights. Under `standard`, the default of
  `Scene`, a lamp clips at white; `khronos`, the default of `ThreeDScene`, keeps more of
  its shading. Very bright mixed colors turn white under every curve.
- Bloom has no limit at white, so in scenes with bloom a stronger lamp glows more and further.
- The denoiser filters linear light, but tells noise from detail on `compared_light` of the exposed
  light. That curve is the same for every `tone_mapping`, so noise is tuned once for all of them.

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
- Measured later, with the linear pipeline: a ray-traced frame without any emitter pays 0.9 ms recorded
  and 0.8 ms in the preview for this code (`make_scene` in `bench_rt_heavy.py`, 1080p). See 4.4.

### Phase 4 — Noise and live preview

*Goal:* clean at the default count and interactive in the preview.
*How:* measure first, then feed the new light into the existing denoiser and frame averaging.
*Why separate:* it is tuned by measurement, which needs phase 3 to be right first.

#### 4.1 — A benchmark to tune against

*How:* emissive scenes in `bench_rt_heavy.py --quality`, against a reference averaged in linear light.
*Why first:* today `reference_pixels` averages finished frames, after the ACES curve and in 8 bits.
That loses the rare bright specks this light has, so the reference itself would be too dark.

1. Capture the seeds under `standard`, which only clips and encodes, decode them to linear light
   and average. Capture each at a second, lower exposure too and use that where the
   first clips. Then apply ACES in numpy, with its constants read from `tonemap.wgsl`, and compare
   with ACES frames as before. Why this way: it needs no float readback and no inverse curve.
2. Set `rt_emissive_samples=32` in the reference, beside the other counts.
3. Add two scenes: one lamp, then 32 small ones. Add a long strip near a wall to
   both, since that is the worst case of phase 3. Turn the scene lights off, so that only this
   noise is measured.
4. Run the three existing scenes again and note them as the new baseline. Their numbers so far
   (`textured_shadow`: 0.34 recorded, 0.37 preview, 0.34 averaged) used the old reference.

**Result (2026-12-24):** done, only the benchmark changed. It takes about 7 minutes. Denoised error (RMS
out of 255 after ACES), the baseline for gate 4:

| Scene | Recorded | Preview | Averaged | Error of the reference |
| --- | --- | --- | --- | --- |
| `heavy` | 0.53 | 0.67 | 0.59 | 0.10 |
| `helmet` | 1.28 | 1.61 | 1.61 | 0.09 |
| `textured_shadow` | 0.37 | 0.40 | 0.37 | 0.03 |
| `one_lamp` | 14.97 | 14.97 | 10.72 | 0.49 |
| `many_lamps` | 15.45 | 15.45 | 10.03 | 0.52 |

- **Exposures:** six instead of two, from 16 to 1/64. With fewer, 8-bit steps in the reference
  added more error than the denoiser leaves (0.51 instead of 0.37 for `textured_shadow`).
- **Seeds:** the lamp scenes need 1024, the others 32. The error of the reference is estimated from two halves
  of the seeds. Better sampling (4.3) should lower it, and then fewer seeds will do.
- **The denoiser does nothing yet** in the lamp scenes: the error is the same with and without it, as
  4.2 expects.
- **The wall around the strip** is 8% of the picture and holds about 80% of the squared error. The
  rest of the picture has an RMS of 6.6 and 7.9. The first step of 4.3 therefore matters most.
- **Gate 4 cannot be checked as written:** it asks the lamp scenes for 0.37 to 0.40, and their
  reference is only good to about 0.5. Set a new limit after 4.2 and 4.3.

#### 4.2 — The denoiser

*How:* `pbr_rt_emissive_light` reports its variance and its light without noise, as shadows,
AO and reflections do.
*Why:* without the first, the à-trous filter keeps this noise as texture. Without the second, it
does not know the texture of a surface that only lamps light, and blurs it.

1. Measure the spread of the samples in linear light with `pbr_rt_mean_variance`, and add it to
   `variance` in `pbr_rt_lighting_ex`, before transmission scales it. `pbr_rt_compared_noise` then
   converts the sum to the scale of the denoiser, exposure included; do not convert it here.
   `PBR_RT_EVENNESS` was measured for other rays, so check it for these over many seeds.
2. Add the estimate of 3.3 to `unshadowed` in the same place. It needs a switch for diffuse light only:
   where reflection rays are traced the lamp's highlight is in `clean_reflected` or is
   noise, and must not count twice (3.2).
3. Do both only under `PBR_RT_MEASURES_NOISE`, so that frames without the denoiser pay nothing.
4. The estimate treats a strip as a point at its center, and is almost 0 on the wall right
   behind it. Check there that dividing by it leaves no visible edge or magnified noise.

**Result (2026-12-24):** done; all goldens unchanged. RMS error of a recorded frame, "outside" being all but
the area around the strip:

| Scene | Before | Now | Outside, before | Outside, now |
| --- | --- | --- | --- | --- |
| `one_lamp` | 14.97 | 12.53 | 6.65 | 2.85 |
| `many_lamps` | 15.45 | 11.51 | 7.87 | 2.95 |

- **Averaged previews** went from 10.03 to 9.68 with many lamps, but from 10.72 to 10.99 with one. The rest
  of that picture is at 1.2, so the difference is around the strip. The other three scenes did not change.
- **Light without noise:** made from the weights of 3.1 instead of the estimate of 3.3. They are smooth and not
  black behind a strip, and need no second loop. Both score about the same (12.53 against 12.59, 11.51
  against 11.60). No edge or halo was visible on the wall.
- **Reported noise** at 16 samples is 0.8 to 1.1 times the real one on the floor and wall, but 3.5 times on
  the evenly lit wall of `one_lamp`. `PBR_RT_EVENNESS` stays: a quarter of the variance left more noise
  (4.04 and 3.72 outside the strip).
- **GPU time** of the scene pass rises by 0.05 ms with one lamp and by 0.15 to 0.3 ms with 32, at 720p.
- **For 4.3 and 4.4:** 32 lamps take 9.0 ms and one takes 4.1 ms, more than twice as much, where gate 4 allows
  25%. This was so before 4.2 (8.8 and 4.0). The two scenes also differ in geometry, so find out first
  how much of it is the loop over the emitters.

#### 4.3 — Fewer wasted samples

*How:* in this order, each kept only if the scenes of 4.1 get better at the same time per frame.
*Why after 4.2:* samples are judged on denoised frames, as `crates/phanim-render/AGENTS.md` asks.

1. Weigh an emitter by the distance to its nearest part instead of its center. This is for the wall
   behind a strip, and needs a box or a segment in the emitter record. The weight must stay above 0
   wherever the emitter can send light, or that light is lost.
2. Sample only the side of a ball that faces the pixel: about half of its points face away and are
   wasted. This is for the floor under a ball.
3. Check `PBR_RT_EMISSIVE_CLAMP` again. It limits linear light, so it does not depend on the curve,
   but the denoiser's firefly step may now make a looser limit possible, which loses less light.

**Result (2026-12-24):** done; all goldens unchanged. Denoised error (RMS), at the same 16 samples:

| Scene | Recorded | Preview | Averaged | Error of the reference |
| --- | --- | --- | --- | --- |
| `one_lamp` | 0.60 | 0.60 | 0.42 | 0.07 |
| `many_lamps` | 0.69 | 0.69 | 0.42 | 0.14 |

- **The reference of 4.1 was wrong** next to the strip: the limit on single samples took 41% of the light
  there, compared with the exact integral. The numbers of 4.1 and 4.2 for the lamp scenes contain that error,
  so do not compare them with these. The new sampling is within 1% there. References settle faster too:
  128 seeds instead of 1024, and `--quality` takes 2 minutes.
- **Nearest part:** a record holds a segment (`axis`) and how far the mesh reaches from it (`radius`). The
  weight is the exact mean of one over the squared distance along the segment.
- **Not in the plan, and most of the gain at the strip:** a triangle that is large for its distance is
  sampled evenly over the directions to it (`PBR_RT_LARGE_TRIANGLE`), not over its area. Good weights still
  spread the samples over all of a strip, and only the part next to the pixel matters.
- **Balls:** taking the opposite point instead of one that faces away did nothing, since our spheres have
  an odd number of segments and no opposite points. Balls are recognized (`as_ball`) and sampled over
  the cone of directions that meets them.
- **The limit** stays at 16, for all other shapes: 4 and 64 or more gave more error.
- **Reported noise** is 4 to 6 times too high for these even samples in the test scene. Correcting it gave more
  error (0.64 and 0.74 recorded), so it stays, and the test allows it.
- **Flat lamps split into many small triangles** are still noisy next to them: the error of `one_lamp` is 2.1
  with a strip of 5 by 5 points and 5.3 with 17 by 17. `Square3D` and `Cube` have 2 by 2 unless told otherwise.
- **GPU time** of the scene pass at 720p: 5.6 ms with one lamp, for 4.1 before, and 9.6 ms with 32, for 9.0.
- **For 4.4:** 32 lamps cost 70% more than one, where gate 4 allows 25%. Most of it is weighing: with one
  sample per pixel it is 3.5 against 1.2 ms. Each pixel weighs every lamp twice, once for the sum and
  once to pick.

#### 4.4 — Preview and speed

*How:* the caps of the other effects, and a shader variant without emitters.
*Why a variant:* a scene without lamps should not pay for them. The loop already ends at once there, so
the cost is most likely the size of the shader, which only leaving the code out removes.

1. Cap preview samples at 4, and at 2 where frames are averaged, through `pbr_rt_preview_cap`, as
   shadows do.
2. Check a moving lamp, a pulsing lamp and a changing exposure in averaged previews for trails. The
   average holds linear light, and neither exposure nor curve restarts it.
3. Add `PBR_RT_HAS_EMITTERS`, a constant that is replaced in the source as `PBR_RT_MEASURES_NOISE` is.
   Compile a variant only when a frame needs it, since there are now up to four per material.
4. Measure the pause when the first lamp of a scene appears in the preview, because its variant is
   compiled then. Keep step 3 only if it wins back most of the 0.9 ms and you accept that pause.

**Result (2026-12-24):**

- **Preview samples** are capped at 8, also where frames are averaged. The 4 and 2 planned here left ripples of
  color in `EmissiveLightsShowcase` (2026-12-25), whose 13 lamps have many colors: `rt_accumulate.wgsl`
  took that much noise for a change of light, so the average started over every few frames. A higher
  `LAG_DEVIATIONS` would keep it, but leaves trails. That room takes 5.3 ms in the scene pass at 720p, for 8.4
  without a cap and 3.0 with 2 samples. With one lamp it is about 3.3 ms, and with 32 about 6.5.
- **Trails:** a changing exposure and a lamp switched off leave none. A moving lamp left a bright rim and black
  specks at its outline (RMS 2.9, for 0.9 without averaging), older than this plan: the average of the floor
  took part of the lamp next to it. `rt_accumulate.wgsl` now compares only pixels of the same surface and
  starts over where an outline moved. RMS 1.1. This costs about 0.5 ms at 720p, in averaged previews only.
- **The variant without emitters is not built.** It would save about 1.1 ms of 36 recorded and 0.1 to 0.7 in
  the preview. A shader the driver has not seen takes 15 to 20 s to compile here, so the preview would stop
  that long at the first lamp. That time was 19 s before the emissive work too.
- **Weighing 32 lamps** could not be made much cheaper. Tried and dropped: keeping the weights in an array (almost twice
  the time), reading only the fields needed (no change), skipping lamps in groups of eight (1.5 ms slower), and
  picking in one pass (5% faster with 32 lamps, 4% slower with one, more noise).

**Gate 4:** measured after the ACES curve against the reference of 4.1, at default settings:

- the emissive scenes' error is no worse than that of `textured_shadow`, recorded, in the preview
  and averaged, and the three existing scenes are no worse than their new baseline;
- 32 emitters cost at most 25% more GPU time than one;
- the tests of gate 3 still pass, so the tuning has not changed how much light arrives;
- goldens without emitters are unchanged.

**Result (2026-12-24):** two limits are missed, the rest passes.

| Scene | Recorded | Preview | Averaged |
| --- | --- | --- | --- |
| `textured_shadow`, the limit | 0.37 | 0.40 | 0.37 |
| `one_lamp` | 0.60 | 0.77 | 0.51 |
| `many_lamps` | 0.69 | 0.91 | 0.59 |

- **Error:** above the limit, but small: `helmet` has 1.28, 1.61 and 1.61.
- **32 lamps** cost about 50% more GPU time than one, for 25% allowed. Of that, about 0.7 to 0.9 ms of 3 is
  the geometry of the lamps, not their light.
- The three existing scenes keep their baseline, within 0.01. All tests and goldens pass.
- Limits accepted instead (2026-12-25): 0.75 recorded, 1.0 in the preview and averaged, and 60% more time for
  32 lamps. Measured again in phase 5, 32 lamps take 47 to 65% more time for the scene and post passes together,
  and 60 to 84% more for the scene pass alone. The low ends are at 1080p, the high ends at 720p.

### Phase 5 — Tests, docs and scenes

*Goal:* hold the behavior and document it.
*How:* extend the existing tests, pages and scenes.
*Why last:* the golden and the benchmark numbers are only final after phase 4. Tests of
the earlier gates are written in their own phase.

Already done with phases 1 to 3: the tests of the switches, of `cast_shadows` in both tiers
and of the light itself (`EmissiveLightTests`), the section in `USAGE/ray-tracing.md`,
`STRUCTURE.md`, the rule of 3.2 in `crates/phanim-render/AGENTS.md`, and the limits of 2.2 (B-89).

1. Tests in `test_renderer_rust.py`: denoising brings a frame lit only by a lamp closer to its
   converged version, and doubling the exposure while halving every emission gives the same picture.
   The second holds the line that everything here is linear.
2. New `EmissiveLightGolden`: a lamp, a panel, a blocker and a mirror. It is a `ThreeDScene`, so it uses
   Khronos, and has no bloom, which `HDRGolden` covers. Record it once, after gate 4.
3. Tune the strengths in `EmissiveLightsShowcase`, which were chosen before the linear pipeline. Try
   `set_exposure` first if the whole room is too dark or too bright, and the strengths
   only for the balance between lamps. Look at `khronos` and `agx` with the F12 dropdown.
4. Review the scenes that look different: `RayTracingShowcase` (emissive ball) and
   `OpticsShowcase` (softbox and bright bars). In `OpticsShowcase`, use
   `cast_light=False` if the light washes out the dark wall its rainbows need.
5. Add emissive rows to `bench_pbr.py`: 1, 4, 8, 16 and 32 samples, and 1 against 32
   emitters.
6. Docs: the final noise and preview behavior in `USAGE/ray-tracing.md`; in `pbr-materials.md`, that
   emission lights other surfaces in ray-traced groups, with a link. Tick the item in `ROADMAP.md`. In
   `crates/phanim-render/AGENTS.md`, only what a test cannot hold, such as the linear reference.

**Gate 5:** the whole suite passes, goldens without emitters are unchanged, and you
approve the new golden and the three showcases by eye.

**Result (2026-12-25):** all six steps are done and every check passes. Your approval is open.

- **Tests:** both are in `EmissiveLightTests`. `EmissiveLightGolden` fails clearly without the light of its lamps.
- **`EmissiveLightsShowcase`:** the green ball has half its strength. It clipped to white and lit most of the
  room green. Exposure and the other lamps stay; `agx` is paler but balanced.
- **`OpticsShowcase`:** its softbox and bars never had any emission, since the default material of the group
  replaced what `set_pbr` set before. They have materials of their own now, which makes the rainbows much
  brighter. Their light barely reaches the wall, so `cast_light` stays on.
- **`RayTracingShowcase`:** unchanged; the ball adds a faint red glow on the floor and the wall next to it.
- **`bench_pbr.py`** has the `emissive` rows.

## 3. Expected cost

Measured by `bench_pbr.py` at 1080p with a lamp and a strip: 1.4 ms for the scene pass without their
light, and 2.5, 4.4, 6.9, 12.0 and 23.6 ms with 1, 4, 8, 16 and 32 samples. With 32 lamps it is 20 ms at 16.
The estimate before the work was 5.5 ms for 16 samples, half of what they cost. Ray-traced scenes without emitters pay about 1 ms recorded and 0.1 to 0.7 ms in the preview
(measured), which stays, see 4.4.

## 4. Risks

| Risk | Mitigation |
| --- | --- |
| Existing ray-traced scenes with emission change look | Decided; `cast_light=False` restores them, and the docs say so |
| Small bright emitters leave specks | Weighted choice, clamped samples, the denoiser's firefly clamp |
| Many emitters are noisy | Accepted with the fixed budget; raise `rt_emissive_samples` |
| The weighing loop is slow with 64 emitters | Measured at gate 4; lower the cap if needed |
| Lamps look white or flat, mostly under `standard` | By design of the curve; `USAGE/pbr-materials.md` explains it. Use `ThreeDScene`, a lower exposure or a purer color |
| A hidden emitter still takes rays | Accepted: the weights ignore blockers. Costs noise, not wrong light |

## 5. Not included

Light bouncing more than once, emission in the raster tier (SSGI
approximates it on screen), textured emitters, a float readback, and a light tree for hundreds of emitters.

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
