# Code review: bugs, bottlenecks and structure

A pass over the fork's own code: the wgpu renderer (`phanimlib/renderer/`), the new
shaders, shader styles, fractals, Typst, video, the preview timeline and the window.
Upstream ManimGL code was only read where the fork changes it.

The correctness bugs small enough to be a few lines are fixed, and are no longer listed.
Each entry which is left says what is wrong, what the fix looks like, roughly how big
it is (S = a few lines, M = a function or a file, L = a design change), and its
severity (0–10, where 0 = resolved/stale or trivial, 10 = critical).

Effort is not the same as importance: the first section has the bugs that produce wrong
output or crash, the second the ones that cost time.

---

## 1. Correctness bugs

None open.

---

## 2. Performance bottlenecks

### P-02 — Every recorded frame collects and re-interns the whole scene's buffers
**File:** `phanimlib/scene/scene.py`, `SceneState`; `phanimlib/scene/timeline.py`,
`record_frame`; `phanimlib/_engine/snapshot.py`, `init_state`
**Problem:** each recorded frame walks every root's family, collects each member's data and
uniform buffers and sends them through `snapshot_create`, which interns them by content; a
moving scene creates new unique buffers every frame. Unchanged subtrees are already reused
through `_subtree_can_reuse` (blob-id equality), so a frame is not a full copy of the scene,
but memory still grows with the number of distinct frame states and the per-frame
collection is the main CPU cost. (`np.array_equal` remains only in `looks_identical`, used
by `n_changes`/undo, not by `record_frame`.)
**Fix:** keep snapshots exact: skip re-capturing family members whose data/uniform version
did not change (Rust already reuses equal blobs), and measure the frame cost first.
Recording at a stride and interpolating, or storing only the mobjects an animation touched,
changes exact seeking/playback and misses updaters, which may change anything.
**Size:** L. | **Severity:** 6/10.

---

## 3. Structure and design debt

### D-04 — SSGI v1 uses lit color as its albedo proxy and only sees the frame
**File:** `crates/phanim-render/src/postprocess.rs`, `phanimlib/shaders/postprocess/ssgi_*.wgsl`
**Problem:** the screen-space GI tier has no G-buffer, so indirect light is
multiplied by normalized lit color rather than true albedo, and rays only hit
visible on-screen surfaces. Very bright/dark materials can be over- or
under-lit, and there are no off-screen light sources or reflections. This is
the documented approximation for the non-RT tier, not a regression: GI is
off by default and SSGI/SSAO keep the existing golden renders unchanged.
**Fix:** add a G-buffer (albedo/normal/roughness as a second color attachment
across every pipeline) and a screen-space fallback probe for off-screen light
in a follow-up; keep the stencil PBR mask and deterministic half-res trace.
**Size:** L. | **Severity:** 4/10.

---

## 4. Portability and fragile assumptions

None open.

---

## Suggested order

1. The frame-time work, measured first: P-14's shared preview device.
2. P-02 last: it is real, it is larger, and it changes behaviour a user can see
   (snapshot granularity).

---

## 6. Post-Rust-rewrite audit findings

A pass over the Rust crates (`crates/phanim-*`), the Python engine bridge
(`phanimlib/_engine/`), `phanimlib/renderer/rust_backend.py`, and
`phanimlib/window.py` after the Phase 1–6 Rust rewrite.

### 6.1 Correctness bugs
---

### 6.2 Performance bottlenecks

#### P-14 — Preview presentation performs a full GPU→CPU→GPU roundtrip across two `wgpu::Device`s
**Files:** `crates/phanim-render/src/readback.rs` (`read_output_rgba`); `crates/phanim-window/src/presenter.rs` (`WgpuPresenter`); `phanimlib/camera/camera.py` (`_present_rust_frame`)
**Problem:** `phanim-render` and `phanim-window` each create their own `wgpu::Instance`/`Adapter`/`Device`. Every preview frame blocks on `read_output_rgba` (`device.poll(wait_indefinitely)` with a freshly allocated staging buffer), copies RGBA bytes to Python, copies them again over an `mpsc::channel` to the window thread, and re-uploads them to the window's separate GPU device (`queue.write_texture` + new `BindGroup` per frame).
**Fix:** Cache the staging buffer in `read_output_rgba` and cache `BindGroup` on `WgpuPresenter.frame_texture` (S); longer term, share a single `wgpu::Instance`/`Device` or surface target between `phanim-render` and `phanim-window` when previewing (L).
**Complexity:** L (S for staging buffer + bind group caching). | **Severity:** 6/10. **Status:** staging buffer and presenter bind-group caching fixed in FieldLines plan Phase D; shared preview `wgpu::Instance`/surface deferred.

---

### 6.3 Structure and design debt
---

## 7. Whole-codebase audit (B/P/S)

A pass over every tracked source file: the Python engine (`phanimlib/`), all WGSL
shaders, and the Rust crates (`crates/phanim-*`). Each entry was checked against
the code it cites. IDs continue the historical numbering (B-19+, P-17+, S-15+).

### 7.1 Correctness bugs

#### B-33 — HDR PBR finish adds emission twice

**File:** `phanimlib/shaders/inserts/pbr.wgsl` (`pbr_finish`/`pbr_hdr_finish`, lines 283–299); `crates/phanim-render/src/material.rs` (lines 172–182)
**Problem:** `pbr_finish` adds `emission.rgb * max(emission.a, 0.0)` to `color` before the `///// INSERT PBR FINISH OVERRIDE /////` marker (line 284), and the uncommitted HDR override replaces that marker with `return pbr_hdr_finish(color, emission, alpha);` (material.rs line 181). `pbr_hdr_finish` adds the same emission term a second time (line 295), so every HDR PBR material emits twice its authored emission. This affects every PBR shader because they all finish through `pbr_finish`: `surface.wgsl`/`textured_surface.wgsl` via `pbr_shade`, `gltf_surface.wgsl` (line 155), and `planet.wgsl`/`star.wgsl` (lines 247/233, where procedural emission is folded into the emission argument and is doubled too). `HDRGolden` uses a lamp with `emission_strength=5.0`, so its updated golden encodes the doubled emission and will not catch the regression.
**Fix:** Have `pbr_hdr_finish` receive the pre-emission `color_in` (replace with `return pbr_hdr_finish(color_in, emission, alpha);`), or move the marker above the emission addition and let both finishes own emission. Regenerate `HDRGolden.png` after the fix.
**Size:** S. | **Severity:** 7/10.

#### B-34 — `RayTracingSettings` default shadow/AO samples changed to 16, contradicting the 8-sample uniform default

**File:** `phanimlib/mobject/mobject.py` (`RayTracingSettings.__init__`, lines 476–477; `Mobject.init_uniforms`, line 869; `PBRGroup.set_ray_tracing_settings`, line 3684); `tests/test_pbr.py`
**Problem:** The uncommitted change raises the `shadow_samples` and `ao_samples` defaults from 8 to 16. `Mobject.init_uniforms` still initializes `pbr_rt_samples` to `(8, 8, 0, 0)`, `set_pbr`'s docstring (lines 2554–2556) says default 8, AGENTS.md documents defaults `(8, 8, 0, 0)`, and `tests/test_pbr.py::RayTracingSettingsTests::test_defaults_match_the_uniform_defaults` fails with `'shadow_samples': 16` vs 8 and `'ao_samples': 16` vs 8. Groups using default settings, or updating only some fields through `PBRGroup.set_ray_tracing_settings(**kwargs)` (which builds its base from `RayTracingSettings()`), now trace 16 shadow and 16 AO rays per fragment instead of 8, roughly doubling the soft-shadow/AO cost while disagreeing with the same material's non-group default.
**Fix:** Restore `shadow_samples: int = 8` and `ao_samples: int = 8` in `RayTracingSettings.__init__`; keep the uniform defaults, AGENTS.md and the test as the source of truth. If 16 is intended, change the uniform defaults, AGENTS.md, docstring and test together, and measure the preview cost.
**Size:** S. | **Severity:** 4/10.

#### B-35 — `RTDenoise()` default passes changed to 1, contradicting the Rust/default 2-pass denoiser

**File:** `phanimlib/renderer/postprocess.py` (`RTDenoise.__init__`, lines 313 and 323); `crates/phanim-render/src/postprocess.rs` (`EffectDesc::default_rt_denoise`); `tests/test_ssgi.py`
**Problem:** The uncommitted change sets both the `passes` parameter default and the hardcoded `self.passes` initial value to 1. The Rust automatic denoiser default is `passes: 2`, AGENTS.md documents `(1.0, 2, 2, 0.15, 1.3, 0.0)`, and `tests/test_ssgi.py::ScreenSpaceGIStateTests::test_rt_denoise_defaults_setters_tuple_and_timeline` fails with `AssertionError: 1 != 2`. Adding `RTDenoise()` to tune or enable the denoiser therefore silently gets one bilateral pass instead of the two-pass default, leaving more residual noise than an RT frame with no explicit `RTDenoise`, and Python timeline state records the wrong default.
**Fix:** Restore `passes: int = 2` and `self.passes = 2`; the following `set_params(passes=passes, ...)` still applies the value.
**Size:** S. | **Severity:** 3/10.

#### B-36 — Non-spectral RT transmission ignores absorption and uses the shadow offset

**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl` (non-spectral branch lines 849–864; `pbr_rt_trace_outgoing` lines 414–426; `PBR_SHADOW_NORMAL_OFFSET` in `inserts/pbr.wgsl`)
**Problem:** The plain refraction branch (used whenever `abbe == 0` or the spectral band count is 1, with no grating) calls `pbr_rt_trace_scene` directly instead of `pbr_rt_trace_outgoing`. It therefore never applies the `mob.pbr_rt_samples.w` absorption attenuation (`exp(-absorption * hit.distance)`) that the spectral and grating paths apply through the shared helper, even though `set_pbr(absorption=...)` and AGENTS.md document absorption as attenuating transmitted light with distance. It also starts the ray at `point - face_normal * PBR_SHADOW_NORMAL_OFFSET` (0.02) while `pbr_rt_trace_outgoing` uses `PBR_RT_TRACE_OFFSET` (0.004), so the same glass changes its refraction origin offset fivefold depending on whether Abbe is non-zero.
**Fix:** In the `else` branch, after validating `refracted`, use `pbr_rt_trace_outgoing(point, face_normal, normalize(refracted), roughness, absorption)` so all transmitted paths share the origin offset and absorption.
**Size:** S. | **Severity:** 5/10.

#### B-37 — `GratingMaterial()` default spacing of 1 nm suppresses every non-zero diffraction order

**File:** `phanimlib/mobject/mobject.py` (`GratingMaterial.__init__`, line 426); `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_grating_transmitted`, lines 484–505)
**Problem:** `GratingMaterial` documents `spacing` in nanometres (and AGENTS.md pins grating spacing/thickness to nanometres), but defaults to `spacing=1.0`. The shader computes `sin_m = sin_zero + order * lambda_nm / max(spacing_nm, 1e-3)` and drops every order with `abs(sin_m) >= 0.999`. With spacing 1.0 nm and visible wavelengths 380–780 nm, `|lambda/spacing|` is 380–780 for every `order != 0`, so all non-zero orders are evanescent for every band. Only order 0 survives, and the `color_total / weight_total` normalization cancels the `(1 - efficiency)` weight, so `GratingMaterial()` renders as plain glass with no dispersion. The example (`spacing=900`) and tests (`900`, `1200`) never exercise the default.
**Fix:** Give `GratingMaterial` a visible-scale default (e.g. 900–1200 nm, such as `spacing: float = 1000.0`) or make `spacing` required; add a test that the default propagates non-zero orders.
**Size:** S. | **Severity:** 4/10.

#### B-38 — Thin-film coating does not tint or weight direct-light specular

**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl` (direct light lines 733–744, film application lines 791–804 and 865–868)
**Problem:** The thin-film block computes `pbr_rt_thin_film_color(...)`, multiplies only `reflected` (the environment/reflection term) by `film.rgb`, and uses the Airy average `film_reflectance` only for the glass `glass_fresnel` mix. The direct-light sum added to `color` at lines 733–744 still uses uncoated `pbr_f0`/Schlick Fresnel and is never multiplied by the film color. On an opaque coated surface, specular highlights from the three scene lights stay white/untinted while only ambient reflection is tinted; on a transmissive surface, direct highlights also remain uncoated. AGENTS.md describes the film as tinting the reflected light by the normalized Airy color and replacing the Fresnel weight (on opaque surfaces it only tints), so the direct highlight path is missing the coating.
**Fix:** Separate the specular part of `pbr_direct_light` (or pass a film color/reflectance into a coated variant) and tint/weight direct specular with the Airy film color while leaving diffuse light untinted; for transmissive surfaces use the film reflectance for the specular lobe.
**Size:** M. | **Severity:** 3/10.

#### B-39 — glTF importer ignores `COLOR_0` vertex colors and non-zero UV sets

**File:** `crates/phanim-import/src/gltf.rs` (`read_primitive`, lines 240–280; `GltfPrimitive`, lines 36–42); `phanimlib/mobject/types/three_d_model.py`
**Problem:** `read_primitive` reads only positions, normals, `TEXCOORD_0` (`reader.read_tex_coords(0)`) and indices. It never reads `COLOR_0`, so glTF primitives whose material relies on vertex colors render with only the material's base-color factor/texture (the vertex color contribution is silently dropped). It also ignores each texture's `texCoord` index, so materials using `TEXCOORD_1` or higher for any slot sample `TEXCOORD_0` instead. Neither limitation is listed in section 7.4.
**Fix:** Read `COLOR_0` (linear per glTF rules) and multiply it into the draw's `rgba`/base color in the Python mesh builder; read per-slot `texCoord` indices and either supply the selected UV set or warn/fall back when a material uses a non-zero set. At minimum document both in 7.4.
**Size:** M. | **Severity:** 3/10.

(B-32 was resolved during the Phase 8 pre-revision: the back-face normal flip in
`surface.wgsl` and `textured_surface.wgsl` is kept for legacy and PBR surfaces
alike, because an opaque face seen from behind must not be lit or shadowed from
the far side; AGENTS.md documents it.)

### 7.2 Performance bottlenecks

#### P-18 — Grating/spectral transmission fans out full secondary traces per pixel with no preview cap

**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_grating_transmitted` lines 453–512; `pbr_rt_spectral_transmitted` lines 520–580; `pbr_rt_trace_scene` lines 196–241)
**Problem:** For one primary fragment on a transmissive grating, the shader loops over every wavelength band and every diffraction order and calls `pbr_rt_trace_outgoing` for each propagating order. With `GratingMaterial(orders=1)` and the default 8 bands, up to 3 orders x 8 bands = 24 full secondary traces per fragment can propagate; `orders=3` gives up to 56; `spectral_samples=16` with `orders=3` gives up to 112. Each `pbr_rt_trace_outgoing` call runs `pbr_rt_trace_scene(..., true)`, which can issue up to three ray-query traces (two glass interface passes) and shades each hit with three GGX direct lights (`pbr_rt_shade_hit`). Spectral (non-grating) transmission likewise runs 8–16 full scene traces per fragment. There is no interactive/preview band reduction, so a full-screen grating or dispersion object at 1080p can issue tens to hundreds of millions of traces per frame and stall preview playback. The clamps (16 bands, orders 0..3) bound the cost but at levels far above the single-ray RT paths.
**Fix:** Derive effective band/order counts from render quality (for example cap at 4 bands and the first diffraction order during interactive preview while keeping full quality for recorded frames), and measure the cost with a full-screen grating benchmark.
**Size:** M. | **Severity:** 4/10.

### 7.3 Structure and design debt

#### S-16 — Direct-light BRDF and the three-light sum are duplicated across raster, RT and procedural shaders

**File:** `phanimlib/shaders/inserts/pbr.wgsl` (`pbr_direct_light` lines 71–106, `pbr_directional_light` lines 108–135, `pbr_lighting_ex` lines 237–249); `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_shade_hit` lines 246–272, `pbr_rt_lighting_ex` lines 733–744); `phanimlib/shaders/planet.wgsl`
**Problem:** `pbr_direct_light` and `pbr_directional_light` duplicate the entire GGX/Smith/Schlick/diffuse evaluation, `pbr_rt_lighting_ex` re-implements the three-light accumulation from `pbr_lighting_ex` because the RT variant early-returns at the lighting marker, and `pbr_rt_shade_hit` repeats another three-light sum. Any BRDF change or coating/film adjustment (such as B-38) has to be made in three or four copies, and the copies are already divergent (RT shadow visibility and film handling exist only in `pbr_rt_lighting_ex`).
**Fix:** Factor the BRDF core into one helper returning diffuse and specular contributions, have `pbr_direct_light`/`pbr_directional_light` wrap it, and extract the three-light loop into a shared helper that takes per-light visibility so raster and RT differences stay in the caller. `planet.wgsl` can keep its own directional call for the sun.
**Size:** M. | **Severity:** 2/10.

#### S-17 — Common PBR uniform comments still describe the old reserved slots and units

**File:** `phanimlib/renderer/uniform_block.py` lines 33–44; `phanimlib/mobject/mobject.py` (`init_uniforms` lines 864–873)
**Problem:** Several comments documenting the common uniforms no longer match the shader contract: `pbr_transmission.w` is documented as reserved but is the Abbe number; `pbr_rt_samples.z/.w` are documented as reserved but are the spectral band count and absorption; `pbr_optics.x` is documented as grating spacing in scene units but is nanometres (the shader divides `lambda_nm` by it); `Mobject.init_uniforms` also still says the last component of `pbr_transmission` is reserved. Phase 8B/8C added these fields without updating the comments, and AGENTS.md warns that common fields are offset-sensitive and must stay in step with the Rust layout.
**Fix:** Update both files to match: `pbr_transmission` = (transmission, ior, reflection_samples, abbe), `pbr_rt_samples` = (shadow_samples, ao_samples, spectral_bands, absorption), `pbr_optics` = (grating spacing nm, orders, efficiency, thin-film thickness nm), `pbr_optics_extra` = (film ior, reserved...).
**Size:** S. | **Severity:** 2/10.

### 7.4 glTF limitations (phase 4)

- Each draw has one sampler shared by all its textures, so a glTF material
  whose texture slots use different wrap modes cannot match every slot: the
  first used texture's wrap applies and a warning is logged. glTF sampler
  magFilter/minFilter are ignored in favor of the mobject's `texture_filter`.
  **Fix:** add per-texture sampler bindings if models with mixed samplers need
  exact handling.
- `alphaMode: BLEND` is drawn opaque with a warning; sorted transparency for
  glTF surfaces is deferred. **Fix:** route BLEND materials through the sorted
  transparent path once it exists.
- Normal mapping always derives its tangent frame from screen-space
  derivatives; glTF `TANGENT` accessors are ignored. **Fix:** read tangents and
  store them when mirror or degenerate UVs need the authored frame.
- glTF animation, skinning, morph targets, Draco/KTX2 compression and
  non-triangle primitive modes are unsupported; non-triangle primitives are
  skipped with a warning.


### 7.5 Rendering pipeline limitations (pre-Phase 8 revision)

- ShaderStyle vertex-stage code (surface and textured-surface fill) displaces
  vertices only in the main shader module. The shadow pass, CPU-built RT
  geometry and `SurfaceOrder` sorting read the raw record positions, so a
  displaced surface casts an undisplaced shadow and takes part in ray tracing
  and depth sorting with its undisplaced shape.
- RT hit shading is deliberately simplified: secondary hits read the first
  corner's RGB, metallic/roughness/specular/transmission and IOR only.
  Textures, normal maps, emission and per-vertex color gradients are not
  evaluated on hits, transmissive surfaces cast opaque shadows and AO, and
  refraction steps through at most two transmissive hits before treating the
  next as opaque.
- RT denoise is spatial only: a deterministic multi-pass edge-aware bilateral
  filter over PBR pixels (default two passes, radius 2, color-sigma 0.15),
  with no temporal history. Very low RT sample counts can still look noisy,
  and increasing denoise passes/radius/color sigma can soften texture detail;
  raise `rt_shadow_samples`, `rt_ao_samples` or `rt_reflection_samples`, or
  tune `RTDenoise` in Python. In a frame mixing RT and raster PBR groups the
  pass also filters the raster PBR pixels (non-PBR pixels are left untouched
  by the PBR stencil mask).

## Other known issues with unknown causes:
- Sometimes scenes randomly freeze permanently. It's not always reproducible: often rerrunning phanim fixes it.
This shouldn't happen anyways, though.