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
- Each primitive samples one UV set shared by all texture slots. The importer
  reads the `texCoord` set the material's slots use; a material mixing distinct
  `texCoord` sets logs a warning and uses the first set.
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
  filter over PBR pixels (default one pass, radius 2, color-sigma 0.15),
  with no temporal history. Very low RT sample counts can still look noisy,
  and increasing denoise passes/radius/color sigma can soften texture detail;
  raise `rt_shadow_samples`, `rt_ao_samples` or `rt_reflection_samples`, or
  tune `RTDenoise` in Python. In a frame mixing RT and raster PBR groups the
  pass also filters the raster PBR pixels (non-PBR pixels are left untouched
  by the PBR stencil mask).

## Other known issues with unknown causes:
- Sometimes scenes randomly freeze permanently. It's not always reproducible: often rerrunning phanim fixes it.
This shouldn't happen anyways, though.