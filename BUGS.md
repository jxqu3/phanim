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

None open here; see 8.1 for the rendering pipeline.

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

1. B-76 with S-27, then B-77, B-78 and B-80.
2. P-30 and the first step of P-27, then P-26.
3. S-26.
4. P-02 last: it is real, it is larger, and it changes behaviour a user can see
   (snapshot granularity).

---

## 6. Post-Rust-rewrite audit findings

A pass over the Rust crates (`crates/phanim-*`), the Python engine bridge
(`phanimlib/_engine/`), `phanimlib/renderer/rust_backend.py`, and
`phanimlib/window.py` after the Phase 1–6 Rust rewrite.

### 6.1 Correctness bugs
---

### 6.2 Performance bottlenecks

(P-14, the GPU to CPU to GPU preview roundtrip, is resolved: the renderer now uses the
window's device and presents its output texture directly. The RGBA path is only a
fallback for renderers without a shared window.)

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

### 7.3 Structure and design debt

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
- The parsed-file cache is keyed by the `.gltf`/`.glb` file's path, size and
  modification time, and nothing clears it on hot reload. A change to only an
  external `.bin` file keeps showing the old geometry until the main file is saved
  again or phanim restarts. **Fix:** call `clear_gltf_cache()` on reload, or
  include the external files in the key.
- glTF animation, skinning, morph targets, Draco/KTX2 compression and
  non-triangle primitive modes are unsupported; non-triangle primitives are
  skipped with a warning.


### 7.5 Rendering pipeline limitations (pre-Phase 8 revision)

- Raster shadows come from the key light only, and their blur (`softness`) is a
  fixed number of shadow-map texels: they do not widen with distance from the
  caster and ignore `Light.radius`. Ray-traced shadows do both and cover all three lights. **Fix:**
  a blocker search (PCSS) and more shadow maps, if the raster tier needs them.
- RT refraction paths are bounded approximations: open surfaces (a single
  `Square3D` pane) are one thin interface with no thickness when hit by a
  secondary ray (the directly viewed one is not, see B-77), spectral
  dispersion, gratings and thin films are evaluated on the primary surface
  only, and a path stops at 8 interfaces / 3 reflection bounces (4 / 1 in live
  preview). BLEND draw-order sorting is still not applied to glTF surfaces.
- ShaderStyle vertex-stage code (surface and textured-surface fill) displaces
  vertices only in the main shader module. The shadow pass, CPU-built RT
  geometry and `SurfaceOrder` sorting read the raw record positions, so a
  displaced surface casts an undisplaced shadow and takes part in ray tracing
  and depth sorting with its undisplaced shape.
- RT denoise is spatial only: a deterministic variance-guided à-trous filter over
  PBR pixels, with no temporal history except in live previews
  (`Camera.temporal_history`). Very low RT sample counts can still look noisy;
  raise `rt_shadow_samples`, `rt_ao_samples` or `rt_reflection_samples`, or
  tune `RTDenoise` in Python. In a frame mixing RT and raster PBR groups the
  pass also filters the raster PBR pixels (non-PBR pixels are left untouched
  by the PBR stencil mask).
- The wave-optics patterns use one wavelength each, so there are no white-light
  fringes. `SlitPattern` and `AiryPattern` are far-field only (no Fresnel near
  field), and `WaveSources` has no slit barriers.

## 8. Rendering pipeline review (2026-12-23)

A pass over the whole frame path: `camera.py` and `rust_backend.py`, `phanim-render`
(draw list, shared buffers, bundles, shadows, ray tracing, post-processing), the window
presenter and the WGSL shaders. IDs continue the historical numbering (B-73+, P-25+,
S-26+). Not covered: the planet, star, fractal, image, video, skybox and dot shaders, the
egui overlay, and the video file writer.

Each entry says how it was checked. **Reproduced** and **Measured** entries were run
headless on the development GPU; timings are medians at 640x360 and show relative cost,
not a target. **Read only** entries come from reading the code and were not run.

### 8.1 Correctness bugs

(B-73, B-74 and B-75 are resolved: HDR frames drop a cached LDR bundle, a changed
depth-test, stroke-order, fill-group or material setting regroups merged draws, and file
images take their texture version from the file. Tests in `tests/test_renderer_rust.py`.)

#### B-76 — Seeking does not restore lights, ambient or HDR
**File:** `phanimlib/camera/camera.py`, `_timeline_shadow_state`; `phanimlib/scene/scene.py`, `SceneState.restore_scene`
**Problem:** snapshots keep the shadow settings and light radii only. Light position,
color and intensity, ambient, `_use_legacy_key_position`, `hdr_enabled` and
`hdr_exposure` keep their latest values, so a scene that changes lighting part way
through shows the end lighting when seeking back.
**Check:** Reproduced. After `set_lighting(...)` and `enable_hdr(2)`, `restore_scene` left
all of the new values in place (up to 161/255 pixel difference).
**Fix:** replace the shadow tuple with one named camera render state that covers lights,
ambient, HDR and shadows (see S-27).
**Complexity:** M. | **Severity:** 6/10.

#### B-77 — An open glass pane is rendered as an endless block of glass
**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl`, `pbr_rt_lighting_ex`, `pbr_rt_trace_transmitted`
**Problem:** a secondary hit on an open surface is a thin interface, but the primary
surface always refracts and pushes its IOR and absorption as a medium. An open pane has
no back face, so the ray never leaves: what is behind is displaced, and absorption runs to
the next hit, or over the full 1000 units on a miss. This contradicts 7.5, which describes
a single `Square3D` pane as one thin interface.
**Check:** Reproduced. A stripe behind a tilted pane moved from x=313-326 to 342-352. With
nothing behind it, `absorption=0.05` takes a pane from 62 to 17 (black), while a sphere
goes from 67 to 64.
**Fix:** give the primary draw the `closed` flag already computed for
`RtInstanceMaterial.flags.y`, and use the thin-interface branch when it is open.
**Complexity:** M. | **Severity:** 5/10.

#### B-78 — `camera.key_light.set_position(...)` is ignored by default
**File:** `phanimlib/camera/camera.py`, `refresh_uniforms`
**Problem:** while `_use_legacy_key_position` is true (the default until
`set_lighting(key=...)`), the position comes from `light_source`. Color and intensity set
on `key_light` do apply, so only the position is dropped, silently.
**Check:** Reproduced: moving the key light changes no pixel.
**Fix:** make `light_source` and `key_light` share one position, or clear the flag when the
key light is moved.
**Complexity:** S. | **Severity:** 5/10.

#### B-79 — Bloom changes size with output resolution
**File:** `phanimlib/shaders/postprocess/blur.wgsl`; `crates/phanim-render/src/postprocess.rs`
**Problem:** the radius is in texels, so the glow covers less of the picture as the
resolution grows. The preview window, `render_scale` and the final render do not match.
The 17-tap kernel also limits how far a large radius can spread.
**Check:** Reproduced. The same scene's glowing row covers 2.3%, 1.1% and 0.8% of the
width at 360p, 720p and 1080p.
**Fix:** define the radius against a reference frame height and scale it to texels. Reach
large radii with a downsample chain, not wider tap spacing (AGENTS.md explains why).
Changes the look of existing scenes and goldens.
**Complexity:** M. | **Severity:** 5/10.

#### B-80 — Ray-traced AO darkens traced reflections
**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl`, `pbr_rt_lighting_ex`
**Problem:** `ambient_visibility` multiplies `diffuse_ambient + fresnel * reflected`. A
traced reflection already accounts for occlusion, so it is occluded twice and mirrors
darken near other objects. The comments and AGENTS.md say AO scales ambient only.
**Check:** Reproduced on a mirror beside a sphere: `rt_ao=1` takes a pixel from
(189, 126, 146) to (156, 93, 111).
**Fix:** apply AO to the diffuse term, and to the reflection only when it is the untraced
environment fallback.
**Complexity:** S. | **Severity:** 4/10.

#### B-81 — Raster shadows ignore glTF alpha cutouts
**File:** `phanimlib/shaders/shadow_surface.wgsl`
**Problem:** the shadow shader discards on clip planes only. Leaves, fences and other MASK
materials cast solid shadows, while the ray-traced path skips cut-out hits.
**Check:** Reproduced: a fully cut-out, invisible quad darkens the floor by 93/255.
**Fix:** a second shadow pipeline for MASK materials with base-color texture, UVs and
cutoff; keep the current one for the rest.
**Complexity:** M. | **Severity:** 4/10.

#### B-82 — Storage buffer sizes are not checked against device limits
**Files:** `crates/phanim-render/src/shared_buffer.rs`, `acceleration.rs`, `renderer.rs`
**Problem:** devices without ray queries are created with default limits (128 MB per
storage binding), and nothing compares shared data windows or the RT hit-vertex buffer
(80 bytes per vertex) with the real limit. Too large a mesh ends in a wgpu validation
panic, not a clear message. The RT memory budget does not count the hit vertices.
**Check:** Read only.
**Fix:** check `max_storage_buffer_binding_size` when claiming and return an error naming
the mobject; count hit vertices in the RT budget.
**Complexity:** M. | **Severity:** 3/10.

#### B-83 — Shadow, AO and ray offsets are fixed world distances
**Files:** `phanimlib/shaders/inserts/pbr.wgsl`, `pbr_rt.wgsl`
**Problem:** the normal offset (0.02), ray step (0.004) and AO radius (1.5) do not follow
scene scale. In a small subzone they are large compared with the objects, so contact
shadows detach and AO reaches everything; in a very large scene they are too small.
**Check:** Read only.
**Fix:** scale them by the frame scale or distance to the camera, and expose the AO radius.
**Complexity:** M. | **Severity:** 3/10.

#### B-84 — Edited post-processing shaders are not hot reloaded
**File:** `crates/phanim-render/src/renderer.rs`, `new_generation`; `postprocess.rs`
**Problem:** `PostProcessCache` reads its WGSL once, in `with_device`. The window keeps one
renderer across reloads and `new_generation` does not touch this cache, so edits to
`postprocess/*.wgsl` need a restart while material shaders reload. `custom_pipelines` also
keeps every variant of a custom effect edited during a session.
**Check:** Read only.
**Fix:** rebuild built-in passes when their source changed, and evict unused custom ones.
**Complexity:** S. | **Severity:** 3/10.

#### B-85 — Growing a shared buffer can lose data past the bytes in use
**File:** `crates/phanim-render/src/shared_buffer.rs`, `grow_to`
**Problem:** the new GPU buffer is empty, but only `[0, used)` is marked dirty, where
`used` covers the claims made so far in this frame. An unchanged later draw at an
unchanged offset is not written again and would read zeros. It needs growth with later
offsets unmoved, so it should be very rare.
**Check:** Read only; no scene was found that triggers it.
**Fix:** mark the whole copied length dirty.
**Complexity:** S. | **Severity:** 2/10.

#### B-86 — `ImageMobject` keeps its image file open
**File:** `phanimlib/mobject/types/image_mobject.py`, `init_texture`
**Problem:** `Image.open` is lazy and the handle is kept on `self.image` until something reads
a pixel. On Windows the file then cannot be deleted or replaced while the mobject lives,
which blocks programs that save by replacing the file.
**Check:** Reproduced: deleting the file raises `PermissionError` (WinError 32).
**Fix:** call `self.image.load()`, or keep only the size and open the file in `point_to_rgb`.
**Complexity:** S. | **Severity:** 3/10.

#### B-87 — SVG `opacity` is ignored
**File:** `crates/phanim-import/src/svg.rs`, style parsing
**Problem:** only `fill-opacity` and `stroke-opacity` are read. A plain `opacity` attribute, on
a shape or a group, has no effect, so faded parts of an SVG import fully opaque.
**Check:** Reproduced: shapes in `<g opacity="0.5">` import with fill opacity 1.
**Fix:** multiply `opacity` into both values, and through nested groups.
**Complexity:** S. | **Severity:** 3/10.

#### B-88 — Flat glass faces show their triangle edges
**File:** `phanimlib/shaders/inserts/pbr_rt.wgsl`, `pbr_rt_trace_path`
**Problem:** a refracted path that lands on the shared diagonal of two coplanar triangles
gets the wrong result, so a thin dark or colored dotted line crosses the glass.
**Check:** Reproduced in the last frame of `RayTracingShowcase` at 1080p, on the
`TriangularPrism`; `OpticsShowcase` shows none. The cause was not traced; a ray that hits
the second triangle of the same face just after the first is the likely one.
**Fix:** find the cause first. If it is the double hit, step past the face or ignore a
second crossing at the same distance.
**Complexity:** S to M. | **Severity:** 4/10.

#### B-89 — Some glowing surfaces light nothing
**File:** `crates/phanim-render/src/emitters.rs`
**Problem:** the emitter table leaves out glTF surfaces with an emissive texture (their
factor alone would make the whole mesh a lamp), the glow `Star` computes in its shader (its
`pbr_emission` does count), surfaces outside a ray-traced `PBRGroup`, those skipped by the
ray tracing budget, and all but the 64 strongest emitters. They keep looking emissive.
**Fix:** weigh the triangles of a textured emitter by the mean of the texture over them,
and read the texture at the sampled point.
**Complexity:** M. | **Severity:** 3/10.

### 8.2 Performance bottlenecks

#### P-26 — Moving a rigid object rebuilds its mesh and BLAS
**File:** `crates/phanim-render/src/acceleration.rs`; `phanimlib/mobject/mobject.py` (transforms are baked into points)
**Problem:** TLAS instances always use an identity transform, so a pure shift or rotation
expands the mesh again, recomputes normals, tangents and the closed test, and rebuilds the
BLAS. Moving a TLAS instance would be nearly free.
**Check:** Measured, per frame, with 40 ray-traced 101x51 spheres: 0.8-1.0 ms static, 1.6 ms
with one moving and 17-24 ms with all moving.
**Fix:** record rigid transforms next to the points and pass them as instance transforms,
or detect a rigid change between data versions.
**Complexity:** L. | **Severity:** 6/10.

#### P-27 — Every mobject is inspected in Python on every frame, even a static one
**File:** `phanimlib/renderer/rust_backend.py`, `draw`, `_ray_tracing_for`
**Problem:** the draw list is cached, but each frame still checks material, versions,
`_pbr_eligible` and the nearest PBR group for every mobject, and builds a 15-element tuple.
The PBR group walk goes through the parent proxies even if the scene has no `PBRGroup`.
**Check:** Measured. 1,000 static squares take 6.9 ms, 2.6 ms of it in Rust. In a profile,
`_ray_tracing_for` was about 40% of the frame (profiling inflates small calls).
**Fix:** cache the ray-tracing and PBR results by tree revision plus a PBR revision, and
skip the walk when no `PBRGroup` exists (S). Then send only changed draws and let Rust keep
the rest (M).
**Complexity:** M. | **Severity:** 5/10.

#### P-30 — Two small changes upload everything between them
**File:** `crates/phanim-render/src/shared_buffer.rs`
**Problem:** a buffer has a single min/max dirty range.
**Check:** Measured. Two small moving spheres cost 0.3 ms per frame when adjacent, and
1.6 ms with a static 700x700 surface between them.
**Fix:** keep a short sorted list of ranges and merge only nearby ones.
**Complexity:** S. | **Severity:** 4/10.

#### P-31 — Surfaces over the RT budget are expanded and discarded every frame
**File:** `crates/phanim-render/src/acceleration.rs`, `prepare` (~1126-1178)
**Problem:** the cheap check counts triangles only, while the exact one adds vertex and
index bytes. A surface between the two is fully expanded, rejected and not remembered.
**Check:** Read only.
**Fix:** estimate vertices and indices in the first check, or cache the rejection by data
version.
**Complexity:** S. | **Severity:** 3/10.

#### P-32 — Changed vertex data is copied up to four times on its way to the GPU
**Files:** `crates/phanim-python/src/renderer.rs`; `crates/phanim-render/src/renderer.rs`, `shared_buffer.rs`
**Problem:** store to a new `Vec`, to `DrawState.data`, to `SharedBuffer.blocks`, then into
wgpu's staging memory.
**Check:** Read only.
**Fix:** move the parsed `Vec` into `DrawState` (S); later write from the store straight
into the shared block (M).
**Complexity:** M. | **Severity:** 3/10.

#### P-33 — Rendering, readback and present hold the GIL
**Files:** `crates/phanim-python/src/renderer.rs`, `window.rs`, `bridge.rs` (`catch_string`)
**Problem:** these calls do not detach, so audio, file watching and video writing threads
stop while the GPU or the window thread is waited for.
**Check:** Read only.
**Fix:** use the existing `detach_core` for readback and present, where no Python object is
touched.
**Complexity:** S. | **Severity:** 3/10.

### 8.3 Structure and design debt

#### S-26 — `render_frame` is one 924-line function
**File:** `crates/phanim-render/src/renderer.rs` (774-1698)
**Problem:** it handles targets, effects, draw state, grouping, uploads, bind groups,
acceleration structures, bundling and every pass. Correctness depends on the order in which
`stale`, `regroup`, `invalidated` and `any_invalidated` are set and read; the fixed B-73 and
B-74 both came from that. The `is_fixed_in_frame` read appears three times, and in a multi-member run
`moved = offset != leader.data_offset` is always false, because the member loop has already
written the leader's offset.
**Fix:** split it into stages (sync draws, group, upload, bind, select bundle, record) which
return explicit change flags.
**Complexity:** L. | **Severity:** 6/10.

#### S-27 — Camera render settings have no single owner
**Files:** `phanimlib/camera/camera.py`, `phanimlib/renderer/lighting.py`, `phanimlib/scene/scene.py`
**Problem:** lights, ambient, HDR, shadows and the legacy light source are loose attributes.
Snapshots use a positional tuple with a special case for its old length, so new settings are
easily missed (B-76), and the key light has two positions (B-78).
**Fix:** one dataclass which produces the frame uniforms, the snapshot and the restore.
**Complexity:** M. | **Severity:** 5/10.

#### S-28 — Draws and effects cross the FFI as long positional tuples
**Files:** `phanimlib/renderer/rust_backend.py`; `crates/phanim-python/src/renderer.rs`
**Problem:** a draw has 15 positions, effects depend on position, and `_material_by_uid`
holds seven values while its annotation lists six. Its validity check is written twice (`draw`
and `_material_for`).
**Fix:** a small `#[pyclass]` draw record and named effect structs, and one validity check.
This also enables the second step of P-27.
**Complexity:** M. | **Severity:** 4/10.

#### S-29 — The frame uniform layout is kept by hand in four places
**Files:** `FRAME_DTYPE` in Python; `frame_uniforms.wgsl`; the `FramePrefix` copies in the GI and denoise shaders; `camera_position` and `FRAME_UNIFORM_SIZE` in Rust
**Problem:** only the total size is checked, so two swapped fields of equal size pass. Rust
reads the camera position from a hardcoded offset.
**Fix:** generate the WGSL and the offsets from `FRAME_DTYPE`, as mobject uniforms already do.
**Complexity:** M. | **Severity:** 4/10.

#### S-30 — Duplicated GPU setup and shader code
**Files:** `crates/phanim-render/src/renderer.rs`, `crates/phanim-window/src/presenter.rs`; `phanimlib/shaders/postprocess/*.wgsl`
**Problem:** adapter, limits and ray-query setup exist twice, although the renderer often
uses the window's device. Twelve post-processing shaders repeat the full-screen vertex stage,
and the ACES curve exists in both `pbr.wgsl` and `display.wgsl`, where a change to one makes
LDR and HDR drift apart.
**Fix:** a shared device-request helper, and `#INSERT` files for the vertex stage and tone map.
**Complexity:** S. | **Severity:** 3/10.

#### S-31 — Calls to the window thread wait forever
**File:** `crates/phanim-window/src/host.rs` (`present_rgba`, `present_texture`, `render_device`)
**Problem:** each call blocks on `recv()` without a timeout while holding the GIL. If the
window thread stalls, Python stalls with it, Ctrl+C does not work and nothing is logged. This
might be related to the random freezes listed below, but that is a guess: no freeze was
reproduced.
**Fix:** `recv_timeout` with a logged warning naming the command, and release the GIL while
waiting (P-33). This makes the next freeze diagnosable even if it is not the cause.
**Complexity:** S. | **Severity:** 4/10.

#### S-32 — Leftovers of the Python renderer in the frame path
**Files:** `phanimlib/camera/camera.py` (`_FrameState` no-op methods, always-`None` texture attributes); `crates/phanim-render/src/targets.rs` (`_formats_are_plain`), `pipeline.rs` (`_assert_size`)
**Problem:** they look live and make the real path harder to follow.
**Fix:** delete the private ones; deprecate the public attributes first.
**Complexity:** S. | **Severity:** 2/10.

## Other known issues with unknown causes:
- Sometimes scenes randomly freeze permanently. It's not always reproducible: often rerrunning phanim fixes it.
This shouldn't happen anyways, though.