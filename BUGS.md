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

### P-01 — Colored pencil hatching is a Python loop of point-in-path tests
**File:** `phanimlib/mobject/style.py`, `ColoredPencilStyle._make_hatches`
**Problem:** for every hatch line it samples the span at `min(spacing * 0.45, 0.025)`
units and calls `SkiaPath.contains` for each sample from a Python generator. For a shape a
few units wide that is thousands of calls per path, and a text object has tens of paths,
so applying the theme to text can take seconds. It is also the slowest part of
`StyleShowcase`.
**Fix:** build one coarse coverage mask with a few vectorized scanlines, or compute the
inside intervals with the Bezier curves directly, instead of one Python call per sample.
Also raise the sample step to about `spacing * 0.5` (the noise hides the coarseness).
**Size:** M. | **Severity:** 6/10.

### P-02 — Every frame is compared against a full copy of the previous frame
**File:** `phanimlib/scene/scene.py`, `SceneState.__init__` with
`Mobject.looks_identical`; `phanimlib/scene/timeline.py`, `record_frame`
**Problem:** each recorded frame compares every point and uniform of every changed mobject
(`np.array_equal` twice per family member) and then copies every mobject that differs. For
a preview of a long, busy scene that is both the main per-frame CPU cost and the largest
memory use: the timeline holds a copy of the scene per frame.
**Fix:** record snapshots per segment or at a fixed stride (say every third frame) and
interpolate on playback; or store only the mobjects that an animation touched. Either is
a change to how `record_frame` is called, not to `SceneState` itself.
**Size:** L. | **Severity:** 6/10.

### P-03 — Re-gathering runs scans the whole uniform buffer several times a frame
**File:** `phanimlib/renderer/renderer.py`, `Renderer.compare_uniforms` / `group`;
`phanimlib/renderer/shared_buffer.py`, `matching_claims`
**Problem:** whenever any mobject's uniforms changed, the whole used part of each uniform
buffer is reshaped and compared element by element, then every drawing is re-batched with
`batch_by_comparison`. A pure movement or camera move does not trigger it, but a fade, a
colour change, or any new mobject does, so most frames of a scene that is not only moving
things pay a pass over the whole uniform buffer.
**Fix:** answer the same question from the uniform versions already recorded per drawing
(a run continues when the previous drawing's version did not change), which removes the
buffer scan. Keep the scan as the fallback for the first frame.
**Size:** M. | **Severity:** 0/10 (stale — `renderer.py`/`shared_buffer.py` removed in Phase 6; superseded by P-11).

### P-04 — `Renderer.resolve` rebuilds the whole draw list every frame
**File:** `phanimlib/renderer/renderer.py`, `resolve`
**Problem:** every frame walks `get_family()` for every top-level mobject and rebuilds a
dict and a list, with a `len(mob.data) == 0` check and a `draws()` call per member. For a
text-heavy scene that is a few thousand Python calls per frame, before any drawing.
**Fix:** cache the flattened list of drawing members on the scene's mobject version, and
only re-walk when a mobject is added, removed, or replaced.
**Size:** M. | **Severity:** 0/10 (stale — `renderer.py` removed in Phase 6; `rust_backend.py` caches on `storage_tree_revision`).

### P-05 — Preview overlay rebuilds number mobjects ten times a second
**File:** `phanimlib/scene/timeline.py`, `TimelineOverlay.update` with
`DecimalNumber.set_value`
**Problem:** `set_value` re-runs `set_submobjects_from_number` (copy or `become` per glyph,
then `arrange`), and `_layout_time_labels` re-positions the labels, twice per tenth of a
second, forever. The digit glyphs come from a cache, but the layout and copies do not.
**Fix:** update the digits in place (only the ones that changed), and update at most four
times a second; the label is 0.1 s resolution anyway.
**Size:** S. | **Severity:** 4/10.

### P-06 — Post-processing submits its own command encoder per pass
**File:** `phanimlib/renderer/postprocess.py`, `Bloom.apply`,
`ShaderPostProcessingEffect.apply`, `_render_pass`
**Problem:** bloom is three separate encoders and three `queue.submit` calls, after the
scene's own pass has already been submitted. Each submit is a chance for the driver to
stall, and the same bind groups and pipelines could be recorded into the frame's encoder.
**Fix:** let the camera hand effects one encoder for the whole frame.
**Size:** M. | **Severity:** 0/10 (stale — `postprocess.py` GPU passes moved into Rust `PostProcessCache`).

### P-07 — The timeline's transport HUD is drawn as ordinary mobjects every frame
**File:** `phanimlib/scene/scene.py`, `draw_frame` and the overlay in
`phanimlib/scene/timeline.py`
**Problem:** the overlay's ten mobjects (backdrop, icons, bar, labels, ticks) join the
draw list on every captured frame, so they go through resolve, material lookup and draw.
`track_fill.set_points_as_corners` and `playhead.move_to` also rewrite points every frame.
That is small per frame but it is constant work for something that changes only when the
playhead moves.
**Fix:** keep the HUD in its own small bundle, or update it only when the playhead moved
by more than a pixel.
**Size:** S. | **Severity:** 3/10.

---

## 3. Structure and design debt

### S-01 — `Gpu` has four jobs
**File:** `phanimlib/renderer/gpu.py`
**Problem:** it creates the device, owns eight caches, hands out shared buffers, and also
records and submits render passes and bundles. The file is the place where three different
kinds of change meet, so every renderer change touches it.
**Fix:** split into a device holder (device, queue, frame uniforms), a cache object
(modules, pipelines, layouts, textures, samplers, buffers), and a recorder (passes and
bundles). No behaviour change.
**Size:** M. | **Severity:** 0/10 (stale — `gpu.py` removed in Phase 6).

### S-02 — Presenting is split between the camera and the window
**File:** `phanimlib/camera/camera.py` (`capture`), `phanimlib/window.py` (`show`,
`present`)
**Problem:** `capture` decides when to show (`if self.window is not None: self.window.show(...)`),
and `Window` owns the device and the present pipeline. The camera knows about windows and
the window knows about frames; neither can be tested alone.
**Fix:** give the camera a small `Presenter` interface (`show(frame_view)`), implemented
by the window.
**Size:** M. | **Severity:** 3/10.

### S-03 — Post-processing effects are built inside Python strings
**File:** `phanimlib/renderer/postprocess.py`
**Problem:** every other shader is a `.wgsl` file with `#INSERT` support; the bloom shaders
are f-strings in Python, and each effect instance compiles its own modules with no cache,
so two `Bloom()` objects mean two pipelines with identical code.
**Fix:** move the three bloom shaders to `shaders/postprocess/`, and cache modules and
pipelines by code on the `Gpu`, as the rest of the renderer does.
**Size:** M. | **Severity:** 0/10 (stale — bloom shaders moved to `.wgsl` in Rust).

### S-04 — `Material.get_code` takes a mobject but only reads its dtypes
**File:** `phanimlib/renderer/material.py`
**Problem:** the signature suggests per-mobject work, but only `mobject.data.dtype` and
`mobject.uniforms.dtype` are used. Also `get_shader_code` returns `None` when a file is
missing, and that `None` goes to `create_shader_module`, which fails with a message about
a null module rather than about the missing file.
**Fix:** pass the two dtypes, and raise a clear error naming the file when it is missing.
**Size:** S. | **Severity:** 0/10 (stale — `material.py` removed in Phase 6).

### S-05 — `lru_cache` on an instance method
**File:** `phanimlib/renderer/pipeline.py`, `PipelineState.resolved`
**Problem:** `@lru_cache` on a method keyed on `self` keeps every `PipelineState` alive for
the life of the process. The states are declared as module constants today, so the leak is
bounded, but it becomes unbounded as soon as a state is built per mobject.
**Fix:** use a module-level dict keyed on `(state, depth_test)` instead.
**Size:** S. | **Severity:** 0/10 (stale — `pipeline.py` removed in Phase 6).

### S-06 — Two copies of the preview playback loop
**File:** `phanimlib/scene/timeline.py`, `handle_live_playback` and `step_interact`
**Problem:** the two loops share about forty lines of the same pacing, seeking and
EndScene handling, written twice and already slightly different (one breaks at the end,
the other stops playing).
**Fix:** one helper that runs a single step, called by both.
**Size:** S. | **Severity:** 3/10.

### S-07 — `Window` depends on private rendercanvas members
**File:** `phanimlib/window.py`, `glfw_window` property and `poll_events`
**Problem:** `self.canvas._window` and `self.canvas._process_events()` are private, and
`RenderCanvas` also has `force_draw` / `get_context("wgpu")` in a fast-moving API. A
rendercanvas update can break the preview with an `AttributeError` inside a frame.
**Fix:** pin the dependency in `pyproject.toml`, and put the two private uses behind a small
compatibility layer with a version check.
**Size:** S. | **Severity:** 0/10 (stale — `rendercanvas` removed in Phase 5).

### S-09 — Style application is tracked in an ad-hoc attribute
**File:** `phanimlib/mobject/style.py`, `StyleModifier._signature` and `_apply_members`
**Problem:** "already applied" is a `set` of strings built from `repr(vars(self))` on a
plain attribute. A style whose attribute has an unstable repr (an array, an object) gets a
new signature each call and is applied again; the set also grows without bound and is
copied in `become`.
**Fix:** compare the modifier object itself (or a tuple of its values) against a list, and
declare which attributes make up the identity.
**Size:** S. | **Severity:** 4/10.

### S-10 — Shader/Python constants duplicated by hand
**Files:** `phanimlib/renderer/drawing.py` (`stroke_verts_per_curve = 6 * (32 - 1)`) and
`phanimlib/shaders/stroke.wgsl` (`MAX_STEPS: i32 = 32`); `float_to_color`'s
`array<vec3f, 9>` and `N_MANDELBROT_COLORS = 9`.
**Problem:** two numbers must agree for a stroke to draw correctly, and one of them is
not checked. `module_specs` already validates the border declaration string; the step
count is not validated.
**Fix:** keep the constant in one place, or read it out of the shader source and assert.
**Size:** S. | **Severity:** 5/10.

### S-11 — `interactive_scene.py` and `scene.py` are too large to change safely
**Files:** `phanimlib/scene/interactive_scene.py` (667 lines), `phanimlib/scene/scene.py`
(1405 lines)
**Problem:** `scene.py` holds lifecycle, timeline glue, zones, themes, sound, reload,
resolution handling and the FPS overlay. `interactive_scene.py` holds camera gestures,
selection, text boxes and clipboard. Most regression risk in the fork sits in these two.
**Fix:** move the FPS overlay to the timeline module and the camera gestures to a helper
object; no API change.
**Size:** M each. | **Severity:** 5/10.

---

## 4. Portability and fragile assumptions

### R-01 — Render bundles have no fallback
**File:** `phanimlib/renderer/gpu.py`, `bundle`; `phanimlib/renderer/renderer.py`,
`Bundling.take`
**Problem:** `create_render_bundle_encoder` is optional in wgpu and not supported on every
backend. When it fails, the exception happens inside a frame, so the preview stops rather
than running slower. `Renderer(bundle=...)` is the only switch, and it is set from config,
not from a failure.
**Fix:** catch the error once, log it, and set `bundling.allowed = False`.
**Size:** S. | **Severity:** 0/10 (stale — `gpu.py`/`renderer.py` removed in Phase 6).

### R-02 — The present path assumes a non-sRGB surface format
**File:** `phanimlib/window.py`, `configure`
**Problem:** the chosen format is `get_preferred_format(...)` with `-srgb` removed, which
relies on the surface listing a plain format that matches. On a backend that offers only
sRGB, the `removesuffix` does nothing and the frame gets gamma-encoded twice, washing it
out.
**Fix:** pick a format from `canvas.get_supported_formats(adapter)` explicitly, and
document the choice next to the shader.
**Size:** S. | **Severity:** 0/10 (stale — moved to `phanim-window` `select_surface_format`).

### R-03 — Texture kinds are string tags shared by name
**Files:** `phanimlib/renderer/shader_source.py` (`TEXTURE_KINDS`),
`phanimlib/renderer/texture.py` (`kind`)
**Problem:** the kind is a bare string on both sides ("2d", "2d-array"), mapped to WGSL and
wgpu values in two places by hand. A new kind means editing both, and a typo is a compile
error from a generated shader with no line number to point at.
**Fix:** one enum with the type name and the wgpu dimension on it.
**Size:** S. | **Severity:** 3/10.

---

## 5. Smaller items, worth a line each

- **`phanimlib/mobject/fractals.py`, `PlaneFractal`:** draws `verts_per_record * records` =
  24 vertices for four corners, of which the shader uses six and discards the rest. Harmless
  but it hides the real count; a `vertices` override would say what is meant. (**Size:** S. | **Severity:** 2/10.)
- **`phanimlib/scene/zone.py`, `Zone.add`:** shifts every added mobject by the zone offset,
  so adding the same mobject twice (or re-adding after a `remove`) shifts it twice. (**Size:** S. | **Severity:** 5/10.)
- **`phanimlib/scene/timeline.py`, `_sync_audio`:** called from every `seek_frame` with
  `sync_audio=True`, which during scrubbing means a device call per mouse move. (**Size:** S. | **Severity:** 4/10.)
- **`phanimlib/renderer/gpu.py`, `render_pass`:** submits in `finally`, so an exception in
  the middle of a frame submits a half-recorded pass. (**Size:** S. | **Severity:** 0/10 — stale, `gpu.py` removed in Phase 6.)
- **`phanimlib/shaders/true_dot.wgsl`:** repeats the `mob.shading != vec3f(0.0)` test that
  `add_light` already makes, so the two can drift apart. (**Size:** S. | **Severity:** 2/10.)
- **`phanimlib/mobject/numbers.py`, `char_to_cahced_mob`:** `lru_cache` on a function with
  `**text_config`, so an unhashable value there raises `TypeError` instead of a useful
  message; the name is also misspelled. (**Size:** S. | **Severity:** 2/10.)
- **`phanimlib/window.py`, `get_position`:** indexes `POSITION_STEPS` with the raw characters
  of the config string, so a typo is a `KeyError` at startup. (**Size:** S. | **Severity:** 2/10.)
- **`phanimlib/scene/scene.py`, `get_top_level_mobjects`:** O(n²) family membership; unused
  by the fork's own code but public. (**Size:** S. | **Severity:** 2/10.)

---

## Suggested order

1. The frame-time work, measured first: P-03, P-04, P-05, P-06.
2. P-01 and P-02 last: both are real, both are larger, and both change behaviour a user
   can see (hatch density, snapshot granularity).

---

## 6. Post-Rust-rewrite audit findings

A pass over the Rust crates (`crates/phanim-*`), the Python engine bridge
(`phanimlib/_engine/`), `phanimlib/renderer/rust_backend.py`, and
`phanimlib/window.py` after the Phase 1–6 Rust rewrite.

### 6.1 Correctness bugs

#### C-01 — Global `_child_refs`/`_parent_refs` leak every parent-child mobject tree
**Files:** `phanimlib/_engine/storage.py` (`_child_refs`, `_parent_refs`, `refresh_links`, `_release_handle`)
**Problem:** `_registry` is a `WeakValueDictionary` and `weakref.finalize(obj, _release_handle, handle)` only fires when `obj` has zero strong references. However, `_child_refs` and `_parent_refs` are module-level global `dict[int, dict[int, object]]` maps holding strong references to both children and parents. Any parent-child link creates a reference cycle anchored in module globals that Python's cyclic GC cannot collect unless `remove()`/`clear()` is explicitly called on every link before dropping the mobjects. Both the Python `Mobject`s and their Rust `MobjectStore` entries and `Buffer`s leak for the life of the process.
**Fix:** Store strong child references on the parent `Mobject` (or its `_TreeProxy`) instead of module-level dicts, or use weak references in `_child_refs`/`_parent_refs` so unreachable trees can be collected by Python's cyclic GC.
**Complexity:** M. | **Severity:** 9/10.

#### C-02 — Evicted textures render blank when re-shown
**Files:** `phanimlib/renderer/rust_backend.py` (`_texture_inputs`, `_textures_sent`); `crates/phanim-render/src/renderer.rs` (`render_frame`); `crates/phanim-render/src/resources.rs` (`upload_texture`)
**Problem:** `Renderer::render_frame` calls `self.resources.remove_unused(&active_texture_keys)` at the end of texture realization, dropping any texture absent from the current frame. However, `RustEngineRenderer._textures_sent` still retains `(version, width, height, layers)` for that key. When the textured mobject is later re-added or shown again (e.g. after being hidden or on a timeline seek) with the same version, `_texture_inputs` sees `last == signature` and passes `payload = None`. `ResourceStore::upload_texture` allocates a fresh zeroed GPU texture and never uploads pixels, rendering blank/black.
**Fix:** Either return evicted texture keys from `render_frame` so Python removes them from `_textures_sent`, or retain textures in `ResourceStore` up to an LRU/memory budget rather than evicting on a single absent frame.
**Complexity:** S. | **Severity:** 8/10.

#### C-03 — Window swapchain configured to rendered frame size instead of window inner size
**Files:** `crates/phanim-window/src/presenter.rs` (`WgpuPresenter::present_rgba`)
**Problem:** `present_rgba(width, height, rgba)` calls `self.resize(width, height)` using the rendered frame's pixel dimensions (`camera.pixel_shape`) rather than the window's physical `inner_size()`. Whenever the camera's render resolution differs from the window's physical size (e.g. `at_output_resolution` or DPI scaling mismatch), the swapchain is reconfigured to the wrong dimensions, causing stretching or `Suboptimal`/`Outdated` surface errors.
**Fix:** Remove `self.resize(width, height)` from `present_rgba`; keep swapchain resizing in `WindowEvent::Resized` and `ScaleFactorChanged`, and let `present.wgsl` sample `frame_texture` (`width x height`) onto the swapchain's actual size.
**Complexity:** S. | **Severity:** 7/10.

#### C-04 — Zero-division in `Window.pixel_coords_to_space_coords` when minimized
**Files:** `phanimlib/window.py` (`Window.pixel_coords_to_space_coords`)
**Problem:** `(fixed_frame_shape / pixel_shape)` divides by `self._logical_size()`. When the window is minimized or not yet sized (`(0, 0)`), this divides by zero and produces `inf`/`nan` coordinates in pointer handlers.
**Fix:** Guard `if min(pixel_shape) <= 0: return np.zeros(3)`.
**Complexity:** S. | **Severity:** 6/10.

#### C-05 — Z-index fast-path check fails when first drawing has negative `z_index`
**Files:** `crates/phanim-render/src/renderer.rs` (`render_frame`); `phanimlib/renderer/rust_backend.py` (`draw`)
**Problem:** Both `render_frame` and `RustEngineRenderer.draw` initialize `prev_z = 0.0` instead of `-inf` when checking if `draws` is already sorted ascending by `z_index`, triggering unnecessary sorts whenever the first drawing has `z_index < 0`.
**Fix:** Initialize `prev_z = f64::NEG_INFINITY` in Rust and `float("-inf")` in Python.
**Complexity:** S. | **Severity:** 2/10.

#### C-06 — Fixed `working.tex` filename in `full_tex_to_svg` is unsafe under concurrency
**Files:** `crates/phanim-import/src/latex.rs` (`full_tex_to_svg`)
**Problem:** `full_tex_to_svg` always writes to `cache_dir/working.tex` and `working.dvi`/`working.xdv`. Concurrent LaTeX compilations in the same `cache_dir` will overwrite each other's source and intermediate files.
**Fix:** Use a per-call unique or content-hashed filename inside `cache_dir` and clean up intermediate files afterward.
**Complexity:** S. | **Severity:** 3/10.

---

### 6.2 Performance bottlenecks

#### P-08 — `_TreeProxy` bypasses incremental Rust link APIs and triggers O(N²) link refreshes
**Files:** `phanimlib/_engine/storage.py` (`_TreeProxy._assign`, `append`, `extend`, `insert`, `remove`, `pop`); `crates/phanim-core/src/storage.rs` (`set_children`, `release_handle`)
**Problem:** Although `phanim-core` and `phanim-python` expose `storage_append_child`, `storage_insert_child`, and `storage_remove_child_at`, `_TreeProxy` never calls them. Every `append`/`insert`/`remove` materializes the full child list (`_objects()`), sends all IDs to `storage_set_children` (which diffs `old` vs `children` in O(N²)), and calls `refresh_links` on the parent and every child in `ids`. Adding N mobjects one by one is O(N²)–O(N³). Additionally, `MobjectStore::release_handle` scans every live `Entry` in `self.entries` instead of visiting only the removed handle's `children` and `parents`.
**Fix:** Wire `_TreeProxy` single-item mutations to the incremental Rust functions and refresh only the affected child; in `MobjectStore::release_handle`, iterate only `removed.children` and `removed.parents`.
**Complexity:** M. | **Severity:** 8/10.

#### P-09 — Full `state.data` and `state.uniforms` cloned per `Surface` per frame
**Files:** `crates/phanim-render/src/renderer.rs` (`render_frame`); `crates/phanim-render/src/surface.rs` (`order_surface`)
**Problem:** Every frame, for every `DrawingKind::Surface`, `render_frame` clones `state.uniforms` and `state.data` `Vec<u8>` before calling `order_surface`, even when neither `data_version` nor `camera` changed. Inside `order_surface`, `material.is_opaque` scans all vertex alphas before checking the `(data_version, camera)` cache, and `order_indices.sort_by` recomputes `distance(a)` and `distance(b)` on every comparison instead of precomputing distances once.
**Fix:** Check the `(data_version, camera)` cache (and cache `is_opaque` per `data_version`) before scanning or sorting; borrow `&state.data`/`&state.uniforms` without cloning; precompute `distances: Vec<f32>` before sorting.
**Complexity:** S. | **Severity:** 7/10.

#### P-10 — O(N²) linear scans over `frame.draws` during run grouping and upload
**Files:** `crates/phanim-render/src/renderer.rs` (`render_frame`, `can_follow`)
**Problem:** `can_follow` performs two `frame.draws.iter().find(|input| input.id == ...)` linear scans for every adjacent pair in `order`, and the run-upload loop performs another `frame.draws.iter().find(...)` for every run leader.
**Fix:** Index `frame.draws` directly via `order[index]` for O(1) lookup.
**Complexity:** S. | **Severity:** 7/10. **Status:** fixed in FieldLines plan Phase D.

#### P-11 — Per-frame `matching_claims()` scan and global `self.rebinds` bind-group churn
**Files:** `crates/phanim-render/src/renderer.rs` (`render_frame`); `crates/phanim-render/src/shared_buffer.rs` (`matching_claims`)
**Problem:** Even when no uniform changed (`regroup == false`), `render_frame` calls `SharedBuffer::matching_claims()` for every uniform size every frame, byte-comparing all adjacent uniform blocks. Furthermore, `texture_signature` includes `Renderer::rebinds`, so any rebind or growth in any unrelated `SharedBuffer` invalidates and recreates the `BindGroup`s of all textured drawings and invalidates `RenderBundle`s.
**Fix:** Only compute `matching_claims()` when `regroup` is true, and track a per-`SharedBuffer` generation counter instead of global `self.rebinds` in `texture_signature`.
**Complexity:** M. | **Severity:** 7/10. **Status:** fixed in FieldLines plan Phase D (matching is also needed when a new draw appears).

#### P-12 — Custom post-processing shader reads disk and runs Naga validation every frame
**Files:** `crates/phanim-render/src/postprocess.rs` (`PostProcessCache::custom_pipeline`, `record`)
**Problem:** Every frame an `EffectDesc::Shader` is active, `custom_pipeline` reads `postprocess/shader_postprocess.wgsl` from disk, performs string replacement, and runs full `naga` WGSL parsing and validation *before* checking `self.custom_pipelines.get(&source)`. `record` also allocates new `BindGroup`s for every bloom and post-process pass every frame.
**Fix:** Cache the template shader at `PostProcessCache::new`, check `custom_pipelines` before `validate_wgsl`, and cache per-pass `BindGroup`s keyed on target view generation.
**Complexity:** S. | **Severity:** 7/10.

#### P-13 — Video/animated textures recreate GPU `Texture` and `TextureView` every frame
**Files:** `crates/phanim-render/src/resources.rs` (`ResourceStore::upload_texture`)
**Problem:** `replace` is true whenever `tex.version != upload.version`. For `VideoMobject` or animated `LayeredPixels` whose dimensions and format stay identical across frames, `upload_texture` destroys and reallocates the GPU `Texture` and `TextureView` on every frame instead of updating in place with `queue.write_texture`.
**Fix:** Only recreate the `Texture` when `kind`, `width`, `height`, or `layers` changes; when only `version` changes, update `tex.version` and write pixels into the existing texture.
**Complexity:** S. | **Severity:** 6/10.

#### P-14 — Preview presentation performs a full GPU→CPU→GPU roundtrip across two `wgpu::Device`s
**Files:** `crates/phanim-render/src/readback.rs` (`read_output_rgba`); `crates/phanim-window/src/presenter.rs` (`WgpuPresenter`); `phanimlib/camera/camera.py` (`_present_rust_frame`)
**Problem:** `phanim-render` and `phanim-window` each create their own `wgpu::Instance`/`Adapter`/`Device`. Every preview frame blocks on `read_output_rgba` (`device.poll(wait_indefinitely)` with a freshly allocated staging buffer), copies RGBA bytes to Python, copies them again over an `mpsc::channel` to the window thread, and re-uploads them to the window's separate GPU device (`queue.write_texture` + new `BindGroup` per frame).
**Fix:** Cache the staging buffer in `read_output_rgba` and cache `BindGroup` on `WgpuPresenter.frame_texture` (S); longer term, share a single `wgpu::Instance`/`Device` or surface target between `phanim-render` and `phanim-window` when previewing (L).
**Complexity:** L (S for staging buffer + bind group caching). | **Severity:** 6/10. **Status:** staging buffer and presenter bind-group caching fixed in FieldLines plan Phase D; shared preview `wgpu::Instance`/surface deferred.

#### P-15 — `SnapshotStore` O(N) free-slot scan and stale `by_hash` accumulation
**Files:** `crates/phanim-core/src/snapshot.rs` (`SnapshotStore::intern`, `release_snapshot`)
**Problem:** `intern` searches for free blob slots with `self.blobs.iter().position(|slot| slot.is_none())`, which is O(total blobs) per allocation. `release_snapshot` clears `self.blobs[id] = None` when `refs[id] == 0` but never removes `id` from `self.by_hash[self.hashes[id]]`, leaving stale and reused IDs in `by_hash` buckets.
**Fix:** Maintain a `free_ids: Vec<usize>` stack and remove `id` from `self.by_hash` when its refcount reaches 0.
**Complexity:** S. | **Severity:** 5/10.

#### P-16 — Typst `Library::default()` rebuilt on every cache miss
**Files:** `crates/phanim-import/src/typst.rs` (`TypstWorld::new`)
**Problem:** Every uncached Typst compilation constructs a fresh `LazyHash::new(Library::default())`, rebuilding the entire Typst standard library.
**Fix:** Cache a `static LIBRARY: OnceLock<LazyHash<Library>>` (like `FONTS`) and clone it into `TypstWorld`.
**Complexity:** S. | **Severity:** 4/10.

---

### 6.3 Structure and design debt

#### S-12 — `BUGS.md` sections 1–5 reference removed Python renderer/window modules
**Files:** `BUGS.md`
**Problem:** Entries P-03, P-04, P-06, S-01 through S-07, and R-01 through R-03 still refer to `phanimlib/renderer/gpu.py`, `renderer.py`, `pipeline.py`, `shared_buffer.py`, `RenderCanvas`, and `SkiaPath.contains`, which were deleted or replaced in Phases 5–6.
**Fix:** Triage and remove/archive resolved pre-Rust items so `BUGS.md` only tracks active issues.
**Complexity:** S. | **Severity:** 3/10.

#### S-13 — `RustEngineRenderer._material_by_uid` grows unboundedly
**Files:** `phanimlib/renderer/rust_backend.py` (`_material_by_uid`)
**Problem:** `_infos` is pruned when it exceeds 4096 entries, but `_material_by_uid` is never pruned when mobjects leave the scene until `new_generation()`.
**Fix:** Prune `_material_by_uid` alongside `_infos` when pruning inactive UIDs.
**Complexity:** S. | **Severity:** 4/10.

#### S-14 — Dead `_views` helper and misleading `len` argument in `MobjectStore`
**Files:** `phanimlib/_engine/storage.py` (`_views`); `crates/phanim-core/src/storage.rs` (`resize_field`)
**Problem:** `_views` in `storage.py` is unused dead code; `resize_field` passes `new_len` (row count) as `len` to `alloc_buffer(new_len, Some(&new_bytes))`, which is only harmless because `Some(...)` ignores the `len` parameter.
**Fix:** Remove `_views` and pass `0` (or `new_bytes.len()`) in `resize_field`.
**Complexity:** S. | **Severity:** 1/10.
