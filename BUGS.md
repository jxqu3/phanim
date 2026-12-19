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

None open.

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

#### B-25 — Camera orientation quaternions are component-lerped
**Files:** `phanimlib/camera/camera_frame.py:29-33`, `:48-49`, `:61-66`
**Problem:** `orientation` is a raw quaternion in the interpolated uniform block. `q` and
`-q` are the same rotation, so a plain float lerp spins the long way and can pass through
the zero quaternion, where `Rotation.from_quat` raises. This hits `camera_follow`,
`go_to_zone`/`add_slide` and `frame.animate.reorient`.
**Fix:** override `CameraFrame.interpolate` to sign-align (flip when the dot product is
negative) and slerp the orientation. Sign canonicalisation is not a stopgap: a `w >= 0` rule
leaves a 180° rotation (`w == 0`) antipodal, and even dot-product alignment only avoids the
zero quaternion while keeping non-uniform angular speed.
**Size:** M. | **Severity:** 6/10.

#### B-26 — Lowering accepts column-matrix arithmetic the Rust evaluator rejects
**Files:** `phanimlib/_engine/expr.py:490-497`; `crates/phanim-expr/src/lib.rs:340-361`, `:364-374`
**Problem:** `try_lower_function` only forces the IR to parse; it never evaluates it.
`coords * 2` lowers to a binary op over the `Columns` binding, but the Rust element-wise
binary/unary paths have no `Columns` arm, so `FieldLines` construction raises instead of
falling back to the Python callback. The same happens for `coords + 1`, `2 * coords`,
`where` with a column condition, and `ImplicitSurface` programs that evaluate to `Columns`.
**Fix:** support `Columns` in the Rust element-wise/unary/where paths, or make the lowerer
reject shapes it cannot evaluate so `try_lower_function` returns `None`.
**Size:** M. | **Severity:** 6/10.

#### B-27 — `Mobject.become` never restores submobject order
**Files:** `phanimlib/mobject/mobject.py:930-1000`; `phanimlib/scene/scene.py:1386-1398`, `:1435-1449`
**Problem:** `become` pairs family members positionally and copies data into them, but never
writes the snapshot's child order back into the live tree. `_trim_submobjects_to_match`
only truncates or appends, so after a reorder (`reverse`, `sort`, `shuffle`) seeking back
cross-assigns each child's data. The docstring promises identical submobjects.
**Fix:** carry identity information in the snapshot (a stable per-node id, or a weak
reference to the live node the shell was captured from) and match children by it during
restore. Reordering the live child list to the shell's order cannot work on its own: the
live list has already been permuted and the shell stores no inverse permutation, so the
reorder is undefined.
**Size:** M. | **Severity:** 5/10.

#### B-30 — `Matrix.copy` leaves `rows`, `columns`, `brackets` and `mob_matrix` pointing at the original
**Files:** `phanimlib/mobject/matrix.py:76-92`
**Problem:** Only `elements` and `ellipses` are remapped. `mob_matrix`, `rows`, `columns`
and `brackets` still reference the original's VGroups/lists, so accessors on the copy read
or mutate the original; `_snapshot_finish_shell` has the same gap and keeps live mobjects in
snapshot shells.
**Fix:** rebuild every container attribute from the family mapping in both `copy` and
`_snapshot_finish_shell`.
**Size:** M. | **Severity:** 5/10.

#### B-31 — Lowered evaluator does not preserve Python/NumPy semantics for `%`, `and`/`or` and min/max
**Files:** `phanimlib/_engine/expr.py:76-93`; `crates/phanim-expr/src/lib.rs:323-338`, `:377-386`, `:1230-1246`
**Problem:** The lowerer maps Python operators one-to-one onto Rust operators with different
semantics. `%` takes the dividend's sign in Rust but the divisor's in Python/NumPy
(`-1.0 % 3.0` is `-1.0` instead of `2.0`); `and`/`or` return `0.0`/`1.0` instead of the
operand (`2.0 and 5.0` is `1.0` instead of `5.0`); and `minimum`/`maximum` map to
`f64::min`/`max`, which do not propagate NaN like NumPy. A lowered field silently computes
different values than the Python function it came from.
**Fix:** implement floored modulo, operand-returning `and`/`or` (or restrict `BoolOp`
lowering), and NaN-propagating min/max in the evaluator.
**Size:** M. | **Severity:** 5/10.

#### B-38 — Tree cycles cause unbounded recursion and a process abort in `family`
**Files:** `crates/phanim-core/src/storage.rs:429-447`, `:624-645`; `phanimlib/_engine/storage.py:449-457`
**Problem:** Link functions accept `parent == child` and never check cycles, while `family`
recurses without a visited set. `A.submobjects.append(A)` (or A→B→A) therefore ends in a
Rust stack overflow that aborts the process; the old Python path raised a catchable
`RecursionError`.
**Fix:** reject self-links in the link functions and make `family` iterative or visited-set
based.
**Size:** M. | **Severity:** 4/10.

#### B-43 — Live window aspect never reaches the camera frame, so previews stretch
**Files:** `phanimlib/camera/camera.py:118-119`, `:391-406`, `:486-488`; `phanimlib/scene/scene.py:1360-1361`; `phanimlib/shaders/inserts/project_point.wgsl:25`
**Problem:** The frame keeps the import-time `FRAME_SHAPE`; `resize_frame_shape` has no callers and `Scene.on_resize` is `pass`, while frames are drawn at the window's pixel size, so a non-16:9 window stretches the picture. Calling the helper alone would crop instead, because `project_point` scales by the fixed `FRAME_WIDTH`/`FRAME_HEIGHT` constants.
**Fix:** on resize, set the frame to the target aspect and derive the x rescale from the frame's own width (the y factor stays `2 / FRAME_HEIGHT`).
**Size:** M. | **Severity:** 4/10.

#### B-68 — Timeline restore leaves the zone and subzone registries pointing at discarded mobjects
**Files:** `phanimlib/scene/scene.py:1435-1449`; `phanimlib/scene/zone.py:76-78`, `:164-174`
**Problem:** Snapshot shells store `subzones`, but `Zone.become` never reads it, and `restore_scene` never syncs `Scene.zones`. After a seek back, zones/subzones that no longer exist stay registered: name lookups resolve ghosts and re-creating one by name raises "already exists".
**Fix:** rebuild `Scene.zones` from the restored roots, restore/prune `Zone.subzones`, and include them in `_snapshot_extra_equal` so a reused shell is invalidated.
**Size:** M. | **Severity:** 4/10.

### 7.2 Performance bottlenecks

#### P-21 — `TracedPath` rebuilds the whole spline from the full history every frame
**Files:** `phanimlib/mobject/changing.py:123-143`
**Problem:** With the default `time_traced = np.inf`, `traced_points` grows without bound and every update runs `set_points_smoothly` over all of it (a banded solve plus a full point-buffer rewrite). Per-frame cost grows linearly, so a scene's total cost is quadratic in frames.
**Fix:** keep a bounded trail and re-smooth only the tail, or record anchors at a fixed stride.
**Size:** M. | **Severity:** 4/10.

#### P-22 — Per-draw `MaterialDesc` and data clones in the frame hot path
**Files:** `crates/phanim-render/src/renderer.rs:508`, `:740`, `:766`
**Problem:** Every drawing, every frame, clones the whole `MaterialDesc` (key, both layout JSON strings, texture names/kinds, every `ModuleSpec` with its replacement strings) just to read three scalars. Separately, `state.data.clone()` copies the entire vertex buffer whenever a draw changed or moved, which is every frame for animated mobjects.
**Fix:** read the needed scalars from the material instead of cloning the descriptor, and `std::mem::take` the data for the `put` call, restoring it afterwards.
**Size:** S. | **Severity:** 3/10.

#### P-23 — The SVG/path caches grow without bound and survive reload
**Files:** `phanimlib/mobject/svg/svg_mobject.py:34-36`, `:46-53`, `:160-165`, `:341-351`
**Problem:** `SVG_HASH_TO_MOB_MAP`, `PATH_TO_POINTS` and `RAW_PATH_TO_POINTS` are module dicts that are only ever inserted into; nothing in the package evicts or clears them. Each distinct text/SVG string keeps a full copied mobject tree alive for the process lifetime, and hot reload does not clear them with the other caches.
**Fix:** bound them (LRU) or clear them alongside the shader/image caches on reload.
**Size:** M. | **Severity:** 3/10.

#### P-24 — Building a path point by point is quadratic
**Files:** `phanimlib/mobject/types/vectorized_mobject.py:1326-1344`, `:962-986`; callers `phanimlib/mobject/boolean_ops.py:26-49`, `phanimlib/mobject/functions.py:38-49`
**Problem:** `append_points` is wrapped by `triggers_refresh`, which runs `set_subpath_range()` over the entire accumulated point array after every append. Code that builds a path segment by segment (skia path conversion, parametric curves) is O(n²) in segments.
**Fix:** let construction loops append with refresh deferred and call `set_subpath_range()` once when the path is complete (or make the range update incremental).
**Size:** M. | **Severity:** 3/10.

### 7.3 Structure and design debt

#### S-15 — Rust timeline snapshots are never released; the release mixin is dead code
**Files:** `phanimlib/_engine/snapshot.py:123-139`, `:429-432`; `phanimlib/scene/scene.py:1401-1415`
**Problem:** `SceneState` does not inherit `SnapshotBackendState` and nothing sets a `release` attribute, so `__del__`'s `getattr(self, "release", None)` always finds nothing and `snapshot_release` is never called outside tests. Every recorded state, including branch-truncated and popped ones, pins its Rust snapshot forever even though the store is built to free them. Simply mixing the class in would be unsafe: shells are shared across states, so a `SnapshotArray` can outlive its blob ids, which the store recycles.
**Fix:** give `SceneState` an explicit, ownership-safe release path (or delete the dead mixin and `__del__` branch).
**Size:** M. | **Severity:** 5/10.

#### S-16 — `old_tex_mobject.py` is dead, unconstructible and still shown in the docs
**Files:** `phanimlib/mobject/svg/old_tex_mobject.py:20-57`, `:312-314`; `docs/source/getting_started/example_scenes.rst:73`
**Problem:** Nothing imports the module, yet `SingleStringTex.__init__` calls `SVGMobject.__init__` without an `svg_string` or `file_name`, so every `OldTex(...)` raises immediately. `set_bstroke` also passes `background=True`, a parameter that no longer exists. The docs still present `OldTex` as working API.
**Fix:** delete the module and update the docs, or restore it (build the SVG string in `__init__`, use `behind=True`).
**Size:** M. | **Severity:** 4/10.

#### S-17 — Non-affine coordinate systems are accepted but can never trace, and the Python update path is dead
**Files:** `phanimlib/mobject/vector_field.py:904-943`, `:1131`, `:1168-1177`; `phanimlib/_engine/field_lines.py:54`
**Problem:** Both `draw_lines()` and `refresh()` call `_trace_slot_paths()` before any non-affine branch, and that always goes through the Rust trace, which raises without an affine mapping. A non-affine system therefore always raises for non-empty seeds, `_update_rust` can only run with zero seeds, and `_update_lines`, `_update_arrows`, `_collect_arrows`, `_sample_drawn_curve`, `_smooth_path_points` and the Python arrow sampler have no live callers. The dead sampler has already diverged from Rust (no per-slot golden-ratio arrow phase).
**Fix:** reject non-affine systems clearly in `__init__` and delete the unreachable path, or implement a real fallback.
**Size:** M. | **Severity:** 3/10.

#### S-18 — `PlaneFractal` is typed for `CoordinateSystem` but only works with `ComplexPlane`
**Files:** `phanimlib/mobject/fractals.py:81-95`; `phanimlib/mobject/coordinate_systems.py:714-718`
**Problem:** `__init__`/`match_plane` accept a `CoordinateSystem`, but `match_plane` calls `plane.get_x_unit_size()` (NumberPlane only) and `plane.n2p(0)` (NumberLine/ComplexPlane only). `MandelbrotFractal(Axes())` raises `AttributeError`, and so does a plain `NumberPlane`.
**Fix:** use `plane.get_axis(0).get_unit_size()` and `plane.c2p(0, 0)`, or narrow and validate the parameter type.
**Size:** S. | **Severity:** 3/10.

#### S-19 — Style decorations can never be removed once their style object is collected
**Files:** `phanimlib/mobject/style.py:137-148`
**Problem:** Decorations hold only a weak reference to their owning style, and `_remove_decorations` removes a child only when that weakref still resolves to the current style. A temporary style (`CartoonStyle(width=3).apply(square)`) dies immediately, and a later style with a different identity can never remove its outline/hatch, so decorations accumulate permanently.
**Fix:** record the owner's identity on the decoration instead of relying on a live weakref, and have `_remove_decorations` drop decorations of the same style class whose recorded identity differs from the current one, plus any whose owner is gone; an explicit `detach()` covers the rest. A stable token alone only helps when the identities match, and a strong reference only keeps the old style alive.
**Size:** S. | **Severity:** 3/10.

#### S-20 — `boxes_are_disjoint`'s Rust sweep is unreachable from its only production caller
**Files:** `phanimlib/utils/space_ops.py:603-623`; `phanimlib/mobject/types/vectorized_mobject.py:178-183`
**Problem:** The fast path runs only when both arrays are exactly float64, but `draw_fills_together_if_disjoint` builds the boxes from `mob.get_points()`, which is float32. The Rust function never runs in production and the Python sweep always does.
**Fix:** cast the box arrays to float64 at the call (cheap next to the sweep), or convert inside the guard.
**Size:** S. | **Severity:** 3/10.

#### S-21 — Python still has a second, already-drifted shader source assembler
**Files:** `phanimlib/renderer/shader_source.py:35-58`, `:80-98`; counterpart `crates/phanim-render/src/shader.rs:121-162`
**Problem:** Real assembly happens in Rust, but `get_shader_code` is kept as a public duplicate that omits the `replacements` step (style snippets, custom color code). `texture_binding_code` zips names with kinds and silently drops trailing names when kinds is shorter, while Rust defaults missing kinds to `"2d"`. Planet/star tests use the Python path, so they can pass while the render path differs.
**Fix:** delegate the Python helper to the Rust builder, or mirror it exactly (apply replacements, per-index default kind).
**Size:** S. | **Severity:** 3/10.

#### S-22 — `VMobject` defines `rotate` twice; the first definition is dead
**Files:** `phanimlib/mobject/types/vectorized_mobject.py:1157-1167`, `:1386-1413`
**Problem:** Both definitions are in the same class body, so the later one silently replaces the earlier one. The first never runs, and readers see two different implementations of the same method.
**Fix:** delete the first definition (or merge what it uniquely did into the second).
**Size:** S. | **Severity:** 2/10.

#### S-23 — `coordinate_systems` accepts options it never uses
**Files:** `phanimlib/mobject/coordinate_systems.py:375`, `:412`, `:755-760`
**Problem:** `show_signed_area` is declared and never read (negative rectangles are always recolored), and `skip_first` is threaded through `add_coordinate_labels` but ignored because the tick range is always sliced `[1:]`.
**Fix:** honor both options or remove them.
**Size:** S. | **Severity:** 2/10.

#### S-25 — Legacy Python window-positioning math duplicates the Rust host and mixes units
**Files:** `phanimlib/window.py:263-294`; `crates/phanim-window/src/math.rs:50-62`, `:92-105`
**Problem:** Placement happens in the Rust host, which converts the work area to logical coordinates first. `window.py` keeps a second implementation fed a physical monitor rectangle and a logical window size; it is used only by `tests/test_window_rust.py`, so the copies can disagree on HiDPI displays.
**Fix:** delete the Python helpers, or make them take an already-logical monitor area and keep Rust as the single implementation.
**Size:** S. | **Severity:** 2/10.

#### S-24 — Leftovers from the removed Python renderer still look live
**Files:** `phanimlib/shaders/postprocess/vertex.wgsl:1-16`; `phanimlib/camera/camera.py:92-95`; `phanimlib/renderer/rust_backend.py:69-74`; `phanimlib/camera/camera_frame.py:110`
**Problem:** `postprocess/vertex.wgsl` is referenced nowhere (each postprocess shader carries its own `vs_main`); `FrameStream.row`/`padded_row` are computed but unused (the Rust ring pads); `_resolved_families` and `_active_drawing_ids` are stored but never read; `get_view_matrix(refresh=False)` ignores `refresh`. Each reads as if it were wired in.
**Fix:** delete the dead shader and fields, or wire them to a real consumer.
**Size:** S. | **Severity:** 1/10.
