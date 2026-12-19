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

### R-03 — Texture kinds are string tags shared by name
**Files:** `phanimlib/renderer/shader_source.py` (`TEXTURE_KINDS`),
`phanimlib/renderer/texture.py` (`kind`)
**Problem:** the kind is a bare string on both sides ("2d", "2d-array"), mapped to WGSL and
wgpu values in two places by hand. A new kind means editing both, and a typo is a compile
error from a generated shader with no line number to point at.
**Fix:** make one serialized kind table the single source of truth for both sides (Rust already parses the kind string for the WGSL type and wgpu view dimension; Python should read the same table), so a new kind is added once. A Python-only enum leaves the cross-language table to agree by hand.
**Size:** S. | **Severity:** 3/10.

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

#### B-19 — `TexturedGeometry` cannot be constructed at all
**Files:** `phanimlib/mobject/types/surface.py:527-547`, `:104-107`
**Problem:** `TexturedGeometry.__init__` calls `Mobject.__init__` directly, skipping
`Surface.__init__`. `Mobject.__init__` runs `init_uniforms`, and `Surface.init_uniforms`
reads `self.closed_axes`, which only `Surface.__init__` ever sets, so construction raises
`AttributeError`. `u_range`, `v_range`, `preferred_creation_axis` and `opaque_version` are
missing too, so a partial animation would fail next.
**Fix:** call `Surface.__init__` with `resolution=(0, 0)` and `closed_axes=(False, False)`
instead of `Mobject.__init__`, or set every field `Surface.__init__` would have set first.
**Size:** S. | **Severity:** 8/10.

#### B-20 — `TexturedSurface` partial paths raise `NameError` and never write the coordinates
**Files:** `phanimlib/mobject/types/surface.py:497-515`
**Problem:** `im_coords` is never bound: the `being_written()` view is named `data`, and the
partial computation at `:512` uses `im_coords`. Any `Create`/`ShowPartial` with `a > 0` or
`b < 1` crashes after `self.data["point"]` has already been partly rewritten. Even without
the `NameError`, the computed coordinates would be discarded because the write happens
outside the `being_written()` block.
**Fix:** `data["im_coords"][:] = self.get_partial_points_array(data["im_coords"], a, b, (nu, nv, 2), axis)`
inside the block.
**Size:** S. | **Severity:** 7/10.

#### B-21 — Camera keyframes wrap `center` and `height` modulo 360
**Files:** `phanimlib/camera/keyframes.py:29-31`, `:129-133`, `:142-146`
**Problem:** `_nearest_turn` is meant for angles but runs for every channel except `phi`,
including `center` (a 3D position) and `height` (a zoom scalar). A centre move of 0 to 400
interpolates through 20 and only reaches 400 by snapping at the keyframe; a height of
8 to 200 collapses through ~0 and then jumps.
**Fix:** wrap only the angle channels (`theta`, `gamma`) and interpolate `center`/`height`
directly.
**Size:** S. | **Severity:** 7/10.

#### B-22 — `stash_mobject_pointers` assumes `parents` is a list, so deep copy and serialize always raise
**Files:** `phanimlib/mobject/mobject.py:843-858`, `:166-190`, `:860-874`, `:919-921`
**Problem:** `parents` is a `_TreeProxy`, not a list, so the decorator stashes `None` and then
`setattr(self, "parents", None)` reaches the proxy branch `existing[:] = list(None)`, raising
`TypeError`. Every `Mobject.deepcopy()`, `copy(deep=True)`, `save_state(use_deepcopy=True)`
and `serialize()` fails.
**Fix:** stash through `object.__setattr__` (with a plain `[]` placeholder for `parents`) and
restore the proxy from the stash, so the engine links are never touched. Treating
`_TreeProxy` like a list only avoids the `TypeError`: the slice assignment still reaches
`storage_set_parents` and clears the real parent links, which the stash restore does not put
back.
**Size:** S. | **Severity:** 6/10.

#### B-23 — A degenerate SVG arc appends an odd number of points and breaks the quadratic invariant
**Files:** `crates/phanim-import/src/svg.rs:805-807`, `:1089-1093`;
`phanimlib/mobject/types/vectorized_mobject.py:1336-1339`
**Problem:** `arc_points` returns a single point when `rx == 0`, `ry == 0` or the endpoints
coincide, and the `A` handler pushes that chunk directly. The extra point leaves an even
total, and `VMobject.set_points` asserts an odd count, so a valid path such as
`M0 0 A 0 5 0 0 1 10 0 L 20 0` raises `AssertionError`. The caller's `line_to` fallback is
unreachable.
**Fix:** return an empty vector for degenerate arcs so the caller's `line_to(end)` handles
them.
**Size:** S. | **Severity:** 6/10.

#### B-24 — Stale `repeats_uniforms` can merge draws with different uniforms
**Files:** `crates/phanim-render/src/renderer.rs:644-678`, `:681-688`, `:1034`
**Problem:** `repeats_uniforms` is recomputed only when `regroup || created_draw`, but runs
are regrouped whenever `bundling.stale` (a draw removed or reordered). `can_follow` then
trusts the stale flag and can merge neighbours whose uniform blocks differ; the whole run is
drawn with the leader's uniform offset, so merged members get the leader's colors/widths.
**Fix:** recompute the matching pass whenever runs are regrouped (inside the
`bundling.stale || regroup` block), or set `regroup` when the order changed.
**Size:** S. | **Severity:** 6/10.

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

#### B-28 — `TexturedSurface` discards its `uv_surface`'s ranges and closed axes
**Files:** `phanimlib/mobject/types/surface.py:433-443`, `:78-90`
**Problem:** `u_range`, `v_range` and `closed_axes` are assigned before `super().__init__`,
which then overwrites them with its defaults `(0, 1)`, `(0, 1)` and derived
`(False, False)`. A textured torus loses seam wrapping, and `uv_to_point`, `get_uv_grid`
and `color_by_uv_function` use the wrong parameter ranges.
**Fix:** pass them (and the resolution) into `Surface.__init__` instead of assigning
beforehand.
**Size:** S. | **Severity:** 5/10.

#### B-29 — `BraceLabel.copy` is incompatible with `Mobject.copy` and shares data
**Files:** `phanimlib/mobject/svg/brace.py:166-172`; `phanimlib/mobject/mobject.py:872-874`, `:914-922`
**Problem:** The override takes no `deep` argument while `generate_target`, `save_state`,
`FadeTransform` and `.animate` call `copy(deep=...)`, so those raise `TypeError`. A plain
`copy()` also only replaces the tree links, leaving `data` and `uniforms` shared with the
original.
**Fix:** accept `deep` and delegate to `super().copy(deep)`, then remap `brace`/`label`
from the copied family.
**Size:** S. | **Severity:** 5/10.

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

#### B-32 — `_lowered_field` is never invalidated when `FieldLines.func` is replaced
**Files:** `phanimlib/mobject/vector_field.py:723`, `:1150-1177`, `:1274`, `:1377`
**Problem:** `func` is a public attribute, but the lowered program is computed once in
`__init__` and never rechecked. After `field.func = other_func`, `refresh()` still traces the
original function while the callback path would use the new one.
**Fix:** remember the function object and re-lower in `refresh()`/`draw_lines()` when it
changed (the pattern `ImplicitSurface` already uses).
**Size:** S. | **Severity:** 5/10.

#### B-33 — `FieldLines.copy()` shares `_line_slots`/`_arrow_visible`, so refreshing a copy rewrites the original
**Files:** `phanimlib/mobject/vector_field.py:707-712`, `:1164-1167`, `:1192-1209`, `:1651`
**Problem:** `Mobject.copy` shallow-copies `__dict__`, so `_line_slots`, `_arrow_slots`,
`_arrow_visible` and `_buffers` are shared. `refresh()` only re-lists `_line_slots` when the
lengths differ, which they do not after a copy, so the copy sends the original's handles and
the Rust update writes the original's buffers; `_arrow_visible` is mutated in place.
**Fix:** copy or re-list the mutable per-line state (`_line_slots`, `_arrow_slots`,
`_arrow_visible`) in `FieldLines.copy()` or unconditionally in `refresh()`. Leave `_buffers`
shared: the dict exists on purpose so timeline copies do not copy the scratch arrays.
**Size:** S. | **Severity:** 5/10.

#### B-34 — `LayeredPixels.copy` drops `version`, so a restored texture can be skipped as uploaded
**Files:** `phanimlib/renderer/texture.py:60-77`; `phanimlib/renderer/rust_backend.py:212-246`;
`phanimlib/mobject/mobject.py:954`; `phanimlib/_engine/snapshot.py:243-244`
**Problem:** Upload skipping is keyed on `(version, width, height, layers)`. `become` and
snapshot shells rebuild textures with `src.copy()`, which resets a non-shared
`LayeredPixels` version to 0. After one timeline restore, a second restore with different
pixels can produce the same signature, so the payload is skipped and the previous frame
stays on screen.
**Fix:** carry `version` over in `copy()`, or include content identity in the signature.
**Size:** S. | **Severity:** 5/10.

#### B-67 — `Zone.play` places an adopted mobject after its animation target was made, so the animation undoes the placement
**Files:** `phanimlib/scene/zone.py:176-204`; `phanimlib/mobject/mobject.py:2500-2531`
**Problem:** `zone.play(sq.animate.shift(...))` receives a builder whose target copy was generated when `.animate` was accessed. `Zone.play` then shifts/scales the live mobject into the zone, but the target keeps the pre-placement coordinates, so the animation interpolates from the placed start to the unplaced target and ends outside the zone (a zone at x=2 turns a RIGHT shift into an end at x=1 instead of x=3).
**Fix:** apply the same `_place_child` transform to the animation's target mobjects after adopting them (recursing into composite animations), or build the animation after placement.
**Size:** S. | **Severity:** 5/10.

#### B-35 — `Axes` forwards every kwarg to `CoordinateSystem`, so Mobject style kwargs raise
**Files:** `phanimlib/mobject/coordinate_systems.py:458-460`, `:60-68`
**Problem:** `CoordinateSystem.__init__` accepts only `x_range`, `y_range` and
`num_sampled_graph_points_per_tick`, and `Axes` passes `**kwargs` to it before popping
anything. `Axes(color=...)`, `Axes(stroke_width=...)` or `Axes(z_index=...)` raise
`TypeError` instead of reaching `VGroup`.
**Fix:** pop the coordinate-system option before the call and pass the rest to `VGroup`.
**Size:** S. | **Severity:** 4/10.

#### B-36 — `stack` only broadcasts scalars that come after a vector
**Files:** `crates/phanim-expr/src/lib.rs:194-229`, `:1186-1229`
**Problem:** A scalar first item fixes `expected` to 0, so the following vector is rejected:
`np.stack([0, x])` fails while `np.stack([x, 0])` works.
**Fix:** evaluate all items, take the maximum vector length, broadcast scalars to it, then
require every vector to have that length.
**Size:** S. | **Severity:** 4/10.

#### B-37 — The accurate field-line solver treats NaN coordinates and magnitudes as valid
**Files:** `crates/phanim-core/src/field_lines.rs:98-108`, `:409`, `:501-504`, `:738-739`
**Problem:** NaN makes every comparison false, so `inside_ranges` reports NaN as inside and
`speed <= min_magnitude` lets a NaN speed through (the adaptive solver uses `>` and rejects
it). NaN rows stall a line with NaN magnitudes, and NaN anchors later make `f64::clamp`
panic in `smooth_path_points`.
**Fix:** use positive predicates (`value >= low - eps && value <= high + eps`,
`speed > min_magnitude`) and skip non-finite points.
**Size:** S. | **Severity:** 4/10.

#### B-38 — Tree cycles cause unbounded recursion and a process abort in `family`
**Files:** `crates/phanim-core/src/storage.rs:429-447`, `:624-645`; `phanimlib/_engine/storage.py:449-457`
**Problem:** Link functions accept `parent == child` and never check cycles, while `family`
recurses without a visited set. `A.submobjects.append(A)` (or A→B→A) therefore ends in a
Rust stack overflow that aborts the process; the old Python path raised a catchable
`RecursionError`.
**Fix:** reject self-links in the link functions and make `family` iterative or visited-set
based.
**Size:** M. | **Severity:** 4/10.

#### B-39 — Surface order cache returns `(false, 0)` even though the order buffer is still valid
**Files:** `crates/phanim-render/src/surface.rs:61-69`
**Problem:** The unsorted path sets `ordered = false`, `count = 0` but keeps `buffer`,
`version` and `camera`. When sorting is requested again with the same data and camera, the
early return hands back the falsified `(false, 0)` and the valid index buffer is never
reused.
**Fix:** invalidate the version on the unsorted path, or return the cached order whenever a
buffer exists.
**Size:** S. | **Severity:** 4/10.

#### B-40 — `Mobject.get_grid(width=...)` sets the height instead
**Files:** `phanimlib/mobject/mobject.py:1069-1077`
**Problem:** The `width` argument calls `grid.set_height(width)`, so the requested width is written into the height and the width is untouched.
**Fix:** call `grid.set_width(width)`.
**Size:** S. | **Severity:** 4/10.

#### B-41 — `always_redraw`'s updater closes over the original mobject
**Files:** `phanimlib/mobject/mobject_update_utils.py:55-58`
**Problem:** The updater takes `m` but ignores it and rebuilds the mobject captured at creation. `Mobject.copy` copies the updater list, so a copy runs an updater that redraws the original instead of itself.
**Fix:** `mob.add_updater(lambda m: m.become(func(*args, **kwargs)))`.
**Size:** S. | **Severity:** 4/10.

#### B-42 — `_applied_style_modifiers` is shared across mobject copies
**Files:** `phanimlib/mobject/style.py:66-81`, `:123-135`; `phanimlib/mobject/mobject.py:885-891`
**Problem:** `_apply_members` appends identities to a list fetched from the member, and `Mobject.copy` shallow-copies it (only the shader slot attributes are copied). Applying a style to a copy records it on the original, so a later application to the original is skipped as already applied; `set_params` on the copy edits the shared list.
**Fix:** copy `_applied_style_modifiers` in `Mobject.copy`, or copy-on-write before mutating it.
**Size:** S. | **Severity:** 4/10.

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

#### B-69 — Branching the timeline on a backward seek leaves stale slides
**Files:** `phanimlib/scene/timeline.py:324-353`, `:265-296`
**Problem:** `record_frame` truncates frames, frame_times and segments when a seek branches the timeline, but leaves `self.slides` and `_active_slide` alone. Their frame indices and `end_state` point into the deleted future, and `show_slide` restores an end state from that discarded branch.
**Fix:** drop slides whose range or end state lies past the new end and reset/recompute `_active_slide` (and the active segment start) when branching.
**Size:** S. | **Severity:** 4/10.

#### B-44 — `find_file` derives the download suffix from the whole URL
**Files:** `phanimlib/utils/file_ops.py:33-37`, `:46`
**Problem:** `Path(file_name).suffix` on the full URL includes the query or fragment (`.png?token=1`), so the cache path contains `?`/`#`. On Windows creating that file raises `OSError`, so any signed or query-string URL used through `get_full_raster_image_path` and friends fails.
**Fix:** take the suffix from `urllib.parse.urlsplit(file_name).path` and sanitize it.
**Size:** S. | **Severity:** 3/10.

#### B-45 — `DotCloud.scale` with a per-axis factor crashes
**Files:** `phanimlib/mobject/types/dot_cloud.py:106-111`, `:143-152`
**Problem:** `Mobject.scale` accepts a vector, but the `(N, 1)` radii multiplied by a `(3,)` factor become `(N, 3)`, and `set_radii` then reshapes that to `(N, 1)` and raises `ValueError`.
**Fix:** reduce a vector factor to one radius factor (norm or mean) before scaling radii.
**Size:** S. | **Severity:** 3/10.

#### B-46 — Copying a group drops its children's `fill_group`
**Files:** `phanimlib/mobject/types/vectorized_mobject.py:207-224`
**Problem:** Children are copied recursively first. In a child's own copy its `fill_group` points at the parent group, which is not in the child's family, so the mapping lookup returns `None` and the reference is erased. The parent then only remaps copies that still have a `fill_group`, so a copied `Text`/`VGroup` loses its fill batching.
**Fix:** remap `fill_group` for the whole copied family after the tree is built, keeping unresolved references until then, and clear any reference that still resolves outside the finished family (a standalone child copy would otherwise point at a group it is not part of).
**Size:** S. | **Severity:** 3/10.

#### B-47 — `expand_uses` silently drops a `<use>` transform when inlining Typst glyphs
**Files:** `crates/phanim-import/src/svg.rs:1638-1696`, `:1423-1457`
**Problem:** When a `<use>` is replaced by its symbol's children, every attribute except `href`, `xlink:href`, `x`, `y` and `transform` is copied, and only `x`/`y` is reapplied as a translate. The use's own `transform` is lost, so `simplify_typst_svg` changes geometry that `parse_svg_records` handles correctly (Typst emits `<use transform=...>` for non-outlined glyphs). A `<use>` whose target is not a `<symbol>` is also removed silently.
**Fix:** compose the use transform into each clone (matching `walk_node`'s order) and keep non-symbol references.
**Size:** S. | **Severity:** 3/10.

#### B-48 — `parse_float_prefix` truncates numbers at the exponent
**Files:** `crates/phanim-import/src/svg.rs:451-477`
**Problem:** After the first mantissa character `saw` is true, so the exponent marker is never accepted: `"1e2"` parses as `1` and `"1e-2"` as `1`. The helper reads `x`, `y`, `width`, `height`, `r`, `cx`, `cy`, `stroke-width`, opacity and `<use>` offsets, and `parse_number_list` disagrees with it.
**Fix:** accept one exponent after the mantissa (optional sign, at least one digit).
**Size:** S. | **Severity:** 3/10.

#### B-49 — Batched field-line writers panic instead of raising on inconsistent inputs
**Files:** `crates/phanim-python/src/field_lines.rs:1630-1680`, `:1864-1882`, `:1994-2037`
**Problem:** The exported `field_lines_write_batched_arrows` trusts `arrow_count`/`arrow_points` and indexes `fills[i]`/`points_flat[base + r]` unchecked, so a length mismatch panics (PyO3 `PanicException`) instead of raising `ValueError`. Separately, `apply_field_lines_batched` computes capacity with `unwrap_or(0)` and then `unwrap()`s the same option, so zero arrows on a handle without a data buffer panics.
**Fix:** validate the array lengths up front and replace the `unwrap` with an error return.
**Size:** S. | **Severity:** 3/10.

#### B-50 — `hex_to_rgb` panics on multibyte strings of the right byte length
**Files:** `crates/phanim-core/src/color.rs:15-21`
**Problem:** `rest.len()` counts bytes but `&rest[0..2]` slices at byte offsets, so `"#€abc"` (six bytes after `#`) splits a character and panics; the Python reference raises `ValueError`.
**Fix:** validate ASCII hex digits on `rest.as_bytes()` first, or use `rest.get(..)` and return the invalid-color error.
**Size:** S. | **Severity:** 3/10.

#### B-51 — `BraceLabel.shift_brace` passes mobjects as `VMobject` style arguments
**Files:** `phanimlib/mobject/svg/brace.py:144-150`
**Problem:** `VMobject(*obj)` feeds the mobjects into `VMobject.__init__`'s color/style parameters rather than adding them as children (the constructor path uses `VGroup` for the same input), producing an empty or erroring brace.
**Fix:** `obj = VGroup(*obj)`.
**Size:** S. | **Severity:** 3/10.

#### B-52 — `ComplexPlane` keeps `unit_tex="i"` after the first imaginary label
**Files:** `phanimlib/mobject/coordinate_systems.py:762-786`
**Problem:** `kwargs["unit_tex"] = "i"` mutates the dict reused for every later label, so a real label after an imaginary one is rendered with an "i" unit.
**Fix:** build per-iteration kwargs.
**Size:** S. | **Severity:** 3/10.

#### B-53 — `Integer` displays truncated values but reports rounded ones
**Files:** `phanimlib/mobject/numbers.py:145-168`, `:365-374`
**Problem:** With `num_decimal_places == 0`, `get_num_string` casts float inputs to `int` (truncation) while `Integer.get_value` rounds, so `Integer(2.9)` displays `"2"` and reports `3`.
**Fix:** round in `get_num_string` so display and value agree.
**Size:** S. | **Severity:** 3/10.

#### B-54 — `NumberPlane.get_y_unit_size` returns the x axis unit size
**Files:** `phanimlib/mobject/coordinate_systems.py:714-718`
**Problem:** Copy-paste from `get_x_unit_size`: the y accessor asks the x axis, so a non-uniformly scaled plane reports the wrong y scale.
**Fix:** `return self.get_y_axis().get_unit_size()`.
**Size:** S. | **Severity:** 3/10.

#### B-55 — Adding a start tip to an object that already has an end tip moves the end outward
**Files:** `phanimlib/mobject/geometry.py:116-129`, `:188-198`
**Problem:** `reset_endpoints_based_on_tip(at_start=True)` takes `end = self.get_end()`, which is tip-aware and returns the existing end tip's start; the line is then scaled to that point and the end tip is carried one tip length farther out. `CurvedDoubleArrow` is exactly this sequence and is asymmetric.
**Fix:** exclude the existing tip from the reset: detach it, run `put_start_and_end_on` on the base path against the raw underlying endpoint, then re-add and re-position the tip. Reading `VMobject.get_end` alone is not enough, because `put_start_and_end_on` transforms the whole family, tip included, so the end tip still moves.
**Size:** S. | **Severity:** 3/10.

#### B-56 — `Slider` crashes with its default `var_name=None`
**Files:** `phanimlib/mobject/number_line.py:298-300`
**Problem:** `label[var_name]` indexes the Tex label with a selector, but `None` is not a valid selector; the surrounding code already treats `var_name` as optional.
**Fix:** guard the fill with `if var_name is not None`.
**Size:** S. | **Severity:** 3/10.

#### B-70 — Source reload / F5 is ignored while an animation is playing
**Files:** `phanimlib/scene/scene.py:829-848`, `:1300-1301`; `phanimlib/scene/timeline.py:619-624`
**Problem:** `check_for_source_reload` runs in the wait loop, `step_interact`, the paused live loop and `update_frame`, but never in `progress_through_animations`. `handle_live_playback` returns immediately while playing at the freshly recorded frame, so a save or F5 during any `play` is not acted on until it finishes.
**Fix:** call `check_for_source_reload()` once per animation frame.
**Size:** S. | **Severity:** 3/10.

#### B-71 — Slides-mode playback uses a stale `current_slide` after a seek or scrub
**Files:** `phanimlib/scene/timeline.py:569-581`, `:471-487`
**Problem:** `_playback_limit` only recomputes the slide when `current_slide` is negative, and no seek/step updates it. After scrubbing to another slide while paused, resuming plays past that slide's end instead of pausing at it.
**Fix:** update `current_slide` from the playhead on every seek, or derive the limit from `current_time` rather than the cached index.
**Size:** S. | **Severity:** 3/10.

#### B-72 — The redo shortcut is unreachable and Shift+Z alone triggers redo
**Files:** `phanimlib/scene/scene.py:1305-1308`
**Problem:** The undo branch matches any Ctrl/Cmd press, including Ctrl+Shift+Z, so the redo branch never sees its intended shortcut; because it only needs Ctrl or Shift, plain Shift+Z triggers redo.
**Fix:** handle the Shift variant first, or require Ctrl without Shift for undo.
**Size:** S. | **Severity:** 3/10.

#### B-57 — `ImageMobject.point_to_rgb` only rejects points outside the image in x
**Files:** `phanimlib/mobject/types/image_mobject.py:78-92`
**Problem:** `if not (0 <= x_alpha <= 1) and (0 <= y_alpha <= 1)` mixes `not` and `and` incorrectly: a point inside in x but outside in y passes and PIL raises `IndexError` instead of the intended exception.
**Fix:** `if not (0 <= x_alpha <= 1 and 0 <= y_alpha <= 1)`.
**Size:** S. | **Severity:** 2/10.

#### B-58 — `point_from_proportion` asserts on a wholly degenerate path
**Files:** `phanimlib/mobject/types/vectorized_mobject.py:1010-1012`, `:1029-1057`, `:1059-1067`
**Problem:** When every curve is null or zero-length, `curve_and_prop_of_partial_point` returns `(len(partials), 1.0)`, one past the last curve, and `point_from_proportion` passes it to `get_nth_curve_function`, whose assertion fails. A collapsed `Line` crashes for `0 < alpha < 1`.
**Fix:** return the single point when the total length is zero.
**Size:** S. | **Severity:** 2/10.

#### B-59 — `NewtonFractal` silently truncates root counts
**Files:** `phanimlib/mobject/fractals.py:241-256`, `:309-313`
**Problem:** `set_roots` caps `n_roots` and the roots uniform at `MAX_DEGREE` but computes coefficients from all roots, which `set_coefs` then truncates, so the shader draws a polynomial unrelated to the requested roots. `set_fixed_roots` forces `n_roots = 3` whatever the sequence length.
**Fix:** raise `ValueError` when there are too many roots instead of truncating.
**Size:** S. | **Severity:** 2/10.

#### B-60 — Storage mutations allocate or mutate before validating handles
**Files:** `crates/phanim-core/src/storage.rs:194-234`, `:449-468`
**Problem:** `attach_buffer`/`replace_field_bytes` insert a buffer and only then check the handle, so an unknown handle leaks a buffer id that can never be released. `insert_child` writes a child id before checking the child exists, leaving a dangling link that desynchronizes proxy indices.
**Fix:** validate the handles before allocating or mutating.
**Size:** S. | **Severity:** 2/10.

#### B-61 — Unchecked `usize` arithmetic on JSON layout values
**Files:** `crates/phanim-core/src/layout.rs:130-139`
**Problem:** The shape product and `offset + size` are plain `usize` arithmetic over descriptor JSON. A wrapped product can pass the size check and emit an absurd WGSL array length, and an offset near `usize::MAX` wraps past the `record_size` check.
**Fix:** `checked_mul`/`checked_add` returning `ValueError`.
**Size:** S. | **Severity:** 2/10.

#### B-62 — `Arrow`'s default end is `LEFT`, the same as its start
**Files:** `phanimlib/mobject/geometry.py:1076-1079`
**Problem:** Both defaults are `LEFT`, so `Arrow()` is zero-length and any caller supplying only `start` gets a degenerate arrow.
**Fix:** `end: Vect3 | Mobject = RIGHT`.
**Size:** S. | **Severity:** 2/10.

#### B-63 — `EnableDisableButton` starts in the default grey
**Files:** `phanimlib/mobject/interactive.py:118-129`
**Problem:** `set_value_anim` runs only on the first toggle, so the initial fill contradicts `get_value()`.
**Fix:** call `set_value_anim(value)` after the box exists.
**Size:** S. | **Severity:** 2/10.

#### B-64 — `FullScreenFadeRectangle` silently drops every extra kwarg
**Files:** `phanimlib/mobject/frame.py:44-56`
**Problem:** `**kwargs` is accepted but never forwarded, so `z_index`, `stroke_color`, `is_fixed_in_frame` and the rest are ignored.
**Fix:** pass `**kwargs` to `super().__init__`.
**Size:** S. | **Severity:** 2/10.

#### B-65 — Four-digit hex colors (`#RGBA`) are rejected
**Files:** `crates/phanim-import/src/svg.rs:397-413`
**Problem:** `normalize_hex` handles 3, 6 and 8 digits; `#RGBA` falls through to `None`, so the fill disappears even though 8-digit hex is honored.
**Fix:** expand 4 digits like 3 and drop the alpha.
**Size:** S. | **Severity:** 2/10.

#### B-66 — A mobject reached twice in one resolve gets a fresh uid each rebuild
**Files:** `phanimlib/renderer/rust_backend.py:296-310`
**Problem:** `held` is the previous frame's id map and new uids go only into `self._ids`, so a mobject appearing in two top-level families is looked up in the stale map and gets a second uid. Every tree-revision rebuild then re-creates its draw state and grows `_infos`/`_material_by_uid`.
**Fix:** consult the new map too (`self._ids.get(mob, held.get(mob))`) or seed the new dict from `held`.
**Size:** S. | **Severity:** 2/10.

### 7.2 Performance bottlenecks

#### P-17 — `Mobject.copy` re-links every child a second time, making copy quadratic
**Files:** `phanimlib/mobject/mobject.py:896-909`
**Problem:** `result.submobjects = [...]` already calls `storage_set_children`, which updates every child's `parents` in Rust. The following loop assigns `sm.parents = [result]` again, and each `_assign` refreshes all n children of `result`: O(n²) work plus n FFI calls returning n-element lists. Line 899 also computes every child's family only to discard it, since the `family` setter is a no-op. Measured: copying a 1000-child Group takes ~574 ms, ~377 ms of it the redundant loop.
**Fix:** delete the loop and the family line; the tree links and family list are already maintained by the store.
**Size:** S. | **Severity:** 5/10.

#### P-18 — `_core()` re-resolves the extension on every math primitive
**Files:** `phanimlib/utils/space_ops.py:20-25`; `phanimlib/utils/bezier.py:28`; `phanimlib/utils/color.py:21`; `phanimlib/_engine/__init__.py:26`, `:67`
**Problem:** Every wrapped primitive calls `_core()`, which imports `_engine`, calls `core_enabled()` (extension import plus the Rust `backend_available()` call) and imports `_phanim`. In hot loops that fixed overhead dwarfs the math: `get_norm` measures 1.75 µs per call versus 0.30 µs for `_phanim.space_norm`.
**Fix:** resolve the extension once in a module-level cached helper.
**Size:** S. | **Severity:** 5/10.

#### P-19 — Readback rings are never released
**Files:** `phanimlib/camera/camera.py:85-110`; `phanimlib/scene/scene_file_writer.py:303-310`;
`phanimlib/renderer/rust_backend.py:102-112`; `crates/phanim-render/src/renderer.rs:239`, `:1269-1275`, `:1305-1307`
**Problem:** `FrameStream.__init__` creates a `ReadbackRing` holding `behind + 1` full-frame GPU buffers, and `drop_readback_ring` is exposed to Python but never called; `close_movie_pipe` only drains. With `--subdivide` a new pipe (and ring) opens per `play()`, and every insert opens one too, so rings accumulate for the renderer's lifetime: ~16 MB each at 1080p.
**Fix:** give `FrameStream` a `close()` that drains and calls `drop_readback_ring`, and call it from `close_movie_pipe`.
**Size:** S. | **Severity:** 5/10.

#### P-20 — `ReadbackRing` waits for the newest copy, so the one-frame-behind pipeline never overlaps
**Files:** `crates/phanim-render/src/readback.rs:198`, `:221-240`
**Problem:** `send` submits the current frame's copy and `write_oldest` then polls `wait_indefinitely`, which waits for the most recent submission, not the oldest frame's copy. The CPU therefore blocks for the copy just submitted every frame, and the ring only avoids reusing a mapped buffer. The `SubmissionIndex` from `queue.submit` is discarded.
**Fix:** store the submission index per ring entry and poll `Wait { submission_index: Some(index) }` for the oldest entry.
**Size:** S. | **Severity:** 4/10.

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
