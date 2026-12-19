# BUGS.md verification

Every entry in `BUGS.md` was checked against the code it cites, and the
Python-level ones were also probed with throwaway scripts in the system temp
directory (nothing in this repository was modified to run them).

**Result: all 76 entries describe a real issue; none is a false positive.**
Several proposed fixes are incomplete or need a different shape, and one
entry's description is partly stale. Those are listed below; the full table
follows.

## Corrections to proposed fixes

### B-22 - the `parents` stash must bypass the proxy, not just avoid `None`

Confirmed: `deepcopy()`, `copy(deep=True)`, `save_state(use_deepcopy=True)`
and `serialize()` all raise `TypeError: 'NoneType' object is not iterable`.

The first suggested option ("treat `_TreeProxy` like a list when choosing the
null value") fixes the exception but not the side effect: assigning a slice on
the proxy goes through `_TreeProxy.__setitem__` -> `_assign` ->
`storage_set_parents`. The engine parent links are cleared, and the later
`self.__dict__.update(stash)` only restores the proxy object, not the links.
Measured: a child of a `Square` has `parents == [Square]` before such a clear
and `[]` after.

Correct fix: stash the attribute through `object.__setattr__` (an empty plain
list is enough for `__deepcopy__`, which does `list(self.parents)`) so the
engine is never touched, then restore the proxy from the stash.

### B-25 - sign canonicalisation is not enough; slerp is the real fix

Confirmed: `orientation` is an ordinary uniform field, and
`StructuredArray.interpolate` blends uniforms componentwise. A frame with
quaternion `q` interpolated halfway to `-q` yields `[0, 0, 0, 0]`, and
`get_orientation()` raises `ValueError: Found zero norm quaternions`.

The entry's main fix (override `CameraFrame.interpolate` to sign-align and
slerp) is correct. The "smaller stopgap" of sign canonicalisation alone is
not: `q` and `-q` are exactly the antipodal pair a `w >= 0` canonicalisation
cannot separate, so the zero-quaternion midpoint survives. Slerp is needed.

### B-27 - reordering alone cannot recover identity

Confirmed: `become` pairs family members positionally, and
`_trim_submobjects_to_match` only truncates or appends. After
`reverse`/`sort`/`shuffle`, seeking back cross-assigns child data.

The second half of the fix is the viable one: carry identity information in
the snapshot (for example each node's original parent/child index or a stable
id) so restore can match children. "Reorder the live child list to the
shell's order before pairing" needs that identity information to know which
live child corresponds to which shell child; without it, the reorder is
undefined and can swap the same data a different way.

### B-33 - do not copy `_buffers`

Confirmed: `Mobject.copy` shallow-copies `__dict__`, so `_line_slots`,
`_arrow_visible` (mutated in place) and `_buffers` are shared. `refresh()`
only re-lists `_line_slots` when the lengths differ, so a copy sends the
original's handles.

The slot/visibility part of the fix is correct. `_buffers` sharing is
deliberate, though: the comment above the field says the dict exists so
timeline copies do not copy the scratch arrays. Copy or re-list the slots and
visibility lists, and leave `_buffers` shared.

### B-46 - remap after the tree is built, and clear unresolved references at the end

Confirmed: after `VGroup(Square(), Square()).draw_fills_together_if_disjoint().copy()`,
the originals' children have `fill_group is group`, the copies' children have
`fill_group is None`.

The proposed whole-family remap is right. One detail: a child copy made on its
own (not through a group copy) would keep a `fill_group` pointing at a group
outside its family under a naive "don't resolve yet" change. The remap should
run after the whole copied family exists and clear references that still
resolve outside it.

### B-55 - resetting against the raw endpoint does not keep the existing tip fixed

Confirmed and measured on `Line(ORIGIN, RIGHT * 10)`:

| step | end tip apex |
| --- | --- |
| after `add_tip()` | `10.0` |
| after `add_tip(at_start=True)`, current code | `10.35` |
| proposed raw-endpoint reset | `9.987` |

`put_start_and_end_on` transforms the whole family, and the existing end tip
is a child, so it is scaled/shifted whichever opposite endpoint is passed. The
bug is real, but the fix has to exclude the existing tip from the transform
(or re-position it afterwards), not only change which endpoint is read.

### P-02 - mechanism partly stale; both fixes are questionable

The per-frame cost is real: every `record_frame` collects and interns every
root's buffers, and a moving scene creates new unique buffers each frame.
The description, however, predates the phase 4 snapshot work:

- the comparison is mostly snapshot blob-id equality in `_subtree_can_reuse`,
  not `np.array_equal` twice per family member (`np.array_equal` remains in
  `looks_identical`, used by `n_changes`/undo, not by `record_frame`);
- buffers are content-interned and unchanged subtrees are reused, so a frame
  is not a full copy of the scene. Memory still grows with the number of
  distinct frame states because animated frames differ.

The suggested stride + interpolation changes exact seeking and playback, and
"store only the mobjects an animation touched" misses updaters, which may
change anything. A fix that preserves exactness would be to skip re-capturing
family members whose data/uniform version did not change, and to measure the
frame cost first.

### S-19 - a stable token helps only when the identity matches

Confirmed: decorations hold `_style_modifier_ref = weakref.ref(self)`, and
`_remove_decorations` removes a child only when that weakref still resolves to
the current style. A temporary style's decorations can never be removed.

A stable owner token lets a later style with the *same* identity clean up; a
strong reference merely keeps the old style alive. Neither lets a style with a
different identity remove someone else's decorations. A complete fix needs a
per-style-class (or per-slot) ownership record on the mobject, or an explicit
detach API.

### R-03 - an enum in Python alone does not remove the cross-language duplication

Confirmed: texture kinds are bare strings, interpreted by
`shader_source.TEXTURE_KINDS` in Python and by `texture_binding_code` in
`crates/phanim-render/src/shader.rs`. An enum is an improvement, but the WGSL
type lives in Python and the wgpu view dimension in Rust, so the two tables
still have to agree. Generating both from one serialized table would actually
remove the duplication.

## Entries verified as written

For these, both the problem and the proposed fix hold as described.

| ID | Real? | Fix correct? | Evidence / notes |
| --- | --- | --- | --- |
| P-02 | yes, description partly stale | questionable | See above. |
| R-03 | yes | partial | See above. |
| P-14 | yes | yes | Staging buffer (`ReadbackScratch`) and presenter bind group are now cached; the two-device GPU->CPU->GPU roundtrip remains. |
| B-19 | yes | yes | Probed: `TexturedGeometry(mesh, png)` raises `AttributeError: 'TexturedGeometry' object has no attribute 'closed_axes'`. |
| B-20 | yes | yes | Probed: `TexturedSurface.pointwise_become_partial` raises `NameError: name 'im_coords' is not defined`. |
| B-21 | yes | yes | Probed: center `(0 -> 400)` reads `20` at alpha 0.5; height `8 -> 200` reads `-76`. `phi` is already exempt; wrap only `theta`/`gamma`. |
| B-22 | yes | partial | See above. |
| B-23 | yes | yes | Probed: `M0 0 A 0 5 0 0 1 10 0 L 20 0` and a coincident-endpoint arc both raise `AssertionError` in `SVGMobject`; the caller's `line_to` fallback is unreachable. |
| B-24 | yes | yes | `repeats_uniforms` is recomputed only for `regroup || created_draw`, while runs regroup on `bundling.stale`; `can_follow` trusts the stale flag. |
| B-25 | yes | yes (slerp) | Probed: halfway between `q` and `-q` gives `[0,0,0,0]` and `Rotation.from_quat` raises. |
| B-26 | yes | yes | `try_lower_function` validates parse only; `elementwise_binary`/`push_binary` have no `Columns` arm, so evaluation fails after lowering succeeded. |
| B-27 | yes | partial | See above. |
| B-28 | yes | yes | Probed: a `ParametricSurface` with `u_range=(0,2)`, `v_range=(-1,3)`, `closed_axes=(True,False)` becomes a `TexturedSurface` with `(0,1)`, `(0,1)`, `(False,False)`. |
| B-29 | yes | yes | Probed: `BraceLabel.copy(deep=True)` raises `TypeError`; a plain copy shares `data`. `super().copy()` also remaps `brace`/`label`, so the extra remap is only defensive. |
| B-30 | yes | yes, needs care | Probed: after `Matrix.copy()`, `rows`, `columns`, `brackets`, `mob_matrix` and even element 0 are the originals. Note `rows`/`columns`/`brackets` are not in the family, so they must be rebuilt from mapped children, not looked up in the mapping. |
| B-31 | yes | yes | `Mod` is Rust `%` (sign of dividend), bool ops return 0/1, and `minimum`/`maximum` use `f64::min`/`max` (no NaN propagation). |
| B-32 | yes | yes | `_lowered_field` is set once in `__init__` and `refresh()` never rechecks `self.func`. |
| B-33 | yes | yes, but keep `_buffers` shared | See above. |
| B-34 | yes | yes | `LayeredPixels.copy()` returns a new object with `version = 0` when `key is None`, and the upload signature is `(version, width, height, layers)`. |
| B-67 | yes | yes | Probed with a stub scene: after `zone.play(sq.animate.shift(RIGHT))` on a zone at x=2, the live center is `[2,0,0]` but the target is `[1,0,0]`. |
| B-35 | yes | yes | Probed: `Axes(color=RED)` raises `TypeError: CoordinateSystem.__init__() got an unexpected keyword argument 'color'`. |
| B-36 | yes | yes | Slow and fast stack both reject a scalar before a vector. |
| B-37 | yes | yes | `inside_ranges` accepts NaN (all comparisons false), `speed <= min` accepts NaN, and a NaN `seg_len` makes `clamp(0.0, NaN)` panic. Positive predicates and skipping non-finite points fix all three. |
| B-38 | yes | yes | Probed in a subprocess: `a.submobjects.append(a); a.family` exits with `0xC00000FD` (stack overflow). |
| B-39 | yes | yes | The unsorted path zeroes `ordered`/`count` but keeps `buffer`/`version`/`camera`; the next sorted call returns the zeroed pair. |
| B-40 | yes | yes | Probed: `Square().get_grid(2, 3, width=1.0)` gives width `1.6`, height `1.0`; the width argument set the height. |
| B-41 | yes | yes | Probed: after shifting an `always_redraw` mobject and updating a copy, the original returns to the origin. |
| B-42 | yes | yes | Probed: `m._applied_style_modifiers is m.copy()._applied_style_modifiers` is `True`. |
| B-43 | yes | yes | `resize_frame_shape` has no callers, `Scene.on_resize` is `pass`, and `refresh_uniforms` uses the fixed `FRAME_WIDTH`/`FRAME_HEIGHT`. |
| B-68 | yes | yes, needs care | `Zone.become` never reads `subzones`, `restore_scene` never syncs `scene.zones`, and `_snapshot_extra_equal` ignores dict attributes. Note `shell.subzones` currently holds live subzone objects, so restore must map them to shells first. |
| B-69 | yes | yes | The branch path in `record_frame` truncates frames/times/segments but leaves `slides`/`_active_slide`. |
| B-44 | yes | yes | `Path(URL).suffix` keeps the query/fragment; `with_suffix` then builds an invalid Windows filename. |
| B-45 | yes | yes | Probed: `DotCloud().scale([1,2,3])` raises `ValueError: cannot reshape array of size 3 into shape (1,1)`. Reducing by the norm is the natural choice. |
| B-46 | yes | yes, with the detail above | See above. |
| B-47 | yes | yes | `expand_uses` copies every use attribute except `transform`, and drops non-symbol references; `walk_node` applies the transform. |
| B-48 | yes | yes | `!saw` gates the exponent, so `"1e2"` parses as `1`. |
| B-49 | yes | yes | `fills[i]`/`points_flat[base+r]` are unchecked, and the `unwrap_or(0)` capacity is followed by `unwrap()`. |
| B-50 | yes | yes | Byte length is checked but byte slicing is performed, so a multibyte string of the right byte length splits a character. |
| B-51 | yes | yes | Probed: `shift_brace([Square(), Circle()])` does not raise, but the mobjects are consumed as `VMobject` style arguments and the brace wraps nothing. `VGroup(*obj)` is the fix used elsewhere. |
| B-52 | yes | yes | Probed with a stubbed `get_number_mobject`: calls for `[1j, 2]` receive `unit_tex='i'` for both. |
| B-53 | yes | yes | Probed: `Integer(2.9)` displays `2` and reports `3`. Match `np.round`'s half-even mode when fixing. |
| B-54 | yes | yes | `get_y_unit_size` returns `self.get_x_axis().get_unit_size()`. |
| B-55 | yes | incomplete | See above. |
| B-56 | yes | yes | Probed: `Slider(ValueTracker(0))` raises `TypeError: 'NoneType' object is not iterable` at `label[var_name]`. |
| B-70 | yes | yes | `check_for_source_reload` is absent from `progress_through_animations`, and `handle_live_playback` returns immediately while playing at the live frontier. |
| B-71 | yes | yes | `_playback_limit` only recomputes the slide when `current_slide < 0`, and seeks do not update it. |
| B-72 | yes | yes | The undo branch matches any Ctrl, so Ctrl+Shift+Z never reaches redo, while plain Shift+Z does. |
| B-57 | yes | yes | Probed: a point inside in x but far outside in y reaches PIL and raises `IndexError: image index out of range`. |
| B-58 | yes | yes | Probed: `Line(ORIGIN, ORIGIN).point_from_proportion(0.5)` raises `AssertionError`. |
| B-59 | yes | yes | `as_complex_pairs` truncates to `MAX_DEGREE` while the coefficients are computed from every root; `set_fixed_roots` hardcodes `n_roots = 3`. |
| B-60 | yes | yes | Buffers are allocated before the handle lookup, and `insert_child` pushes the child id before checking the child exists. |
| B-61 | yes | yes | `shape.iter().product::<usize>()` and `offset + size` are unchecked. |
| B-62 | yes | yes | Probed: `Arrow()` has length `0.0`; both defaults are `LEFT`. |
| B-63 | yes | yes | Probed: `EnableDisableButton(value=True).box` is grey `[0.53, 0.53, 0.53, 1]`, not green. |
| B-64 | yes | yes | Probed: `FullScreenFadeRectangle(z_index=7).z_index` is `0`. |
| B-65 | yes | yes | `normalize_hex` accepts 3, 6 and 8 digits only. |
| B-66 | yes | yes | `_resolve` reads uids only from `held`, so a mobject new this frame and reached twice gets two uids, growing `_infos`/`_material_by_uid` on every rebuild. |
| P-17 | yes | yes | `result.submobjects = [...]` already updates every child's parents in Rust; the following `sm.parents = [result]` loop refreshes all children per child, and the `result.family = ...` line hits a no-op setter. |
| P-18 | yes | yes | `_core()` re-runs the import checks and a Rust call per primitive. |
| P-19 | yes | yes | `FrameStream` has no close, and `drop_readback_ring` is never called from Python. |
| P-20 | yes | yes | `write_oldest` calls `poll(wait_indefinitely)` after submitting the newest copy; the submission index is discarded. |
| P-21 | yes | yes, but changes semantics | With `time_traced = inf`, every update smooths the whole unbounded history. Incremental tail smoothing preserves the full trail; a bounded trail does not. |
| P-22 | yes | yes | `MaterialDesc` is cloned per draw per frame, and `state.data.clone()` runs for every changed draw. |
| P-23 | yes | yes | The three module dicts are only ever inserted into, and reload does not clear them. |
| P-24 | yes | yes | `append_points` is wrapped by `triggers_refresh`; `triggers_refresh` already accepts `refresh=False`, so deferred construction is straightforward. |
| S-15 | yes | yes, needs care | `SceneState` does not mix in `SnapshotBackendState`; `init_state` sets `_snapshot_id` but nothing sets `release`, so `snapshot_release` never runs. Shells are shared, so release needs ownership tracking. |
| S-16 | yes | yes | The module is imported nowhere; `SingleStringTex` reaches `SVGMobject.__init__` with no file name or SVG string, which raises; `set_bstroke` passes the removed `background=`; the docs still show `OldTex`. |
| S-17 | yes | yes | A non-affine system has no `_affine_mapping`, and every trace path goes through Rust, which raises. The Python update helpers are only reachable with zero seeds. |
| S-18 | yes | yes | `match_plane` calls `get_x_unit_size` (NumberPlane) and `n2p` (NumberLine/ComplexPlane); a plain `NumberPlane` lacks `n2p`. |
| S-19 | yes | incomplete | See above. |
| S-20 | yes | yes | The caller builds boxes from float32 points, while the Rust path requires exactly float64. |
| S-21 | yes | yes | The Python assembler omits replacements and `zip` drops trailing names; the Rust builder defaults each missing kind to `"2d"`. Planet/star tests use the Python path. |
| S-22 | yes | yes | Both `rotate` definitions are in the `VMobject` class body; the later one wins. |
| S-23 | yes | yes | `show_signed_area` is never read, and `skip_first` is ignored because the tick range is always sliced `[1:]`. |
| S-25 | yes | yes | The Rust host converts the work area to logical coordinates; the Python helper mixes a physical monitor rectangle with a logical window size and is only used by a test. |
| S-24 | yes | yes | `postprocess/vertex.wgsl` has no user, `FrameStream.row`/`padded_row` are unused, `_resolved_families`/`_active_drawing_ids` are write-only, and `get_view_matrix` ignores `refresh`. |

## Severity notes

- B-38 is arguably worse than 4/10: a tree cycle aborts the whole process
  (verified), which is not catchable from Python.
- P-02's severity still fits the per-frame CPU cost, but its memory wording
  should be updated for the phase 4 snapshot store.
- S-24 and R-03 are correctly rated low; both are cleanup/documentation.
