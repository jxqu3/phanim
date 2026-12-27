# AGENTS.md

Mobject, geometry, text and SVG invariants. Read before changing
`phanimlib/mobject/`. Typst is the default text backend (see the root
`AGENTS.md`); importer invariants are in `crates/AGENTS.md`.

- Each `Mobject` handle owns its `data`/`uniforms` buffers and tree links in
  Rust (`MobjectStore`); NumPy views sit on top. `submobjects`/`parents` are
  `_TreeProxy`, not `list`, and `family` is a property. The Python proxies hold
  the strong child/parent references, so no module-level maps (cyclic GC must
  collect trees). The display-list cache is keyed on `storage_tree_revision`
  (bumped on tree changes and `note_changed_family`).
- A mobject which `keeps_transform` (surfaces) holds its mesh in `data[point_key]`, in its own
  coordinates, and places it by the `model` uniform. Read world points with `get_points()`; reading
  the field is only right for code which also takes the matrix along. Code which changes points by
  anything but a matrix calls `_bake_transform()` first. Writes through views onto `data` are not
  counted, and `get_points()` caches by the version: wrap them in `being_written()`.
- `Mobject.replace_submobject` assigns through `submobjects`; removing the old
  parent link first shifts the index.
- `ImplicitSurface` keeps shader resolution `(0, 0)` (triangle-list mode of
  `surface_mesh.wgsl`); its sampling grid is `grid_resolution`. New extraction
  inputs must go into `_mesh_key`.
- `Planet`/`Star` derive surface direction from grid indices (so detail follows
  rotation) and ignore scene lights (`Planet` uses `sun_direction`). Their
  `animate.set_*` chains interpolate only those uniforms.
- Geometry style decorations must be marked with `_mark_decoration`. Each
  `ShaderStyle` claims its own uniform slot (`STYLE_PARAM_SLOTS`); two on one
  shader target and stage raise `ValueError`. Style identity is `_identity()`
  (public attributes).
- `NeonTheme` fills only paths whose every subpath is closed.
- `FieldLines` requires an affine coordinate system. The accurate solver must
  stay unchanged and parallel tracing bit-identical to sequential; `"auto"`
  quality is fast only in live preview. `batched=True` packs all lines and
  arrows into one mobject each; `refresh()` assumes fixed seeds and options.
- Wrap segment-by-segment appends in `VMobject.deferred_refresh()`, and leave
  it before reading subpath ranges. Infinite `TracedPath` re-solves only its
  tail; keep two anchors of left context.
- SVG caches are LRU-bounded: use `_cache_get`/`_cache_set`.
- `Text` scales `font_size` against the font it draws with; `Tex` being
  slightly taller is the fonts' metrics, not a bug.
