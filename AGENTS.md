# AGENTS.md
Notes for a new chat that works on this repository.

## What this project is

`phanim` is a fork of Grant Sanderson's ManimGL (3b1b/manim).
However, it is fundamentally different, so ignore most of the pretraining data concerning ManimCE and ManimGL. The engine is rewritten in rust (crates/). Rendering is wgpu. There is an opt-in PBR rendering system with raytracing. There are new features (documented in USAGE/, read only if needed for usage instructions). The structure of the project is documented in STRUCTURE.md (read only if necessary).

## CORE PRINCIPLES
- This project should serve as an EASY to use and FAST (as in fast workflow for animations!!) way to make 3D cinematic-looking physics animations. Therefore, APIs should be simple to write and read, but they should be optionally deep and customizable, with sensible defaults. Low skill floor, high skill ceiling.
- Users should be able to develop their own styles of video, hence, the library should be expandable.
- It should be easy to prototype: hot reload as fast as humanly possible. Everything as close to realtime as possible.
- It should allow for making *cohesive* and *rich* animations, not generic or repetitive ones. This should be a tool for people wanting to teach hard concepts in a visual manner, rather than a tool to make viral instagram reels.
- The project should be thought of as a game engine. 

## Environment

- Python 3.12 or newer. Use uv if possible.
- The Rust stable toolchain is pinned to 1.97.1 in `rust-toolchain.toml`.
  `uv sync` builds the PyO3 extension `phanimlib._phanim` with maturin.
  End users of binary wheels do not need Rust.

```sh
uv sync                    # make .venv, build extension, install this checkout
uv run phanim example_scenes/basics.py OpeningManimExample
uv run python -m phanimlib example_scenes/basics.py OpeningManimExample
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

- Typst is built into the Rust extension; there is no Python `typst` extra.
- If `uv sync` leaves the environment without the `phanim` command, run
  `uv sync --reinstall-package phanimgl`.

## What runs where

- `phanimlib/__main__.py` is the command line. `extract_scene.py` loads the
  scene file and picks the scene class.
- `phanimlib/scene/scene.py` holds the main `Scene` class: play, wait, add,
  camera, zones, themes, sound, reload. Most behaviour changes start here.
  It is 1405 lines, so find the method before you edit.
- `phanimlib/__init__.py` re-exports the public API for `from phanimlib import
  *`. Export a new public class here.
- `phanimlib/shaders/*.wgsl` and `phanimlib/shaders/postprocess/*.wgsl` are
  loaded at run time. The Python side lives in `phanimlib/renderer/` and the
  Rust side in `crates/phanim-render/`. Change them together.
- Package data is configured under `[tool.maturin] include` in `pyproject.toml`;
  it keeps `*.wgsl`, `*.yml` and the inserts inside the wheel and sdist.
- `phanimlib/_engine/` holds diagnostic capability flags and Rust wrappers; the
  old `PHANIM_ENGINE` selector is ignored and there is no runtime Python engine
  fallback. The compiled extension is required. `core_enabled()` reports the
  extension availability used by the phase 1 wrappers in `space_ops`, `bezier`,
  `color`, `shader_source` and `uniform_block`. `_engine/layout.py` builds
  structured-dtype descriptors and shares WGSL layout code generation.
  `_engine/geometry.py` wraps the phase 2D Rust geometry kernels (transforms,
  bounds, f32 blending, interpolation, corners and path containment).
  `_engine/import_engine.py` wraps the phase 2E `phanim-import` Typst/LaTeX/SVG
  pipeline, structured shape records and caches. `_engine/snapshot.py` wraps
  the phase 4 Rust snapshot store and compact metadata shells. `_engine/expr.py`
  lowers simple field functions to Rust IR and uses callback evaluation for
  unsupported Python constructs. See `PLAN.md` for what is finished in each
  phase.
- `crates/phanim-core/` is pure Rust with no Python or GPU dependency. It
  holds shared math, bezier, color, geometry, layout and snapshot modules (`math`,
  `bezier`, `color`, `geometry`, `layout`, `snapshot`, `error`), field-line tracing
  (`field_lines`), marching cubes (`implicit`), and other shared numerics.
  `crates/phanim-expr/` evaluates the expression IR; `crates/phanim-import/`
  embeds the Typst compiler and SVG exporter, parses SVG paths/shapes/styles,
  and runs the LaTeX/dvisvgm toolchain; `crates/phanim-render/` owns the wgpu
  device, shader/pipeline caches, shared buffers, generic materials,
  vector/surface passes, render targets, post-processing, readback and the
  ray-query acceleration structures (`acceleration.rs`);
  `crates/phanim-window/` owns the winit window host, pure position/workarea/
  key/input/model modules and the wgpu `present.wgsl` presenter.
  `crates/phanim-python/` holds the PyO3 bindings for `phanimlib._phanim`,
  including shared NumPy array, error-mapping and panic-guard helpers in
  `bridge.rs`. Its `extension-module` feature is enabled by maturin, so plain
  `cargo test --workspace` needs no Python link.
- Shader or Python constant pairs must agree by hand. See `BUGS.md`, S-10.

`STRUCTURE.md` has the full file map and a table of "where to make common
changes".

## Tests

The tests use `unittest`. `.github/workflows/build.yml` runs Rust checks, the CPU
suite on three OSes, and the wheel matrix.

```sh
uv run python -m unittest discover -s tests
```

316 tests, about a minute and a half on a development machine; golden render and
Rust renderer feature tests run only when a GPU adapter, recorded PNGs, and
optional external tools (LaTeX) are present. Typst is built in. Sources:

- `tests/test_timeline.py`
- `tests/test_sounds.py`
- `tests/test_coordinate_systems.py`
- `tests/test_field_lines.py`
- `tests/test_changing.py`
- `tests/test_animation.py`
- `tests/test_physics.py`
- `tests/test_engine_storage.py`
- `tests/test_camera_keyframes.py`
- `tests/test_camera_follow.py`
- `tests/test_camera_frame.py`
- `tests/test_matrix.py`
- `tests/test_implicit_surface.py`
- `tests/test_planet.py`, `tests/test_star.py`
- `tests/test_typst.py`
- `tests/test_geometry_rust.py`
- `tests/test_import_rust.py`
- `tests/test_timeline_rust.py`
- `tests/test_window_rust.py`
- `tests/test_style_postprocess_animation.py`
- `tests/test_ssgi.py`
- `tests/test_renderer_rust.py`
- `tests/test_public_api.py` (fixture in `tests/fixtures/public_api.json`,
  regenerate with `tests/tools/record_public_api.py` only for deliberate API
  changes)
- `tests/test_core_math.py` (Math/bezier/color/layout differential,
  array/GIL and panic-guard tests)
- `tests/test_engine_info.py`
- `tests/test_engine_expr.py`
- `tests/test_golden_renders.py` (goldens in `tests/goldens/`, recorded with
  `tests/tools/make_goldens.py`)

`tests/parity.py`, `tests/golden_scenes.py` and `tests/tools/` hold test helpers.

- Prefer extending an existing test or its case table over adding a near copy.
  Do not test default values, or behaviour a golden or cargo test covers.
- CI has no GPU, so goldens are only checked locally. After any change to how
  scenes render, run `uv run python -m unittest tests.test_golden_renders`. If
  the new look is deliberate, look at the image and re-record it in the same
  change with `uv run python tests/tools/make_goldens.py --only NAME`. Do not
  loosen a tolerance to hide a difference. `GOLDEN_SAMPLES` in
  `golden_scenes.py` pins MSAA, so the `Scene.samples` default does not matter.
- For the expected side of a Rust-vs-Python comparison use
  `parity.python_reference()`. Setting `PHANIM_ENGINE` compares Rust to Rust.
- Creating a `Camera` compiles pipelines and takes most of a second. Test
  classes that build many cameras enter `parity.shared_renderer()`; within it,
  only the newest camera may capture.

Benchmarks live in `benchmarks/`; run `uv run python benchmarks/run_benchmarks.py`
to write `benchmarks/final_rust.json` for comparison with
`benchmarks/baseline_python.json`.

Other files in `tests/` are manual checks: `preview_window.py`,
`render_compare.py`, `readback.py`, `bounding_box.py`, `surface_order.py`.
They open a window or a GPU device, so do not run them in a chat.

`BUGS.md` lists known bugs and slow paths that are still open. Do not report
them as new findings.

## Test files
- `example_scenes/` is the project example scene package, grouped by category (`basics.py`, `math.py`, `text.py`, `animation.py`, `surfaces.py`, `camera.py`, `styles.py`, `physics.py`, `pbr.py`), used to showcase features. Change it only when the task
  needs it. It is also the working API reference. `example_scenes.py` is a compatibility shim that re-exports every scene.
- `test.py`, `test.wav` and `skybox.png` are untracked or ignored scene assets
  for local preview testing. Do not delete or otherwise modify them unless explicitly requested.

## Release and publishing

Do not release and publish anything unless explicitly requested.
Also, do not make git commits, unless explicitly requested. 
It is expected that the user will do these procedures manually.

## Names that must not be renamed

These still say `manim` on purpose. A rename breaks the code or the docs:

- `manim_config` and `get_manim_dir()`
- the cache directories `manim` and `manim_downloads`
- the upstream links in `README.md` that point to 3b1b

## Documentation

`USAGE/` is the hand-written Markdown usage manual, one page per topic, with
`USAGE/README.md` as the index. It is plain Markdown with no build step. When you
document a feature, edit the page that matches its category (or add one and link
it from the index) instead of growing a single file.

## Work rules

- Do not commit, tag, push or publish unless the user asks.
- `dist/`, `build/`, `videos/` and `latex_cache/` are build output. Leave them
  out of commits.
- Match the style of the nearest code. Keep new behaviour beside the closest
  existing feature.
- When there's a big feature or process involved, write a **detailed** step by step plan in PLAN.md, and ask the user to revise it and confirm.
- Update the status at the top of `PLAN.md` after every phase gate.
- **Do not refactor, reformat, or "clean up"** code outside the exact scope of the requested task. Preserve existing architectural quirks, naming conventions, and workarounds, even if they seem suboptimal, unless one of those tasks are specifically requested.
- If you encounter a complex issue that requires deep architectural changes, **stop and explain the trade-offs** rather than guessing or writing speculative code.

# After doing a change

If a new feature is implemented, document superficial instructions for its usage in the matching page under `USAGE/`. Only if asked to, make a showcase scene in example_scenes/.
Changes to the project structure should also introduce an update to STRUCTURE.md
When new behaviour that is important to keep in mind for future changes is introduced, add it to the next section

# Behavioural notes and side effects

## Engine, storage, window

- `PHANIM_ENGINE` is ignored and there are no Python fallback engines.
  Rebuild after Rust changes with `uv sync --reinstall-package phanimgl`.
- Each `Mobject` handle owns its `data`/`uniforms` buffers and tree links in
  Rust (`MobjectStore`); NumPy views sit on top. `submobjects`/`parents` are
  `_TreeProxy`, not `list`, and `family` is a property. The Python proxies hold
  the strong child/parent references, so no module-level maps (cyclic GC must
  collect trees). The display-list cache is keyed on `storage_tree_revision`
  (bumped on tree changes and `note_changed_family`).
- `Mobject.replace_submobject` assigns through `submobjects`; removing the old
  parent link first shifts the index.
- The preview window is Windows-only (Rust winit host). Presenting never
  resizes the swapchain. Wheel: positive `dy` scrolls down.
- The camera frame follows the window aspect; pixel mapping uses
  `FRAME_HEIGHT * window aspect`, never a fixed `FRAME_WIDTH`.
- Camera code depends on the `Presenter` protocol (`_presenter.py`), not
  `Window`. With a window, the renderer shares its GPU device and presents the
  texture directly; RGBA readback is the headless/video/test path.
- The window keeps one native renderer (`Window._native_renderer`) across
  scenes and reloads. Do not create a second one or call `new_generation()`
  twice before a frame.
- File image textures are versioned from mtime and size, never a constant
  (the renderer outlives reloads). Evicted `unique:` textures must be removed
  from `_textures_sent` so they upload again.
- The preview HUD is egui in `phanim-window` (custom mesh renderer; do not add
  `egui-wgpu` unless its wgpu version matches). Widgets send `OverlayAction`s;
  playback stays in `SceneTimeline`. A new egui `Area` appears one present late.
- Hot reload reloads only modules whose source signature changed, from source
  rather than `.pyc`. `--fast-reload` still replays `construct()` but records
  only from the old playhead (`SceneTimeline.record_from`), always keeping the
  final frame.

## Timeline and scene

- Snapshots intern buffers by content (`phanim-core::snapshot`), and
  `_engine/snapshot.py` builds shells that reuse unchanged subtrees. Types
  customise via `_snapshot_native_shell`, `_snapshot_extra_equal`,
  `_snapshot_finish_shell`; subclasses overriding `copy`/`looks_identical` use
  the generic copy path. Extra ndarray/scalar attributes are compared and
  restored; updater/animation flags are excluded.
- Shells hold a weak `_snapshot_source` so reordered trees (`sort`, `shuffle`)
  seek back to the right child. Do not replace it with a handle or index.
- Snapshot lifetime is owned by `_SnapshotLease`; never run its finalizer by
  hand while arrays can still read the blobs.
- `Matrix`'s parallel containers (`rows`, `brackets`, etc.) are remapped in
  both `copy` and `_snapshot_finish_shell`; do the same for new containers.
- State outside mobjects needs its own snapshot: effects implement
  `_timeline_state()`/`_restore_timeline_state()`, camera shadows and light
  radii live in `SceneState.shadow_state`.
- Zone state outside `submobjects` (e.g. `subzones`) must be handled in
  timeline restore, `Zone.become` and `Zone._snapshot_extra_equal`;
  `Zone.copy` shallow-copies `subzones`. Subzone scales multiply through
  parents.
- `play_bg` animations advance only via `_progress_background_animations(dt)`
  (any new frame loop must call it) and jump to their end when `construct` ends.
- `camera_follow` is one frame updater (so seeking restores it) that eases pose
  and tracks the target; a new follow stops the previous one.
- `CameraFrame.interpolate` slerps the sign-aligned orientation quaternion;
  a plain lerp can hit the zero quaternion.
- Slides store their own `end_state`. In slides mode, `draw_frame` skips
  drawing while `timeline.is_live`.

## Mobjects, geometry, text
- Typst is heavily prefered over LaTeX. Use it unless explicitly requested or required.
- `_engine/geometry.py` fast paths return `None` to fall back to Python; keep
  input dtype behaviour.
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
- `try_lower_function` probes programs and returns `None` to keep the Python
  callback. `phanim-expr` keeps NumPy semantics (floored `%`, operand-returning
  `and`/`or`, NaN-propagating min/max), implemented separately in the general
  and flat evaluators: change both.
- Wrap segment-by-segment appends in `VMobject.deferred_refresh()`, and leave
  it before reading subpath ranges. Infinite `TracedPath` re-solves only its
  tail; keep two anchors of left context.
- SVG caches are LRU-bounded: use `_cache_get`/`_cache_set`.
- The Rust importer rounds path points through float32, except for Typst.
  `Typst` scales stroke widths with its points, and its `color=None` keeps
  Typst fills. Keep `_document` (`typst_mobject.py`) and
  `typst_document_source` (Rust) in step; keep bundled fonts unmodified (OFL).
- `Text` scales `font_size` against the font it draws with; `Tex` being
  slightly taller is the fonts' metrics, not a bug.

## Rendering

- Shaders own shared constants: `MAX_STEPS` (`stroke.wgsl`), `COLORMAP_STOPS`
  (`finalize_color.wgsl`). Texture kinds are defined only in `resources.rs`
  `TEXTURE_KINDS`.
- Merged draw runs regroup only on a stale bundle, a changed uniform version or
  an invalidated draw; anything `can_follow` compares must trigger one.
- Strokes test depth (`LessEqual`) but write none, so they do not occlude later
  draws; `stroke.wgsl` moves non-flat corners onto the fill's plane.
- Do not widen bloom by spacing taps apart (banding). Its bright pass uses the
  brightest channel, not luminance.
- GI (SSGI/SSAO) uses stencil bit `GI_MASK_BIT` as every stencil reference:
  PBR surfaces set it, other draws zero it, winding uses the low 7 bits, and
  `GI_MASK_CLEAR` stops hidden fills erasing it. Fixed-in-frame 2D overlays
  write no depth. GI runs before `Bloom`. Keep `gi_common.wgsl` in step with
  `project_point.wgsl`.
- HDR (`Camera.enable_hdr`) tone maps only PBR pixels, in the display pass;
  fixed vector overlays draw after it, and there is no render bundle. Do not
  tone map in the material, keep LDR order and formats unchanged, and clamp
  wherever code assumes values <= 1.
- Raster shadows (`Camera.enable_shadows`) come from the key light only. The
  pass is skipped while its signature (casters, resolution, `shadow_key`) is
  unchanged, but must still clear the map when casters disappear. The depth
  pipeline binds only group 0 binding 0.
- `FRAME_UNIFORM_SIZE` must match `FRAME_DTYPE.itemsize`.

## PBR, glTF, ray tracing

- PBR is opt-in via `pbr_params.w`. A shader with its own `uniform_dtype` must
  build on `COMMON_UNIFORMS`; adding a common field shifts later offsets, so
  update `shader.rs`'s layout test. Shaders including `finalize_color.wgsl`
  must not also include `pbr.wgsl`. Vector fill/stroke stay legacy-lit.
- Change the BRDF only in `pbr_brdf_terms` / `pbr_light_sum`.
- `PBRGroup` keeps per-member binding stacks (not snapshotted; uniforms are),
  follows inner tree changes, and yields to `set_pbr_material` overrides. RT
  settings bind separately (`_rt_stack`), and a member's explicit RT fields win
  field by field. Never share stacks between mobjects.
- `set_pbr` RT, optics and sample arguments do not enable PBR on their own.
- glTF: Rust stays Y-up, the Python wrapper rotates to Z-up. Only base color
  and emissive are sRGB. BLEND is drawn opaque (no sorting yet). One UV set and
  one wrap mode per material; glTF filters and tangents are ignored.
  `_keeps_pbr_material` makes `PBRGroup` keep the model's materials.
- Ray query is enabled only if the adapter reports it (the one `unsafe` call);
  `ray_tracing_supported` reflects the device, which may be the window's.
- RT covers depth-tested, non-fixed PBR surfaces (transparent included) under
  the nearest RT-enabled `PBRGroup`. wgpu 31 cannot refit a BLAS, and a changed
  BLAS forces a TLAS rebuild. Budget: 2M triangles / 128 MB.
- `pbr_rt.wgsl` is a material variant with bind group 3, spliced into
  `pbr.wgsl` at marker comments; keep its declarations out of the shadow module.
  No render bundles while RT is active. Guard storage lookups with
  `arrayLength`; sample the hit atlas with explicit level 0.
- Shadow/AO/alpha rays attenuate by transmittance. `pbr_rt_trace_path` handles
  nested media with interface and bounce caps. Dispersion, gratings and thin
  films apply to the primary hit only; hits see ordinary materials. Live
  preview (`frame.light_radii.w`) lowers sample, band, order and bounce caps.
- Spectral refraction weights bands photopically times a white-balanced tint.
  Do not integrate RGB bands through XYZ (neon, pink results).
- `RtDenoise` is inserted automatically first in the effect list on RT frames
  and stripped otherwise; an explicit one only configures or disables it.
- `make_goldens` hides its argv while importing `phanimlib`, which parses
  `sys.argv`. `RayTracingGolden` needs ray-query hardware.
