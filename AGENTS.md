# AGENTS.md
Notes for a new chat that works on this repository. Read this file first, then
`STRUCTURE.md` for the file-by-file map (might be updated, take with a gain of salt).

## What this project is

`phanim` is a fork of Grant Sanderson's ManimGL (3b1b/manim). It adds features that improve the 3D and physics animation experience and visuals, including a timeline, hot reload, audio sync, zones, styles and themes with shaders, a skybox,
post-processing, and Typst text.

The most important differences are the timeline and the modified lighting pipeline.
These are the biggest features and therefore the most prone to have bugs caused by them.

Three names are easy to mix up:

| Thing | Value |
| --- | --- |
| Repository and project | `phanim` |
| Import name (the package) | `phanimlib` |
| Name on PyPI (the distribution) | `phanimgl` |
| Commands | `phanim`, `phanim-render` |

`phanimgl` is used because `phanim` on PyPI already belongs to another person.

## CORE PRINCIPLES
- This project should serve as an EASY to use and FAST (as in low time to develop animations!!) way to make 3D cinematic-looking physics animations. Therefore, APIs should be simple to write and read, but they should be optionally deep and customizable. Low skill floor, high skill ceiling.
- Users should be able to develop their own styles of video, hence, the library should be expandable.
- It should be easy to prototype: hot reload as fast as humanly possible. Everything as close to realtime as possible.
- It should allow for making *cohesive* and *rich* animations, not generic or repetetive ones. This should be a tool for people wanting to teach hard concepts in a visual manner, rather than a tool to make viral instagram reels.
- The project should be thought of as a game engine. 

## Environment

- Python 3.12 or newer. `.python-version` says `3.12` and `requires-python` is
  `>=3.12`.
- The package manager is `uv`. The machine is Windows, and terminal commands
  run in Git Bash.
- Bare `python` and `python3` are the Microsoft Store stub, so they fail. Use
  `uv run python`, `uv run phanim`, or `.venv/Scripts/python.exe`.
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
- `uv run` changes whenever `pyproject.toml` or `uv.lock` changes. After you
  edit either file, commit `uv.lock` too. CI runs `uv lock --check`.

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

The tests use `unittest`, not `pytest`. There is no pytest config and no dev
dependency group. `.github/workflows/build.yml` runs Rust checks, the CPU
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

Do not release and publish anything unless explictly requested.
Also, do not make git commits, unless explicitly requested. 
It is expected that the user will do these procedures manually.

In case of a EXPLICIT REQUEST to release or publish:

```sh
uv version --bump alpha    # 0.1.0a3 -> 0.1.0a4
uv lock
```

Then commit, and publish a GitHub Release with the tag equal to the version
(`0.1.0a3`, no `v` prefix). `.github/workflows/publish.yml` runs on a
published release only. A tag push alone starts nothing.

- The workflow builds per-interpreter wheels for CPython 3.12-3.14 on
  Windows/macOS/Linux plus an sdist, then uploads with `uv publish`.
- It uses PyPI trusted publishing. There is no token and no secret. The
  publisher on PyPI must name owner `jxqu3`, repository `phanim`, workflow
  `publish.yml`, environment `pypi`.
- Do not add a `License ::` classifier. `license = "MIT"` plus that classifier
  makes the build fail on setuptools 77 and newer.
- PyPI never replaces a file. Every upload needs a higher version. A failed
  run can be re-run for the same version, if no file reached PyPI.
- A `missing credentials` error after a trusted publishing error means the
  first error is the real one.
- On PyPI today: `0.1.0a1`, `0.1.0a3`. PyPI `phanim` is someone else's project.
- Tags made through the GitHub release page are not in a local clone until you
  run `git fetch --tags`.

## Names that must not be renamed

These still say `manim` on purpose. A rename breaks the code or the docs:

- `manim_config` and `get_manim_dir()`
- the cache directories `manim` and `manim_downloads`
- the `manimgl_assets` CDN URLs in `docs/source/conf.py`
- the upstream links in `README.md` and `USAGE.md` that point to 3b1b

## Documentation

`docs/` is a hand-written Sphinx project. It uses no autodoc, so it needs no
runtime dependencies.

```sh
pip install -r docs/requirements.txt
cd docs && make html
```

`make` needs a Unix shell; on Windows use `docs/make.bat` in cmd, or run
`sphinx-build -b html docs/source docs/build/html`. The deploy step uses the
`DOC_DEPLOY_TOKEN` secret, and `docs.yml` runs only when `docs/**` changes.

## Work rules

- Do not commit, tag, push or publish unless the user asks.
- `dist/`, `build/`, `videos/` and `latex_cache/` are build output. Leave them
  out of commits.
- Match the style of the nearest code. Keep new behaviour beside the closest
  existing feature.
- When a there's a big feature or process involved, write a detailed step by step plan in PLAN.md, and ask the user to revise it and confirm.
- Update the status at the top of `PLAN.md` after every phase gate.

# After doing a change

If a new feature is implemented, document superficial instructions for its usage in USAGE.md. Only if asked to, make a showcase scene in example_scenes/.
Changes to the project structure should also introduce an update to STRUCTURE.md
When new behaviour that is important to keep in mind for future changes is introduced, add it to the next section

# Behavioural notes and side effects

- Phase 5 window host: `phanim-window` keeps pure logic in `math.rs`, `model.rs`
  and `input.rs`; `presenter.rs` owns the surface and `present.wgsl` pass;
  `host.rs` runs winit on a dedicated Windows any-thread event loop and exposes
  a manual `poll_events` queue plus synchronous RGBA presentation commands.
  Non-Windows builds return a clear error and need a main-thread winit pump;
  Windows is the supported preview platform after the phase 5 checklist.
  `phanimlib/window.py` always uses `_phanim.RustWindow`; the legacy public
  `Window` methods stay as compatibility shims, and `Camera` sends finished RGBA
  bytes through `Window._show_rgba`. The old GLFW/rendercanvas path and the
  Python `wgpu` dependency are removed. The swapchain size follows the window's
  physical inner size (`Resized` and `ScaleFactorChanged`); presenting a frame
  never resizes the swapchain, and `present.wgsl` scales the frame texture to
  the surface. Pointer coordinate conversion returns the origin while the
  logical window size has a zero dimension (for example, when minimized). With the default `monitor_index: 0`,
  the window picks the monitor under the mouse cursor and falls back to the
  primary monitor; it is centered on that monitor in physical pixels. Wheel
  events use the old canvas sign convention (positive `dy` scrolls down), and
  `d`-drag is FPS mouse-look: moving right turns the view right (theta
  decreases) and moving up looks up (phi increases). The Windows taskbar
  shows the Python process icon because the Rust window runs inside
  `python.exe`; `engine_info()` and the startup banner report `window=rust`.
- Phase 6 legacy cleanup: Python fallback engines and dependencies are gone.
  `renderer/gpu.py`, `renderer/renderer.py`, `renderer/material.py`,
  `renderer/pipeline.py` and `renderer/shared_buffer.py` were deleted; the
  drawing/texture modules keep only descriptor classes, and `postprocess.py`
  keeps effect settings/timeline state with GPU passes in Rust. `Camera` owns a
  lightweight CPU `_FrameState` instead of a Python GPU device. Snapshot,
  FieldLines (affine systems), ImplicitSurface marching cubes, and Typst/SVG
  import have only their Rust paths. `wgpu`, `rendercanvas`, `svgelements` and
  the Python `typst` package are removed from `pyproject.toml`/`uv.lock`.
  `PHANIM_ENGINE` is ignored; `engine_info()` is diagnostic. Phase 6 step 2
  adds `phanim-core::storage::MobjectStore` (bound in
  `crates/phanim-python/src/storage.rs`): each `Mobject` handle owns its
  canonical `data`/`uniforms` byte buffers, dtype descriptors, versions,
  z_index and tree links (`submobjects`, `parents`, family cache).
  `phanimlib/_engine/storage.py` installs NumPy views over the Rust buffers; a
  `_RustBufferOwner` keeps an old allocation alive while a field view escapes,
  and resized buffers stay until their owner is released. `StructuredArray`
  reads/writes the shared views, delegates version updates and resize modes to
  Rust, and copies into a fresh buffer on `copy()`; `submobjects`/`parents`
  are list-compatible `_TreeProxy` instances backed by Rust, and `Mobject.family`
  is a read-only-style property computed from the Rust family cache. Snapshot
  shells still use read-only `SnapshotArray` proxies; their handles own tree
  links but no live field buffers. `Mobject.become`, renderer draw packets and
  timeline restore all operate on the same storage. Renderer packets pass the
  mobject handle for changed data/uniforms, and the Rust renderer reads bytes
  from the store; the Python display-list cache is keyed on the Rust tree
  revision (`storage_tree_revision`), bumped on tree changes and
  `note_changed_family`. Strong Python child/parent references live on each mobject's
  `submobjects` and `parents` `_TreeProxy` objects, not in module-level maps, so
  unreachable trees are ordinary Python cycles that cyclic GC collects. Rust
  owns link order; single-item proxy mutations call the incremental Rust link
  functions and refresh only the changed neighbor, while membership checks use
  the proxy references. Handle finalizers detach only the removed handle's
  direct links and release its buffers when the tree is collected. `family` changing from an instance attribute to a property
  and tree proxies not being exact `list` instances are the only public-shape
  adjustments and are listed in `USAGE.md`.

- Phase 4 timeline snapshots: `phanim-core::snapshot::SnapshotStore` interns
  `data`/`uniforms` byte buffers by content, keeps an `Arc` canonical copy and
  reference-counts it per snapshot; releasing a `SceneState` releases its
  snapshot. `_engine/snapshot.py` builds lightweight metadata shells without
  engine handles or tree links, using plain `submobjects`/`parents` lists and a
  cached family order, plus read-only `SnapshotArray` proxies; unchanged
  subtrees and buffers are reused at subobject level, so a moving parent does
  not copy its static children's arrays. `_build_shell_tree` pairs children by
  index (no proxy `.index()`), and shell attribute checks use a per-class
  cached layout. `Mobject.become` detects snapshot proxies and copies bytes directly
  into the live array (falling back to `set_data`/`set_uniforms` when the
  layout differs). `Mobject.looks_identical` compares proxies with the Rust
  store. Types declare snapshot behavior through `_snapshot_native_shell`,
  `_snapshot_extra_equal` and `_snapshot_finish_shell`; custom subclasses that
  override `copy` or `looks_identical` fall back to the generic Python copy
  hook. `Mobject.become` also restores extra ndarray/scalar attributes and
  `looks_identical` compares them, so custom subclass fields survive timeline
  seeks. Internal updater/animation flags (`_has_updaters_in_family`,
  `_has_time_based_updaters_in_family`, `updating_suspended`, `_is_animating`,
  `skip_box_interpolation`) are excluded from that comparison to match the
  reference dedup rules. Scene internals are split into controllers in
  `phanimlib/scene/controllers.py`; `Scene` methods stay as public delegates.
- Snapshot shells carry `_snapshot_source`, a weak reference to the live node
  they were taken from. `_subtree_can_reuse` only reuses a shell for that same
  live node, and `Mobject.become` (with `restore_scene` reordering before
  `_trim_submobjects_to_match`) puts children back in the shell's order by
  matching that identity, so a tree reordered by `reverse`, `sort` or
  `shuffle` seeks back to the right child's data. Shell copies keep the
  reference; a plain copy has none and keeps positional matching. Do not
  replace the weak reference with a reused handle or index.
- `Matrix` keeps `mob_matrix`, `rows`, `columns`, `brackets`, `elements` and
  `ellipses` as parallel containers over the same family. `Matrix.copy`
  rebuilds them as live groups, and `_snapshot_finish_shell` rebuilds them as
  plain lists of shell mobjects (never live ones). Any new container attribute
  has to be remapped in both places.
- Phase 2D geometry fast paths live in `Mobject._apply_affine_points`,
  `VMobject.rotate`/`set_points_as_corners`, `StructuredArray.interpolate`,
  `iterables.resize_with_interpolation` and `ColoredPencilStyle._make_hatches`.
  They call `_engine/geometry.py` only when `core_enabled()` is true and return
  `None` to keep the Python reference path otherwise. `looks_identical` uses
  the Rust f32 array equality helper; bounds and transforms keep input dtype
  behavior (float32 mobject data is converted through float64 for transforms
  and cast back).
- `ImplicitSurface` is a `Surface` whose shader resolution stays `(0, 0)`. That is
  the triangle-list mode of `surface_mesh.wgsl`: each record is one triangle
  corner and `verts_per_record = 1`. Its own sampling grid lives in
  `grid_resolution`, not in `uniforms["resolution"]`. Do not set the uniform to
  the sampling resolution or the shader will read the triangle data as a grid.
- Extracted implicit meshes are kept in a class-level bounded cache on
  `ImplicitSurface`, keyed by a hash of the sampled field and the sampling box.
  Anything that changes the extraction inputs must be included in `_mesh_key`.
- Style modifiers remember the targets they were applied to in `_targets`, a
  weak dictionary. `set_params` updates shader style uniforms in place and
  rebuilds geometry style decorations. Decorations added by a geometry style
  must be marked with `_mark_decoration` (or carry `_style_modifier_ref`) so a
  refresh removes only its own children and does not duplicate them. Style
  signatures ignore underscore attributes. Each `ShaderStyle` on one mobject gets
  its own four-float uniform slot: slot 0 is `style_params`, further slots are
  rows of `style_params_extra` (see `STYLE_PARAM_SLOTS`). The style rewrites its
  snippet's `mob.style_params` to the slot it claimed. Two shader styles cannot
  share one shader target and stage on the same mobject; applying a second one
  raises `ValueError`. Slot ownership is kept in `_shader_style_slots` and
  `_shader_style_owners` and is copied by `Mobject.copy` and `become`.
- Unique (`unique:` prefixed) textures are evicted by the Rust renderer when absent
  from a frame. `render_frame` returns the evicted keys, its draw states drop matching
  texture bind-group signatures, and `RustEngineRenderer.draw` removes them from
  `_textures_sent` so a re-shown mobject uploads its pixels again instead of binding a
  blank texture.
- `VideoSource._sources` is a weak-value cache keyed by path. A source closes its
  `av` container when no mobject holds it; `RustEngineRenderer.drop_images()`
  calls `VideoSource.clear()` with the texture caches so scene reload releases
  open files.
- Post-processing settings are not mobjects, so `SceneState.effect_states`
  saves them separately through each effect's `_timeline_state()` and
  `_restore_timeline_state(state)`. New effects with animatable settings must
  implement both methods or timeline seeking will not restore them. Style
  settings need no extra snapshot because they live in mobject uniforms and
  data, which `SceneState` already copies.
- `Scene.play_bg(...)` starts background animations and returns at once. They
  advance only inside `play`, `wait`, and `update_frame` through
  `_progress_background_animations(dt)`, so any new frame loop must call it too.
  `Scene.run()` calls `_finish_background_animations()` before
  `timeline.finish_recording()`, so an animation still active when `construct`
  ends jumps to its final state. Timeline seeking relies on per-frame mobject
  snapshots, not on animation timers.
- Rust import compiles Typst documents in `phanim-import` with a 256-entry LRU
  cache, runs LaTeX/dvisvgm through `std::process`, and parses SVG into
  structured records. The Rust SVG raw path cache is keyed by the path string
  and approximation mode; the default full cubic approximation matches the
  removed Python path reader, while `use_simple_quadratic_approx` (used by Pango
  `Text`) uses the single-quad approximation per cubic. Generic SVG/Tex/Text
  paths round the previous cubic point through float32 because VMobject data is
  stored in float32; Typst passes `vmobject_f32_points=False` and keeps float64
  coordinates. `SVGMobject`, `Typst`, `Typst`'s `_typst_layout` and
  `typst_file_writing.typst_to_svg` call the Rust importer directly; there is no
  `svgelements` or Python `typst` package path anymore. `_from_points` bypasses
  the subclass `path_obj` path during initialization.
- Typst layout is cached in `_typst_layout(text, preamble)` as simplified SVG.
  `Typst` defaults `color` to `None`, so `#text(fill: ...)` in the Typst source
  is kept; an explicit `color` or `fill_color` overrides every fill. The SVG
  simplifier registers the default SVG namespace so it does not emit `ns0:`
  tags. `Typst` keeps geometry in Typst units (`height = None`) and scales by
  `font_size` against the cached `"0"` reference height. Typst passes its
  simplified SVG to `SVGMobject.mobjects_from_svg_string` and the Rust record
  importer; the old Python fast SVG reader was removed. `timeline.suspend_audio()`
  and `timeline.resume_audio()` are the public hooks
  `suspend_preview_audio_during_typst_work` uses. `Typst` scales stroke widths
  by the same factor as its points after import, because stroke widths do not
  follow `Mobject.scale`; without that a Typst fraction bar keeps its raw SVG
  stroke and renders as a slab.
- `FieldLines` caches an affine coordinate mapping when the coordinate system is linear (`_affine_mapping`); tracing requires that affine mapping and uses the Rust solver through `_engine/field_lines.py`. The Python integrator was removed in phase 6. Integration keeps only active rows, reuses RK4 workspace buffers, and batches forward and backward directions together. Compiled field functions lower through `phanim-expr` and run the flat-bytecode fast evaluator in parallel across seed chunks with rayon; Python callbacks use the sequential Rust solver with a Python callback. Parallel tracing chunks rows with `n.div_ceil(threads).max(4)` and must stay bit-identical to sequential tracing. `quality` is resolved at construction: `"auto"` picks `"fast"` only when `manim_config.run.current_scene` has a window and `file_writer.write_to_movie` is false; headless and movie renders stay `"accurate"`. The accurate solver path must stay unchanged. The fast solver is adaptive RK4: max step 0.3, min step 0.01, initial step 0.1, target turn 8 degrees, max turn 40 degrees, and a length budget of `step_size * max_steps` capped by `max_length`. At a turn over 40 degrees it halves the step and retries until min step instead of stopping at the first sharp turn; it only stops at min step or the step limit. `integrate(step)` stays fixed-step; `line_paths()` uses the selected solver.
  `batched=True` is the default: one line `VMobject` holds all curves as null-curve-separated subpaths with `subpath_range` per row, and one arrow `VMobject` holds every arrowhead with per-point `stroke_rgba` fill; `batched=False` keeps one fixed slot per seed (`2 * max_points_per_line - 1` points). `lines` and `arrows` remain `VGroup`s in both modes. Refresh uses one fused Rust FFI call (`refresh_batched_compiled` / `refresh_compiled` for lowered fields, `refresh_batched_callback` / `refresh_callback` for callbacks) for field scaling, tracing, bidirectional merge, decimation, smoothing, coloring, arrow sampling and buffer writes into storage bytes with version bumps. Decimation keeps `max_points_per_line` anchors; smoothing uses tangent-intersection quadratic handles clamped to each segment length (no overshoot); arrows sample the same drawn quadratic chain. Arrow spacing starts at `0.5 * spacing` plus a per-slot golden-ratio phase within another `0.5 * spacing`, so lines that begin at the same point do not pile arrows into overlapping rings. The batched arrow buffer grows when full and never shrinks; extra arrows are hidden with zero fill alpha. In unbatched mode hidden line slots have zero stroke alpha and collapsed points and are not rewritten while hidden. Arrow fill colors travel in per-point `stroke_rgba` (`_ARROW_FILL_SHADER` replaces `fill_color_at(point)`), so visible arrows share `fill_rgba = [1,1,1,1]` and `fill_group = self.arrows`. Magnitude colors use a cached colormap; auto `magnitude_range` and `min_magnitude` are recomputed on refresh to match a fresh build. `refresh()` assumes fixed seeds, point count, arrow options and style; a changed fixed option triggers a full `draw_lines()` rebuild. Timeline restore can trim or extend the unbatched arrow pool, so `refresh()` syncs `_arrow_slots` and its visibility list before writing. Python still sets the lazy `refresh_unit_normal` flag on updated line mobjects. `_TreeProxy.__getitem__` resolves only the requested handle(s) instead of scanning all objects.
- `try_lower_function` probes a lowered program before accepting it: vector fields are evaluated on 3-row coordinate matrices of 2, 3 and 4 columns (accepted if any of them runs), grid programs on three equal-length vectors. A program that only parses but cannot run for those shapes returns `None`, so the caller keeps the Python callback. The `phanim-expr` general evaluator supports `Columns` in the element-wise binary/unary/boolean/where/call paths (scalar broadcast, and matching shapes between column matrices); the flat fast path still declines column operands and the general evaluator runs instead.
- The lowered evaluator must keep Python/NumPy semantics rather than Rust's: `%` is floored modulo (the remainder takes the divisor's sign), `and`/`or` return an operand instead of a boolean, and `minimum`/`maximum` propagate NaN. The general evaluator and the flat fast path implement each of these separately, so a change to one needs the same change in the other.
- Zones and subzones live in `Zone.subzones`. A `Subzone` is a `Zone` with `parent`, `scale` and `view_height`. `add_subzone(scale, offset)` places its origin at the parent origin plus `offset` and stores `view_height = parent.view_height / scale`, so nested subzones multiply their scale. `go_to_subzone` moves the camera to the subzone center and uses that stored height; it uses the same direction alignment as `camera_face`, with `OUT` as the default viewing direction. `add_zone` and `go_to_zone` also default to viewing from `OUT`. `Subzone.add` (and `play` when it adopts new targets) scales each new child by `1 / total_scale`, where `total_scale` is the product of the subzone's scale and its parent subzones' scales, before shifting it by the subzone offset. `go_to_zone` restores the zone's saved `view_height`. Keep `Zone.subzones` shallow-copied in `Zone.copy` so timeline snapshots do not share the dictionary, and preserve `subzones` in `Zone.become`.
- `Scene.camera_follow(target, distance=..., run_time=..., animate=..., direction=...)` adds one updater on `self.frame`. That updater both eases the pose from a saved start frame to a saved end frame (using `scene.time - start_time` and `smooth`) and moves the frame center toward `target.get_center()` with the same eased alpha, so a moving target is tracked during the approach and never snaps at the end. It runs in `update_mobjects`, after background animations, and is a plain frame updater, so timeline snapshots record it and seeking restores it. The approach duration is advanced by a no-op `Animation` on the frame played with `run_time`. `distance` sets the end frame height to `2 * distance * tan(fovy / 2)` so the implied camera location is that far from the target. `camera_follow` returns a `CameraFollow` handle; `handle.stop()` or `Scene.stop_camera_follow()` removes the updater. Starting a new follow stops the previous one.
- `Planet` is a `Sphere` with `shader_file = "planet.wgsl"`. Its shader derives the local sphere direction from the surface grid indices (`mob.resolution`), not from world `point` or `normal`, so the procedural surface stays attached to the planet when the mobject is rotated or moved. It ignores scene lights and uses its own `sun_direction` uniform. Its extra uniforms live in `Planet.uniform_dtype`, so timeline snapshots restore them with the rest of the mobject uniforms. `Planet.animate` returns a `_PlanetAnimateBuilder`: chains of `set_*` calls build a `_PlanetUniformAnimation` that interpolates only the changed uniform fields (for example `seed` or the color vectors) and leaves points, other uniforms and other active animations alone; this lets a `play_bg` seed animation and foreground color animations run together. Any non-`set_*` method falls back to the standard `_AnimationBuilder`/`MoveToTarget` path.
- `Star` is a `Sphere` with `shader_file = "star.wgsl"` and the same local-direction-from-grid-indices trick as `Planet`. Its color comes from a blackbody approximation of `temperature` in the shader, blended with `forced_color` by `use_forced_color` (0 or 1), so temperature and forced-color animations stay visible and can blend. `Star.animate` uses the shared `_ParamAnimateBuilder`/`_ParamUniformAnimation` (same as `Planet`) so `set_*` chains only touch their own uniforms. Its extra uniforms live in `Star.uniform_dtype`.
- `Scene.camera_follow(...)` calls `stop_camera_follow()` first, so starting a follow on a new target automatically stops the previous follow. Tested in `tests/test_camera_follow.py`.
- `CameraFrame.interpolate` sign-aligns and slerps the `orientation` quaternion instead of the component-wise blend `Mobject.interpolate` gives every other uniform. Keep that override: a plain lerp takes the long way round and can pass through the zero quaternion, where `Rotation.from_quat` raises. Tested in `tests/test_camera_frame.py`.
- Slides live in `SceneTimeline.slides`. `Scene.add_slide(...)` marks a boundary
  before moving the camera to the given zone. Each `Slide` stores its own
  `end_state` snapshot, so still slides that share one scene time can be shown
  without extra timeline frames. `--slides` sets `Scene.slides_mode`; playback
  pauses at each slide's `end_time`, and slide keys use
  `SceneTimeline.show_slide`, `next_slide` and `previous_slide`. While
  `timeline.is_live` is true, slides mode skips preview drawing and pacing in
  `draw_frame`, so `construct()` records the timeline quickly and the preview
  enters presentation directly in `Scene.interact()`.
- The camera presents finished frames through the small `Presenter` protocol in
  `phanimlib/_presenter.py` (`show(FrameView)` and `get_size()`), which
  `Window` implements; `Window.show` forwards to `_show_rgba`. Camera code
  should depend on that protocol, not on the `Window` class.
- When a window exists, the renderer shares its GPU device:
  `RustRenderer(..., window)` calls `Renderer::with_device` with the window
  presenter's device/queue (the adapter's capabilities are reported, not the
  features the device requested), and `Camera._present_rust_frame` presents the
  renderer's output texture through `WindowHost::present_texture` instead of
  reading it back to the CPU. `Window.note_frame_presented` mirrors the
  bookkeeping of `_show_rgba`. The RGBA path stays as the fallback for a
  renderer without a shared window (headless, video, tests) or a destroyed
  window, and `get_frame_bytes` is still how frames reach files and tests.
- Stroke vertex counts and colormap stops are owned by the shaders: the Rust
  renderer reads `MAX_STEPS` from `stroke.wgsl`, and
  `shader_source.COLORMAP_STOPS` (aliased as `N_MANDELBROT_COLORS`) is read
  from the `COLORMAP_STOPS` declaration in `inserts/finalize_color.wgsl`.
  Change the WGSL declaration rather than a Python or Rust copy.
- Texture kind names, WGSL types and view dimensions are defined once in
  `crates/phanim-render/src/resources.rs` (`TEXTURE_KINDS`). Python builds
  `shader_source.TEXTURE_KINDS` from `_phanim.texture_kinds()` instead of
  keeping its own copy, so a new kind is added there once.
- Style modifiers identify themselves through `_identity()`, a tuple of their
  public attribute values frozen to stable hashable forms (ndarrays included),
  kept in `_applied_style_modifiers` lists on each mobject. `identity_attributes`
  can leave out an attribute which is not part of the identity.
- Preview HUD: the transport bar, FPS counter and debug panel are drawn by the
  Rust `InteractiveOverlay` in `phanim-window` with egui, not as scene
  mobjects. Before each capture, `Scene.draw_frame` pushes
  `SceneTimeline.overlay_state()` through `Window.set_overlay_state`. That
  state includes `ray_tracing`, which comes from
  `RustEngineRenderer.ray_tracing_active` (updated only after a successful
  `draw()` when any active draw uses an RT material); the F12 debug panel shows
  it as `on`/`off` so `ray_tracing="auto"` outcomes are visible. Widgets
  emit `OverlayAction`s (`toggle_play`, `rewind`, `seek`, `seek_released`) that
  return as window events and are applied by
  `SceneTimeline.handle_overlay_action`, so playback stays in Python. Pointer
  events the overlay wants are consumed by the host, and a `wake` event makes
  the scene draw a frame anyway. `F11` toggles the FPS counter, `F12` the debug
  panel, and `Tab` still toggles the transport through the timeline. The egui
  mesh renderer is custom (`overlay/renderer.rs`, `overlay/egui.wgsl`) because
  `egui-wgpu` tracks a different wgpu release; do not add `egui-wgpu` unless the
  workspace wgpu version matches. The first egui frame of a new `Area` is an
  invisible sizing pass, so a brand-new HUD element appears one present later.
- The camera frame follows the drawable's aspect: `Scene.on_resize` calls
  `Camera.resize_frame_shape(fixed_dimension=True, aspect_ratio=width / height)`
  and `Camera.__init__` does the same at startup when a window exists. The x
  entry of `frame_rescale_factors` is the frame width in canonical units
  (`2 * frame.get_scale() / frame.get_width()`), while y stays
  `2 / FRAME_HEIGHT`; `Window.pixel_coords_to_space_coords` maps pixels through
  `FRAME_HEIGHT * window aspect`. Do not reintroduce the fixed `FRAME_WIDTH`
  there, or a resized preview stretches and mouse picking drifts.
- Timeline restore rebuilds `Scene.zones` from the restored roots and prunes
  every restored `Zone.subzones` to entries that are themselves restored.
  `Zone.become` restores `subzones` from the snapshot, and
  `Zone._snapshot_extra_equal` compares them so a shell taken before a subzone
  existed is not reused. Any new zone state that lives outside `submobjects`
  has to be handled in all three places.
- Bloom's blur is a separable 17-tap Gaussian whose taps sit one source texel
  apart, with `sigma = 0.375 * radius` in texels. Do not widen the radius by
  spacing the taps further apart: skipped texels leave a comb that shows as a
  weave of bright and dark bands in the glow (`BloomTextGolden`). The bright
  pass thresholds on the brightest channel rather than luminance, so a
  saturated red or blue blooms as strongly as white.
- SSGI/SSAO are opt-in post-processing effects in `phanimlib/renderer/postprocess.py`
  (`SSGI`, `SSAO`, shared `_ScreenSpaceGIEffect`). The Rust `PostProcessCache`
  owns their pipelines, half/full-resolution Rgba16Float trace+denoise targets,
  and a depth-resolve target for MSAA scenes. Depth is sampled through
  `RenderTargets.depth_sample_view` (depth-only aspect); the main depth texture
  carries `TEXTURE_BINDING`. The shared `postprocess/gi_common.wgsl` helpers
  mirror `project_point.wgsl`'s projection and are injected by the Rust loader
  (keep the two in step; a Rust test validates the assembled shaders). The
  trace uses stratified cosine-weighted directions on a golden-angle spiral
  rotated per pixel, jittered march steps, and a decorrelated hash plus
  `frame.time` as the seed (no temporal accumulation), then denoises with a
  3x3 bilateral blur weighted by distance off the centre's tangent plane
  (a raw depth test rejects every neighbour on a curved surface and leaves the
  grain). Composite uses normalized lit color as the albedo proxy; add a
  G-buffer before assuming true albedo. `sample_count` is capped at 64 and
  `denoise_steps` at 8.
- GI masking uses stencil bit `GI_MASK_BIT` (0x80). Every stencil state uses
  0x80 as its reference, so the scene pass sets one reference value and a
  render bundle stays valid on GI frames; the bundle is only invalidated when
  GI turns on or off, because the depth-tested `GI_MASK_CLEAR` fill pass is
  part of the batch list only on GI frames. PBR-eligible surfaces set the bit
  via `PipelineState::PBR_MASK`; non-PBR generic/surface draws and vector
  border/stroke passes clear it with a `Zero` pass op (a `Replace` would write
  the reference back); vector winding counts use only the low seven bits
  (`stencil_read_mask` 0x7F) and `WINDING_COVER` resets only those bits.
  Because the cover pass runs its zero op on depth failure too, a depth-hidden
  vector fill used to erase the mask of the surface behind it; when GI is
  active, the renderer adds a depth-tested `GI_MASK_CLEAR` fill pass so only
  visible fills clear it. The composite pipeline
  (`PipelineState::GI_COMPOSITE`) stencil-tests the bit and runs at the target
  MSAA sample count into the scene MSAA view (resolving to the effect output)
  or directly into the single-sample output. The MSAA depth resolve reads the
  nearest of all MSAA samples, not sample 0. Fixed-in-frame 2D overlays
  (vector/generic draws) are drawn with depth writes disabled, so a HUD
  element at the frame plane cannot block GI rays or hide later world draws;
  fixed Surfaces keep their depth for self-occlusion.
- GI effects are always reordered before the first `Bloom` in
  `RustEngineRenderer._effects()`; timeline snapshots capture their settings
  through `_timeline_state`. `EffectDesc::Gi` carries SSGI/SSAO
  parameters over the existing tuple effect FFI; existing effects keep their
  single/composite layouts and render exactly as before when GI is off.
- `Circle` keeps red as the stroke of a bare `Circle()`, but an explicit
  `color=` now wins over that default; `stroke_color=` still wins over both.
- Default typography is bundled in `phanimlib/fonts/` under the SIL OFL:
  Fira Sans for text and Fira Math. Typst receives them through
  `phanim-import`'s `FontStore` (embedded with `include_bytes!` from the
  workspace), Pango through `_register_bundled_fonts()`, and LaTeX through the
  `neon` template (xelatex + fontspec/unicode-math) whose `{PHANIM_FONT_DIR}`
  placeholder is filled by `tex_file_writing.latex_to_svg`. Keep `_document` in
  `typst_mobject.py` and `typst_document_source` in Rust in step, and keep the
  font files unmodified so the OFL reserved names still apply.
- `TracedPath` records anchors at most once per `time_per_anchor` and, when
  `time_traced` is infinite, appends only the tail: it re-solves a
  `smoothing_window` slice and appends one curve instead of calling
  `set_points_smoothly` over the whole history. A finite trace rebuilds only
  its time-bounded window. Keep the window wide enough that every re-solved
  handle still has two anchors of left context.
- `SVG_HASH_TO_MOB_MAP`, `PATH_TO_POINTS` and `RAW_PATH_TO_POINTS` are
  LRU-bounded `OrderedDict`s (`SVG_CACHE_LIMIT`) accessed through `_cache_get` /
  `_cache_set`. They are content-keyed and stay across hot reloads; an edited
  SVG just misses to a new key. `clear_svg_caches()` remains for tests and
  benchmarks. Do not insert into them directly, which would bypass the bound.
- `VMobject.deferred_refresh()` batches point appends: `triggers_refresh`
  skips its range/unit-normal update while `_refresh_deferred` is set, and the
  scope updates once on exit. Leave the scope before anything reads subpath
  ranges (`reverse_points`, `make_smooth`, `get_subpaths`), and use it for any
  loop that appends a path segment by segment.
- Timeline snapshots are kept alive by `_SnapshotLease` objects shared between
  a `SceneState` and every shell array made from its snapshot. A snapshot is
  released when the last of those is collected, so `SceneState.release()` only
  drops the state's own reference: never run the lease finalizer by hand while
  arrays can still read the blobs.
- `FieldLines` rejects coordinate systems whose mapping is not affine in
  `__init__`, so `_affine_mapping` is always set afterwards. Do not add branches
  for a missing mapping; a non-affine system needs a real tracing fallback
  first.
- `Mobject.replace_submobject` assigns through `submobjects` and lets the
  engine's `replace_child` move both links. Removing the old parent link first
  drops the child from the parent's list and shifts the index, which broke
  replacing the last submobject in `Tex.make_number_changeable`.
- `Text` calibrates `font_size` against the font it actually draws with
  (`get_text_mob_scale_factor(font)`), not Pango's default. A single shared
  factor made Text 25-35% larger than Typst and LaTeX at the same `font_size`.
  The math font's digit is about 3% taller than the text font's, so `MathTypst`/
  `Tex` remain slightly taller than `Text` for the same size; that is the fonts'
  own metric difference, not a scaling bug.
- `NeonTheme` (in `style.py`) wraps `NeonStyle`: it sets stroke width 2
  wherever stroke opacity is nonzero and fill opacity 0.5 on closed paths,
  which covers polygons, circles and text glyphs. The fill test checks that
  *every* subpath is closed, not just the first: a FieldLines mobject holds
  many separate curves, and `is_closed` on the first one alone painted big
  grey wedges through the field. Open curves stay unfilled.
- Depth-tested vector strokes are made consistent with their fill in the Rust
  renderer. A non-flat stroke is a camera-facing ribbon whose corners all sit
  at the curve's depth, while a planar fill slopes in depth, so the two used to
  fight in the depth buffer. `stroke.wgsl` now slides each non-flat corner
  along the camera ray onto the plane through the curve point with
  `mob.unit_normal`, keeping its screen position but taking the surface's
  depth (the crossing is clamped near one ray length, and fades back to the
  ribbon position as the plane turns edge on). Depth-tested
  passes compare with `LessEqual`, and the stroke pass
  (`PipelineState::STROKE` in `phanim-render`) tests depth but writes none,
  with a small bias: its joint fans, miters and AA fringes overlap each other,
  and any depth write made them reject one another and eat holes out of the
  stroke. The cost is that a stroke no longer occludes geometry drawn after
  it (a fill still does); `VMobject.apply_depth_test` therefore leaves
  `anti_alias_width` alone unless one is passed.
- PBR is opt-in through `mob.pbr_params.w` (`0` keeps the legacy lighting,
  `1` selects the PBR path). `pbr_params`, `pbr_emission` and `pbr_options`
  live in `COMMON_UNIFORMS`, because `finalize_color.wgsl` is shared by every
  lit shader and references them; a new shader with its own `uniform_dtype`
  must build it from `COMMON_UNIFORMS` too. `inserts/pbr.wgsl` is inserted once
  by `finalize_color.wgsl`; shaders which do their own lighting instead
  (`planet.wgsl`, `star.wgsl`) include it directly and must not also include
  `finalize_color.wgsl`. Surfaces defer PBR lighting to the fragment stage
  through `surface_vertex_color`, while the legacy path stays per vertex;
  `fill.wgsl`/`stroke.wgsl` never set the PBR model and keep their exact old
  path. The Rust shader-layout test in `phanim-render/src/shader.rs` hardcodes
  uniform offsets, so adding a common uniform means updating it.
  `pbr_brdf_terms` is the one direct-light BRDF (diffuse and specular), wrapped
  by `pbr_direct_light`, `pbr_direct_light_coated` and
  `pbr_directional_light`; `pbr_light_sum` is the one three-light sum, with
  per-light visibility and coating arguments, shared by `pbr_lighting_ex`,
  `pbr_rt_shade_hit` and `pbr_rt_lighting_ex`. Change the BRDF there, not in
  the callers.
  `PBRGroup` stores the group fallback as `default_material` (the old `material`
  name was removed) and applies it to eligible family members and keeps a
  per-member binding stack (`_pbr_stack`, with the pre-PBR uniforms and the
  original `rgba` and `pbr_transmission` in `_pbr_original`);
  a member's own material
  (`set_pbr_material`, tracked by `_pbr_override`, saves its pre-override
  state in `_pbr_override_original` so clearing it without a group restores the
  legacy path) wins. `_pbr_stack`, `_pbr_original`, `_pbr_override_original`
  and `_pbr_syncing` are in `_SNAPSHOT_SKIP_ATTRS`: uniform values are what
  timeline snapshots restore, and the stack is refreshed on the next group
  mutation. `_pbr_override` is deleted (not set False) when dropped, and
  `become` deletes it (and `_pbr_override_original`) when the snapshot lacks
  it. `_refresh_pbr_member` restores the saved `rgba` before applying the next
  material and when the stack empties, so `base_color` unwinds correctly.
  `PBRGroup._sync` re-adds already-bound members to `_bound` (needed after
  `copy(deep=True)` and `become`). Membership also follows inner tree changes:
  `note_changed_family` calls `PBRGroup._sync` unless the group itself is
  mid-add/remove (`_pbr_syncing`), so adding or removing descendants inside an
  already-contained child binds/unbinds them. `PBRGroup.add`/`insert`/`replace`
  bind only their new members to stay linear. `set_pbr` skips fixed-in-frame
  mobjects in the family.
  `fill.wgsl` and `stroke.wgsl` call `add_light(apply_color_function(...))`
  directly, so vector paths keep the legacy lighting even if `set_pbr` set
  `pbr_params.w`; `pbr_lighting` normalizes the interpolated normal.
  `surface.wgsl` and `textured_surface.wgsl` flip the normal on back-facing
  fragments (`@builtin(front_facing)`), so an opaque surface seen from behind
  is lit only from its own side and does not show shadows cast on the far side
  (legacy and PBR alike).
  Copies start with an empty stack, so never share
  one between mobjects.
  `PBRGroup.ray_tracing_settings` is an optional `RayTracingSettings`
  (shadows/AO/reflections, seed and the three sample counts). RT binding is
  separate from material binding: `_rt_stack`/`_rt_bound` cover every
  ray-eligible member, including ones with a `set_pbr_material` override or
  `_keeps_pbr_material`, while `_pbr_stack`/`_bound` still skip overrides for
  the material. Group settings are the defaults; a member's own `set_pbr` RT
  fields are recorded in the `_rt_explicit` bitmask and win field by field,
  and `clear_ray_tracing_settings` drops them. `_rt_original` restores the
  pre-group RT state when the last RT group unbinds. `PBRGroup.set_pbr` routes
  RT keywords to `ray_tracing_settings` instead of marking members explicit.
  `_rt_stack`/`_rt_original` are in `_SNAPSHOT_SKIP_ATTRS`; `_rt_explicit` is a
  plain int so copy and snapshots keep it. `PBRMaterial` does not carry RT
  options. `_pbr_capture_state` also saves `pbr_options`, so removing a member
  or clearing an override restores the previous RT switches, not just the
  material and sample counts.
- Raster shadows (phase 3): `Camera.enable_shadows(resolution, softness)` turns
  them on; off by default. `Light` holds `shadow`, `shadow_angle` (cone
  half-angle in degrees), `shadow_distance`, `shadow_bias` and `shadow_target`,
  and only the key light casts (`camera._shadows_active()` is
  `shadows_enabled and key_light.shadow`). `lighting.shadow_view_projection`
  builds the column-vector matrix; `Camera.refresh_uniforms` uploads it as
  `shadow_view_proj` with `shadow_enabled`, `shadow_bias`, `shadow_softness`;
  `light_radii` (x/y/z = key/fill/rim `Light.radius` in scene units, w = 1
  while drawing live preview frames and 0 for recorded/output frames) is the
  last frame uniform; `FRAME_UNIFORM_SIZE` (320) must match
  `FRAME_DTYPE.itemsize`, checked by `_phanim.frame_uniform_size()`. `SurfaceDrawing.module_specs` adds a `shadow`
  module (`shadow_surface.wgsl`); `Material::build` compiles a depth-only
  `shadow_pipeline` using `shadow_frame_layout`, which has only group 0
  binding 0 so the shadow pass does not sample the map it is writing.
  `Renderer` owns the Depth32Float shadow map, comparison sampler and a 1x1
  dummy when disabled; frame group 0 has bindings 1 (comparison sampler) and 2
  (depth texture). `render_frame` runs the shadow pass before the main pass
  for opaque, depth-tested, non-fixed-in-frame surfaces (all SurfaceDrawing
  draws, PBR or not); the shadow shader discards fragments clipped by the
  mobject's clip planes (its depth-only pipeline has a fragment stage with no
  color targets for that), and the shadow pass skips surfaces with
  `depth_test=False`. The fixed-in-frame test reads the uniform field offset
  from the material's `uniform_layout`. The draw list is reused between frames
  (`Renderer.shadow_batches`) and the shadow pass is skipped when it is empty;
  there is no light-frustum culling. Shadow resolution is clamped to the
  device's `max_texture_dimension_2d`. `pbr_shadow` in `pbr.wgsl` offsets along
  the normal, uses taps one texel apart (spaced taps give a comb pattern) and
  softness 0 gives one tap; softness N gives a (2*N+1)x(2*N+1) kernel up to
  9x9. `pbr_lighting` multiplies only the key light by it and skips the lookup
  when the key light does not reach the point. `shadow_view_projection` uses a
  small near plane (`max(1e-5, far * 1e-4)`) so a close light does not clip
  surfaces out of the map. Timeline snapshots store the camera shadow settings
  and key light shadow fields in `SceneState.shadow_state` and restore them in
  `restore_scene`. `ShadowGolden` is the golden scene. The shadow pass is
  skipped while its signature is unchanged: a hash of the shadow-casting
  draws' ids, data/uniform versions and material keys, the shadow resolution
  and a `shadow_key` the camera computes from the shadow matrix and settings.
  Moving the camera alone therefore does not redraw the map or re-run the
  per-vertex opacity scan (`new_generation` resets the signature). The pass
  still runs, clearing the map, when nothing casts a shadow, and recreating the
  shadow texture resets the signature: otherwise a removed caster, or shadows
  turned off and on, keep the old map.
- glTF/GLB import (phase 4): `crates/phanim-import/src/gltf.rs` parses through
  the `gltf` crate (`import`, `names`, `utils`, `KHR_materials_emissive_strength`),
  returns encoded image bytes (no Rust image decoder) and caches parsed scenes
  by canonical path, length and modification time. The cache stays across hot
  reloads (an edited file changes its signature); `import_clear_gltf_cache()`
  remains for tests and explicit resets. Coordinates stay glTF Y-up in Rust; the Python
  wrapper accumulates node matrices (column-major) and rotates once into
  Phanim's Z-up frame (`(x, y, z) -> (x, -z, y)`) before `set_height(height)`
  and `center()`. `TriangleMeshSurface` is a resolution-zero triangle-list
  `Surface` with data fields `point`, `normal`, `im_coords`, `opacity`, `rgba`
  and uniforms `resolution`, `closed_axes`, `gltf_options` = `(double_sided,
  alpha_cutoff, normal_scale, occlusion_strength)`; its shader is
  `gltf_surface.wgsl`. The stored normal is read through the
  `///// INSERT TRIANGLE NORMAL OVERRIDE /////` marker in `surface_mesh.wgsl`
  only when the primitive has normals; otherwise the marker stays a comment and
  the cross-product normal is used. The shader always declares five textures
  (`BaseColorTexture`, `MetallicRoughnessTexture`, `NormalTexture`,
  `EmissiveTexture`, `OcclusionTexture`), with cached neutral one-pixel PNGs
  for missing slots and content-addressed image files for embedded or external
  images under `<cache>/gltf_images/`. `pbr_emission` holds the glTF
  emissive factor and strength, `pbr_params` the metallic/roughness factors;
  metallic-roughness is multiplied in G/B, occlusion scales ambient only through
  `pbr_lighting_ex`, and the tangent frame comes from screen-space derivatives.
  Base color and emissive textures are sRGB, so `gltf_surface.wgsl` decodes
  those two to linear; metallic-roughness, normal and occlusion stay linear.
  Base color alpha only decides a MASK discard: `TriangleMeshSurface` imports
  OPAQUE materials with alpha 1, and the drawn alpha is the mobject's opacity,
  because BLEND is not sorted yet. `COLOR_0` vertex colors are read as linear
  RGBA and multiplied per vertex into the base color in `TriangleMeshSurface`.
  A primitive carries one UV set: Rust reads the `texCoord` set its material's
  texture slots use (TEXCOORD_0 when there are no textures); slots with mixed
  sets log a warning and use the first set. Rust keeps glTF UVs as stored and
  Python uses them unchanged (glTF UVs tile outside 0..1 and must be sampled
  with the material's wrap mode).
  `TriangleMeshSurface._texture_wrap` encodes the used textures' sampler wrap
  as `"u,v"` (`clamp`, `repeat` or `mirror`), is sent with `texture_filter` in
  each draw packet, and selects a per-draw sampler cached by `filter|wrap` in
  `ResourceStore`. All five glTF slots share one sampler; a material mixing
  wrap modes warns and uses its first used texture's wrap. Other mobjects keep
  `clamp,clamp` by default. BLEND alpha is drawn opaque, glTF sampler
  magFilter/minFilter are not read (Phanim's `linear`/`nearest` filter is
  used), and glTF `TANGENT` accessors are ignored (normal mapping always uses
  screen-space derivatives). `TriangleMeshSurface._keeps_pbr_material = True`
  makes `PBRGroup` skip binding it, so wrapping a model in a `PBRGroup` keeps
  its glTF metallic,
  roughness, base color and emission instead of replacing them with the group
  default; explicit `set_pbr_material`/`material_override` still overrides
  through `_pbr_override`. `GLTFModel` is a `Group`; `ThreeDModel` dispatches
  to it by suffix.
- Hardware ray queries (`EXPERIMENTAL_RAY_QUERY`) are requested only when the
  adapter reports them, in both `Renderer::new` and the window presenter, and
  the device is created with the adapter's limits (the default limits leave the
  acceleration-structure counts at zero). The wgpu opt-in token is the one
  `unsafe` call in the workspace; the workspace lint is `deny` (not `forbid`)
  so it can be allowed at that function. `ray_tracing_supported` reflects the
  device's enabled features, not the adapter's, because a renderer can share a
  window device. `engine_info()["ray_tracing"]` is `available`, `unavailable`
  or `unknown` before a renderer exists.
- `phanim-render/src/acceleration.rs` expands surface records on the CPU into
  triangles (grid surfaces use the `SQUARE_CORNERS` order of
  `surface_mesh.wgsl`; resolution zero is a triangle list, three records per
  triangle), caches one BLAS per drawing by data version, and builds a TLAS
  with identity instance transforms and `custom_data` = instance index. Only
  opaque, depth-tested, non-fixed 3D surfaces whose drawing asked for ray
  tracing (`PBRGroup.ray_tracing` resolved against hardware support, and
  `pbr_params.w == 1`) take part. The nearest `PBRGroup` ancestor decides the
  scope, so a glTF surface which keeps its own material still inherits it; the
  binding stack only breaks ties between groups at the same distance. A TLAS
  stores references to its BLASes, so it is rebuilt whenever a BLAS changes.
  wgpu 31 has no BLAS update/refit, so a changed BLAS is fully rebuilt, reusing
  its buffers and object while the topology fits. The triangle/memory budget
  (2M triangles, 128 MB estimate) skips excess surfaces with one warning.
  `uv sync --reinstall-package phanimgl` is needed after Rust changes to
  rebuild the extension.
- RT material variant (phase 6C): `MaterialDesc.ray_tracing` makes
  `make_layouts` append bind group 3 (one
  `BindingType::AccelerationStructure` entry from `make_ray_tracing_layout`)
  and makes `Material::build` insert `inserts/pbr_rt.wgsl` at the
  `///// INSERT PBR RAY TRACING /////` marker in `pbr.wgsl`. WGSL only allows
  `enable` directives before declarations, so `split_enable_directives` pulls
  `enable wgpu_ray_query;` out of the insert and
  `build_shader_source_with_directives` prepends it to the module; keep the RT
  insert's declarations out of the shadow module, which has no group 3.
  `Drawing.key` includes the RT flag so the two variants cache separately, and
  `RustEngineRenderer._ray_tracing_for` only enables it for `_pbr_eligible`
  surfaces. The renderer creates `ray_tracing_bind_group` after
  `AccelerationStructures::encode` (using `ensure_tlas` for an empty TLAS when
  no eligible geometry exists yet) and `record_batches` sets group 3 only for
  RT batches. Render bundles are disabled while any RT material is active
  because the TLAS bind group changes each frame; a non-RT frame can still
  bundle. `AccelerationStructures::prepare_tlas` keeps a one-slot empty
    capacity instead of dropping the TLAS when the active instance count is 0.
- RT rays (phase 6D): `inserts/pbr_rt.wgsl` defines `trace_occlusion`
  (naga's `RAY_FLAG_TERMINATE_ON_FIRST_HIT` is the first-hit/end-search flag,
  cull mask `0xFFu`, t_min epsilon) plus `pbr_rt_lighting_ex`. The RT variant
  replaces the `///// INSERT PBR RAY TRACING LIGHTING /////` marker in
  `pbr_lighting_ex` with an early return to `pbr_rt_lighting_ex`; the raster
  variant leaves the marker as a comment and runs the unchanged shadow-map
  path, and the early return leaves the raster tail unreachable (valid WGSL).
  Shadows trace `pbr_rt_samples.x` fixed golden-angle disk samples per
  contributing key/fill/rim light over `frame.light_radii` with a per-fragment
  hash rotation seeded by `pbr_options.w`; radius 0 does one hard ray.
  `pbr_options.x` selects RT shadows (0 falls back to raster key-only shadows);
  `pbr_options.y` is AO strength (0 skips AO rays, 1 full), tracing
  `pbr_rt_samples.y` cosine-weighted hemisphere rays within 1.5 units and
  scaling ambient only. `pbr_rt_samples` `(shadow_samples, ao_samples,
  spectral_bands, absorption)` is a common uniform appended after `pbr_transmission`
  (so it shifted every shader-specific uniform field by 16 bytes; update
  `shader.rs` hardcoded offsets if you add another common field), with
  defaults `(16, 16, 0, 0)`. `pbr_options` defaults to `(1, 0, 0, 0)` so RT groups
  shadow by default; non-RT shaders never read it. `Mobject.set_pbr` accepts
  `rt_shadows`, `rt_ao`, `rt_reflections`, `rt_shadow_samples`,
  `rt_ao_samples`, `rt_reflection_samples` and `sample_seed` (finite checks,
  sample counts clamped to 1..32) without changing the PBR model when given
  alone; `_pbr_capture_state` saves `pbr_rt_samples` so removing a group or
  override restores the sample counts.
  `Light.radius` is validated finite/non-negative and feeds `light_radii`;
  timeline shadow state also restores the three light radii.
- RT tests and golden (phase 6E): Rust unit tests cover the 3x3 grid vertex
  positions and full index list, triangle-list passthrough, budget clamp and
  naga validation of both PBR variants. Python tests in `test_pbr.py` use a
  fake renderer to check that vectors/fixed mobjects keep their own PBR options
  and never resolve as RT. `RayTracingFallbackTests` runs with any GPU adapter
  (no native ray-query requirement), simulates an unsupported device, and checks
  that `ray_tracing="on"` warns and falls back while `"auto"` stays silent.
  `tests/goldens/RayTracingGolden.png` records the shadowed sphere with RT
  shadows and AO; its `GOLDEN_SCENES` spec requires `ray_tracing` (the harness
  probes `Camera.renderer.ray_tracing_supported`) and sets generous tolerances
  that `test_golden_renders.py` passes to `parity.frames_close`. `make_goldens`
  temporarily hides its `--only`/`--out` arguments while importing `phanimlib`
  because `phanimlib.config` parses `sys.argv` at import time, then restores
  them for its own argparse; `--only RayTracingGolden` regenerates the golden.
- RT hit scene, reflections and refraction (phase 7): `acceleration.rs` keeps
  `RtScene` with hit vertices, globally offset triangle indices, per-instance
  `RtInstanceMaterial` records and `RtInstanceRange` offsets in TLAS
  custom-index order.   `RtVertex` stores position, normal, color (alpha is
  opacity), UV and tangent (bitangent sign in `w`) in four-float rows;
  `TriangleMesh` builds `colors`/`uvs` from the record
  `rgba`/`opacity`/`im_coords` fields using `SurfaceRecordLayout` (delta shape:
  `opacity` replaces the `rgba` alpha when present; grid surfaces use the
  `surface_mesh.wgsl` finite-difference normal rule, triangle lists use a
  stored `normal` field when valid or the geometric face normal) and
  `compute_tangents` accumulates per-vertex tangents from triangle positions
  and UVs, perpendicular to the normals. `RtInstanceMaterial` carries the
  base-color factor (white; the vertex color carries albedo), parameters,
  optics (IOR, Abbe number, absorption), emission, `pbr_rt_samples`,
  `pbr_optics`, `pbr_optics_extra`, `options`, `flags.x` (PBR model),
  `gltf_options` and five `RtTextureSlot` entries (base mode,
  metallic-roughness, normal, emissive, occlusion) with atlas rect and flags
  `(present, wrap_u, wrap_v, 0)`. `Material::rt_material` fills it from the
  uniform bytes through `SurfaceRtOffsets`; the renderer fills the texture
  slots from `DrawInput.textures`, the material texture names and
  `_texture_wrap` (`clamp` 0, `repeat` 1, `mirror` 2). The hit scene is rebuilt
  only when geometry, layout, order or instance material changes; `MeshKey`
  includes `SurfaceRecordLayout`. Secondary hit shading uses interpolated
  color, texture slots, normal map with the stored tangent frame, material
  direct terms including film coating, occlusion-scaled ambient with
  film-tinted environment and emission. Alpha-cutout hits are skipped and
  alpha-transparent surfaces pass through by transmittance (8C.3); only the
  five glTF texture names map to slots, with single-level linear atlas
  sampling (nearest filter and mip chains are not used on hits).
  Bind group 3 binds the TLAS, four read-only storage buffers at bindings 1-4,
  the RT atlas sampler at binding 5 and the layered atlas texture at binding 6
  (`D2Array`); the shader guards every array lookup with `arrayLength`.
  `RtAtlas` in `resources.rs` packs the textures used by RT-eligible surface
  draws into a linear `Rgba8Unorm` texture array (`RT_ATLAS_SIZE` 2048 minimum
  layer side, 2-pixel gaps inside a layer). It starts a new layer when the
  current layer is full, grows the layer side to the largest source texture up
  to the device limit, and skips a texture only when it exceeds the device
  dimension or the layer limit (one warning). `RtTextureSlot.flags` is
  `(present, wrap_u, wrap_v, layer)`; a texture supplied by a draw but not
  packed gets `present = 0, layer = -1`, and hit shading treats that missing
  emissive texture as black instead of using the raw emissive factor. The
  atlas rebuilds when the keys, versions or sizes change and queues
  GPU-to-GPU copies into the target layers on that frame; resource textures
  have `COPY_SRC` for that, and `drop_images` resets the atlas. The shader
  wraps UVs itself, insets by half a texel inside the atlas rect and uses
  `textureSampleLevel(..., layer, 0.0)` because implicit derivatives are
  invalid inside a ray-query branch. Base color and emissive textures decode
  sRGB; metallic-roughness uses G/B; occlusion scales ambient; normal maps use
  the vertex tangent and bitangent sign. `pbr_rt.wgsl` traces closest hits with
  a candidate/confirm ray-query loop and shades hits with direct light plus
  ambient and emission, without shadow rays.
  `pbr_options.z` traces reflection rays for metallic, low-roughness or
  transmissive surfaces. Smooth surfaces use one ray; rough surfaces average
  `rt_reflection_samples` golden-angle disk samples over a roughness-sized cone
  (one ray per sample, deterministic per-point rotation). Each ray uses the
  hit color or the studio environment on a miss. The sample count is clamped
  to 1..32 (default 16) and is stored in `pbr_transmission.z`; it is set by
  `set_pbr(rt_reflection_samples=...)` and does not enable PBR or reflections
  alone. `COMMON_UNIFORMS` has `pbr_transmission`
  `(transmission, ior, reflection_sample_count, abbe)` followed by
  `pbr_rt_samples` `(shadow_sample_count, ao_sample_count, spectral_bands, absorption)`; each
  appended common field shifts every shader-specific uniform field by 16
  bytes, so update `shader.rs` hardcoded offsets if you add another common
  field. `set_pbr`
  and `PBRMaterial` validate/clamp `transmission` and require finite
  `ior >= 1.0`; raster shaders ignore the uniform so RT-off output is unchanged.
  The RT shader traces one refracted ray through an interface and skips up to
  two transmissive hits (single-interface approximation for nested media), then
  blends transmitted and reflected color by dielectric Fresnel;
  `RayTracingShadingTests` checks reflection, hit-instance color, refraction,
  determinism and the non-RT transparent fallback. `RayTracingShowcase` in
  `example_scenes/pbr.py` is the manual mirror/glass showcase.
- Transparent RT shadows and AO (phase 8C.3): `pbr_rt.wgsl` has no 
  `trace_occlusion`; `pbr_rt_shadow_transmittance` traces closest hits in a
  loop, multiplies a running transmittance color, skips MASK-clipped hits and
  stops at an opaque hit, at `t_max` or at the hit limit (8 recorded, 4 when
  `frame.light_radii.w` marks a live preview frame). The shadow model lives in
  `pbr_rt_surface_transmittance`: a surface with opacity `a` and transmission
  `t` passes `(1 - a) + a * t * tint` and blocks `a * (1 - t)`; passing glass
  tints by the linear base color (vertex color times material base color and
  base-color texture). `pbr_rt_shadow_visibility` and
  `pbr_rt_ambient_visibility` return `vec3f` transmittance colors, and
  `pbr_light_sum` takes `vec3f` visibilities so each light is tinted; the
  raster path passes `vec3f(scalar)`. `pbr_rt_trace_alpha` also skips
  MASK-clipped hits and passes through alpha-transparent surfaces by
  transmittance for reflection and refraction rays, returning a
  `PbrRtTraceResult` while alpha-1 surfaces (including glass) stay hit points.
  Renderer TLAS eligibility no longer rejects non-opaque surfaces, so
  alpha-transparent surfaces are included for shadow/AO attenuation and
  reflections/refraction pass through them by transmittance. BLEND draw-order
  sorting remains deferred to 9.
- RT denoise (phase 7): `Renderer::render_frame` inserts an internal
  `EffectDesc::RtDenoise` at the front of the effect list whenever any active
  material has `ray_tracing`. An explicit `RtDenoise` from Python configures it
  (it is moved to the front, and a disabled/zero-strength one removes it so the
  raw ray-traced output shows); without one the defaults are used; non-RT
  frames ignore and strip any explicit effect and otherwise keep the exact
  effect list and output. The variant fields are `strength`, `passes`, `radius`,
  `color_sigma`, `spatial_sigma` and `color_floor`, with defaults `(1.0, 1, 2,
  0.15, 1.3, 0.0)`. The pass is `postprocess/rt_denoise.wgsl` (with
  `gi_common.wgsl` helpers and the existing `gi_layout`/`gi_frame_buffer`): one
  deterministic edge-aware bilateral iteration at runtime `radius` (clamped
  1..4) with depth tangent-plane and relative-depth weights (tolerances scaled
  by the pixel footprint), the reconstructed normal and a color-range weight
  (floor 0 keeps texture edges sharp). `params.a = (strength, color_sigma,
  spatial_sigma, color_floor)` and `params.b.x = radius`. `PostProcessCache`
  chains `passes` (clamped 1..4) iterations: intermediate passes ping-pong
  through two single-sample `RtDenoiseSlot` textures, and the final pass writes
  the effect output. Each pass first copies its input into the target (preserving
  non-PBR pixels), then runs the stencil-masked `PipelineState::GI_COMPOSITE`
  pipeline built for the target sample count so only PBR-masked pixels change.
  MSAA frames resolve depth into `gi_depth` with `depth_resolve.wgsl`, while
  single-sample frames copy depth with `depth_copy.wgsl` because the denoise
  pass attaches the scene depth-stencil for the stencil test; MSAA passes use
  `color_view` with the resolved single-sample ping-pong/output target as
  `resolve_target`. `EffectDesc::is_depth_reader` covers GI and denoise;
  `rt_denoise` runs before all user effects (GI included). Python exposes
  `RTDenoise` in `phanimlib.renderer.postprocess` (also exported from
  `phanimlib`) with `set_passes`, `set_radius`, `set_color_sigma`,
  `set_spatial_sigma`, `set_color_floor`, `set_strength`, `set_enabled`,
  `set_params`, `get_params` and timeline state; `RustEngineRenderer._effects`
  sends `("rt_denoise", strength or 0 when disabled, passes, radius,
  color_sigma, spatial_sigma, color_floor)` and `parse_effects` converts it.
  `RayTracingShadingTests` covers noise smoothing on a rough mirror, explicit
  tuning/disable/non-RT ignore, deterministic MSAA with SSGI and multi-pass
  MSAA; the shader validation test includes `rt_denoise.wgsl` and
  `depth_copy.wgsl`.

 - HDR rendering (phase 8A) is opt-in through `Camera.enable_hdr(exposure=...)`.
  `RenderTargets.format` is `Rgba16Float` in HDR and `Rgba8Unorm` otherwise;
  the output texture, readback, video and the window presenter stay
  `Rgba8Unorm`. Material pipelines are keyed by target format
  (`PipelineKey.format`), so LDR and HDR variants cache separately. HDR PBR
  materials replace `///// INSERT PBR FINISH OVERRIDE /////` in `pbr_finish` to
  return linear radiance instead of tone mapping and gamma encoding.
  `EffectDesc::Display` is appended internally and runs two full-screen draws
  against the scene depth-stencil: `DISPLAY_LEGACY` (stencil NotEqual) copies
  non-PBR pixels, which are already display-referred, and `GI_COMPOSITE`
  (stencil Equal) applies exposure, ACES and gamma to PBR pixels. Fixed-in-frame
  vector overlays are split out of the HDR scene pass and recorded in that same
  display pass after tone mapping, so text and HUD shapes keep their exact
  display colors instead of blending against linear radiance; fixed images and
  videos stay in the scene pass (a skybox is fixed in frame too). HDR frames
  therefore do not use a render bundle, and split overlays do not take part in
  bloom or GI for that frame. Multisampled HDR frames use
  `RenderTargets.display_msaa` (RGBA8) and resolve into the output. Do not tone
  map inside the HDR PBR variant, and keep the LDR effect order and formats
  unchanged. HDR values are linear radiance and may exceed 1, so anything that
  assumes display-referred color must clamp: the bloom composite's headroom
  factor is `max(1 - base, 0)` (a plain `1 - base` goes negative above white and
  subtracted light from the brightest highlights, which showed as black dots
  with blue rims), `pbr_hdr_finish` bounds the written radiance below the
  Rgba16Float limit (60000) and maps NaN to black, `display.wgsl` sanitizes
  NaN/Inf before ACES, and `rt_denoise.wgsl` clamps to 60000 instead of 1 so it
  does not crush HDR highlights.
- Refractive paths (phase 8C.4): `pbr_rt_trace_path` replaces the two-pass
  `pbr_rt_trace_scene`. It carries throughput, the remaining `t` range, a
  medium stack of IOR and absorption (`PBR_RT_MAX_MEDIUM_STACK` = 8), an
  interface count and a reflection-bounce count. Caps are 8 interfaces, 3
  bounces and 10 segments for recorded frames, and 4 / 1 / 6 when
  `frame.light_radii.w` marks a live preview. A closed instance enters its
  medium on a front face and leaves it on a back face. `TriangleMesh.closed`
  (grid topology for surfaces, welded-edge counting for triangle lists)
  reaches the shader as `RtInstanceMaterial.flags.y`; `PbrRtHit.front_face`
  keeps the winding side that `pbr_rt_trace` otherwise discards when it flips
  the shading normal toward the ray. Open surfaces are thin interfaces:
  transmission keeps the direction and changes no medium. `eta` comes from
  the current medium and the hit IOR; dielectric Fresnel weights the
  transmitted branch and the reflected term is added analytically from
  `pbr_environment` (no binary Monte Carlo reflect/refract choice). Total
  internal reflection still reflects and is bounded by the bounce budget. The
  primary interface keeps its deterministic reflection/transmission split in
  `pbr_rt_lighting_ex`. Absorption is Beer-Lambert per segment inside the
  current medium, and the base color tints on entry (and on thin
  transmission). Spectral dispersion, gratings and thin films stay
  primary-only; shadow and AO rays keep the 8C.3 transmittance helper. Live
  preview also caps shadow/AO/reflection sample counts at 4/8/8, which is what
  keeps a 1080p interactive frame near its 8C.3 cost. Residual speckle at a glass/floor contact is aliasing
  of the folded image at one sample per band and is what the RT denoiser is
  for.
- Spectral RT (phase 8B): `pbr_transmission.w` is the Abbe number (0
  disables), `pbr_rt_samples.z` the band count (1..16, default 8 when Abbe is
  set) and `.w` the absorption. `pbr_rt.wgsl` derives each band's Cauchy IOR
  from the d-line `ior` and Abbe number over 380-780 nm, traces one refracted
  ray per band, and combines the band radiances as a photopic-weighted average
  (CIE 1931 y, from the Wyman multilobe Gaussian fit) multiplied by a spectral
  tint. The tint is the CMF-weighted spectrum of the band luminances,
  white-balanced and normalized to the average luminance, then gamut mapped
  (lift negatives, scale the peak); it is white for a constant hit color, so
  dispersion only adds color where the bands differ. Do not integrate the RGB
  bands as if they were a spectrum through XYZ and normalize by the
  equal-energy white point: that amplifies saturated colors (red by about
  2.6x) and tints warm light pink, which clips into neon primaries. The
  average returns the input color when every band sees the same thing, and
  both factors stay bounded. Spectral rays use at least four
  bands because two or three undersample the matching functions. Only the
  transmitted ray is spectral: direct lighting, shadows and the achromatic
  surface reflection are unchanged. One band (or Abbe 0) takes the existing
  non-spectral refraction branch, which a test pins against the plain path.
  `set_pbr(abbe=..., absorption=..., spectral_samples=...)` writes these
  fields; none of them enables PBR alone.
- Optical materials (phase 8C): `pbr_optics` holds grating spacing (nm),
  highest grating order, grating efficiency and thin-film thickness (nm);
  `pbr_optics_extra.x` is the thin-film IOR. They are common uniforms, so
  every shader-specific uniform offset after them moved by 32 bytes and
  `shader.rs` pins the new layout. Grating spacing is in nanometres like film
  thickness, so the grating equation is unit-free; do not mix scene units in.
  `DispersionMaterial`, `ThinFilmMaterial` and `GratingMaterial` are
  `PBRMaterial` subclasses that only set fields, and `PBRMaterial.copy`
  clones through `__dict__` so a subclass copy keeps its type.
  `GratingMaterial` defaults `transmission` to 1 because only transmitted
  orders are simulated, and `spacing` to 1000 nm so non-zero orders propagate
  for visible light. In `pbr_rt_lighting_ex` the grating takes priority
  over Abbe dispersion and spawns `(2*orders+1) * bands` rays: order 0 keeps
  the plain refracted direction weighted by `1 - efficiency`, the others share
  `efficiency` evenly, and evanescent orders are dropped. The thin film tints
  the reflected light and direct specular by the normalized Airy color and
  replaces the Fresnel   weight of the glass mix; on transmissive surfaces its
  average reflectance also weights the direct specular lobe, while diffuse
  light stays untinted and opaque surfaces only get the tint.
  `pbr_rt_lighting_ex` caps spectral bands at 8 and grating orders at 2 when
  `frame.light_radii.w` marks a live preview frame; recorded frames and saved
  images use the full settings. Both effects run
  on the primary surface only: a grating or film seen at a hit instance still
  shades as an ordinary surface. `pbr_rt_trace_outgoing` is the shared
  trace-and-attenuate helper for refracted and diffracted rays. These are
  approximations, not wave optics.
- The preview window owns the GPU renderer across scenes. `RustEngineRenderer`
  keeps one native `RustRenderer` on `Window._native_renderer` and reuses it for
  the next scene or reload, calling `new_generation()` once on reuse so shader
  modules and compiled pipelines carry over; `Window.destroy()` drops it. Do
  not create a second renderer for the same window or call `new_generation()`
  twice before a frame: `ShaderCaches::new_generation` keeps the previous
  generation when the current one is empty.
- Merged draw runs in `Renderer::render_frame` are regrouped when the bundle is stale,
  a uniform version changed, or any draw was invalidated before grouping. Anything
  `can_follow` compares must set one of those before that point. HDR frames drop the
  cached bundle, because the scene pass executes any bundle it finds.
- File image textures use a version derived from the file's mtime and size. Do not
  send a constant version: the window's native renderer outlives a reload and skips
  uploads whose version it already has.
- Hot-reload module loading (`phanimlib/module_loader.py`) tracks each user
  module's source signature: unchanged modules are not reloaded, changed ones
  are reloaded from source rather than through the `.pyc` cache, and the scene
  file is executed a second time only when a dependency was actually reloaded.
- `--fast-reload` (preview) still replays `construct()` so code edits apply,
  but `SceneTimeline.record_from` makes `record_frame` skip every frame before
  the old playhead; recording resumes there and covers the rest of the scene.
  The timeline therefore starts at the playhead after the reload, and
  `end_segment` clamps segments that began before it. `finish_recording` drops
  the skip and always keeps the final frame, so a scene that became shorter
  than the old playhead still yields a one-frame timeline.
