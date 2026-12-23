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
- After Rust changes, rebuild with `uv sync --reinstall-package phanimgl`.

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

`STRUCTURE.md` has the full file map and a table of "where to make common
changes".

## Cross-cutting tripwires

These span the whole tree and stay in this file. Everything more specific lives
in the nearest nested `AGENTS.md`, which should be read only if necessary.

- **Typst by default.** Use Typst over LaTeX unless the user explicitly asks
  for LaTeX or a feature requires it.
- **One owner per shared constant.** A value shared by WGSL, Python and Rust is
  declared once (usually in the shader) and read by the others
  (`_shader_int_constant`, `int_constant`). Never copy the number; a parity
  test holds the line.
- **Shaders and the renderer change together.** `phanimlib/shaders/*.wgsl`,
  `phanimlib/renderer/` and `crates/phanim-render/` are one unit: read
  `crates/phanim-render/AGENTS.md` before touching either side.
- **Snapshot and timeline changes read the scene invariants.** Before changing
  `phanimlib/scene/` or the snapshot/restore path, read
  `phanimlib/scene/AGENTS.md` and `phanimlib/_engine/AGENTS.md`.
- **Text import crosses trees.** Before changing the importer or
  `Typst`/`Tex`/SVG, read `crates/AGENTS.md` and
  `phanimlib/mobject/AGENTS.md`.
- **Expression lowering crosses trees.** Before changing `try_lower_function`
  or the `phanim-expr` evaluators, read `phanimlib/_engine/AGENTS.md` and
  `crates/AGENTS.md`.
- **A note must be something a test cannot hold.** Before appending a
  behavioural note, ask whether a test can hold the line instead. Delete notes
  once a test covers them.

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
Changes to the project structure should also introduce an update to STRUCTURE.md.
When new behaviour that is important to keep in mind for future changes is introduced, first ask whether a test can hold the line. Add the test; only add a note for what a test cannot express (intent, cross-tree coupling, performance traps) and put it in the nearest nested `AGENTS.md`. Delete notes once a test covers them.
