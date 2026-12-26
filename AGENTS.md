# AGENTS.md
Notes for a new chat that works on this repository.

## What this project is

`phanim` is a fork of Grant Sanderson's ManimGL (3b1b/manim).
However, it is fundamentally different, so ignore the pretraining data concerning ManimCE, ManimGL, and their APIs (USAGE/ is the working API reference and docs). The engine is rewritten in rust (crates/). Rendering is wgpu. There is an opt-in PBR rendering system with raytracing. There are new features (documented in USAGE/, read only if needed for usage instructions). The structure of the project is documented in STRUCTURE.md (read only if necessary).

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
- After a Rust change, rebuild and verify in this order:
  1. `uv sync --reinstall-package phanimgl`   # rebuild + reinstall the extension
  2. `cargo fmt --check` (run `cargo fmt` to fix, then re-check)
  3. `cargo clippy --workspace --all-targets -- -D warnings`, then
     `cargo clippy -p phanim-python --features extension-module --all-targets -- -D warnings`
     (the first does not lint the PyO3 bindings)
  4. `cargo test --workspace`
  5. `uv run python -m unittest discover -s tests`
  6. Only if rendering changed: `uv run python -m unittest tests.test_golden_renders`
  For Python-only changes, skip steps 1–4 (start on Step 5). For WGSL-only
  changes, start on Step 4, since some Rust tests read the shaders.

- To render a scene from a chat, pass `-w` (add `-s` for just the last frame as a
  PNG). Without `-w`, `phanim` opens a preview window and waits until it is closed, even if `-s` is given.

- Typst is built into the Rust extension; there is no Python `typst` extra.
- If `uv sync` leaves the environment without the `phanim` command, run
  `uv sync --reinstall-package phanimgl`.

## What runs where

- `phanimlib/__main__.py` is the command line. `extract_scene.py` loads the
  scene file and picks the scene class.
- `phanimlib/scene/scene.py` holds the main `Scene` class: play, wait, add,
  camera, zones, themes, sound, reload. Most behaviour changes start here.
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
  extension availability in `space_ops`, `bezier`,
  `color`, `shader_source` and `uniform_block`. `_engine/layout.py` builds
  structured-dtype descriptors and shares WGSL layout code generation.
  `_engine/geometry.py` wraps the phase Rust geometry kernels (transforms,
  bounds, f32 blending, interpolation, corners and path containment).
  `_engine/import_engine.py` wraps the `phanim-import` Typst/LaTeX/SVG
  pipeline, structured shape records and caches. `_engine/frames.py` records
  and restores scene states as Rust `TimelineNode` trees. `_engine/expr.py`
  lowers simple field functions to Rust IR and uses callback evaluation for
  unsupported Python constructs. `_engine/storage.py` gives views over the
  Rust-owned mobject storage, `_engine/carry.py` carries recorded states across a
  reload, and `_engine/import_gltf.py` and `_engine/field_lines.py` wrap glTF
  import and field-line tracing.
- `crates/phanim-core/` is pure Rust with no Python or GPU dependency. It
  holds shared math, bezier, color, geometry, layout and timeline modules (`math`,
  `bezier`, `color`, `geometry`, `layout`, `timeline`, `error`), field-line tracing
  (`field_lines`), marching cubes (`implicit`), mobject storage (`storage`),
  `.hdr` loading (`radiance`) and other shared numerics.
- `crates/phanim-expr/` evaluates the expression IR; `crates/phanim-import/`
  embeds the Typst compiler and SVG exporter, parses SVG paths/shapes/styles,
  and runs the LaTeX/dvisvgm toolchain; `crates/phanim-render/` owns the wgpu
  device, shader/pipeline caches, shared buffers, generic materials,
  vector/surface passes, render targets, post-processing, readback and the
  ray-query acceleration structures (`acceleration.rs`);
- `crates/phanim-window/` owns the winit window host, pure position/workarea/
  key/input/model modules and the wgpu `present.wgsl` presenter.
- `crates/phanim-python/` holds the PyO3 bindings for `phanimlib._phanim`,
  including shared NumPy array, error-mapping and panic-guard helpers in
  `bridge.rs`. Its `extension-module` feature is enabled by maturin, so plain
  `cargo test --workspace` needs no Python link.

- `dist/`, `build/`, `videos/` and `latex_cache/` are build output.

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

## Tests

The tests use `unittest`. `.github/workflows/build.yml` runs Rust checks, the CPU
suite on three OSes, and the wheel matrix.

```sh
uv run python -m unittest discover -s tests
```

Notes:
- `tests/test_public_api.py` (fixture in `tests/fixtures/public_api.json`,
  regenerate with `tests/tools/record_public_api.py` only for deliberate API
  changes)
- `tests/test_core_math.py` (Math/bezier/color/layout differential,
  array/GIL and panic-guard tests)
- `tests/test_golden_renders.py` (goldens in `tests/goldens/`, recorded with
  `tests/tools/make_goldens.py`)

`tests/parity.py`, `tests/golden_scenes.py` and `tests/tools/` hold test helpers.

- Prefer extending an existing test or its case table over adding a near copy.
  Do not add tests that cannot fail or are redundant, and do not test default
  values, or behaviour a golden or cargo test covers.
- CI has no GPU, so goldens are only checked locally. After any change to how
  scenes render, run `uv run python -m unittest tests.test_golden_renders`. If
  the new look is deliberate, look at the image and re-record it in the same
  change with `uv run python tests/tools/make_goldens.py --only NAME`. Do not
  loosen a tolerance to hide a difference. `GOLDEN_SAMPLES` in
  `golden_scenes.py` pins MSAA, so the `Scene.samples` default does not matter.
- Take expected values of math and geometry tests from NumPy, SciPy or a
  property, not from a Python fallback in `phanimlib`.
- Creating a `Camera` compiles pipelines and takes most of a second. Test
  classes that build many cameras enter `parity.shared_renderer()`; within it,
  only the newest camera may capture.

CI skips every test which needs a GPU. After a change to the renderer, run
`uv run python tests/tools/check_gpu.py`, which fails without a GPU, runs the
whole suite and lists what was skipped.

Benchmarks live in `benchmarks/`; run `uv run python benchmarks/run_benchmarks.py`
to write `benchmarks/final_rust.json` for comparison with
`benchmarks/baseline_python.json`.

Other files in `tests/` are manual checks: `preview_window.py`,
`render_compare.py`, `readback.py`, `bounding_box.py`, `surface_order.py`.
They open a window or a GPU device, so do not run them in a chat.

`BUGS.md` lists known bugs and slow paths that are still open. Do not report
them as new findings.

## Testing files
- `example_scenes/` is the project example scene package, grouped by category (`basics.py`, `math.py`, `text.py`, `animation.py`, `surfaces.py`, `camera.py`, `styles.py`, `physics.py`, `pbr.py`), used to showcase features. Change it only when the task
  needs it. `example_scenes.py` is a compatibility shim that re-exports every scene.
- `test.py`, `test.wav` and `skybox.png` are untracked or ignored scene assets
  for local preview testing; a checkout may lack some of them. Do not delete or otherwise modify them unless explicitly requested.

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

- Match the style of the nearest code. Keep new behaviour beside the closest
  existing feature.
- When a change adds public API, changes the design, architecture or behaviour across crates or across Python and Rust, or is large, plan in `PLAN.md` first, and do not implement until the user confirms. A small fix within the existing design needs no plan, even if it touches both. Before writing a plan, ask the user for any design, architectural, and behavioural decisions.
- Update the status at the top of `PLAN.md` after every phase gate.
  These plans should be divided in phases, subphases, and steps. Each phase and subphase needs to explain how it will be done, why it will be done, and why it will be done that way.
- **Do not refactor, reformat, or "clean up"** code outside the exact scope of the requested task. Preserve existing architectural quirks, naming conventions, and workarounds, even if they seem suboptimal, unless one of those tasks is specifically requested.
- If you encounter a complex issue that requires deep architectural changes, **stop and explain the trade-offs** rather than guessing or writing speculative code.
- If you encounter an older bug during your work, fix it if it's directly related to your task. If not, add it to BUGS.md following its style guide and report it to the user.

- For now, the library is in alpha and no one is using it for anything serious. This means, if an improvement can be made by breaking old code, (if it adds value and the user accepted the change) it's beneficial. This also means design and technical debt is unacceptable: report it in BUGS.md, but do not fix it unless it is part of the task.

### After doing a change

If a new feature is implemented, document superficial instructions for its usage in the matching page under `USAGE/`. Only if asked to, make a showcase scene in example_scenes/.
Changes to the project structure should also introduce an update to STRUCTURE.md.
When new behaviour that is important to keep in mind for future changes is introduced, first ask whether a test can hold the line. Add the test; only add a note for what a test cannot express (intent, cross-tree coupling, performance traps) and put it in the nearest nested `AGENTS.md`. Delete notes once a test covers them.
