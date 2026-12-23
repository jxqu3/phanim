# Installation and first run

## System requirements

- [FFmpeg](https://ffmpeg.org/) is required to write video files.
- LaTeX is optional and is needed for `Tex` objects.
- Typst is built into the Rust extension and needs no extra Python package.
- Linux users need Pango and its development headers for text rendering (for Debian or Ubuntu: `sudo apt install ffmpeg libpango1.0-dev`).
- The interactive preview needs a working graphics driver. Timeline audio playback uses the system's default audio output device.

## Install

This is a Python project with a Rust extension. Its metadata and dependencies live in `pyproject.toml`, and the exact versions live in `uv.lock`. [`uv`](https://docs.astral.sh/uv/getting-started/installation/) reads both files and builds the environment for you. It needs Python 3.12 or newer, and `uv` can download that Python for you.

Building this checkout needs the Rust stable toolchain (pinned to 1.97.1 in `rust-toolchain.toml`). Install it with [rustup](https://rustup.rs/). End users who install a binary wheel do not need Rust.

From the repository directory, run one command:

```sh
uv sync
```

This makes `.venv`, installs the dependencies at the versions in `uv.lock`, and builds and installs this checkout in editable mode with `maturin`. The first build compiles the Rust extension (`phanimlib._phanim`) and can take a little time. Editable mode means changes to this checkout are used directly by the environment; Rust changes need another `uv sync`.

Run ManimGL through the project environment:

```sh
uv run phanim example_scenes/basics.py OpeningManimExample
```

`uv run phanim` works the same on Windows, macOS and Linux. `uv run python -m phanimlib ...` also works.

To add a package, run `uv add <name>`. It writes the requirement to `pyproject.toml` and updates `uv.lock`. Use `uv remove <name>` to take a package out again.

`pip` works too. In an environment with Python 3.12, run `pip install -e .`. It also needs the Rust toolchain.

## Rust checks for development

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

## Engine and preview notes

The engine is implemented in Rust inside the mandatory compiled extension. All subsystems — core math/bezier/color/layout, vectorized geometry, `field_lines`, `implicit_surface`, Typst/LaTeX/SVG import, the renderer, timeline snapshots and the preview window — have only the Rust path. The old `PHANIM_ENGINE` selector is gone; `phanimlib._engine.engine_info()` remains as a diagnostic helper and reports the available Rust capabilities.

The preview window uses the Rust winit host, which presents finished RGBA frames on its own window-thread wgpu device and keeps the same `Window` methods and event handlers. Windows is the supported preview platform; other platforms need a main-thread winit pump before the window can open. The old GLFW/rendercanvas path and the Python `wgpu` dependency were removed. Because the window runs inside the Python process, Windows shows the Python taskbar icon even though the window host is Rust.

## Example scenes

Example scenes live in the `example_scenes/` folder, grouped by category (`basics.py`, `math.py`, `text.py`, `animation.py`, `surfaces.py`, `camera.py`, `styles.py`, `physics.py`, `pbr.py`). You can replace `example_scenes/basics.py OpeningManimExample` with the path to your scene file and the scene class name. To see all command-line options, add `--help`. The old `example_scenes.py` path still works as a shim that re-exports every scene.

## Render scale

To render faster at the same output size, pass `--render_scale` with a percentage. Frames are drawn at that percentage of the output resolution, then scaled back up to the full resolution before they are written:

```sh
uv run phanim example_scenes/basics.py OpeningManimExample -w --render_scale 75
```

The value can be a number like `75` or a percentage like `75%`. The camera setting `render_scale` in the config file takes the same value as a fraction (`0.75` is 75%). The preview window also draws at the scaled size and stretches the frame to the window; a [slider in the window](preview-and-hot-reload.md#render-toggles) changes the scale of the preview alone.

### Sharper preview

The stretched preview is soft by default. For sharper edges and text, choose the FSR upscaler in your `custom_config.yml`:

```yaml
window:
  upscaler: "fsr"          # or "bilinear", the default
  upscale_sharpness: 0.5   # 0 to 1; lower it if ray-tracing noise stands out
```

The FSR button in the preview window switches it on and off for the session, and hovering over it shows a slider for the sharpness. It takes a fraction of a millisecond per frame, does nothing while the preview is drawn at full size, and never changes written frames.

### Supersampling

Above 100, written frames are drawn larger and scaled down, which smooths edges and ray-tracing noise:

```sh
uv run phanim example_scenes/pbr.py RayTracingShowcase -w --render_scale 200
```

`200` draws 4 times the pixels, so expect about 4 times the render time. The preview window stays at 100. Effects measured in pixels, such as bloom, look smaller in a supersampled frame. A size that the GPU cannot draw is an error.
