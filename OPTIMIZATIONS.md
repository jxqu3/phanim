# OPTIMIZATIONS.md

Startup and hot-reload performance notes for `phanim`.

Diagnosis only, except cold-start items 1 (lazy post-process pipelines),
3 (background Typst warm-up) and 5 (window/GPU setup overlapped with the scene
import), plus hot-reload items 2 (reusing GPU caches across reloads),
3 (`--fast-reload` skipping timeline snapshots before the playhead),
4 (clearing caches only when their source changed) and 5 (reloading only
changed user modules), which are now implemented. Numbers marked
**measured** were taken on the development machine; numbers marked
**estimated** come from reading the code and from typical wgpu/DX12 pipeline
compile costs, and should be confirmed on the target machine before being
trusted.

## TL;DR

- **Cold start (~5-10s to first pixels):** the Python side is only about
  1.5s. The rest is GPU/window bring-up, eager shader-pipeline compilation
  (12 pipelines before any scene content, 10 of them for post-processing that
  most scenes never use), and whatever the scene does before its first draw.
- **Hot reload:** a reload rebuilds everything. The scene module is
  re-executed, a brand-new GPU renderer is created (so all pipelines compile
  again), and `construct()` is replayed from 0 to the playhead while a
  timeline snapshot is recorded for every frame. About 70% of that replay is
  snapshot recording (measured). Reload cost therefore grows with scene size
  times playhead position.

---

# 1. Cold start: ~5-10s from command to first frame

## 1.1 The launch path

1. `uv run phanim ...` starts Python (`phanimlib/__main__.py`).
2. `import phanimlib` executes `phanimlib/__init__.py`, which eagerly imports
   the whole public API (all mobjects, animations, the scene, SVG/text, video,
   sounds...). `phanimlib/config.py` also runs `initialize_manim_config()` at
   import time, parsing the CLI and loading YAML.
3. `run_scenes()` creates the `Window` (`__main__.py:79-82`) **before** the
   scene file is imported. `Window.__init__` blocks while `phanim-window`
   creates the winit window, the wgpu instance/adapter/device, the present
   pipeline and the egui HUD pipeline, then shows the window
   (`phanimlib/window.py:129-140`, `crates/phanim-window/src/host.rs:280-360`,
   `crates/phanim-window/src/presenter.rs:52-195`).
4. `extract_scene.main` imports the scene file and builds the `Scene`, whose
   `Camera` creates a `RustEngineRenderer` sharing the window's device
   (`phanimlib/camera/camera.py:272-277`).
5. `Renderer::with_device` builds `PostProcessCache`, which eagerly compiles
   post-processing pipelines (`crates/phanim-render/src/renderer.rs:590-591`,
   `crates/phanim-render/src/postprocess.rs:277-680`).
6. `Scene.run()` calls `setup()`, warms the Typst compiler, starts timeline
   recording and runs `construct()` (`phanimlib/scene/scene.py:223-265`).
7. The first `play`/`wait` draws a frame: materials are registered, their
   shader modules are validated and their pipelines compiled, then the frame
   is presented.

Until step 7 the window is visible but blank.

## 1.2 Measurements (this machine, no window opened)

| Stage | Time | Notes |
| --- | --- | --- |
| `uv run` + interpreter | 0.12s | 0.08s for direct `python` |
| `import phanimlib` | ~1.1-1.2s warm | 1.6s under `-X importtime` |
| Typst warm-up (`warm_typst_compiler`) | 0.28s warm | 1.7s observed cold (single observation) |
| Bundled font registration | 0.01s | only when `Text` is used |
| Scene file import (example scene) | 0.02s | |

Import breakdown from `python -X importtime -c "import phanimlib"`:

| Contributor | Cumulative |
| --- | --- |
| scipy (via `space_ops`, `bezier`, `camera`, `camera_frame`, `vector_field`) | ~0.4-0.5s total |
| `importlib.metadata` (version lookup in `phanimlib/__init__.py`) | 0.13s |
| `phanimlib.config` (`colour`, `yaml`, `addict`, CLI parse) | 0.25s |
| `av` | 0.04s |
| `manimpango` | 0.01s |
| `phanimlib._phanim` extension load | ~3ms |

So roughly **1.5s of the blank period is CPU/Python**; the remaining
**~3.5-8.5s** is GPU/window work and scene code before the first draw.

## 1.3 Where the GPU-side time goes (estimated from code)

Pipeline compiles before the first frame of a minimal 2D scene:

| Source | Pipelines |
| --- | --- |
| `PostProcessCache::new` (bloom bright/blur/composite x LDR+HDR, GI accumulate/blur, depth resolve/copy) | 10 |
| Presenter present pass | 1 |
| egui overlay renderer | 1 |
| First vector material (winding count, fill border, winding cover, stroke) | 4 |
| **Total** | **~16** |

Details:

- `PostProcessCache::new` also runs naga validation over 11 WGSL sources
  (`postprocess.rs:301-315`) even though wgpu validates them again when the
  shader modules are created. All 10 pipelines are built even if bloom, GI,
  depth resolve and RT denoise are never used.
- The vector draw always adds the stroke pass, even when stroke alpha is zero
  (`crates/phanim-render/src/renderer.rs:1969-2054`).
- Surfaces add a shadow pipeline and PBR/RT variants; RT materials compile the
  very large `pbr_rt.wgsl` source.
- Every `RenderPipelineDescriptor` passes `cache: None`
  (`pipeline.rs:393,466,509,559`, `presenter.rs:180`,
  `overlay/renderer.rs:197`), so nothing compiled is reused across process
  launches.
- `Material::build` eagerly creates (and thus naga-validates) every shader
  module of a material (`crates/phanim-render/src/material.rs:212-215`).

## 1.4 Improvements, ranked

Expected savings are per launch; the ranges are estimates unless marked.

1. **Make post-process pipelines lazy.** Build them per (effect, format,
   sample count) on first use instead of all 10 in `PostProcessCache::new`,
   and drop the explicit `validate_wgsl` loop. Saves **~0.3-1.5s** on every
   launch.
2. **Persist a `wgpu::PipelineCache` to disk**, keyed by adapter/driver and
   shader hash, and pass it to every pipeline descriptor. Saves most pipeline
   compilation on subsequent launches: **~1-3s** after the first run. The
   first run is unchanged.
3. **Stop warming Typst before `construct()`.** `scene.py:245-246` warms it
   for every windowed scene, even ones that never use Typst. Gate it on actual
   Typst use, run it in the background, or warm after the first frame. Saves
   **0.28s warm / up to ~1.7s cold** (measured).
4. **Trim the import graph.** Import scipy lazily where only used inside
   functions, replace the `importlib.metadata` version scan with a generated
   constant, and defer `av`/`colour`. Saves **~0.4-0.7s**. (A lazy
   `phanimlib/__init__.py` helps only entry points that do not star-import;
   example scenes do `from phanimlib import *`, which imports everything
   anyway.)
5. **Overlap GPU bring-up with scene work.** The window host already runs on
   its own thread, but `RustWindow(...)` blocks before the scene file is even
   imported. Letting the scene import and early mobject building proceed
   while the device/pipelines are prepared could hide **~0.3-1.5s**.
6. **Cache Typst SVG output on disk.** `Text` uses `cache_on_disk` for its SVG
   (`markup_to_svg`), but `typst_to_svg` only has an in-memory `lru_cache`
   (`phanimlib/utils/typst_file_writing.py:36-41`). Repeated launches of
   text-heavy scenes recompile every Typst object. Scene-dependent, potentially
   seconds.
7. **Remove perceived blankness.** Present one clear/background frame right
   after the window opens, or defer `show()` until the first real frame. No
   real speedup, but the window stops looking blank after ~1.5s instead of
   5-10s.
8. **Micro-optimizations.** Skip the stroke pipeline when stroke alpha is
   zero; on Windows, consider pinning the wgpu backend to DX12 to skip Vulkan
   ICD enumeration (uncertain, ~0.1-0.5s).

## 1.5 Expected outcome

- First launch ever: 5-10s -> **~4-6s**.
- Later launches with a persisted pipeline cache: **~2-4s** (50-70% cut).
- Scene-dependent text work (new Tex/Typst expressions before the first
  `play`) can still dominate for text-heavy scenes; that is separate from
  engine startup.

## 1.6 How to verify

```sh
# imports
.venv/Scripts/python.exe -X importtime -c "import phanimlib" 2> importtime.txt

# phase timing without changing the repo: time the three objects separately
.venv/Scripts/python.exe -c "
import time
from phanimlib.window import Window
from phanimlib.camera.camera import Camera
t=time.perf_counter(); w=Window(); print('window', time.perf_counter()-t)
t=time.perf_counter(); c=Camera(window=w); print('camera+renderer', time.perf_counter()-t)
t=time.perf_counter(); c.capture(); print('first capture', time.perf_counter()-t)
"
```

(The last command opens a window; run it yourself, not in an agent chat.)
For per-pipeline GPU timings, use GPUView/PIX or RenderDoc on a launch.

---

# 2. Hot reload

## 2.1 Current flow

1. `Scene.check_for_source_reload` stats the watched file every frame, waits
   for the signature to settle for **0.2s**, syntax-checks the file, clears
   shader/SVG/glTF caches, drops images, calls `new_generation()` on the
   current renderer, stores `reload_state` and raises `EndScene`
   (`phanimlib/scene/scene.py:387-462`).
2. `run_scenes` keeps the existing window and loops back into
   `extract_scene.main` (`__main__.py:78-97`).
3. `ModuleLoader.get_module(..., is_reload=True)` executes the scene file once
   to track imports, deep-reloads every user-defined module it imported, then
   executes the scene file **a second time** from source
   (`phanimlib/module_loader.py:44-51, 62-95, 148-186`). phanimlib itself is
   skipped by default (`ignore_phanimlib_modules_on_reload: True`,
   `default_config.yml:207`).
4. A **new** `Scene` -> `Camera` -> `RustEngineRenderer` is created
   (`camera.py:272-277`). The old renderer is discarded, so its shader and
   pipeline tables are discarded with it. The `new_generation()` in step 1 ran
   on that outgoing renderer and has no effect on the new one.
5. `Scene.run()` replays `construct()` from time 0. While `_reload_state` is
   set, `draw_frame` returns immediately (`scene.py:471-477`) - nothing is
   drawn - but `timeline.record_frame()` still snapshots every frame
   (`scene.py:852`).
6. After the replay, the timeline seeks to the old playhead and restores that
   snapshot (`scene.py:252-264`), and interaction resumes.

The window shows the frozen pre-reload frame during the whole rebuild.

## 2.2 Measurements (this machine, no window/GPU)

The replay was measured with a stub camera and `_reload_state` set, so
`draw_frame` returns early exactly as it does during a real reload. No GPU
device was created.

| Component | Measured |
| --- | --- |
| Module reload of an example scene file (2 exec passes + deep reload) | ~2ms |
| Debounce before reload starts | 200ms |
| Replay of 10s @ 60fps, 1 square | 0.09s |
| Replay, 60 squares, with recording | 1.81s |
| Replay, 60 squares, recording disabled | 0.50s |
| Replay, 200 squares, with recording | 8.14s |
| Replay, 200 squares, recording disabled | 2.40s |
| Snapshot recording share of replay | **~70%** (1.3s of 1.8s; 5.7s of 8.1s) |
| Restoring one snapshot (`seek`) | ~1.7ms (recorded benchmark) |

The GPU-side renderer rebuild is not measured. From the code it repeats the
post-process pipeline set plus material pipelines: **~0.5-2.5s estimated** per
reload.

## 2.3 Findings

- **Replay from 0 is the dominant cost** and grows linearly with the playhead,
  and roughly linearly with mobject count (`0.15ms/frame` for 1 square,
  `2.8ms/frame` for 60, `13.5ms/frame` for 200 at 60fps).
- **Snapshot recording is ~70% of the replay**, even though only the final
  frame at the playhead is actually used for the restore. Intermediate
  snapshots exist to keep a seekable history.
- **The pipeline-reuse machinery is defeated**: `new_generation()` runs on the
  renderer that is about to be deleted, while the new scene builds a fresh
  `RustRenderer` with empty `ShaderCaches` and a fresh `PostProcessCache`.
- **Caches are cleared unconditionally**, even when only Python scene code
  changed: shader file cache, SVG caches, glTF cache, all image textures.
- **The scene file executes twice** per reload, and unchanged user modules are
  reloaded anyway.

## 2.4 Improvements, ranked

1. **Do not record every frame during a reload replay.** Only the frame at the
   target playhead is needed for the restore. Record that one (optionally plus
   a sparse skeleton, e.g. one frame per second or per segment, to keep
   scrubbing history). Measured saving: **~70% of replay** - 8.1s -> 2.4s for
   200 squares, 1.8s -> 0.5s for 60 squares.
2. **Reuse GPU caches across reloads.** Keep the `RustRenderer` (or make
   `ShaderCaches`/`PostProcessCache` device-scoped) and hand it to the new
   `Camera`, so the existing previous-generation reuse actually applies.
   Estimated **0.5-2.5s** per reload, and it avoids re-running naga validation
   of every material module.
3. **Add a fast-reload mode that skips timeline snapshots before the
   playhead.** The scene still replays, so edits apply, but `record_frame`
   does nothing until the old playhead is reached; recording then resumes for
   the rest of the scene (`--fast-reload`). The saving is the ~70% snapshot
   share of the pre-playhead replay (item 2.3). The timeline starts at the
   playhead, so earlier history is not seekable after the reload. A
   restore-only variant (adopt the old snapshot, ~2ms, under ~1s total) was
   rejected: it never shows edits, because `construct()` is not executed.
4. **Clear caches only when their source changed.** Check shader file mtimes
   before `read_shader_file.cache_clear()`, and keep SVG/glTF/image caches
   keyed by path+mtime. Estimated **0.1-0.5s**, plus cheaper first frame
   because textures are not re-uploaded.
5. **Reload only changed user modules** (mtime check) and avoid the second
   execution of the scene file when the tracking pass already ran the new
   source. Small for simple files (~ms), meaningful for projects with heavy
   helper modules.
6. **Reduce the debounce** from 0.2s to ~0.1s, or use OS file events. Saves
   ~0.1-0.2s.
7. **Overlap the renderer rebuild with the replay** by compiling pipelines on
   a worker thread while `construct()` replays. Hides most of item 2's cost
   without sharing state.

## 2.5 Expected outcome

- Conservative set (1, 2, 4, 6): a ~10s reload becomes **~2.5-4s**.
- Adding `--fast-reload` (3): the pre-playhead snapshot share disappears. On
  the measured 200-square, 10s replay that is 8.1s -> ~2.4s of replay, plus
  renderer init; the deeper the playhead, the closer to the full ~70% cut.
- Without changes, reload time keeps growing with playhead depth and scene
  size; that is the unbounded part.

## 2.6 How to verify

The replay harness used for the numbers above (no GPU, no window):

```python
import time
import phanimlib.scene.scene as scene_mod
from phanimlib.camera.camera_frame import CameraFrame

class FakeCamera:
    def __init__(self, window=None, samples=0, **kwargs):
        self.window = window
        self.fps = kwargs.get("fps", 60)
        self.animation_time = 0.0
        self.frame = CameraFrame()
        self.post_processing_effects = []
    def capture(self, *mobjects): pass
    def resize_frame_shape(self, **kwargs): pass
    def _timeline_shadow_state(self): return None
    def _restore_timeline_shadow_state(self, state): pass

scene_mod.Camera = FakeCamera

from phanimlib.scene.scene import Scene
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.constants import BLUE, RIGHT
from phanimlib.utils.rate_functions import linear

def make_scene(count, record):
    class ReplayScene(Scene):
        def construct(self):
            shapes = VGroup(*(
                Square(side_length=0.3).set_fill(BLUE, 0.6)
                .move_to([(i % 10 - 4.5) * 0.6, (i // 10 - 2.5) * 0.5, 0])
                for i in range(count)
            ))
            self.add(shapes)
            self.play(shapes.animate.shift(RIGHT), run_time=10, rate_func=linear)
    return ReplayScene(
        camera_config={"fps": 60},
        file_writer_config={"write_to_movie": False, "quiet": True},
        record_timeline=record,
    )

for count in (60, 200):
    for record in (False, True):
        scene = make_scene(count, record)
        scene.setup()
        scene._reload_state = {"time": 10.0, "is_playing": False}
        t = time.perf_counter()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        print(count, record, f"{time.perf_counter() - t:.2f}s")
```

For the GPU part, time `Camera(window=...)` and the first capture after a
reload on a real window (run outside of an agent chat).

---

# 3. Caveats

- All measured numbers are machine-specific (Windows 11, AMD64, Python 3.12,
  the Rust extension built from this checkout). Import times in particular
  vary with disk cache warmth.
- GPU pipeline times are estimates from the code structure (pipeline counts,
  eager creation sites) and typical DX12/DXC behavior, not measurements.
- The replay harness stubs the camera; it is faithful for the reload path
  because that path suppresses all drawing, but it does not include window
  event polling or the renderer rebuild.
