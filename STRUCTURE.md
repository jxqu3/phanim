# Project structure and modification guide

This document describes the files in this checkout and the path a scene takes
from Python source to the preview window or a rendered video. The project is a
ManimGL fork: most objects and animation APIs live under `phanimlib/`, while
scene files such as those in `example_scenes/` use that API.

## The short version

- Put your animation in a Python scene file. A scene subclasses `Scene` (or
  `InteractiveScene`) and implements `construct()`.
- `phanimlib/__main__.py` starts the command line. `extract_scene.py` loads the
  requested Python file, finds scene classes, and runs them.
- `scene.py` controls scene construction, animation timing, camera updates,
  preview reloads, sound placement, and final cleanup.
- `mobject/` defines things that can appear in the scene. `animation/` defines
  ways to change or reveal them.
- `camera/` and `renderer/` turn the current mobjects into frames. `shaders/`
  contains WGSL code used by the GPU renderer.
- `scene/timeline.py` records and plays the interactive preview timeline;
  `utils/sounds.py` and `scene_file_writer.py` handle audio data and output.

## A scene's path through the project

1. `python -m phanimlib` enters `phanimlib/__main__.py`.
2. `config.py` reads command-line arguments and merges configuration from
   `default_config.yml`, optional `custom_config.yml`, and CLI options.
3. `extract_scene.py` and `module_loader.py` import the requested scene file and
   select a `Scene` subclass.
4. `Scene.run()` in `scene/scene.py` prepares the writer and preview timeline,
   calls `setup()`, then calls the scene's `construct()` method. Calls such as
   `self.add`, `self.play`, `self.wait`, `self.add_sound`, `self.add_zone`, and
   `self.go_to_zone` are handled here or by a helper it owns.
5. Animation objects update mobjects; the scene records timeline states and
   asks `Camera` / `Renderer` to draw each frame.
6. In preview mode, `Window` dispatches input and the timeline handles play,
   pause, seeking, reloads, and audio sync. In movie mode, `SceneFileWriter`
   stores frames and combines them with the audio track.

The preview calls `construct()` to build and record the scene before normal
interaction. That design is why operations that compile text or build large
surfaces inside `construct()` can briefly delay preview generation.

## Repository map

### Top-level files and assets

| File or directory | Purpose |
| --- | --- |
| `README.md` | Upstream project overview and introductory notes. |
| `USAGE/` | This fork's usage manual, one Markdown page per topic: installation, PBR/ray tracing, glTF models, shadows/HDR, skyboxes, planets/stars, animation/slides, zones/camera, post-processing, styles/themes, field lines, physics mobjects, implicit surfaces, preview/hot reload, rendering/performance, migration notes and text/fonts. `USAGE/README.md` is the index. |
| `STRUCTURE.md` | This architecture and file reference. |
| `example_scenes/` | Example scenes for the fork's Manim objects and added features, grouped by category (`basics.py`, `math.py`, `text.py`, `animation.py`, `surfaces.py`, `camera.py`, `styles.py`, `physics.py`, `pbr.py`). Use it as a working API reference; `CONTENTS.md` indexes every scene by file. `example_scenes.py` is a compatibility shim that re-exports every scene. |
| `test.py` | Live preview showcase scenes for style modifiers, including `StyleShowcase` and `ColoredPencilShowcase`. |
| `pyproject.toml` | Project metadata, Python version floor, dependencies (with the optional Typst extra), console entry points, maturin build settings, and file includes. |
| `uv.lock` | Exact versions of every dependency, for all platforms and Python versions in the supported range. Made by `uv lock`. Commit it. |
| `.python-version` | The Python version that `uv` uses for this project. |
| `Cargo.toml` | Rust workspace manifest with shared package settings and lints. |
| `Cargo.lock` | Exact Rust dependency versions. Commit it. |
| `rust-toolchain.toml` | Pinned Rust toolchain (1.97.1) with rustfmt and clippy. |
| `crates/` | Rust crates: `phanim-core` (`math`, `bezier`, `color`, `geometry`, `layout`, `snapshot`, `storage`, `error` plus rayon-parallel field-line solvers with reusable scan workspace and marching cubes), `phanim-expr` (expression IR evaluator with a flat-bytecode fast vector-field path), `phanim-import` (Typst/LaTeX compilation, SVG parsing, and glTF/GLB geometry/material/image parsing), `phanim-render` (wgpu renderer, materials, shared buffers, surfaces, targets, post-processing, cached readback staging, generation-tracked texture signatures and hardware ray-query acceleration structures), `phanim-window` (winit window host, pure position/input/model logic, wgpu present pass with a cached frame bind group, and the egui `InteractiveOverlay` transport/FPS/debug HUD), and `phanim-python` (PyO3 bindings for `phanimlib._phanim`, including `storage.rs`, with shared error/panic/NumPy bridge helpers in `bridge.rs`). |
| `benchmarks/` | Benchmark scripts, the pre-rewrite `baseline_python.json`, and `final_rust.json` results for the Rust engine. `bench_rt_heavy.py` records `rt_baseline.json` and the PNGs in `reference/`; its per-pass GPU times come from `crates/phanim-render/src/timing.rs`. |
| `LICENSE.md` | Project license. |
| `logo/` | Logo-generation script and logo images used by project materials. |
| `skybox.png` | Example HDRI/equirectangular skybox image used by the example scene. |
| `CAMBIODEORBITA.wav` | Example audio asset used by the scene examples. |

### `phanimlib/`: the engine package

#### Package entry, configuration, and loading

| File | Purpose |
| --- | --- |
| `phanimlib/__init__.py` | Public convenience API. Re-exports common mobjects, animations, scene classes, utilities, and fork additions so scenes can use `from phanimlib import *`. Add public classes here when appropriate. |
| `phanimlib/__main__.py` | Command-line entry point; runs selected scenes and coordinates preview restarts after source edits. |
| `phanimlib/config.py` | Parses CLI flags and builds the runtime configuration from defaults, local YAML, and command-line options. |
| `phanimlib/default_config.yml` | Default camera, window, scene, output, and preview settings. |
| `phanimlib/tex_templates.yml` | Named LaTeX templates and preambles used by `Tex`. |
| `phanimlib/fonts/` | Bundled SIL OFL fonts: Fira Sans for text and Fira Math, used by Typst, Pango text and the `neon` LaTeX template, with their license texts. |
| `phanimlib/logger.py` | Logging setup used throughout the package. |
| `phanimlib/module_loader.py` | Imports scene source files, including reload-safe loading for hot reload. |
| `phanimlib/extract_scene.py` | Finds scene classes in a loaded module, handles scene selection, and starts each selected scene. |
| `phanimlib/event_keys.py` | Key names and modifier constants used by window event handling. |
| `phanimlib/typing.py` | Shared type aliases for arrays, colors, selectors, and other engine types. |
| `phanimlib/_engine/__init__.py` | Diagnostic capability flags, `core_enabled()`, `engine_info()`, and extension version lookup. All subsystems resolve to Rust; the old `PHANIM_ENGINE` selector is ignored. |
| `phanimlib/_engine/expr.py` | Lowers supported Python field functions into the Rust expression IR, with dynamic binding thunks and callback fallback. |
| `phanimlib/_engine/field_lines.py` | Configures `FieldLinesState`, converts Rust trace arrays back to NumPy paths and magnitudes, and runs the fused compiled bidirectional trace. |
| `phanimlib/_engine/geometry.py` | Wrappers for the Rust vectorized geometry kernels (affine transforms, bounds, f32 blending, interpolation, corner handles and path containment), with `None` fallback to Python. |
| `phanimlib/_engine/import_engine.py` | Wrappers for the Rust Typst/LaTeX/SVG import pipeline: compiled documents/SVGs, structured shape records, raw path cache, SVG simplification and TeX template parsing. |
| `phanimlib/_engine/import_gltf.py` | Wrappers for the Rust glTF/GLB parser, its scene cache and hot-reload cache clear. |
| `phanimlib/_engine/layout.py` | Builds structured-array layout descriptors from NumPy dtypes and generates WGSL data-layout constants and uniform-block members through `LayoutSpec` when Rust is enabled. |
| `phanimlib/_engine/snapshot.py` | Phase 4 timeline snapshots: captures `data`/`uniforms` buffers into the Rust snapshot store, builds compact metadata shells with read-only `SnapshotArray` views, and restores blobs directly into live mobject arrays. |
| `phanimlib/_engine/storage.py` | Phase 6 bridge to `MobjectStore`: NumPy views over Rust-owned `data`/`uniforms` buffers with buffer owners, handle registry, and list-compatible tree proxies that hold the strong child/parent references inside the Python mobject graph. |

#### `phanimlib/scene/`: scene lifecycle and timeline

| File | Purpose |
| --- | --- |
| `scene/scene.py` | Core `Scene` class and public thin delegates: construct/play/wait/play_bg, add/remove mobjects, camera helpers, zones, slides, reload handling, sound placement, themes, and per-frame updates. Internals live in `scene/controllers.py`; start here for public behavior or in the controller for its details. |
| `scene/controllers.py` | Small Scene controllers: `SceneRuntime` (background animations and play/wait/play_bg), `TimelineController` (transport and slides), `CameraGestures` (mouse/key navigation of the preview camera), `CameraController` (moves, follow handles, keyframes), `ZoneManager` (zones/subzones) and `SoundTrack`. |
| `scene/interactive_scene.py` | Interactive scene subclass and controls for camera and user interaction. |
| `scene/timeline.py` | Timeline frames, segments and slide markers, state snapshots, seeking, playback transport, live preview catch-up, synchronization with preview audio, and the `OverlayState` snapshot handed to the Rust HUD. |
| `scene/zone.py` | Zone and Subzone groups, their `play()` shorthand, nested subzone creation and placement, and camera-facing direction behavior. |
| `scene/scene_file_writer.py` | Collects rendered frames and audio, writes output files, and combines media for movie rendering. |
| `scene/scene_embed.py` | Embedding scenes into other scenes and checkpoint/state support used by interactive embedding. |
| `scene/__init__.py` | Package marker. |

#### `phanimlib/mobject/`: scene objects

`Mobject` is the base object. `VMobject` stores vector paths; `Group` and
`VGroup` collect objects. Subclasses define geometry or data and expose methods
that animations and updaters can change.

| File | Purpose |
| --- | --- |
| `mobject/mobject.py` | Base `Mobject`, groups, transformations, family traversal, updater management, and state copying. |
| `mobject/geometry.py` | Common 2D shapes and lines such as circles, rectangles, arcs, and polygons. |
| `mobject/three_dimensions.py` | 3D geometry, including spheres, cubes, cylinders, polyhedral objects, and the procedural `Planet` and `Star` spheres. |
| `mobject/coordinate_systems.py` | Axes, number planes, coordinate conversion, graphs, and coordinate-system helpers. |
| `mobject/number_line.py` | Number lines, intervals, ticks, and sliders. |
| `mobject/numbers.py` | Decimal/integer number mobjects and numeric formatting. |
| `mobject/matrix.py` | Matrix layouts and matrix-specific mobjects. |
| `mobject/physics.py` | Physics mobjects: `Particle`, `ThreeDParticle`, `BohrAtom`, and `ThreeDAtom`. |
| `mobject/probability.py` | Probability diagrams, sample spaces, and charts. |
| `mobject/vector_field.py` | Vector fields, streamlines, batched `FieldLines` line/arrow drawing and refresh, and numerical flow helpers. |
| `mobject/value_tracker.py` | Scalar, complex, and exponential value trackers for animated values. |
| `mobject/mobject_update_utils.py` | Convenience functions that attach or manage mobject updaters. |
| `mobject/changing.py` | Dynamic boundaries and traced paths. |
| `mobject/fractals.py` | Fractal mobjects. |
| `mobject/functions.py` | Function-backed mobject helpers. |
| `mobject/implicit_surface.py` | `ImplicitSurface`: marching cubes on `f(x, y, z) = level`, triangle-list surface mode, and the in-memory mesh cache. |
| `mobject/boolean_ops.py` | Vector path union, difference, intersection, and exclusion. |
| `mobject/shape_matchers.py` | Helper shapes positioned around or across other shapes, such as surrounding rectangles and crosses. |
| `mobject/style.py` | Reusable style modifiers, including Drawn, Cartoon, Colored Pencil, and fragment-shader styles, plus ordered `Theme` composition and live parameter updates for animation. |
| `mobject/frame.py` | Screen-sized rectangles and fade overlays. |
| `mobject/interactive.py` | Mobjects designed for interactive scene use. |
| `mobject/svg/svg_mobject.py` | Imports SVG files or strings into vector mobjects; this is also the SVG bridge used by Typst, LaTeX and Pango `Text`, using Rust structured records when the import engine is enabled. |
| `mobject/svg/string_mobject.py` | Base class for text-like objects that retain source strings and support selecting pieces. |
| `mobject/svg/tex_mobject.py` | `Tex` and `TexText` construction, LaTeX formatting, and selection/color helpers. |
| `mobject/svg/typst_mobject.py` | `Typst` and `MathTypst`, which compile Typst markup/math into SVG-backed mobjects. |
| `mobject/svg/text_mobject.py` | Pango-backed `Text`, markup text, and code text rendering. |
| `mobject/svg/special_tex.py` | Higher-level LaTeX objects such as titles and bulleted lists. |
| `mobject/svg/brace.py` | Brace and brace-label mobjects. |
| `mobject/svg/drawings.py` | Ready-made vector drawings and illustrated objects. |
| `mobject/svg/__init__.py` | Package marker. |
| `mobject/types/vectorized_mobject.py` | Vector path representation, styling, point manipulation, and `VGroup`. Change this when altering vector path behavior. |
| `mobject/types/point_cloud_mobject.py` | Point-cloud base objects. |
| `mobject/types/dot_cloud.py` | Efficient dot clouds and glow-dot variants. |
| `mobject/types/image_mobject.py` | Raster images and `Skybox`, including image/skybox texture data. |
| `mobject/types/surface.py` | 3D surfaces, textured geometry, and imported 3D model wrappers (`ThreeDModel` dispatches `.gltf`/`.glb` to `GLTFModel`). |
| `mobject/types/three_d_model.py` | `GLTFModel` and `TriangleMeshSurface`: glTF/GLB triangle-list PBR surfaces, node transforms, Y-up to Z-up conversion, material mapping, texture cache files and neutral defaults. |
| `mobject/types/video_mobject.py` | Video decoding, frame access, video mobjects, and sprites. |
| `mobject/types/__init__.py` | Package marker. |
| `mobject/__init__.py` | Renderer re-exports (`Gpu` and `Renderer`); despite the path, it is not the top-level mobject API. |

#### `phanimlib/animation/`: ways to change mobjects

Most animation classes derive from `Animation`. Its lifecycle is `begin()`,
repeated `interpolate(alpha)`, then `finish()` / cleanup. For a new animation,
implement those hooks or compose existing animations.

| File | Purpose |
| --- | --- |
| `animation/animation.py` | Base animation lifecycle, rate functions, and animation-builder conversion. |
| `animation/creation.py` | Reveal/draw animations such as `ShowCreation`, `Write`, and `DrawBorderThenFill`. |
| `animation/fading.py` | Fade in/out and opacity transitions. |
| `animation/growing.py` | Grow, shrink, and expansion animations. |
| `animation/movement.py` | Homotopies, path movement, and vector-field movement animations. |
| `animation/rotation.py` | Rotation animations. |
| `animation/transform.py` | Transform, replacement, and matching-shape transitions. |
| `animation/transform_matching_parts.py` | Matching subparts between two objects during transforms. |
| `animation/composition.py` | Groups, succession, lagged starts, and animation composition. |
| `animation/indication.py` | Highlights and attention effects such as `Indicate`, `Flash`, and `ApplyWave`. |
| `animation/numbers.py` | Number/value-specific animation helpers. |
| `animation/specialized.py` | Specialized animations not covered by the general categories. |
| `animation/update.py` | Animations that apply update functions to mobjects. |
| `animation/__init__.py` | Package marker. |

#### `phanimlib/camera/`: camera and frame capture

| File | Purpose |
| --- | --- |
| `camera/camera.py` | 2D/3D cameras, frame capture, render targets, and resizing. |
| `camera/camera_frame.py` | The camera's movable frame mobject and orientation/zoom state. |
| `camera/keyframes.py` | Camera keyframe track: poses at scene times with smooth interpolation, applied from scene time. |
| `camera/__init__.py` | Package marker. |

#### `phanimlib/renderer/`: GPU drawing and post-processing

| File | Purpose |
| --- | --- |
| `renderer/rust_backend.py` | Facade from `Camera` to the Rust `phanim-render` engine: material registration, display-list packets (engine handles for changed data/uniforms, resolved from the Rust mobject store), textures, effects and readback wrappers. |
| `renderer/drawing.py` | Drawing descriptor classes (`Drawing`, `SurfaceDrawing`, `VDrawing`) read by the Rust renderer; no Python GPU code. |
| `renderer/texture.py` | Texture source descriptors (`ImageFile`, `LayeredPixels`) and filter validation. |
| `renderer/uniform_block.py` | Uniform-buffer layouts and values sent to shaders. |
| `renderer/shader_source.py` | Loads WGSL files and assembles shared shader code. |
| `renderer/postprocess.py` | Full-frame post-processing effect descriptors (`Bloom`, `Posterize`, `ShaderPostProcessingEffect`, `SSGI`, `SSAO`), their animatable settings, and timeline state snapshots. GPU passes (including GI depth-reading trace, depth-aware denoise, and stencil-masked composite) run in Rust. |
| `renderer/__init__.py` | Package marker. |

#### `phanimlib/shaders/`: WGSL programs

Shader changes often need matching Python changes in `renderer/` for bindings,
uniforms, and pipeline setup. Keep the shader's resource declarations aligned
with the Python-side bind groups.

| File | Purpose |
| --- | --- |
| `shaders/fill.wgsl` | Filled vector geometry. |
| `shaders/stroke.wgsl` | Vector outlines and strokes. |
| `shaders/surface.wgsl` | 3D surface rendering. |
| `shaders/planet.wgsl` | Procedural planet surface, clouds, lighting, and atmosphere. |
| `shaders/star.wgsl` | Procedural star surface with blackbody color, granulation, sunspots, and glow. |
| `shaders/textured_surface.wgsl` | Textured 3D surfaces. |
| `shaders/gltf_surface.wgsl` | glTF/GLB triangle meshes with metallic-roughness PBR and five texture slots. |
| `shaders/video.wgsl` | Video/image frame rendering. |
| `shaders/image.wgsl` | Image texture rendering. |
| `shaders/true_dot.wgsl` | Point/dot rendering. |
| `shaders/present.wgsl` | Presents the rendered texture to the window. |
| `shaders/upscale.wgsl` | FSR 1 upscaling and sharpening of a preview frame smaller than the window; run by `crates/phanim-window/src/scaler.rs`. |
| `shaders/skybox.wgsl` | Equirectangular skybox rendering. |
| `shaders/newton_fractal.wgsl` | Newton fractal shader. |
| `shaders/mandelbrot_fractal.wgsl` | Mandelbrot fractal shader. |
| `shaders/inserts/NOTE.md` | Notes about shared WGSL insertion snippets. |
| `shaders/inserts/complex_functions.wgsl` | Shared complex-number math. |
| `shaders/inserts/finalize_color.wgsl` | Shared final color/alpha calculation. |
| `shaders/inserts/pbr.wgsl` | Shared physically based shading (GGX, Fresnel, tone mapping, shadow lookup). |
| `shaders/shadow_surface.wgsl` | Depth-only key-light shadow pass for surface grids. |
| `shaders/temporal_surface.wgsl` | Normal, depth and velocity pass for ray-traced previews with a frame history (`Camera.temporal_history`), run by `crates/phanim-render/src/temporal.rs`, which also keeps the previous frame and the running average. |
| `shaders/inserts/fill_color.wgsl` | Shared fill color calculation. |
| `shaders/inserts/clip_test.wgsl` | Shared clipping checks. |
| `shaders/inserts/frame_units.wgsl` | Coordinate conversion into camera-frame units. |
| `shaders/inserts/frame_uniforms.wgsl` | Shared camera/frame uniforms. |
| `shaders/inserts/image_quad.wgsl` | Shared textured-quad geometry. |
| `shaders/inserts/mobject_uniforms.wgsl` | Per-mobject uniforms. |
| `shaders/inserts/project_point.wgsl` | World-to-screen projection. |
| `shaders/inserts/quad_corners.wgsl` | Shared quad corner coordinates. |
| `shaders/inserts/read_data.wgsl` | Helpers for reading packed object data. |
| `shaders/inserts/surface_mesh.wgsl` | Shared surface mesh logic. |
| `shaders/postprocess/*.wgsl` | Full-screen post-process shaders: bloom bright/blur/composite, custom shader template, SSGI/SSAO trace and bilateral blur with shared depth helpers (`gi_common.wgsl`), GI stencil composite, RT denoise (`rt_denoise.wgsl` bilateral, `rt_atrous.wgsl` variance-guided, run by `crates/phanim-render/src/rt_atrous.rs`; `rt_accumulate.wgsl` averages preview frames before it), the HDR display pass (`display.wgsl`), copy and MSAA depth resolve. |

#### `phanimlib/utils/`: reusable infrastructure

| File | Purpose |
| --- | --- |
| `utils/bezier.py` | Bezier curves, interpolation, and path construction. |
| `utils/cache.py` | Disk cache helpers. |
| `utils/color.py` | Color conversion, gradients, and colormaps. |
| `utils/debug.py` | Debugging helpers for inspecting mobject families. |
| `utils/directories.py` | Project cache, output, asset, and temp directories. |
| `utils/dict_ops.py` | Recursive dictionary merging for configuration. |
| `utils/family_ops.py` | Mobject-family traversal and removal helpers. |
| `utils/file_ops.py` | File lookup and directory creation helpers. |
| `utils/images.py` | Resolves image, vector, video, sound, and model paths. |
| `utils/iterables.py` | General iteration, grouping, and hashing helpers. |
| `utils/paths.py` | Path interpolation and path-related calculations. |
| `utils/rate_functions.py` | Easing and animation rate functions. |
| `utils/simple_functions.py` | Small general-purpose helpers. |
| `utils/space_ops.py` | Vector, rotation, projection, intersection, and 3D space math. |
| `utils/structured_array.py` | Structured NumPy-array helpers used by render data. |
| `utils/svg_export.py` | Exports vector mobjects to SVG. |
| `utils/sounds.py` | Audio loading, editing/mixing, playback stream, and timeline audio player. |
| `utils/tex.py` | LaTeX string cleanup and symbol-count helpers. |
| `utils/tex_file_writing.py` | LaTeX template assembly, compilation, caching, and SVG output. |
| `utils/tex_to_symbol_count.py` | CLI/helper for estimating LaTeX symbol counts. |
| `utils/typst_file_writing.py` | Rust Typst compile/cache wrappers, SVG cleanup wrapper, and preview-audio protection during compilation. |
| `utils/__init__.py` | Package marker. |

#### Event and window handling

| File | Purpose |
| --- | --- |
| `phanimlib/_presenter.py` | The small `Presenter` protocol a camera shows frames through (`show(frame_view)` and `get_size()`), and the `FrameView` RGBA frame it carries. The preview window implements it. |
| `phanimlib/window.py` | Window facade, event dispatch, key/mouse handling, coordinate helpers and presentation through the phase 5 `_phanim.RustWindow` host. It forwards timeline HUD state to the Rust overlay and routes its actions back to the scene, and holds the preview-only ray tracing, effects and render scale settings. The old GLFW/rendercanvas path is removed; legacy public methods remain as compatibility shims. |
| `event_handler/event_dispatcher.py` | Registers and dispatches events to listeners. |
| `event_handler/event_listner.py` | Event-listener abstractions (the filename uses the existing spelling `listner`). |
| `event_handler/event_type.py` | Event type identifiers. |
| `event_handler/__init__.py` | Package marker. |

### Tests and development tools

| File | Purpose |
| --- | --- |
| `tests/test_timeline.py` | Timeline recording, background animation, playback, and seeking checks. |
| `tests/test_sounds.py` | Sound utility and playback checks. |
| `tests/test_coordinate_systems.py` | Coordinate-system behavior checks. |
| `tests/test_field_lines.py` | `FieldLines` integration, bounds, batching, compiled-vs-callback parity, refresh and style checks. |
| `tests/test_changing.py` | `TracedPath` anchor stride, incremental tail smoothing against a full rebuild, and bounded finite windows. |
| `tests/test_camera_keyframes.py` | Camera keyframe track: holds, interpolation, angle wrapping and unused channels. |
| `tests/test_camera_follow.py` | `Scene.camera_follow`: approach animation, distance, following, stopping, and timeline restore. |
| `tests/test_camera_frame.py` | `CameraFrame` orientation interpolation: shortest arc, uniform speed, no zero quaternion, and `animate.reorient`. |
| `tests/test_matrix.py` | `Matrix` container remapping on copy and in snapshot shells. |
| `tests/test_implicit_surface.py` | `ImplicitSurface` Rust mesh extraction, winding, watertightness, level changes, empty fields, and mesh cache. |
| `tests/test_planet.py`, `tests/test_star.py` | Planet and Star uniform animation and shader-state checks. |
| `tests/test_typst.py` | Typst import, color, cache, height, stroke width and bundled font checks. |
| `tests/test_geometry_rust.py` | Differential checks against the Python reference code for Rust transforms, bounds, corner paths, interpolation and colored-pencil hatching. |
| `tests/test_import_rust.py` | SVG import against known geometry and styles, LaTeX errors, bundled fonts, and import caches. |
| `tests/test_gltf.py` | glTF/GLB parser, geometry, hierarchy, Y-up conversion, material mapping, textures, copy/become/snapshot and GPU render; fixtures in `tests/fixtures/gltf_triangle.gltf` and `gltf_cube.glb` are made by `tests/tools/make_gltf_fixtures.py`. |
| `tests/test_timeline_rust.py` | Phase 4 timeline snapshot tests: record/seek consistency, branch recording, slides, effect state, custom subclasses, snapshot dedupe and memory payload. |
| `tests/test_window_rust.py` | `Window` wrapper tests without a real window: position strings, zero-size guard, overlay state and events. The pure window math is covered by cargo tests. |
| `tests/test_style_postprocess_animation.py` | Live style parameter updates, effect setters, and timeline restoration of style and effect parameters. |
| `tests/test_ssgi.py` | SSGI/SSAO effect API, off-path bit identity, color bleed and contact darkening, stencil masking of vector/image overlays, MSAA/denoise modes, and timeline restore. |
| `tests/test_temporal_history.py` | Velocity, normals and depth of ray-traced previews against a NumPy reference, frame history and its resets, varied samples, averaging (error, moving shadows, reflective surfaces), and written frames staying unchanged. |
| `tests/test_public_api.py` | Compares the public API snapshot against `tests/fixtures/public_api.json`. Regenerate with `tests/tools/record_public_api.py` only for deliberate changes. |
| `tests/test_engine_info.py` | Extension binding and `phanimlib._engine` backend selection checks. |
| `tests/test_engine_expr.py` | Expression lowering, dynamic bindings, grid/vector parity, and fallback checks. |
| `tests/test_golden_renders.py` | Renders `tests/golden_scenes.py` and compares against `tests/goldens/` (needs GPU; skips missing tools/goldens). |
| `tests/parity.py` | Array/frame comparison and CLI scene-run helpers, `python_reference()` and `shared_renderer()`. |
| `tests/golden_scenes.py` | Small scenes covering vector, surface, texture, post-processing, text, field-line, implicit-surface, and timeline-seek rendering. |
| `tests/tools/make_goldens.py` | Records golden PNGs into `tests/goldens/`. |
| `tests/tools/record_public_api.py` | Regenerates `tests/fixtures/public_api.json`. |
| `tests/scenes.py` | Scene fixtures used by development checks. |
| `tests/preview_window.py` | Preview-window diagnostic. |
| `tests/render_compare.py` | Render comparison helper. |
| `tests/readback.py` | GPU readback diagnostic. |
| `tests/bounding_box.py` | Bounding-box diagnostic. |
| `tests/surface_order.py` | Surface ordering diagnostic. |

### Documentation

`USAGE/` holds the usage manual as plain Markdown. `USAGE/README.md` indexes
the pages, and each page covers one category: `installation.md`,
`text-and-fonts.md`, `pbr-materials.md`, `ray-tracing.md`, `gltf-models.md`,
`shadows-and-hdr.md`, `skyboxes.md`, `planets-and-stars.md`,
`animation-and-slides.md`, `zones-and-camera.md`, `post-processing.md`,
`styles-and-themes.md`, `field-lines.md`, `physics-mobjects.md`,
`implicit-surfaces.md`, `preview-and-hot-reload.md`,
`rendering-and-performance.md` and `migration-notes.md`.

## Where to make common changes

| Goal | Start in | Also check |
| --- | --- | --- |
| Add a scene or example | `example_scenes/` (pick the category file) or your own scene file | `USAGE/installation.md` for the CLI command |
| Change RT shadow/AO transparency or refractive paths | `phanimlib/shaders/inserts/pbr_rt.wgsl`, `crates/phanim-render/src/acceleration.rs` (mesh closedness and instance records), `crates/phanim-render/src/renderer.rs` TLAS eligibility | `tests/test_renderer_rust.py` (`RayTracingShadingTests`) |
| Add a shape/mobject | The relevant file under `phanimlib/mobject/` | Export from `phanimlib/__init__.py` if users should import it directly |
| Add an animation | `phanimlib/animation/` | `scene/scene.py` animation lifecycle and timeline state capture |
| Change camera behavior | `phanimlib/camera/` | `scene/scene.py`, `renderer/`, preview controls in `window.py` |
| Add a post-processing effect | `renderer/postprocess.py` | GPU textures/pipelines and `camera.py` capture flow |
| Change a shader | The relevant `shaders/*.wgsl` file | `renderer/shader_source.py`, `pipeline.py`, and `uniform_block.py` |
| Change timeline playback/seeking | `scene/timeline.py` | `scene/scene.py` frame recording; `utils/sounds.py` audio sync; transport widgets in `crates/phanim-window/src/overlay/` |
| Change zones or zone playback | `scene/zone.py` | zone helpers in `scene/scene.py` |
| Change audio loading or playback | `utils/sounds.py` | `scene/scene_file_writer.py` and `scene/timeline.py` |
| Change LaTeX or Typst rendering | `utils/tex_file_writing.py` or `utils/typst_file_writing.py` | matching object file in `mobject/svg/` and SVG importer |
| Change reload behavior | `scene/scene.py` and `__main__.py` | `module_loader.py`, `window.py`, and timeline state restoration |
| Add a CLI/config option | `config.py` | `default_config.yml`, then the class that consumes the option |

## Adding a public feature safely

1. Put the implementation beside the closest existing feature. Keep scene
   orchestration in `scene/`, rendering in `renderer/`, shader code in
   `shaders/`, and general algorithms in `utils/`.
2. If the feature adds an object or animation, follow the nearest base class and
   lifecycle. For a new `Mobject`, initialize geometry/data in its constructor
   and preserve its copy/restore behavior. For an `Animation`, make its begin,
   interpolation, and cleanup paths deterministic so recorded timeline seeks
   can reconstruct the same state.
3. Export it from `phanimlib/__init__.py` if scene authors should be able to use
   it via `from phanimlib import *`.
4. Add or update a focused check under `tests/` and a small scene example when
   the public API is user-facing.
5. Update the matching page under `USAGE/` if the change affects installation or normal scene usage.

For renderer changes, also verify both preview and file rendering paths: the
preview uses a window canvas and interactive timeline, while file rendering
passes frames and audio through `SceneFileWriter`.
