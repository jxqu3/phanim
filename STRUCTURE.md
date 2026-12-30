# Project structure and modification guide

`phanim` is a ManimGL fork. Scene code uses the Python API in `phanimlib/`; the
engine (rendering, window host, import/field-line/implicit kernels, storage,
snapshots) is Rust in `crates/`. Nested `AGENTS.md` files hold invariants that
tests cannot express; this file maps the tree.

## A scene's path

1. `python -m phanimlib` enters `phanimlib/__main__.py`. `config.py` merges
   `default_config.yml`, optional local YAML, and CLI flags.
2. `extract_scene.py` and `module_loader.py` load the scene file and select
   `Scene` subclasses.
3. `Scene.run()` (`scene/scene.py`, internals in `scene/controllers.py`)
   creates the writer/timeline, calls `setup()` and `construct()`.
4. `mobject/` and `animation/` build and update objects; `camera/` and
   `renderer/` send a display list to the Rust `phanim-render` engine, which
   loads `phanimlib/shaders/`.
5. In preview mode, `Window` handles input/HUD and `scene/timeline.py` records,
   plays, seeks, syncs audio, and handles slides. In movie mode,
   `scene_file_writer.py` writes frames and combines them with audio.

The preview records the scene by calling `construct()` before interaction.
Expensive work inside `construct()` (text compilation, large surfaces) delays
preview startup.

## Repository map

### Top level

- `README.md` / `USAGE/` — project overview and usage manual (`realistic-rendering.md` has `pbr_quality`); `USAGE/README.md`
  indexes the topic pages.
- `AGENTS.md`, `BUGS.md`, `ROADMAP.md`, `PLANS/` (phased plans; style in
  `PLANS/README.md`) —
  working notes: invariants, known bugs, planning/status. `archive/OLD_BUGS.md`
  holds the resolved bugs.
- `example_scenes/` — categorized showcase scenes (`basics`, `math`, `text`,
  `animation`, `surfaces`, `camera`, `styles`, `physics`, `pbr`,
  `pbr_showcases`);
  `example_scenes/README.md` lists every scene. `example_scenes.py` re-exports
  all of them as a compatibility shim.
- `pyproject.toml` — maturin build metadata, dependencies, `phanim` /
  `phanim-render` entry points, and package includes (`*.wgsl`, `*.yml`,
  `fonts/`, `inserts/NOTE.md`). `uv.lock`, `.python-version` pin the Python
  environment.
- `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml` — Rust workspace and pinned
  1.97.1 toolchain.
- `crates/` — Rust workspace:
  - `phanim-core` — pure numerics: `math`, `bezier`, `color`, `geometry`, `shadow`,
    `layout`, `storage`, `timeline`, `chunk` (recorded buffers and their memory budget),
    `spill` (the temporary file for what is past it), `transform` (the matrix which places a
    mesh), `error`, rayon `field_lines`,
    marching-cubes `implicit`, and `radiance` (`.hdr` pictures).
  - `phanim-expr` — expression IR evaluator (general and flat-bytecode
    vector-field paths).
  - `phanim-import` — Typst, LaTeX, SVG, and glTF/GLB import.
  - `phanim-render` — wgpu engine: `device` (GPU choice, also for the window), `renderer`, `frame/` (the stages of a frame, listed in
    order by `render_frame` in `mod.rs`), `material`, `pipeline`,
    `shader`, `resources`, `texture_mips` (smaller levels of surface textures), `shared_buffer`, `surface`, `targets`,
    `postprocess`, `readback`, `environment` (the sky as light), `brdf_table`, `shadow_mips`, `screen_gi` (prepass and ambient occlusion), `voxels` (light that bounces), `voxel_light` (lights the voxels), `voxel_keep` (which surfaces need not be drawn into them again), `lamps` (lists the strongest lamps and their shapes), `reflections` (adds what surfaces reflect after the scene pass), `glass` (the picture behind glass and its far side), `shadow_tints` (colored shadows of glass), `acceleration`, `emitters`, `temporal`, `rt_atrous`,
    `timing`, `memory` (what the GPU memory is used for). `tests/tonemap.rs` checks the tone curves.
  - `phanim-window` — winit host/input/model/math, presenter + FSR `scaler`,
    the egui `overlay/` HUD, and the `debug_window/` of `F12` (painted on its own thread and device;
    `profiler.rs` and `pages.rs` hold its tabs, `table.rs` their tables, `history.rs` the last 600 frames,
    `stats.rs` what is worked out from them, and `sections.rs` the names and tooltips of the sections).
  - `phanim-python` — PyO3 bindings for `phanimlib._phanim`; `bridge.rs` holds
    shared NumPy/error/panic helpers, and `draw.rs` what Python gives the renderer (`Draw`, `PostEffect`).
- `benchmarks/` — benchmark scripts and results (`baseline_python.json`,
  `final_rust.json`, `rt_baseline.json`, `raster_pbr_baseline.json`, `timeline_baseline.json`,
  `moving_baseline.json`, `long_baseline.json`, `reference/` PNGs); see
  `benchmarks/README.md`.
- `tests/` — `unittest` suite, goldens/fixtures, and manual checks (below).
- `logo/` — logo generator (`logo.py`) and images. `LICENSE.md` — license,
  `THIRD_PARTY_NOTICES.md` and `LICENSES/` — licenses of ported code.
  `.github/` — build/publish workflows and issue/PR templates.

Local-only / ignored: `test.py` (preview test scenes for fonts/Typst/Tex, Neon
theme, glTF), `custom_config.yml`, `skybox.png`, `test.wav`, `downloads/`,
`dist/`, `build/`, `videos/`, `latex_cache/`, `target/`, `.venv/`,
`tests/assets/`.

### `phanimlib/`

- **Entry/config:** `__init__.py` (public `from phanimlib import *` API; export
  new public classes here), `__main__.py` (CLI loop, scene loading, preview
  restart), `extract_scene.py`, `module_loader.py`, `config.py`,
  `default_config.yml`, `constants.py`, `tex_templates.yml`, `fonts/` (Fira
  Sans/Fira Math + OFL licenses), `logger.py`, `typing.py`, `event_keys.py`.
- **`_engine/`** — wrappers over the required Rust extension; the old
  `PHANIM_ENGINE` selector is ignored. `__init__.py` (diagnostics/capabilities),
  `expr.py` (Python field lowering + callback fallback), `field_lines.py`
  (`FieldLinesState`), `geometry.py` (geometry kernels), `import_engine.py` /
  `import_gltf.py` (import bridges), `layout.py` (layout descriptors + WGSL
  layout code), `frames.py` (recording and restoring scene states for the
  timeline, undo and checkpoints), `carry.py` (`Carrier`: compares states of two
  scenes and gives the frames of one to the other),
  `storage.py` (`MobjectStore` bridge, NumPy views, handles, tree proxies).
- **`scene/`** — `scene.py` (`Scene` public API: construct, play/wait/play_bg,
  add/remove, camera, zones, slides, sound, themes, reload), `controllers.py`
  (`SceneRuntime`, `TimelineController`, `CameraGestures`, `CameraController`,
  `ZoneManager`, `SoundTrack`), `timeline.py` (`SceneTimeline`: frames,
  segments, slides, snapshots, seeking, live playback, audio sync, overlay
  state), `reload.py` (`SourceWatcher`, and `KeptPreview`: the old scene during
  a hot reload), `fast_forward.py` (`FastForward`: which plays a reload takes
  from the last run), `code_changes.py` (the first statement of `construct()` an
  edit can affect), `profiler.py` and `inspector.py` (what the debug window shows),
  `interactive_scene.py`, `zone.py`, `scene_file_writer.py`,
  `scene_embed.py`.
- **`mobject/`** — scene objects:
  - Core: `mobject.py` (`Mobject`, `Group`, `PBRGroup`, `PBRMaterial`,
    `DispersionMaterial`, `ThinFilmMaterial`, `GratingMaterial`, `RayTracingSettings`, transforms, updaters, copying),
    `mobject_update_utils.py`, `style.py` (style modifiers, `Theme`,
    `NeonTheme`), `frame.py`, `interactive.py`.
  - Shapes/data: `geometry.py`, `three_dimensions.py` (`Sphere`, `Cube`,
    `Cylinder`, `SurfaceMesh`, `Planet`, `Star`), `coordinate_systems.py`,
    `number_line.py`, `numbers.py`, `matrix.py`, `probability.py`,
    `physics.py` (`Particle`, `ThreeDParticle`, `BohrAtom`, `ThreeDAtom`),
    `vector_field.py` (`VectorField`, `StreamLines`, `FieldLines`), `value_tracker.py`, `changing.py`,
    `wave_optics.py` (`SlitPattern`, `AiryPattern`, `WaveSources`),
    `fractals.py`, `functions.py`, `implicit_surface.py` (`ImplicitSurface`),
    `boolean_ops.py`, `shape_matchers.py`.
  - `types/`: `vectorized_mobject.py` (`VMobject` paths/styling, `VGroup`),
    `point_cloud_mobject.py`, `dot_cloud.py`, `image_mobject.py`
    (`ImageMobject`, `Skybox`, `ProceduralSkybox`, `SpaceSkybox`, `StudioSkybox`), `surface.py`
    (`Surface`, `ParametricSurface`, `TexturedSurface`, `TexturedGeometry`,
    `ThreeDModel`), `three_d_model.py` (`GLTFModel`, `TriangleMeshSurface`),
    `video_mobject.py`.
  - `svg/`: `svg_mobject.py` (SVG import/bridge), `string_mobject.py`,
    `tex_mobject.py` (`Tex`, `TexText`), `typst_mobject.py` (`Typst`,
    `MathTypst`), `text_mobject.py` (Pango `Text`, `MarkupText`, `Code`),
    `special_tex.py`, `brace.py`, `drawings.py`.
- **`animation/`** — `animation.py` (`Animation` lifecycle, rates, builders)
  plus effect modules: `creation`, `fading`, `growing`, `movement`, `rotation`,
  `transform`, `transform_matching_parts`, `composition`, `indication`,
  `numbers`, `specialized`, `update`.
- **`camera/`** — `camera.py` (`Camera`, `ThreeDCamera`, capture/readback,
  `FrameStream`), `render_state.py` (`RenderState`: lights, ambient, environment, shadows, PBR quality,
  tone mapping, exposure and background, with their snapshot), `camera_frame.py` (`CameraFrame`),
  `keyframes.py` (`CameraKeyframe`, `CameraKeyframeTrack`).
- **`renderer/`** — Python bridge/descriptors; GPU work is in `phanim-render`:
  - `rust_backend.py` (`RustEngineRenderer`: display lists, materials,
    textures, effects, readback), `display_list.py` (`DrawItem`: what is drawn of a live or
    recorded mobject, `LiveItems`, `RecordedItems`), `drawing.py` (`Drawing`, `SurfaceDrawing`,
    `VDrawing`), `texture.py` (`ImageFile`, `LayeredPixels`, filters).
  - `lighting.py` (`Light`, `shadow_view_projection`), `pbr_quality.py` (what each level of
    `Camera.set_pbr_quality` turns on), `postprocess.py`
    (`PostProcessingEffect`, `ShaderPostProcessingEffect`, `Bloom`,
    `Posterize`, `RTDenoise`; `SSGI` and `SSAO` only name what replaced them).
  - `shader_source.py` (WGSL loading, layout/texture binding generation,
    `TEXTURE_KINDS`), `uniform_block.py` (`COMMON_UNIFORMS`,
    `STYLE_PARAM_SLOTS`, uniform dtype/code).
- **`shaders/`** — WGSL loaded at runtime:
  - Mobject shaders: `fill`, `stroke`, `true_dot`, `image`, `video`, `skybox`,
    `procedural_skybox`, `planet`, `star`, `surface`, `textured_surface`,
    `brdf_table` (what a GGX surface reflects, drawn once by `brdf_table.rs`), `environment` (filters the sky for `environment.rs`), `gltf_surface`, `shadow_surface` (with `shadow_styled_surface` for vertex styles and `shadow_cutout` for glTF `MASK`), `shadow_tint` and `shadow_tint_gltf` (the color of shadows of glass), `shadow_mips` (nearest depths for soft shadows, drawn by `shadow_mips.rs`), `prepass_surface` and `prepass_gltf` (normals and depths, drawn before the scene), `ambient_occlusion` (GTAO, reads them), `screen_shadows` (soft shadows, reads them too), `voxels` (averages, lists and shrinks what is in the voxel cubes), `voxel_light` (lights it, once for each bounce), `voxel_cones` (traces it from the prepass, and the shadows of lamps), `voxel_surface` (fills it for shaders that cannot), `reflections` (what surfaces reflect of the voxels, the sky, lamps and the screen), `reflection_data` and `reflection_levels` (the pixels and blurred pictures it reads), `glass_data` (depths behind glass), `temporal_surface`, `newton_fractal`,
    `mandelbrot_fractal`, `wave_optics`.
  - Window/post: `present`, `upscale` (FSR, used by `phanim-window`), and
    `postprocess/*.wgsl` (bloom, copy, depth copy/resolve,
    `display` (exposure and tone curve), `shader_postprocess`, `gi_common`, RT atrous/accumulate).
  - `inserts/` — `#INSERT` snippets: `NOTE.md`, `complex_functions`,
    `cie` (wavelength colors, shared by RT and wave optics),
    `finalize_color`, `fill_color`, `ggx`, `pbr`, `pbr_environment` (what surfaces reflect of the sky and lamps), `glass` (what is seen through a surface), `screen_trace` (follows rays across the picture, for reflections and glass), `packing` (normals and depths in few bits), `shadow_tint`, `pbr_rt`, `shadow_pass`, `prepass` (what the prepass writes), `screen_surface` (places on what it has drawn, and reading only what is on the same surface), `raster_shadows` (reads the shadow maps, for `pbr`, `screen_shadows` and `voxel_light`), `voxel_volume` (layout of the voxels), `voxel_list` (lists of those that hold something), `voxel_trace` (follows cones through them), `voxel_store` (ends the voxel shader of a material), `lamps` (light and highlights of the listed lamps), `lighting_uniforms`, `sky_cube` and `sky_filter` (the cube map of the sky), `color_space` (sRGB and
    linear light, limits), `tonemap` (operator choice; `tonemap_khronos` and `tonemap_agx` have their own licenses), `clip_test`, `frame_units`,
    `frame_uniforms`, `image_quad`, `mobject_uniforms`, `project_point`,
    `quad_corners`, `read_data`, `space_skybox`, `studio_skybox`, `surface_mesh`.
- **`utils/`** — shared helpers: math/color (`bezier`, `color`, `paths`,
  `space_ops`, `rate_functions`, `simple_functions`, `iterables`,
  `structured_array`, `transforms`), infrastructure (`cache`, `directories`, `file_ops`,
  `dict_ops`, `family_ops`, `images`, `debug`, `svg_export`), audio (`sounds`),
  TeX/Typst (`tex`, `tex_file_writing`, `tex_to_symbol_count`,
  `typst_file_writing`).
- **Window/events:** `window.py` (`Window` facade over the Rust host: events,
  overlay state/actions, preview RT/effects/render-scale toggles, legacy shims),
  `_presenter.py` (`Presenter`, `FrameView`), `event_handler/`
  (`event_dispatcher.py`, `event_listner.py`, `event_type.py`).

## Where to make common changes

| Goal | Start in | Also check |
| --- | --- | --- |
| Add a scene or example | `example_scenes/` (category file) or your own scene file | `example_scenes/README.md`, `USAGE/installation.md` |
| Add a shape/mobject | `phanimlib/mobject/` | export in `phanimlib/__init__.py`; `phanimlib/mobject/AGENTS.md` |
| Add an animation | `phanimlib/animation/` | `scene/controllers.py` lifecycle; `scene/timeline.py` snapshots |
| Change camera behavior | `phanimlib/camera/` | `scene/controllers.py`, `renderer/rust_backend.py`, `window.py` |
| Add a post-processing effect | `phanimlib/renderer/postprocess.py` | `crates/phanim-render/src/postprocess.rs`, `camera/camera.py`, `scene/timeline.py` |
| Change how draws merge or when they are recorded again | `crates/phanim-render/src/frame/` (`sync.rs`, `group.rs`, `bundle.rs`) | `Changes` in `frame/mod.rs`; `test_a_change_reaches_a_recorded_bundle` in `tests/test_renderer_rust.py` |
| Change a shader | `phanimlib/shaders/*.wgsl` (or `inserts/`, `postprocess/`) | `renderer/shader_source.py`, `uniform_block.py`; `crates/phanim-render/src/{shader,pipeline}.rs` |
| Change timeline playback/seeking | `phanimlib/scene/timeline.py` | `scene/scene.py`, `Camera.capture_state`, `renderer/display_list.py`, `utils/sounds.py`, `crates/phanim-window/src/overlay/` |
| Change zones | `phanimlib/scene/zone.py` | `scene/controllers.py` (`ZoneManager`), timeline restore |
| Change audio | `phanimlib/utils/sounds.py` | `scene/scene_file_writer.py`, `scene/timeline.py` |
| Change LaTeX/Typst | `utils/tex_file_writing.py`, `utils/typst_file_writing.py` | `crates/phanim-import/src/`, `mobject/svg/` |
| Change PBR shading or materials | `shaders/inserts/pbr.wgsl`, `mobject/mobject.py` (`set_pbr`, `PBRMaterial`, `PBRGroup`) | `crates/phanim-render/AGENTS.md`; `renderer/uniform_block.py`; `tests/test_pbr.py` |
| Change light from the sky | `shaders/environment.wgsl`, `crates/phanim-render/src/environment.rs` | `fs_environment` in `skybox.wgsl` and `procedural_skybox.wgsl`; `shaders/inserts/pbr_environment.wgsl`; `_find_sky` in `renderer/rust_backend.py`; `SkyLightTests` in `tests/test_renderer_rust.py` |
| Change raster shadows | `shaders/inserts/shadow_pass.wgsl`, `renderer/lighting.py` | `crates/phanim-core/src/shadow.rs` (fitted cones, boxes of casters); `shaders/inserts/raster_shadows.wgsl`; `shaders/screen_shadows.wgsl` with `crates/phanim-render/src/screen_shadows.rs`, and `pbr_read_screen` in `shaders/inserts/pbr.wgsl`; `shaders/shadow_*.wgsl`; `crates/phanim-render/src/frame/ahead.rs` and `shadow_mips.rs`; `_shadow_inputs` in `renderer/rust_backend.py`; `tests/test_shadows.py` |
| Change ambient occlusion or the PBR quality levels | `shaders/ambient_occlusion.wgsl`, `renderer/pbr_quality.py` | `pbr_read_screen` in `shaders/inserts/pbr.wgsl`; `shaders/prepass_*.wgsl`; `crates/phanim-render/src/screen_gi.rs`; `_screen_gi_input` in `renderer/rust_backend.py`; `camera/render_state.py`; `tests/test_pbr_quality.py` |
| Change light that bounces (`gi` in `Camera.set_pbr_quality`) | `crates/phanim-render/src/voxels.rs`, `voxel_light.rs` and `voxel_keep.rs`, `shaders/voxel_cones.wgsl`, `shaders/voxel_light.wgsl` | `voxel_variant` in `crates/phanim-render/src/shader.rs`; `shaders/voxels.wgsl`; `shaders/inserts/voxel_*.wgsl`; `place_voxels` in `renderer/pbr_quality.py`; `_voxel_input` in `renderer/rust_backend.py`; `tests/test_voxel_gi.py`; `benchmarks/bench_raster_pbr.py` |
| Change reflections without ray tracing | `shaders/reflections.wgsl`, `crates/phanim-render/src/reflections.rs` | `PBR_REFLECTS_LATER` in `shaders/inserts/pbr.wgsl`; `shaders/inserts/pbr_environment.wgsl`; `reflection_variant` in `crates/phanim-render/src/shader.rs`; `SceneExtra` in `pipeline.rs`; `reflections` in `renderer/pbr_quality.py`; `tests/test_reflections.py` |
| Change glass without ray tracing | `shaders/inserts/glass.wgsl`, `crates/phanim-render/src/glass.rs` | `frame/see_through.rs` (what is drawn when); `glass_variant` in `crates/phanim-render/src/shader.rs`; `shaders/inserts/screen_trace.wgsl`; `shaders/shadow_tint*.wgsl` and `shadow_tints.rs`; `glass_layers` in `renderer/pbr_quality.py`; `tests/test_glass.py` |
| Change glTF import | `mobject/types/three_d_model.py`, `crates/phanim-import/src/gltf.rs` | `shaders/gltf_surface.wgsl`, `tests/test_gltf.py` |
| Change the lamps that light surfaces without ray tracing | `crates/phanim-render/src/lamps.rs`, `shaders/inserts/lamps.wgsl` | `fs_lamps` in `shaders/voxel_cones.wgsl`; `pbr_lamp_highlights` in `shaders/inserts/pbr.wgsl`; `voxel_listed_share` in `shaders/inserts/voxel_store.wgsl`; `find_lamps` in `frame/ahead.rs`; `lamps` and `lamp_cones` in `renderer/pbr_quality.py` |
| Change which surfaces emit light | `crates/phanim-render/src/emitters.rs` | `RtEmitter` in `shaders/inserts/pbr_rt.wgsl`; `crates/phanim-render/src/acceleration.rs` |
| Change RT shadows/AO/refraction | `shaders/inserts/pbr_rt.wgsl`, `crates/phanim-render/src/acceleration.rs` | TLAS eligibility in `crates/phanim-render/src/frame/ray_tracing.rs`; `tests/test_renderer_rust.py` (`RayTracingShadingTests`) |
| Change what the profiler measures | `phanimlib/scene/profiler.py` | `Window._end_profiled_frame`, `crates/phanim-render/src/timing.rs` (GPU marks and CPU laps), `crates/phanim-window/src/debug_window/sections.rs` (names and tooltips); `tests/test_profiler.py` |
| Change the renderer, scene or memory tab | `phanimlib/scene/inspector.py`, `crates/phanim-window/src/debug_window/pages.rs` | `crates/phanim-python/src/window.rs`; draw counts in `crates/phanim-render/src/frame/counts.rs`, groups of memory in `crates/phanim-render/src/memory.rs`; `tests/test_inspector.py` |
| Change reload behavior | `phanimlib/scene/reload.py`, `phanimlib/__main__.py`, `scene/scene.py` | `module_loader.py`, `window.py`, timeline state restore |
| Change which plays a reload skips | `phanimlib/scene/fast_forward.py`, `scene/code_changes.py` | `_engine/carry.py`, `TimelineCarrier` in `crates/phanim-python/src/timeline.rs`; `tests/tools/check_fast_forward.py` |
| Add a CLI/config option | `phanimlib/config.py` | `default_config.yml` and its consumer |

## Tests and development tools

Run CPU tests with `uv run python -m unittest discover -s tests`. `tests/` uses
`unittest`; GPU/tool-dependent cases skip cleanly. `parity.py` provides
array/frame comparison plus `shared_renderer()`. `tests/tools/check_gpu.py`
runs the whole suite on a machine with a GPU and lists what was skipped.

- **Engine/math:** `test_core_math.py`, `test_geometry_rust.py`,
  `test_import_rust.py`, `test_engine_expr.py`,
  `test_engine_storage.py`, `test_public_api.py` (fixture
  `tests/fixtures/public_api.json`; regenerate only for deliberate API changes
  with `tests/tools/record_public_api.py`, which shares
  `tests/tools/public_api_snapshot.py` with the test).
- **Mobjects/animation:** `test_mobject.py`, `test_animation.py`, `test_changing.py`,
  `test_coordinate_systems.py`, `test_field_lines.py`,
  `test_implicit_surface.py`, `test_matrix.py`, `test_pbr.py`,
  `test_physics.py`, `test_planet.py`, `test_star.py`,
  `test_style_postprocess_animation.py`, `test_typst.py`, `test_gltf.py`,
  `test_wave_optics.py`.
- **Scene/timeline/UI:** `test_timeline.py`, `test_timeline_rust.py`,
  `test_timeline_frames.py` (every recorded frame against the video's),
  `test_reload.py` (the hot reload loop on a window without a surface),
  `test_profiler.py` and `test_inspector.py` (what the debug window shows),
  `test_fast_forward.py` (skipped plays against a run in full; all example
  scenes: `tests/tools/check_fast_forward.py`), a check that recorded buffers come back
  bit for bit (`tests/tools/check_recipes.py`),
  `test_moving_surfaces.py` (world points of moving surfaces against recorded ones),
  `test_camera_frame.py`, `test_camera_keyframes.py`, `test_camera_follow.py`,
  `test_window_rust.py`, `test_sounds.py`, `test_output_files.py` (output names
  and which scene the command line picks).
- **GPU/rendering:** `test_renderer_rust.py`, `test_shadows.py`, `test_pbr_quality.py`, `test_voxel_gi.py`, `test_reflections.py`, `test_glass.py`,
  `test_temporal_history.py`, `test_golden_renders.py`
  (compares `tests/golden_scenes.py` renders with `tests/goldens/`; record with
  `tests/tools/make_goldens.py`).
- **Helpers/fixtures:** `tests/scenes.py` (scenes for `render_compare.py`),
  `tests/golden_scenes.py`, `tests/fixtures/` (glTF and public-API fixtures;
  glTF fixtures made by `tests/tools/make_gltf_fixtures.py`, `moving_surfaces.npz`
  by `tests/tools/make_moving_fixture.py`), `tests/tools/`.
- **Manual checks (need a window/GPU):** `long_preview.py`, `bounding_box.py`,
  `preview_window.py`, `readback.py`, `render_compare.py`, `surface_order.py`.

## Adding a public feature safely

1. Put code beside the closest existing feature. Renderer/shader changes usually
   span `phanimlib/renderer/`, `phanimlib/shaders/`, and `crates/phanim-render/`
   (read `crates/phanim-render/AGENTS.md`).
2. For new `Mobject`s preserve copy/restore/snapshot behavior; for new
   `Animation`s keep `begin`/`interpolate`/`finish` deterministic so timeline
   seeks reconstruct the same state.
3. Export user-facing classes from `phanimlib/__init__.py`, add a focused test
   under `tests/`, and add a showcase scene only when asked.
4. Document usage on the matching `USAGE/` page and update this file when the
   structure changes.
5. Renderer changes must work in both preview (window + interactive timeline)
   and movie (`SceneFileWriter`) paths.
