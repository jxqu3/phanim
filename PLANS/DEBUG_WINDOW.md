# Plan: a debug window with a profiler

`F12` opens a second window with tabs for an overview, a profiler, the renderer, the scene and memory. The profiler shows where each frame of the preview spends its CPU and GPU time.

**Status:** all phases are done. Phase V waits at its gate for the user to accept the window.

| Phase                          | Size | Status |
| ------------------------------ | ---- | ------ |
| I. The window                  | M    | done   |
| II. Measuring                  | L    | done   |
| III. The profiler tab          | M    | done   |
| IV. Renderer, scene and memory | M    | done   |
| V. Documentation and checks    | S    | done   |

Work stops at every gate for the user to try the result.

Each phase runs clippy, the cargo tests of the crates it changed and the Python tests of that area. The whole suite, the goldens and the benchmarks run in phase V, and also in phase II, which changes the renderer.

## Problem

- The `F12` panel covers the scene, and has no room for more than a short list.
- It shows one frame time. That is the time between two pictures, so it says 16.7 ms whether a frame took 2 ms of work or 16.
- `GpuTimer` (`crates/phanim-render/src/timing.rs`) already times the sections of a frame, but reading it waits for the GPU. It suits benchmarks, not a running preview.
- Nothing measures the CPU side, except separate benchmarks. A slow updater can only be found with an outside profiler.

## Goal

- One key shows which part of a frame is slow, on the CPU and on the GPU, down to the updater or animation by name.
- Users can time their own code as a named row.
- A spike can be looked at after it happened.
- With the window closed, the preview is as fast as today. Open, it costs at most 0.5 ms of CPU time per frame.
- Written frames do not change.

## Decisions

Chosen by the user:

| Topic       | Decision                                                                                                             |
| ----------- | -------------------------------------------------------------------------------------------------------------------- |
| `F12`       | Opens and closes the window. The panel over the scene goes away, and the tone curve list moves to the window         |
| CPU detail  | Engine stages, each updater and animation by name, and a public API for custom scopes                                |
| Display     | A graph of recent frames above a CPU and a GPU table. Pausing and clicking a frame shows that frame                  |
| Other tabs  | Renderer, scene and memory, besides the overview and the profiler                                                    |

Proposed, and confirmed together with this plan:

| Topic                       | Proposal                                                                                  | Reason                                                                                              |
| --------------------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Custom scopes               | `with self.profile("physics"):` on `Scene`. Does nothing while the window is closed or a video is written | Short, needs no import, and can stay in the code                                    |
| Who draws the window        | The window thread, from the last data it got, at most 30 times a second                    | It still answers while Python is busy, which is when it is needed most                              |
| Waiting                     | Waiting for the next picture or for vsync has its own row, and does not count as CPU work  | Otherwise every frame seems to take 16.7 ms                                                         |
| Building ahead              | Work of `construct()` between two pictures is a separate top row and color                | The preview builds ahead in spare time. Mixed in, it would hide what playback costs                 |
| History                     | The last 600 frames, 10 seconds at 60 fps                                                 | Enough to stop and look for a spike                                                                 |
| Closing                     | Its close button closes only it. Closing the preview closes both. A hot reload keeps it    | The preview is the main window                                                                      |
| Keys                        | Apart from `F12`, keys pressed in the debug window do not reach the scene                 | Typing or clicking there should not change the scene                                                |

## Limits

- The preview draws a picture only when something changes. A paused scene adds no frames, so the graph stands still.
- GPU times arrive 1 to 3 frames late. Each is stored with the number of its frame, so the two sides still match.
- GPU sections are measured between timestamps. The GPU can overlap work of neighbouring sections, so a single section is less exact than the sum.
- A GPU with little to do slows its clock down, and then the same work takes longer. Times of light scenes are not comparable with those of heavy ones.
- A GPU without timestamps shows only the CPU table, with a line that says why.
- The preview window exists only on Windows, and so does this one.

---

## Phase I. The window

**What:** `F12` opens a second window with the overview tab, which holds everything the panel has today.

**Why:** all later phases need a place to show their data. It also has the largest unknown, two windows on one event loop, so it goes first.

**How:** a second window in the host (A), then the move of the panel (B).

**Why this way:** the overview needs no new data, so a fault in this phase can only come from the window.

### A. A second window in the host

**What:** the window thread owns a debug window beside the preview.

**Why:** `App::window_event` ignores the window's ID today, so events of a second window would be taken for the preview's, down to closing it.

**How:**
1. Keep the `wgpu::Instance` in `WgpuPresenter`, which drops it today. A surface for a second window needs it.
2. Add `crates/phanim-window/src/debug_window/` with the winit window, its surface, and its own egui context, input state and `OverlayRenderer`. Create it on the first `F12` and drop it on close.
3. Send events in `App::window_event` by window ID. Those of the debug window go only to its egui.
4. Paint and present it on a thread and a GPU device of its own (`painter.rs`), see the results below. If it is still busy with one picture, the next one waits for its turn.
5. Redraw on new data and on input, at most 30 times a second, with `ControlFlow::WaitUntil`. Skip it while minimized.
6. Open it beside the preview if there is room, or else on the side of the monitor with more space. Above a full-screen preview, make it an owned window, so that it stays in front. Remember its place until the preview closes.

**Why this way:** the event loop and the egui renderer exist. Events and layout take 0.25 ms, so they can stay on the window thread, where the data is. egui's own multi-window support expects `egui-wgpu`, which this crate avoids.

### B. The overview tab

**What:** the rows of the panel and the tone curve list, in the new window.

**Why:** the user chose to replace the panel.

**How:**
1. Move `debug_panel` and `tone_mapping_box` from `overlay/ui.rs` to `debug_window/`, and take `debug_visible` out of the overlay.
2. Send the actions of the debug window through the same `OverlayAction` events, so Python handles the tone curve as before.
3. Tell Python with a new event when the window opens or closes, and which tab is shown. Python then prepares only the data that is on screen.
4. Move the tests of the panel along with it, and test that events go to the right window.

**Why this way:** Python stays the owner of the tone curve setting, which already survives reloads.

**Gate I:** the window opens, closes, resizes and survives a hot reload, on a normal and a full-screen preview. Closing it leaves the preview running. The preview keeps its frame rate with the window open, measured on `CyberpunkStreet` and on a 2D scene.

**Result:** all of this holds, at normal size and full screen.

- **The window thread could not present both windows, as first planned.** Presenting waits until the GPU is done with everything on the queue, also in `Mailbox` mode: 13 ms in the median and up to 95. The average stayed at 60 fps, but the pictures came unevenly. With a thread and a device of its own, the debug window no longer holds up the preview.

  | `CyberpunkStreet`, gaps over 25 ms in 7 s, five runs | Closed | Open |
  | --- | --- | --- |
  | One thread and device for both | 0 to 14 | 0 to 117 |
  | Its own thread and device | 0 to 1 | 0 |

- For phase II: work of the debug window on its own device does not show up in the GPU times of the preview, but it can still slow them down a little.
- Found on the way: B-155, which phase IV fixed.

## Phase II. Measuring

**What:** each frame yields a record with its CPU and GPU times.

**Why:** the profiler tab only displays what is measured here.

**How:** the CPU (A), custom scopes (B), the GPU (C), then one record per frame (D).

**Why this way:** the data can be tested without a window, before any of it is drawn.

### A. CPU times

**What:** a tree of named sections for each frame.

**Why:** Python does most of the work outside of drawing, and nothing measures it.

**How:**
1. Add `phanimlib/scene/profiler.py` with a `Profiler`, which the `Window` owns since it outlives reloads. It keeps a stack of open sections, and adds up time and calls per path. A frame ends when its picture was presented.
2. Mark the stages: events, animations, updaters, recording, restoring a state, camera and uniforms, draw list, rendering, presenting, waiting. In the scene's loop, `timeline.py`, `controllers.py`, `Camera` and `RustEngineRenderer`.
3. Name each updater by the function's `__qualname__` and the mobject's type, and each animation by its type. Rows with the same name are added up, with the number of calls.
4. Put work of `construct()` between two calls of `SceneTimeline.pump` under "building". During a reload the old scene draws and the new one is built, so that counts as building too.
5. Time the stages of `Renderer::run_stages` in Rust (sync, textures, records, bind groups, encoding, submit), and return them with the frame. Do the same for the presenter (interface, waiting for the surface, encoding).
6. While off, updaters check a single module variable, and stages get one shared object that does nothing.

**Why this way:** marks in known places cost little and give names that mean something. A sampling profiler or `sys.setprofile` would slow down the code it measures, and show internals instead of parts.

### B. Custom scopes

**What:** `Scene.profile(name)`, a context manager.

**Why:** a long updater or a simulation step has parts that only its author can name.

**How:**
1. Return a section of the profiler, nested under whatever is open: `with self.profile("physics"):`.
2. Sections opened in another thread are ignored, since they do not belong to a frame's stack.
3. Update `tests/fixtures/public_api.json`.

**Why this way:** it uses the same sections as the engine, so custom rows need no code of their own.

### C. GPU times

**What:** the sections of each frame without waiting for the GPU.

**Why:** `GpuTimer::read` waits until the GPU is done, which would slow down what it measures.

**How:**
1. Give `GpuTimer` a ring of read buffers. Each holds a frame number and is read once its mapping is ready. If none is free, that frame has no GPU times.
2. Keep `gpu_timings()` for the benchmarks, with the same section names.
3. Split `post` into its effects (depth copy, denoise, bloom, each custom shader, tone curve) as parts of `post`, so that benchmarks still get the sum. Raise `MAX_MARKS`.
4. Time the presenter too (upscaling, and the interface). `phanim-window` does not depend on `phanim-render`, so it gets the timer through a small trait in `WindowOptions`, as it does `open_device`.
5. Time only while the profiler is shown, and never for written frames.

**Why this way:** the sections and their marks exist and are used by all GPU benchmarks. Only the way they are read has to change.

### D. One record per frame

**What:** both sides joined, and sent to the window.

**Why:** they are measured in different places and arrive at different times.

**How:**
1. Number the frames, and send each CPU tree with its number. GPU times follow under the same number.
2. Keep the history in the window thread, in a ring of 600.
3. Send names once and then their index, since they repeat in every frame.

**Why this way:** the window can then pause, scroll and average without asking Python.

**Gate II:** tests cover nesting, frame numbers, a full ring, a reload, and an exception inside a section. The sum of the sections is within 5% of the whole frame, on both sides. GPU sections agree with `gpu_timings()` within 5%. `bench_renderer.py` and `bench_timeline.py` show no difference with profiling off, and at most 0.5 ms per frame with it on. All goldens pass unchanged.

**Result:** passed, with one remark about light scenes below. The whole suite ran on the GPU with nothing skipped.

| Check | Result |
| --- | --- |
| Sections compared with the time between two pictures | 99% or more, waiting included |
| Sections compared with the CPU work alone | 97% in `CyberpunkStreet` (9.7 ms). 90% in a scene that takes 2 ms, where the missing 0.2 ms are spread over many small steps |
| GPU times of the preview compared with `gpu_timings()`, under the same load | within 1% |
| Benchmarks with profiling off | no difference beyond the noise |
| Cost with profiling on | 0.04 ms, 0.06 with 20 updaters and 0.30 with 400 |

- The profiler tab exists already, as two plain lists, since measuring only runs while it is shown. Phase III replaces them. What the sections do not cover will be its "other" row.
- The interface is drawn in the same GPU pass as the picture, so both are timed as `present/window`, and only the upscaling has a time of its own.
- The first five custom shaders of a frame have a GPU time each, and any further ones share one.
- What the profiler takes itself has a row, `profiler`.

## Phase III. The profiler tab

**What:** the graph and the two tables.

**Why:** this is what the user asked for.

**How:** the graph (A), then the tables (B).

**Why this way:** choosing a frame in the graph decides what the tables show.

### A. The graph

**What:** one bar per frame, for CPU and for GPU.

**Why:** averages hide spikes.

**How:**
1. Draw two strips, one for CPU work and one for GPU work, with lines at 16.7 and 33.3 ms. Building has its own color, and waiting is left out.
2. Add a pause button. A click on a bar pauses and picks that frame, and another click or "live" goes back.
3. Scale the height to the slowest 1%, and cut off bars above it, so that one spike does not flatten the rest.

**Why this way:** the painter of egui draws this directly. `egui_plot` would be a new dependency for a chart of bars.

### B. The tables

**What:** a CPU and a GPU table, side by side, or one below the other in a narrow window.

**Why:** they answer which part is slow.

**How:**
1. Show name, last, average and worst time, share of the frame with a bar, and calls. Averages cover the last second. For a picked frame, show its times beside the average.
2. CPU rows fold open into their parts. What a row's parts do not cover is shown as "other".
3. Keep the order of the frame by default, and sort by time on a click. Rows that were not in the last frame stay for a second, so that the table does not jump.
4. Give the sections readable names, with a tooltip on what they do and which setting makes them cheaper.
5. State at the top what limits the frame rate: CPU, GPU or neither.

**Why this way:** the tooltips connect a slow row to something the user can change. Section names such as `cones` mean nothing outside of the engine.

**Gate III:** the user tries it on `CyberpunkStreet`, a ray-traced scene, a scene with a slow updater, and a scene that is still being built. The slow updater is found by its name.

**Result:** passed. Tried on all four kinds of scenes, and accepted by the user.

- A scene with a slow updater, while it was still being built, showed "the CPU, which builds the scene ahead". The updater was found by its name, with 92% of the frame. `RayTracingShowcase` showed the GPU as the limit, with 20 ms per frame.
- **The numbers of the tables change 4 times a second, and not with every picture.** Adding up 600 frames took as long as drawing the window, and nobody can read faster. A picture of the window now takes 0.5 ms, at most 30 times a second, also with 400 updaters.
- "Worst" is the longest time in the whole graph. Within the last second only, a spike would be gone before it is read.
- The graph always reaches up to 16.7 ms, so that a light scene does not look like a heavy one.
- A click takes the slowest frame within 2.5 points, as bars are hardly wider than a pixel. The arrow keys reach the frames beside it.
- A test looks up every section that the code times, so a new one needs a name and a tooltip in `sections.rs`.

## Phase IV. Renderer, scene and memory

**What:** the other three tabs.

**Why:** they explain the times: how much is drawn, by what, and what it takes up.

**How:** one subphase for each.

**Why this way:** they are independent of each other, and each only collects data while it is shown.

### A. Renderer

**What:** what the last frame was drawn with.

**Why:** the settings and counts behind the GPU times.

**How:**
1. Show the GPU, backend, frame size, render scale, upscaler and antialiasing.
2. Count draw calls, triangles and vertices per pass while the frame is encoded, and whether the render bundle was used again.
3. Show the active effects, the PBR quality, shadow maps, voxels and lamps, and `acceleration_info`.

**Why this way:** most of it is known already, and only the draw counts are new.

### B. Scene

**What:** a tree of the mobjects on screen.

**Why:** it shows what a scene really holds, such as leftovers that should have been removed.

**How:**
1. Show type, name, points, updaters and whether each mobject is drawn, with a search field, and the camera's position above.
2. Read it from the state on screen: the recorded one if there is one, or else the live scene. It must not call `give_shown_state()`, which would change the scene.
3. Send only the branches that are open, at most 200 children each and 4 times a second.

**Why this way:** a scene can hold thousands of mobjects, and describing all of them would show up in the profile.

### C. Memory

**What:** what the preview takes up.

**Why:** long scenes and large models can run out of either memory.

**How:**
1. Show recorded frames in memory and on disk against `timeline.memory_budget_mb`, from `timeline_stats()`.
2. Show the GPU total from `Device::generate_allocator_report()`, which wgpu has for Vulkan and DirectX 12.
3. Split it into what the renderer knows: mobject data, textures, frame targets, shadow maps, voxels and ray tracing. The rest is "other".

**Why this way:** wgpu's total is exact but has no categories we choose, and our own counts would miss what wgpu adds.

**Gate IV:** the numbers agree with a scene of known size. Scrubbing and building ahead with the scene tab open leave the recorded frames unchanged, which a test checks.

**Result:** passed, and accepted by the user. Tried on `CyberpunkStreet`, `RayTracingShowcase` and `TextExample`. Tests compare the counts with scenes of known size, and the recorded frames with and without the scene tab. The goldens pass unchanged.

| Cost of collecting a tab (`CyberpunkStreet`) | Time |
| --- | --- |
| Scene | 0.25 to 0.36 ms |
| Scene, with a search through 309 mobjects | 3.0 ms |
| Memory | 0.07 ms |

- **The GPU memory is split by wgpu's own report, and not by counts of our own as planned.** The report names each allocation by its label, so the groups add up to the exact total. Each group folds open to its labels. A resource with an unknown label counts as "other", which holds 0.5 MB in `CyberpunkStreet`.
- A tab is collected at most 4 times a second, and only when a new picture was shown. After a slow collection it waits 20 times as long as that took, so a search through a large scene takes at most 5% of the time.
- Rows that are open stay open after a hot reload, as long as the mobject is in the same place in the tree.
- Draw calls that only fill the screen, such as those of effects, are not counted. The GPU total leaves out the debug window itself and the pictures that wait for the screen.
- Closing the preview during playback often printed an error while the debug window was open (B-155). That is fixed.

## Phase V. Documentation and checks

**What:** the manual, the notes and a last run of all checks.

**Why:** `F12` changes, and there is a new public method.

**How:**
1. Update `USAGE/preview-and-hot-reload.md`, and add a page about finding slow parts of a scene to `USAGE/`.
2. Update `STRUCTURE.md`, and `crates/phanim-window/AGENTS.md` with what tests cannot hold: the second window must never wait, and new stages need a section.
3. Run all checks of the root `AGENTS.md`, `tests/tools/check_gpu.py` and the benchmarks.

**Why this way:** the texts describe what was built, after the gates have settled it.

**Gate V:** all checks pass, and the user accepts the window.

**Result:** all checks pass. It waits for the user to accept the window.

- The whole Python suite ran on the GPU: 565 tests with nothing skipped, and the goldens unchanged. The Rust checks and all cargo tests pass.
- With profiling off, there is no difference beyond the noise. The renderer, timeline and moving benchmarks, which draw without a window, ran five times each, in turns with the commit before the debug window. The ranges of all times overlap. Most medians are within 3%, and the largest increase is 0.01 ms in 0.1 (`seek_restore`).
- `benchmarks/final_rust.json` was not recorded again. In the full run, small CPU times were up to twice as long as in it. In the runs in turns, the old version was slower than the recorded times as well, so that comes from the machine and not from this plan.
- The profiler moved from `USAGE/preview-and-hot-reload.md` to a page of its own, `USAGE/finding-slow-parts.md`, with a list of common causes.
