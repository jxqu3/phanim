# AGENTS.md

Window host and HUD invariants. Read before changing `crates/phanim-window/`
or `phanimlib/window.py`.

- The preview window is Windows-only (Rust winit host). Presenting never
  resizes the swapchain. Wheel: positive `dy` scrolls down.
- The window opens its device with `WindowOptions.open_device`, which is `phanim_render::open_device`
  (`crates/phanim-render/src/device.rs`). The renderer shares that device, so ask for features and
  limits only there.
- The preview HUD is egui in `phanim-window` (custom mesh renderer; do not add
  `egui-wgpu` unless its wgpu version matches). Widgets send `OverlayAction`s;
  playback stays in `SceneTimeline`, the ray tracing, effects, render scale
  and tone curve settings in `Window` (it outlives reloads), and the FSR toggle and sharpness
  in the presenter. HUD buttons, sliders and lists must not keep focus: egui would
  react to Space and the arrow keys, which belong to the scene. A new
  egui `Area` appears one present late. Icons are drawn in `ui.rs`; do not add
  an icon font or image without checking its license.
- The debug window (`debug_window/`) has its events and layout on the thread that presents the
  preview, so nothing there may wait. Presenting waits for all the GPU work on the same queue (13 ms
  in `CyberpunkStreet`), so `painter.rs` has its own thread and device. Keep them apart, and
  keep that device while the window is closed (`DebugDevice`), since some are never closed. Also
  judge changes by the gaps between the preview's frames, since the average fps hides them.
- What `debug_window/profiler.rs` computes from all 600 frames belongs in `Numbers`, which is made 4 times
  a second. The graph is drawn up to 30 times a second and shares the preview's thread.
- The user can close the window at any time in the middle of a frame, so commands of `WindowHost` do nothing
  once it is closed. Only a window thread that failed is an error.
- `presenter.rs` splits a present into `PresentTimes` (interface, encoding, waiting) and times its GPU passes
  with marks. No test notices a new stage without either: its time counts for a neighbor. Waiting for the
  screen or the GPU always goes to `waiting`, or the profiler blames the CPU for it.
