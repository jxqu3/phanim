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
