# AGENTS.md

Window host and HUD invariants. Read before changing `crates/phanim-window/`
or `phanimlib/window.py`.

- The preview window is Windows-only (Rust winit host). Presenting never
  resizes the swapchain. Wheel: positive `dy` scrolls down.
- The preview HUD is egui in `phanim-window` (custom mesh renderer; do not add
  `egui-wgpu` unless its wgpu version matches). Widgets send `OverlayAction`s;
  playback stays in `SceneTimeline`, the ray tracing and effects toggles in
  `Window` (it outlives reloads), and the FSR toggle in the presenter. HUD
  buttons must not be focusable: egui would click a focused one on Space. A new
  egui `Area` appears one present late. Icons are drawn in `ui.rs`; do not add
  an icon font or image without checking its license.
