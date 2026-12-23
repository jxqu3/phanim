# AGENTS.md

Window host and HUD invariants. Read before changing `crates/phanim-window/`
or `phanimlib/window.py`.

- The preview window is Windows-only (Rust winit host). Presenting never
  resizes the swapchain. Wheel: positive `dy` scrolls down.
- The preview HUD is egui in `phanim-window` (custom mesh renderer; do not add
  `egui-wgpu` unless its wgpu version matches). Widgets send `OverlayAction`s;
  playback stays in `SceneTimeline`. A new egui `Area` appears one present late.
