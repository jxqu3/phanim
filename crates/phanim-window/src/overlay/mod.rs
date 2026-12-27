//! The interactive preview overlay.
//!
//! The transport bar, render toggles, FPS counter and debug panel used to be ordinary mobjects
//! rebuilt by the Python scene every frame. They are now an egui interface
//! inside the Rust window host: Python only pushes [`OverlayState`] and reacts
//! to the [`OverlayAction`]s the widgets produce.
//!
//! Layout lives in [`ui`], the wgpu mesh pass in [`renderer`].

mod renderer;
mod ui;

use std::collections::VecDeque;
use std::time::Instant;

use egui::ViewportId;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::keyboard::{Key, NamedKey};
use winit::window::Window;

use renderer::OverlayRenderer;

/// A snapshot of the timeline, sent by the Python scene with each frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OverlayState {
    /// Whether the transport bar is shown (`timeline.should_show_overlay`).
    pub visible: bool,
    pub playing: bool,
    /// Seconds into the timeline.
    pub current_time: f64,
    /// Total timeline length in seconds.
    pub total_time: f64,
    /// Playhead position, 0 to 1.
    pub progress: f64,
    /// Segment boundaries as fractions of the timeline.
    pub segments: Vec<f64>,
    /// Slide boundaries as fractions of the timeline.
    pub slides: Vec<f64>,
    pub frame_index: i64,
    pub frame_count: i64,
    /// Whether the last presented scene frame used a ray-traced PBR material.
    pub ray_tracing: bool,
    pub scene_title: String,
    /// Whether the timeline is still being built, so that it gets longer.
    pub building: bool,
    /// What the recorded frames take up in memory and in the temporary file.
    pub memory_bytes: u64,
    pub disk_bytes: u64,
    /// Whether the render toggles and the video outline are shown.
    pub toggles_visible: bool,
    pub ray_tracing_toggle: Toggle,
    pub effects_toggle: Toggle,
    /// The size of preview frames relative to the window, up to 1.
    pub render_scale: f64,
    /// The tone curves to choose from, and which of them is in use. Python names them.
    pub tone_mappings: Vec<String>,
    pub tone_mapping: usize,
    /// The part of the window's width and height that the video covers, around the center.
    /// The rest shows more of the scene than is written.
    pub video_extent: (f64, f64),
}

/// A render feature the HUD can switch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Toggle {
    pub enabled: bool,
    /// Whether switching it changes the current frame; greyed out otherwise.
    pub available: bool,
}

/// The FSR settings, which the presenter owns rather than the Python scene.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FsrStatus {
    pub toggle: Toggle,
    /// From 0 to 1.
    pub sharpness: f64,
}

/// An intent from an overlay widget, handled by the Python timeline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OverlayAction {
    TogglePlay,
    Rewind,
    Seek(f64),
    SeekReleased,
    SetRayTracing(bool),
    SetEffects(bool),
    SetFsr(bool),
    SetRenderScale(f64),
    SetSharpness(f64),
    /// An index into [`OverlayState::tone_mappings`].
    SetToneMapping(usize),
}

impl OverlayAction {
    /// Name used by the Python event payload.
    pub fn name(self) -> &'static str {
        match self {
            Self::TogglePlay => "toggle_play",
            Self::Rewind => "rewind",
            Self::Seek(_) => "seek",
            Self::SeekReleased => "seek_released",
            Self::SetRayTracing(_) => "set_ray_tracing",
            Self::SetEffects(_) => "set_effects",
            Self::SetFsr(_) => "set_fsr",
            Self::SetRenderScale(_) => "set_render_scale",
            Self::SetSharpness(_) => "set_sharpness",
            Self::SetToneMapping(_) => "set_tone_mapping",
        }
    }

    /// Numeric payload used by the Python event payload.
    pub fn value(self) -> f64 {
        match self {
            Self::Seek(fraction) => fraction,
            Self::SetToneMapping(index) => index as f64,
            Self::SetRenderScale(value) | Self::SetSharpness(value) => value,
            Self::SetRayTracing(on) | Self::SetEffects(on) | Self::SetFsr(on) => {
                f64::from(u8::from(on))
            }
            _ => 0.0,
        }
    }
}

/// Rolling frame-rate estimate for the FPS counter and debug panel.
#[derive(Default)]
struct FpsMeter {
    frame_times: VecDeque<Instant>,
    fps: f32,
    frame_time_ms: f32,
    last_frame: Option<Instant>,
}

impl FpsMeter {
    /// Count one presented frame at `now`.
    fn note_present(&mut self, now: Instant) {
        if let Some(last) = self.last_frame {
            self.frame_time_ms = now.duration_since(last).as_secs_f32() * 1000.0;
        }
        self.last_frame = Some(now);
        self.frame_times.push_back(now);
        while let Some(front) = self.frame_times.front() {
            if now.duration_since(*front).as_secs_f32() > 1.0 {
                self.frame_times.pop_front();
            } else {
                break;
            }
        }
        if let (Some(first), Some(last)) = (self.frame_times.front(), self.frame_times.back()) {
            let elapsed = last.duration_since(*first).as_secs_f32();
            if elapsed > 1.0e-6 {
                self.fps = (self.frame_times.len().saturating_sub(1)) as f32 / elapsed;
            }
        }
    }

    fn fps(&self) -> f32 {
        self.fps
    }

    fn frame_time_ms(&self) -> f32 {
        self.frame_time_ms
    }
}

fn configure(ctx: &egui::Context) {
    ctx.set_visuals(egui::Visuals::dark());
    // Icon buttons are named by their tooltips, so show those at once.
    ctx.global_style_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.show_tooltips_only_when_still = false;
    });
}

/// Whether egui has to run again even if nothing happens, as a new tooltip does.
fn wants_repaint(output: &egui::FullOutput) -> bool {
    output
        .viewport_output
        .get(&ViewportId::ROOT)
        .is_some_and(|viewport| viewport.repaint_delay.is_zero())
}

/// Owns the egui context, its winit input state and the mesh renderer.
pub struct InteractiveOverlay {
    ctx: egui::Context,
    input: egui_winit::State,
    renderer: OverlayRenderer,
    state: OverlayState,
    fps_visible: bool,
    debug_visible: bool,
    fps: FpsMeter,
    actions: Vec<OverlayAction>,
    repaint: bool,
    /// Last clickable panel rectangles in egui points, for pointer capture.
    panel_rects: Vec<egui::Rect>,
    cursor: Option<egui::Pos2>,
}

impl InteractiveOverlay {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat, window: &Window) -> Self {
        let ctx = egui::Context::default();
        configure(&ctx);
        let input = egui_winit::State::new(
            ctx.clone(),
            ViewportId::ROOT,
            window,
            Some(window.scale_factor() as f32),
            None,
            Some(device.limits().max_texture_dimension_2d as usize),
        );
        Self {
            ctx,
            input,
            renderer: OverlayRenderer::new(device, target_format),
            state: OverlayState::default(),
            // The FPS counter kept its place from the old HUD; F11 hides it.
            fps_visible: true,
            // Detailed diagnostics are opt-in with F12.
            debug_visible: false,
            fps: FpsMeter::default(),
            actions: Vec::new(),
            repaint: false,
            panel_rects: Vec::new(),
            cursor: None,
        }
    }

    pub fn set_state(&mut self, state: OverlayState) {
        self.state = state;
    }

    pub fn state(&self) -> &OverlayState {
        &self.state
    }

    /// Count one presented frame and refresh the rolling FPS estimate.
    pub fn note_present(&mut self) {
        self.fps.note_present(Instant::now());
    }

    pub fn fps(&self) -> f32 {
        self.fps.fps()
    }

    pub fn fps_visible(&self) -> bool {
        self.fps_visible
    }

    pub fn debug_visible(&self) -> bool {
        self.debug_visible
    }

    pub fn toggle_fps(&mut self) {
        self.fps_visible = !self.fps_visible;
    }

    pub fn toggle_debug(&mut self) {
        self.debug_visible = !self.debug_visible;
    }

    /// Feed one winit event to egui. Returns whether egui wants the event.
    pub fn on_window_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                let scale = window.scale_factor().max(1.0e-6);
                self.cursor = Some(egui::pos2(
                    position.x as f32 / scale as f32,
                    position.y as f32 / scale as f32,
                ));
            }
            WindowEvent::CursorLeft { .. } => self.cursor = None,
            _ => {}
        }
        if let WindowEvent::KeyboardInput {
            event:
                KeyEvent {
                    logical_key,
                    state: ElementState::Pressed,
                    repeat: false,
                    ..
                },
            ..
        } = event
        {
            match logical_key {
                Key::Named(NamedKey::F11) => self.toggle_fps(),
                Key::Named(NamedKey::F12) => self.toggle_debug(),
                _ => {}
            }
        }
        let consumed = self.input.on_window_event(window, event).consumed;
        let over_panel = matches!(
            event,
            WindowEvent::MouseInput { .. } | WindowEvent::MouseWheel { .. }
        ) && self
            .cursor
            .is_some_and(|cursor| self.panel_rects.iter().any(|rect| rect.contains(cursor)));
        consumed || over_panel
    }

    /// Run the interface for this frame and upload its meshes.
    ///
    /// Returns whether anything was drawn. Must be followed by [`Self::render`]
    /// in an open pass before presenting.
    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        window: &Window,
        target_size: (u32, u32),
        fsr: FsrStatus,
    ) -> bool {
        if !(self.state.visible
            || self.state.toggles_visible
            || self.fps_visible
            || self.debug_visible)
        {
            // Keep egui's input queue from growing while the HUD is hidden.
            drop(self.input.take_egui_input(window));
            self.panel_rects.clear();
            self.repaint = false;
            return false;
        }

        let raw_input = self.input.take_egui_input(window);
        let mut actions = Vec::new();
        let mut panel_rects = Vec::new();
        let output = self.ctx.run_ui(raw_input, |ui| {
            // A discarded pass runs this closure again; keep only the final pass's intents.
            actions.clear();
            panel_rects = ui::draw(
                ui.ctx(),
                &self.state,
                self.fps.fps(),
                self.fps_visible,
                self.debug_visible,
                self.fps.frame_time_ms(),
                target_size,
                fsr,
                &mut actions,
            );
        });
        self.panel_rects = panel_rects;
        self.repaint = wants_repaint(&output);
        let egui::FullOutput {
            platform_output,
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = output;
        self.input.handle_platform_output(window, platform_output);
        let primitives = self.ctx.tessellate(shapes, pixels_per_point);
        self.renderer.prepare(
            device,
            queue,
            &primitives,
            &textures_delta,
            pixels_per_point,
            target_size,
        );
        self.actions.extend(actions);
        !primitives.is_empty()
    }

    /// Record the prepared meshes into an open render pass.
    pub fn render<'pass>(&'pass self, pass: &mut wgpu::RenderPass<'pass>) {
        self.renderer.render(pass);
    }

    /// Widget intents not yet drained by [`Self::take_actions`].
    pub fn actions(&self) -> &[OverlayAction] {
        &self.actions
    }

    /// Whether the last interface run needs another frame to finish.
    pub fn wants_repaint(&self) -> bool {
        self.repaint
    }

    pub fn take_actions(&mut self) -> Vec<OverlayAction> {
        std::mem::take(&mut self.actions)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn overlay_actions_expose_python_payloads() {
        assert_eq!(OverlayAction::TogglePlay.name(), "toggle_play");
        assert_eq!(OverlayAction::Rewind.name(), "rewind");
        assert_eq!(OverlayAction::SeekReleased.name(), "seek_released");
        assert_eq!(OverlayAction::Seek(0.25).name(), "seek");
        assert_eq!(OverlayAction::Seek(0.25).value(), 0.25);
        assert_eq!(OverlayAction::TogglePlay.value(), 0.0);
        assert_eq!(OverlayAction::SetRayTracing(true).name(), "set_ray_tracing");
        assert_eq!(OverlayAction::SetEffects(true).name(), "set_effects");
        assert_eq!(OverlayAction::SetFsr(true).name(), "set_fsr");
        assert_eq!(OverlayAction::SetFsr(true).value(), 1.0);
        assert_eq!(
            OverlayAction::SetRenderScale(0.5).name(),
            "set_render_scale"
        );
        assert_eq!(OverlayAction::SetRenderScale(0.5).value(), 0.5);
        assert_eq!(OverlayAction::SetSharpness(0.5).name(), "set_sharpness");
        assert_eq!(OverlayAction::SetSharpness(0.5).value(), 0.5);
        assert_eq!(OverlayAction::SetFsr(false).value(), 0.0);
        assert_eq!(OverlayAction::SetToneMapping(3).name(), "set_tone_mapping");
        assert_eq!(OverlayAction::SetToneMapping(3).value(), 3.0);
    }

    #[test]
    fn overlay_state_defaults_to_hidden_and_idle() {
        let state = OverlayState::default();
        assert!(!state.visible);
        assert!(!state.playing);
        assert_eq!(state.progress, 0.0);
        assert!(state.segments.is_empty());
        assert!(!state.ray_tracing);
    }

    #[test]
    fn fps_meter_averages_recent_frames_and_drops_old_ones() {
        let mut meter = FpsMeter::default();
        let start = Instant::now();
        for step in 0..=10 {
            meter.note_present(start + Duration::from_millis(step * 16));
        }
        // Ten 16 ms intervals in 160 ms.
        assert!((meter.fps() - 62.5).abs() < 0.5, "fps was {}", meter.fps());
        assert!((meter.frame_time_ms() - 16.0).abs() < 0.5);

        // A two second gap is outside the one second window, so it is dropped.
        meter.note_present(start + Duration::from_secs(2));
        assert!(meter.fps() > 0.0);
    }
}
