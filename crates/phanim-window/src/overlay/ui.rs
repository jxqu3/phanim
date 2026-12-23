//! Widgets of the interactive overlay: transport bar, render toggles, FPS counter
//! and debug panel.

use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, pos2, vec2};

use super::{FsrStatus, OverlayAction, OverlayState, Toggle};

fn panel_fill() -> Color32 {
    Color32::from_rgba_unmultiplied(16, 16, 16, 212)
}

fn panel_stroke() -> Stroke {
    Stroke::new(1.0, Color32::from_gray(70))
}

/// Draw whichever overlay parts are enabled. Returns where the clickable ones are.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    ctx: &egui::Context,
    state: &OverlayState,
    fps: f32,
    fps_visible: bool,
    debug_visible: bool,
    frame_time_ms: f32,
    target_size: (u32, u32),
    fsr: FsrStatus,
    actions: &mut Vec<OverlayAction>,
) -> Vec<egui::Rect> {
    let mut panel_rects = Vec::new();
    if state.visible {
        panel_rects.push(transport(ctx, state, actions));
    }
    if state.toggles_visible {
        panel_rects.push(render_toggles(ctx, state, fsr, actions));
    }
    if fps_visible {
        fps_counter(ctx, fps);
    }
    if debug_visible {
        debug_panel(ctx, state, fps, frame_time_ms, target_size);
    }
    panel_rects
}

fn render_toggles(
    ctx: &egui::Context,
    state: &OverlayState,
    fsr: FsrStatus,
    actions: &mut Vec<OverlayAction>,
) -> egui::Rect {
    let mut button = |ui: &mut egui::Ui,
                      icon: ToggleIcon,
                      toggle: Toggle,
                      action: fn(bool) -> OverlayAction,
                      unavailable: &str| {
        if toggle_button(ui, icon, toggle, unavailable).clicked() && toggle.available {
            actions.push(action(!toggle.enabled));
        }
    };
    egui::Area::new(egui::Id::unique("phanim_render_toggles"))
        .order(egui::Order::Foreground)
        .anchor(Align2::RIGHT_TOP, vec2(-10.0, 10.0))
        .interactable(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(panel_fill())
                .stroke(panel_stroke())
                .corner_radius(8)
                .inner_margin(4)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.horizontal(|ui| {
                        button(
                            ui,
                            ToggleIcon::RayTracing,
                            state.ray_tracing_toggle,
                            OverlayAction::SetRayTracing,
                            "nothing here is ray traced, or the GPU cannot do it",
                        );
                        button(
                            ui,
                            ToggleIcon::Effects,
                            state.effects_toggle,
                            OverlayAction::SetEffects,
                            "the scene has none",
                        );
                        button(
                            ui,
                            ToggleIcon::Fsr,
                            fsr,
                            OverlayAction::SetFsr,
                            "needs a render_scale below 1",
                        );
                    });
                });
        })
        .response
        .rect
}

#[derive(Clone, Copy)]
enum ToggleIcon {
    RayTracing,
    Effects,
    Fsr,
}

impl ToggleIcon {
    fn name(self) -> &'static str {
        match self {
            Self::RayTracing => "Ray tracing",
            Self::Effects => "Post-processing effects",
            Self::Fsr => "FSR upscaling",
        }
    }
}

/// An icon button: blue while on, white while off, dark while unavailable.
fn toggle_button(
    ui: &mut egui::Ui,
    icon: ToggleIcon,
    toggle: Toggle,
    unavailable: &str,
) -> egui::Response {
    // Not focusable: Tab and Space belong to the scene, and egui would click a
    // focused button on Space.
    let sense = if toggle.available {
        Sense::CLICK
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(vec2(26.0, 26.0), sense);
    let painter = ui.painter();
    let on = toggle.available && toggle.enabled;
    if on {
        painter.rect_filled(rect, 5, Color32::from_rgb(30, 68, 80));
    }
    if toggle.available && response.hovered() {
        let outline = Stroke::new(1.0, Color32::from_gray(140));
        painter.rect_stroke(rect, 5, outline, egui::StrokeKind::Inside);
    }
    let color = if on {
        Color32::from_rgb(88, 196, 221)
    } else if toggle.available {
        Color32::from_gray(225)
    } else {
        Color32::from_gray(85)
    };
    draw_toggle_icon(painter, rect.center(), icon, color);
    let status = if !toggle.available {
        unavailable
    } else if toggle.enabled {
        "on"
    } else {
        "off"
    };
    response.on_hover_text(format!("{}: {status}", icon.name()))
}

/// The icons are drawn here rather than taken from an icon set.
fn draw_toggle_icon(painter: &egui::Painter, center: Pos2, icon: ToggleIcon, color: Color32) {
    let at = |x: f32, y: f32| center + vec2(x, y);
    let stroke = Stroke::new(1.6, color);
    match icon {
        // A ray bouncing off a surface
        ToggleIcon::RayTracing => {
            painter.line_segment([at(-9.0, 7.0), at(9.0, 7.0)], stroke);
            painter.add(Shape::line(
                vec![at(-7.0, -6.0), at(0.0, 5.0), at(7.0, -6.0)],
                stroke,
            ));
            painter.add(Shape::line(
                vec![at(2.5, -5.0), at(7.0, -6.5), at(8.0, -2.0)],
                stroke,
            ));
        }
        // Sparkles
        ToggleIcon::Effects => {
            for (x, y, size) in [(-2.0, 1.5, 8.5), (6.5, -6.0, 4.0)] {
                let waist = size * 0.24;
                for (dx, dy) in [(waist, size), (size, waist)] {
                    painter.add(Shape::convex_polygon(
                        vec![at(x, y - dy), at(x + dx, y), at(x, y + dy), at(x - dx, y)],
                        color,
                        Stroke::NONE,
                    ));
                }
            }
        }
        // A small frame growing into a large one
        ToggleIcon::Fsr => {
            let small = Rect::from_min_max(at(-8.0, 1.0), at(-1.0, 8.0));
            painter.rect_filled(small, 1, color);
            painter.add(Shape::line(
                vec![
                    at(-8.0, -2.5),
                    at(-8.0, -8.0),
                    at(8.0, -8.0),
                    at(8.0, 8.0),
                    at(2.5, 8.0),
                ],
                stroke,
            ));
            painter.line_segment([at(0.0, 0.0), at(4.5, -4.5)], stroke);
            painter.add(Shape::line(
                vec![at(0.5, -4.5), at(4.5, -4.5), at(4.5, -0.5)],
                stroke,
            ));
        }
    }
}

fn transport(
    ctx: &egui::Context,
    state: &OverlayState,
    actions: &mut Vec<OverlayAction>,
) -> egui::Rect {
    egui::Area::new(egui::Id::unique("phanim_transport"))
        .order(egui::Order::Foreground)
        .anchor(Align2::CENTER_BOTTOM, vec2(0.0, -10.0))
        .interactable(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(panel_fill())
                .stroke(panel_stroke())
                .corner_radius(8)
                .inner_margin(6)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if transport_button(ui, Icon::Rewind).clicked() {
                            actions.push(OverlayAction::Rewind);
                        }
                        let icon = if state.playing {
                            Icon::Pause
                        } else {
                            Icon::Play
                        };
                        if transport_button(ui, icon).clicked() {
                            actions.push(OverlayAction::TogglePlay);
                        }
                        ui.add_space(4.0);
                        let width = (ui.ctx().content_rect().width() - 270.0).clamp(140.0, 640.0);
                        progress_bar(ui, state, width, actions);
                        ui.add_space(8.0);
                        ui.label(
                            RichText::new(format!(
                                "{:.1} / {:.1}",
                                state.current_time, state.total_time
                            ))
                            .monospace()
                            .color(Color32::from_gray(230)),
                        );
                    });
                });
        })
        .response
        .rect
}

#[derive(Clone, Copy)]
enum Icon {
    Play,
    Pause,
    Rewind,
}

fn transport_button(ui: &mut egui::Ui, icon: Icon) -> egui::Response {
    let size = 24.0;
    let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::click());
    let painter = ui.painter();
    if response.hovered() {
        painter.rect_filled(rect, 4, Color32::from_gray(48));
    }
    let center = rect.center();
    let color = Color32::WHITE;
    match icon {
        Icon::Play => {
            painter.add(Shape::convex_polygon(
                vec![
                    pos2(center.x - 3.0, center.y - 6.0),
                    pos2(center.x - 3.0, center.y + 6.0),
                    pos2(center.x + 6.0, center.y),
                ],
                color,
                Stroke::NONE,
            ));
        }
        Icon::Pause => {
            for x in [center.x - 3.0, center.x + 3.0] {
                painter.rect_filled(
                    Rect::from_center_size(pos2(x, center.y), vec2(3.0, 12.0)),
                    1,
                    color,
                );
            }
        }
        Icon::Rewind => {
            painter.rect_filled(
                Rect::from_center_size(pos2(center.x - 8.0, center.y), vec2(2.0, 12.0)),
                1,
                color,
            );
            for offset in [0.0, 7.0] {
                painter.add(Shape::convex_polygon(
                    vec![
                        pos2(center.x - 6.0 + offset, center.y),
                        pos2(center.x + 1.0 + offset, center.y - 6.0),
                        pos2(center.x + 1.0 + offset, center.y + 6.0),
                    ],
                    color,
                    Stroke::NONE,
                ));
            }
        }
    }
    response
}

fn progress_bar(
    ui: &mut egui::Ui,
    state: &OverlayState,
    width: f32,
    actions: &mut Vec<OverlayAction>,
) {
    let (rect, response) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
    let painter = ui.painter();
    let track = Rect::from_center_size(rect.center(), vec2(rect.width(), 6.0));
    painter.rect_filled(track, 3, Color32::from_gray(64));

    let progress = state.progress.clamp(0.0, 1.0) as f32;
    if progress > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(track.min, vec2(track.width() * progress, track.height())),
            3,
            Color32::from_rgb(88, 196, 221),
        );
    }
    for fraction in &state.segments {
        let x = track.left() + fraction.clamp(0.0, 1.0) as f32 * track.width();
        painter.line_segment(
            [pos2(x, track.top() - 3.0), pos2(x, track.bottom() + 3.0)],
            Stroke::new(1.0, Color32::from_gray(150)),
        );
    }
    for fraction in &state.slides {
        let x = track.left() + fraction.clamp(0.0, 1.0) as f32 * track.width();
        painter.add(Shape::convex_polygon(
            vec![
                pos2(x, track.top() - 3.0),
                pos2(x - 3.0, track.top() - 8.0),
                pos2(x + 3.0, track.top() - 8.0),
            ],
            Color32::from_rgb(240, 190, 90),
            Stroke::NONE,
        ));
    }
    painter.circle_filled(
        pos2(track.left() + progress * track.width(), track.center().y),
        5.0,
        Color32::WHITE,
    );

    let pointer_fraction = response
        .interact_pointer_pos()
        .map(|pos| ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0) as f64);
    if response.is_pointer_button_down_on()
        && let Some(fraction) = pointer_fraction
    {
        actions.push(OverlayAction::Seek(fraction));
    }
    if response.drag_stopped() || response.clicked() {
        actions.push(OverlayAction::SeekReleased);
    }
}

fn fps_counter(ctx: &egui::Context, fps: f32) {
    egui::Area::new(egui::Id::unique("phanim_fps"))
        .order(egui::Order::Foreground)
        .anchor(Align2::LEFT_TOP, vec2(10.0, 10.0))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(panel_fill())
                .stroke(panel_stroke())
                .corner_radius(5)
                .inner_margin(5)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(format!("{fps:.0} FPS"))
                            .monospace()
                            .color(Color32::from_gray(235)),
                    );
                });
        });
}

fn debug_panel(
    ctx: &egui::Context,
    state: &OverlayState,
    fps: f32,
    frame_time_ms: f32,
    target_size: (u32, u32),
) {
    // Below the render toggles, or in their place while they are hidden.
    let top = if state.toggles_visible { 52.0 } else { 10.0 };
    let pointer = ctx
        .input(|input| input.pointer.latest_pos())
        .map(|pos| format!("{:.0}, {:.0}", pos.x, pos.y))
        .unwrap_or_else(|| "-".to_string());
    let rows = [
        ("fps", format!("{fps:.1}")),
        ("frame time", format!("{frame_time_ms:.2} ms")),
        (
            "timeline",
            format!("{:.2} / {:.2} s", state.current_time, state.total_time),
        ),
        ("progress", format!("{:.1}%", state.progress * 100.0)),
        (
            "frame",
            format!("{} / {}", state.frame_index, state.frame_count),
        ),
        (
            "playing",
            if state.playing { "yes" } else { "no" }.to_string(),
        ),
        (
            "ray tracing",
            if state.ray_tracing { "on" } else { "off" }.to_string(),
        ),
        ("segments", state.segments.len().to_string()),
        ("slides", state.slides.len().to_string()),
        ("surface", format!("{}x{}", target_size.0, target_size.1)),
        ("pointer", pointer),
        ("scene", state.scene_title.clone()),
    ];
    egui::Area::new(egui::Id::unique("phanim_debug"))
        .order(egui::Order::Foreground)
        .anchor(Align2::RIGHT_TOP, vec2(-10.0, top))
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(panel_fill())
                .stroke(panel_stroke())
                .corner_radius(5)
                .inner_margin(8)
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("phanim debug")
                            .font(FontId::monospace(13.0))
                            .strong()
                            .color(Color32::from_gray(240)),
                    );
                    for (key, value) in &rows {
                        ui.label(
                            RichText::new(format!("{key:<10} {value}"))
                                .font(FontId::monospace(12.0))
                                .color(Color32::from_gray(210)),
                        );
                    }
                    ui.label(
                        RichText::new("F11 fps · F12 debug · Tab bar")
                            .font(FontId::monospace(11.0))
                            .color(Color32::from_gray(150)),
                    );
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::RawInput;

    #[test]
    fn transport_fps_and_debug_panels_tessellate() {
        let ctx = egui::Context::default();
        let state = OverlayState {
            visible: true,
            playing: true,
            current_time: 1.0,
            total_time: 4.0,
            progress: 0.25,
            segments: vec![0.5],
            slides: vec![0.75],
            frame_index: 3,
            frame_count: 10,
            ray_tracing: true,
            scene_title: "Demo".to_string(),
            ..Default::default()
        };
        let run = |actions: &mut Vec<OverlayAction>| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
                ..Default::default()
            };
            let output = ctx.run_ui(input, |ui| {
                draw(
                    ui.ctx(),
                    &state,
                    60.0,
                    true,
                    true,
                    16.0,
                    (1280, 720),
                    FsrStatus::default(),
                    actions,
                );
            });
            let egui::FullOutput {
                mut textures_delta,
                shapes,
                pixels_per_point,
                ..
            } = output;
            textures_delta.clear();
            ctx.tessellate(shapes, pixels_per_point)
        };
        let mut actions = Vec::new();
        // A new Area spends its first frame measuring itself invisibly.
        run(&mut actions);
        let primitives = run(&mut actions);
        let vertices: usize = primitives
            .iter()
            .map(|primitive| match &primitive.primitive {
                egui::epaint::Primitive::Mesh(mesh) => mesh.vertices.len(),
                _ => 0,
            })
            .sum();
        assert!(vertices > 0, "the overlay produced no geometry");
    }

    /// Click across the whole toggle panel and collect what it asks for.
    fn sweep_toggles(state: &OverlayState, fsr: FsrStatus) -> Vec<OverlayAction> {
        let ctx = egui::Context::default();
        let mut found = Vec::new();
        let mut run = |events: Vec<egui::Event>| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
                events,
                ..Default::default()
            };
            let mut rects = Vec::new();
            let mut actions = Vec::new();
            ctx.run_ui(input, |ui| {
                actions.clear();
                let size = (1280, 720);
                rects = draw(
                    ui.ctx(),
                    state,
                    60.0,
                    false,
                    false,
                    16.0,
                    size,
                    fsr,
                    &mut actions,
                );
            })
            .textures_delta
            .clear();
            for action in actions {
                if !found.contains(&action) {
                    found.push(action);
                }
            }
            rects
        };
        run(vec![]);
        let panel = run(vec![])[0];
        let mut x = panel.left();
        while x < panel.right() {
            let pos = pos2(x, panel.center().y);
            run(vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                run(vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                }]);
            }
            x += 8.0;
        }
        found
    }

    #[test]
    fn render_toggles_ask_for_the_opposite_state_only_when_available() {
        let on = Toggle {
            enabled: true,
            available: true,
        };
        let off = Toggle {
            enabled: false,
            available: true,
        };
        let mut state = OverlayState {
            toggles_visible: true,
            ray_tracing_toggle: on,
            effects_toggle: off,
            ..Default::default()
        };
        assert_eq!(
            sweep_toggles(&state, off),
            [
                OverlayAction::SetRayTracing(false),
                OverlayAction::SetEffects(true),
                OverlayAction::SetFsr(true),
            ]
        );
        state.ray_tracing_toggle.available = false;
        state.effects_toggle.available = false;
        assert_eq!(sweep_toggles(&state, FsrStatus::default()), []);
    }

    #[test]
    fn a_resting_pointer_gets_a_tooltip_and_then_lets_the_window_idle() {
        let ctx = egui::Context::default();
        super::super::configure(&ctx);
        let state = OverlayState {
            toggles_visible: true,
            ..Default::default()
        };
        let run = |events| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(640.0, 360.0))),
                events,
                ..Default::default()
            };
            let mut rects = Vec::new();
            let mut output = ctx.run_ui(input, |ui| {
                let fsr = FsrStatus::default();
                let size = (640, 360);
                let mut actions = Vec::new();
                rects = draw(
                    ui.ctx(),
                    &state,
                    60.0,
                    false,
                    false,
                    16.0,
                    size,
                    fsr,
                    &mut actions,
                );
            });
            output.textures_delta.clear();
            let tooltip = output.shapes.iter().any(|clipped| {
                matches!(&clipped.shape, Shape::Text(text)
                    if text.galley.text().starts_with("Ray tracing"))
            });
            (rects, super::super::wants_repaint(&output), tooltip)
        };
        run(vec![]);
        let panel = run(vec![]).0[0];
        let mut repaint = {
            let pos = panel.left_center() + vec2(12.0, 0.0);
            run(vec![egui::Event::PointerMoved(pos)]).1
        };
        // Only frames that egui asks for, as in an otherwise idle window.
        let mut tooltip = false;
        let mut frames = 0;
        while repaint {
            (_, repaint, tooltip) = run(vec![]);
            frames += 1;
            assert!(frames < 60, "the overlay never stops asking for frames");
        }
        assert!(tooltip);
    }
}
