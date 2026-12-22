//! Widgets of the interactive overlay: transport bar, FPS counter and debug panel.

use egui::{Align2, Color32, FontId, Rect, RichText, Sense, Shape, Stroke, pos2, vec2};

use super::{OverlayAction, OverlayState};

fn panel_fill() -> Color32 {
    Color32::from_rgba_unmultiplied(16, 16, 16, 212)
}

fn panel_stroke() -> Stroke {
    Stroke::new(1.0, Color32::from_gray(70))
}

/// Draw whichever overlay parts are enabled.
#[allow(clippy::too_many_arguments)]
pub(super) fn draw(
    ctx: &egui::Context,
    state: &OverlayState,
    fps: f32,
    fps_visible: bool,
    debug_visible: bool,
    frame_time_ms: f32,
    target_size: (u32, u32),
    actions: &mut Vec<OverlayAction>,
) -> Option<egui::Rect> {
    let mut transport_rect = None;
    if state.visible {
        transport_rect = Some(transport(ctx, state, actions));
    }
    if fps_visible {
        fps_counter(ctx, fps);
    }
    if debug_visible {
        debug_panel(ctx, state, fps, frame_time_ms, target_size);
    }
    transport_rect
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
        .anchor(Align2::RIGHT_TOP, vec2(-10.0, 10.0))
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
    use egui::{Pos2, RawInput};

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
}
