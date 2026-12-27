//! Widgets of the interactive overlay: transport bar, render toggles, video outline,
//! FPS counter and debug panel.

use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Sense, Shape, Stroke, pos2, vec2};

use super::{FsrStatus, OverlayAction, OverlayState, Toggle};

/// The lowest render scale the slider offers.
const MIN_RENDER_PERCENT: i32 = 25;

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
        video_outline(ctx, state.video_extent);
        panel_rects.extend(render_toggles(ctx, state, fsr, actions));
    }
    if fps_visible {
        fps_counter(ctx, fps);
    }
    if debug_visible {
        panel_rects.extend(debug_panel(
            ctx,
            state,
            fps,
            frame_time_ms,
            target_size,
            actions,
        ));
    }
    panel_rects
}

/// Mark where the video ends in a window that shows more of the scene. The lines lie just
/// outside of the video, and an edge at the window's border gets none.
fn video_outline(ctx: &egui::Context, (width, height): (f64, f64)) {
    let window = ctx.viewport_rect();
    let pixel = 1.0 / ctx.pixels_per_point();
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::unique("phanim_video_outline"),
    ));
    let line = |min: Pos2, max: Pos2| {
        painter.rect_filled(
            Rect::from_min_max(min, max),
            0.0,
            // Visible on black and on white
            Color32::from_rgba_unmultiplied(128, 128, 128, 190),
        );
    };
    // The space beside the video, in whole physical pixels
    let margin = |extent: f64, size: f32| {
        let hidden = (0.5 * (1.0 - extent) * f64::from(size / pixel)).round() as f32;
        (extent > 0.0 && hidden >= 1.0).then_some(hidden * pixel)
    };
    if let Some(x) = margin(width, window.width()) {
        line(
            pos2(window.left() + x - pixel, window.top()),
            pos2(window.left() + x, window.bottom()),
        );
        line(
            pos2(window.right() - x, window.top()),
            pos2(window.right() - x + pixel, window.bottom()),
        );
    }
    if let Some(y) = margin(height, window.height()) {
        line(
            pos2(window.left(), window.top() + y - pixel),
            pos2(window.right(), window.top() + y),
        );
        line(
            pos2(window.left(), window.bottom() - y),
            pos2(window.right(), window.bottom() - y + pixel),
        );
    }
}

fn render_toggles(
    ctx: &egui::Context,
    state: &OverlayState,
    fsr: FsrStatus,
    actions: &mut Vec<OverlayAction>,
) -> Vec<egui::Rect> {
    let mut button = |ui: &mut egui::Ui,
                      icon: ToggleIcon,
                      toggle: Toggle,
                      action: fn(bool) -> OverlayAction,
                      unavailable: &str| {
        let response = toggle_button(ui, icon, toggle);
        if response.clicked() && toggle.available {
            actions.push(action(!toggle.enabled));
        }
        let status = if !toggle.available {
            unavailable
        } else if toggle.enabled {
            "on"
        } else {
            "off"
        };
        (response, format!("{}: {status}", icon.name()))
    };
    let mut fsr_button = None;
    let panel = egui::Area::new(egui::Id::unique("phanim_render_toggles"))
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
                        let (response, text) = button(
                            ui,
                            ToggleIcon::RayTracing,
                            state.ray_tracing_toggle,
                            OverlayAction::SetRayTracing,
                            "nothing here is ray traced, or the GPU cannot do it",
                        );
                        response.on_hover_text(text);
                        let (response, text) = button(
                            ui,
                            ToggleIcon::Effects,
                            state.effects_toggle,
                            OverlayAction::SetEffects,
                            "the scene has none",
                        );
                        response.on_hover_text(text);
                        fsr_button = Some(button(
                            ui,
                            ToggleIcon::Fsr,
                            fsr.toggle,
                            OverlayAction::SetFsr,
                            "needs a render scale below 100%",
                        ));
                    });
                });
        })
        .response
        .rect;
    let mut rects = vec![panel];
    if let Some((response, text)) = fsr_button {
        rects.extend(upscaling_panel(
            ctx, state, fsr, panel, &response, &text, actions,
        ));
    }
    rects
}

/// The render scale and sharpness sliders, open while the pointer is on the FSR button or on it.
///
/// Not an egui tooltip, which would close when a drag leaves it.
fn upscaling_panel(
    ctx: &egui::Context,
    state: &OverlayState,
    fsr: FsrStatus,
    toggles: egui::Rect,
    button: &egui::Response,
    status: &str,
    actions: &mut Vec<OverlayAction>,
) -> Option<egui::Rect> {
    let id = egui::Id::unique("phanim_upscaling");
    // Where the panel was last frame and whether a slider was held, if open.
    let last: Option<(Rect, bool)> = ctx.data(|data| data.get_temp(id));
    let open = button.hovered()
        || last.is_some_and(|(rect, held)| {
            // Reach over the gap between the button and the panel.
            let reach = vec2(0.0, 8.0);
            held || ctx
                .input(|input| input.pointer.hover_pos())
                .is_some_and(|pos| {
                    rect.expand2(reach).contains(pos) || button.rect.expand2(reach).contains(pos)
                })
        });
    if !open {
        ctx.data_mut(|data| data.remove::<(Rect, bool)>(id));
        return None;
    }
    let mut held = false;
    let rect = egui::Area::new(id)
        // Above the debug panel
        .order(egui::Order::Tooltip)
        .anchor(Align2::RIGHT_TOP, vec2(-10.0, toggles.bottom() + 4.0))
        .interactable(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_gray(24))
                .stroke(panel_stroke())
                .corner_radius(8)
                .inner_margin(8)
                .show(ui, |ui| {
                    ui.set_width(200.0);
                    ui.spacing_mut().slider_width = 200.0;
                    let mut slider = |ui: &mut egui::Ui, name, value, min, action| {
                        let (slider_held, moved) = percent_slider(ui, name, value, min);
                        held |= slider_held;
                        actions.extend(moved.map(action));
                    };
                    slider(
                        ui,
                        "Render scale",
                        state.render_scale,
                        MIN_RENDER_PERCENT,
                        OverlayAction::SetRenderScale as fn(f64) -> OverlayAction,
                    );
                    let active = fsr.toggle.available && fsr.toggle.enabled;
                    ui.add_enabled_ui(active, |ui| {
                        slider(
                            ui,
                            "FSR sharpness",
                            fsr.sharpness,
                            0,
                            OverlayAction::SetSharpness,
                        );
                    });
                    // Last, since its height changes with the scale.
                    ui.label(status);
                });
        })
        .response
        .rect;
    ctx.data_mut(|data| data.insert_temp(id, (rect, held)));
    Some(rect)
}

/// A labelled slider over a fraction, shown in percent. Returns whether it is held,
/// and the fraction it was moved to.
fn percent_slider(ui: &mut egui::Ui, name: &str, value: f64, min: i32) -> (bool, Option<f64>) {
    let current = (value * 100.0).round() as i32;
    let mut percent = current;
    ui.label(format!("{name}: {current}%"));
    // Without the number field, which would take the keyboard.
    let slider = ui.add(
        egui::Slider::new(&mut percent, min..=100)
            .step_by(5.0)
            .show_value(false),
    );
    // The arrow keys belong to the timeline.
    slider.surrender_focus();
    let held = slider.is_pointer_button_down_on();
    let moved = (held && percent != current).then(|| f64::from(percent) / 100.0);
    (held, moved)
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
fn toggle_button(ui: &mut egui::Ui, icon: ToggleIcon, toggle: Toggle) -> egui::Response {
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
    response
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
                                "{:.1} / {:.1}{}",
                                state.current_time,
                                state.total_time,
                                if state.building { "+" } else { "" }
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
    let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::CLICK);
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
    let (rect, response) = ui.allocate_exact_size(vec2(width, 22.0), Sense::CLICK | Sense::DRAG);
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

fn megabytes(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn debug_panel(
    ctx: &egui::Context,
    state: &OverlayState,
    fps: f32,
    frame_time_ms: f32,
    target_size: (u32, u32),
    actions: &mut Vec<OverlayAction>,
) -> Vec<Rect> {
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
        ("memory", megabytes(state.memory_bytes)),
        ("on disk", megabytes(state.disk_bytes)),
        ("segments", state.segments.len().to_string()),
        ("slides", state.slides.len().to_string()),
        ("surface", format!("{}x{}", target_size.0, target_size.1)),
        ("pointer", pointer),
        ("scene", state.scene_title.clone()),
    ];
    let mut list = None;
    let panel = egui::Area::new(egui::Id::unique("phanim_debug"))
        .order(egui::Order::Foreground)
        .anchor(Align2::RIGHT_TOP, vec2(-10.0, top))
        .interactable(true)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(panel_fill())
                .stroke(panel_stroke())
                .corner_radius(5)
                .inner_margin(8)
                .show(ui, |ui| {
                    ui.style_mut().interaction.selectable_labels = false;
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
                    if !state.tone_mappings.is_empty() {
                        list = tone_mapping_box(ui, state, actions);
                    }
                    ui.label(
                        RichText::new("F11 fps · F12 debug · Tab bar")
                            .font(FontId::monospace(11.0))
                            .color(Color32::from_gray(150)),
                    );
                });
        })
        .response
        .rect;
    let mut rects = vec![panel];
    rects.extend(list);
    rects
}

/// Chooses the tone curve of the preview. Returns where its list is, if open.
fn tone_mapping_box(
    ui: &mut egui::Ui,
    state: &OverlayState,
    actions: &mut Vec<OverlayAction>,
) -> Option<Rect> {
    let text = |name: &str| {
        RichText::new(name)
            .font(FontId::monospace(12.0))
            .color(Color32::from_gray(210))
    };
    let current = state.tone_mappings.get(state.tone_mapping);
    ui.horizontal(|ui| {
        ui.label(text(&format!("{:<10}", "tone curve")));
        let shown = egui::ComboBox::from_id_salt("phanim_tone_mapping")
            .width(150.0)
            .selected_text(text(current.map_or("", String::as_str)))
            .show_ui(ui, |ui| {
                for (index, name) in state.tone_mappings.iter().enumerate() {
                    let entry = ui.selectable_label(index == state.tone_mapping, text(name));
                    if entry.clicked() && index != state.tone_mapping {
                        actions.push(OverlayAction::SetToneMapping(index));
                    }
                    entry.surrender_focus();
                }
                // With the frame around the entries
                let margin = ui.style().spacing.menu_margin;
                ui.min_rect() + margin
            });
        // Space and the arrow keys belong to the timeline.
        shown.response.surrender_focus();
        shown.inner
    })
    .inner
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

    /// One frame of the HUD in a 1280x720 window, without the FPS and debug panels.
    fn run_hud(
        ctx: &egui::Context,
        state: &OverlayState,
        fsr: FsrStatus,
        events: Vec<egui::Event>,
    ) -> (Vec<Rect>, Vec<OverlayAction>, egui::FullOutput) {
        run_overlay(ctx, state, fsr, false, events)
    }

    fn run_overlay(
        ctx: &egui::Context,
        state: &OverlayState,
        fsr: FsrStatus,
        debug_visible: bool,
        events: Vec<egui::Event>,
    ) -> (Vec<Rect>, Vec<OverlayAction>, egui::FullOutput) {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
            events,
            ..Default::default()
        };
        let mut rects = Vec::new();
        let mut actions = Vec::new();
        let mut output = ctx.run_ui(input, |ui| {
            actions.clear();
            let size = (1280, 720);
            let ctx = ui.ctx();
            rects = draw(
                ctx,
                state,
                60.0,
                false,
                debug_visible,
                16.0,
                size,
                fsr,
                &mut actions,
            );
        });
        output.textures_delta.clear();
        (rects, actions, output)
    }

    fn mouse_button(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: Default::default(),
        }
    }

    /// Click across the whole toggle panel and collect what it asks for.
    fn sweep_toggles(state: &OverlayState, fsr: FsrStatus) -> Vec<OverlayAction> {
        let ctx = egui::Context::default();
        let mut found = Vec::new();
        let mut run = |events| {
            let (rects, actions, _) = run_hud(&ctx, state, fsr, events);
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
                run(vec![mouse_button(pos, pressed)]);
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
            sweep_toggles(
                &state,
                FsrStatus {
                    toggle: off,
                    ..Default::default()
                }
            ),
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
    fn the_video_outline_comes_and_goes_with_the_toggles() {
        let ctx = egui::Context::default();
        // The window is 1280x720, and a line one pixel wide
        let outline = |toggles_visible, video_extent| {
            let state = OverlayState {
                toggles_visible,
                video_extent,
                ..Default::default()
            };
            // The panel of toggles fades in, and then the window can idle
            let mut frames = 0;
            while super::super::wants_repaint(
                &run_hud(&ctx, &state, FsrStatus::default(), vec![]).2,
            ) {
                frames += 1;
                assert!(frames < 60, "the overlay never stops asking for frames");
            }
            let (rects, actions, output) = run_hud(&ctx, &state, FsrStatus::default(), vec![]);
            let lines: Vec<Rect> = output
                .shapes
                .iter()
                .filter_map(|clipped| match &clipped.shape {
                    Shape::Rect(shape) if shape.rect.width().min(shape.rect.height()) == 1.0 => {
                        Some(shape.rect)
                    }
                    _ => None,
                })
                .collect();
            assert!(actions.is_empty());
            // Only the panel of toggles claims clicks
            assert_eq!(rects.len(), usize::from(toggles_visible));
            lines
        };
        let line = |x0, y0, x1, y1| Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
        assert_eq!(
            outline(true, (0.75, 1.0)),
            [
                line(159.0, 0.0, 160.0, 720.0),
                line(1120.0, 0.0, 1121.0, 720.0),
            ]
        );
        assert_eq!(
            outline(true, (1.0, 0.5)),
            [
                line(0.0, 179.0, 1280.0, 180.0),
                line(0.0, 540.0, 1280.0, 541.0),
            ]
        );
        assert_eq!(outline(false, (0.75, 1.0)), []);
        // The video's own aspect, exactly and with a rounded window size
        assert_eq!(outline(true, (1.0, 1.0)), []);
        assert_eq!(outline(true, (0.9995, 1.0)), []);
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
            let (rects, _, output) = run_hud(&ctx, &state, FsrStatus::default(), events);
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

    #[test]
    fn hovering_fsr_opens_a_render_scale_slider_that_survives_a_drag() {
        let ctx = egui::Context::default();
        super::super::configure(&ctx);
        let mut state = OverlayState {
            toggles_visible: true,
            render_scale: 1.0,
            ..Default::default()
        };
        // At full size FSR is unavailable, but the slider is what makes it useful.
        let mut run = |events| {
            let (rects, actions, _) = run_hud(&ctx, &state, FsrStatus::default(), events);
            for action in &actions {
                if let OverlayAction::SetRenderScale(scale) = action {
                    state.render_scale = *scale;
                }
            }
            (rects, state.render_scale)
        };
        let move_to = |pos| vec![egui::Event::PointerMoved(pos)];
        run(vec![]);
        let toggles = run(vec![]).0[0];
        assert_eq!(run(vec![]).0.len(), 1);

        run(move_to(toggles.right_center() - vec2(14.0, 0.0)));
        let slider = run(vec![]).0[1];
        // Across the gap, and onto the slider, which is below one line of text
        assert_eq!(
            run(move_to(slider.right_top() - vec2(14.0, 2.0))).0.len(),
            2
        );
        let start = slider.right_top() + vec2(-16.0, 38.0);
        run(move_to(start));
        assert_eq!(run(vec![]).1, 1.0);
        run(vec![mouse_button(start, true)]);
        let middle = pos2(slider.center().x, start.y);
        let (_, scale) = run(move_to(middle));
        assert!((0.55..=0.7).contains(&scale), "scale was {scale}");

        // Far outside the panel, but still held
        let outside = pos2(10.0, 600.0);
        run(move_to(outside));
        let (rects, scale) = run(vec![]);
        assert_eq!(rects.len(), 2);
        assert_eq!(scale, 0.25);
        run(vec![mouse_button(outside, false)]);
        run(vec![]);
        assert_eq!(run(vec![]), (vec![toggles], 0.25));
    }

    #[test]
    fn the_sharpness_slider_works_only_while_fsr_does() {
        for active in [true, false] {
            let ctx = egui::Context::default();
            super::super::configure(&ctx);
            let state = OverlayState {
                toggles_visible: true,
                render_scale: 0.5,
                ..Default::default()
            };
            let fsr = FsrStatus {
                toggle: Toggle {
                    enabled: active,
                    available: true,
                },
                sharpness: 0.5,
            };
            let run = |events| run_hud(&ctx, &state, fsr, events);
            run(vec![]);
            let toggles = run(vec![]).0[0];
            let button = toggles.right_center() - vec2(14.0, 0.0);
            run(vec![egui::Event::PointerMoved(button)]);
            let panel = run(vec![]).0[1];
            // Press down the right end of the panel until a slider reacts.
            let mut found = Vec::new();
            let mut y = panel.top() + 4.0;
            while y < panel.bottom() {
                let pos = pos2(panel.right() - 12.0, y);
                run(vec![egui::Event::PointerMoved(pos)]);
                for action in run(vec![mouse_button(pos, true)]).1 {
                    if !found.contains(&action) {
                        found.push(action);
                    }
                }
                run(vec![mouse_button(pos, false)]);
                y += 4.0;
            }
            let mut expected = vec![OverlayAction::SetRenderScale(1.0)];
            if active {
                expected.push(OverlayAction::SetSharpness(1.0));
            }
            assert_eq!(found, expected);
        }
    }

    /// The debug panel of a preview that follows the choice, as Python does.
    struct Panel {
        ctx: egui::Context,
        state: OverlayState,
        chosen: Vec<usize>,
    }

    impl Panel {
        fn new() -> Self {
            let ctx = egui::Context::default();
            super::super::configure(&ctx);
            let names = ["Scene (khronos)", "standard", "khronos", "agx", "aces"];
            let state = OverlayState {
                tone_mappings: names.map(String::from).to_vec(),
                ..Default::default()
            };
            let mut panel = Self {
                ctx,
                state,
                chosen: Vec::new(),
            };
            panel.run(vec![]);
            panel.run(vec![]);
            panel
        }

        /// Where the panel is, and its list if that is open.
        fn run(&mut self, events: Vec<egui::Event>) -> Vec<Rect> {
            let (rects, actions, _) =
                run_overlay(&self.ctx, &self.state, FsrStatus::default(), true, events);
            for action in actions {
                if let OverlayAction::SetToneMapping(index) = action {
                    self.chosen.push(index);
                    self.state.tone_mapping = index;
                }
            }
            rects
        }

        fn click(&mut self, pos: Pos2) -> Vec<Rect> {
            self.run(vec![egui::Event::PointerMoved(pos)]);
            self.run(vec![mouse_button(pos, true)]);
            self.run(vec![mouse_button(pos, false)]);
            self.run(vec![]);
            self.run(vec![])
        }

        /// Click down the right part of the panel until the list opens.
        fn open(&mut self) -> Rect {
            let panel = self.run(vec![])[0];
            let mut y = panel.bottom() - 4.0;
            while y > panel.top() {
                if let [_, list] = self.click(pos2(panel.right() - 40.0, y))[..] {
                    return list;
                }
                y -= 6.0;
            }
            panic!("no click opened the list");
        }

        fn key(&mut self, key: egui::Key) -> Vec<Rect> {
            for pressed in [true, false] {
                self.run(vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Default::default(),
                }]);
            }
            self.run(vec![])
        }
    }

    #[test]
    fn every_tone_curve_can_be_chosen_from_the_list() {
        let mut panel = Panel::new();
        let count = panel.state.tone_mappings.len();
        for index in [2, 1, 4, 3, 0] {
            let list = panel.open();
            // The entries share the height of the list evenly
            let y = list.top() + list.height() * (index as f32 + 0.5) / count as f32;
            let rects = panel.click(pos2(list.center().x, y));
            assert_eq!(rects.len(), 1, "the list stayed open");
        }
        assert_eq!(panel.chosen, [2, 1, 4, 3, 0]);
    }

    #[test]
    fn the_debug_panel_claims_clicks_on_itself_and_on_the_open_list() {
        let mut panel = Panel::new();
        let rects = panel.run(vec![]);
        assert_eq!(rects.len(), 1);
        let list = panel.open();
        assert!(!rects[0].contains_rect(list), "the list adds nothing");
        // A click elsewhere closes it and chooses nothing
        assert_eq!(panel.click(pos2(100.0, 600.0)), rects);
        assert!(panel.chosen.is_empty());
        // Without curves, as before the first frame, there is no box
        panel.state.tone_mappings.clear();
        assert_eq!(panel.run(vec![]).len(), 1);
    }

    #[test]
    fn the_tone_curve_box_leaves_the_keyboard_to_the_scene() {
        let mut panel = Panel::new();
        let list = panel.open();
        panel.click(pos2(list.center().x, list.center().y));
        let chosen = panel.chosen.clone();
        assert_eq!(chosen.len(), 1);
        for key in [
            egui::Key::Space,
            egui::Key::ArrowDown,
            egui::Key::Tab,
            egui::Key::Space,
            egui::Key::Enter,
        ] {
            assert_eq!(panel.key(key).len(), 1, "{key:?} opened the list");
            assert_eq!(panel.ctx.memory(|memory| memory.focused()), None);
        }
        // Also while the list is open
        panel.open();
        for key in [egui::Key::ArrowDown, egui::Key::Tab, egui::Key::Space] {
            panel.key(key);
        }
        assert_eq!(panel.chosen, chosen);
    }
}
