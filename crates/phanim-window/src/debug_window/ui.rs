//! Widgets of the debug window: the tabs and what is in them.

use egui::{Color32, RichText};

use super::pages::{self, PageView, Pages};
use super::profiler::{self, Numbers, ProfilerView};
use super::{Asked, DebugInfo, DebugTab, History};
use crate::overlay::{OverlayAction, OverlayState};

pub(super) fn draw(
    ui: &mut egui::Ui,
    tab: &mut DebugTab,
    (view, numbers): (&mut ProfilerView, &mut Option<Numbers>),
    (page_view, pages): (&mut PageView, &Pages),
    info: &DebugInfo,
    history: &History,
    asked: &mut Asked,
) {
    egui::Panel::top("phanim_debug_tabs").show(ui, |ui| {
        ui.horizontal(|ui| {
            for choice in DebugTab::ALL {
                ui.selectable_value(tab, choice, choice.title());
            }
        });
    });
    egui::CentralPanel::default().show(ui, |ui| match tab {
        DebugTab::Overview => {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| overview(ui, info, &mut asked.actions));
        }
        // Its graph stays in place above the tables
        DebugTab::Profiler => profiler::draw(ui, view, numbers, history, info.gpu_cannot_time),
        DebugTab::Renderer => pages::renderer(ui, pages, info.upscaler),
        // The tree scrolls by itself, below the search
        DebugTab::Scene => pages::scene(ui, pages, page_view, &mut asked.requests),
        DebugTab::Memory => pages::memory(ui, pages, page_view),
    });
}

pub(super) fn value(text: impl Into<String>) -> RichText {
    RichText::new(text)
        .monospace()
        .color(Color32::from_gray(225))
}

fn megabytes(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / (1024.0 * 1024.0))
}

fn overview(ui: &mut egui::Ui, info: &DebugInfo, actions: &mut Vec<OverlayAction>) {
    let state = info.state;
    let rows = [
        ("scene", state.scene_title.clone()),
        ("fps", format!("{:.1}", info.fps)),
        ("frame time", format!("{:.2} ms", info.frame_time_ms)),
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
        (
            "surface",
            format!("{}x{}", info.surface_size.0, info.surface_size.1),
        ),
        (
            "pointer",
            format!("{:.0}, {:.0}", info.pointer.0, info.pointer.1),
        ),
    ];
    egui::Grid::new("phanim_overview")
        .num_columns(2)
        .spacing([24.0, 6.0])
        .show(ui, |ui| {
            for (name, text) in rows {
                ui.label(name);
                ui.label(value(text));
                ui.end_row();
            }
            if !state.tone_mappings.is_empty() {
                ui.label("tone curve");
                tone_mapping_box(ui, state, actions);
                ui.end_row();
            }
        });
}

/// Chooses the tone curve of the preview.
fn tone_mapping_box(ui: &mut egui::Ui, state: &OverlayState, actions: &mut Vec<OverlayAction>) {
    let current = state.tone_mappings.get(state.tone_mapping);
    egui::ComboBox::from_id_salt("phanim_tone_mapping")
        .width(170.0)
        .selected_text(value(current.map_or("", String::as_str)))
        .show_ui(ui, |ui| {
            for (index, name) in state.tone_mappings.iter().enumerate() {
                let entry = ui.selectable_label(index == state.tone_mapping, value(name));
                if entry.clicked() && index != state.tone_mapping {
                    actions.push(OverlayAction::SetToneMapping(index));
                }
            }
        });
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::PageRequest;
    use super::*;
    use crate::overlay::configure;
    use egui::{Pos2, Rect, Shape, pos2, vec2};

    /// The window of a preview that follows the choice, as Python does.
    pub struct Shown {
        ctx: egui::Context,
        tab: DebugTab,
        state: OverlayState,
        chosen: Vec<usize>,
        pub pages: Pages,
        page_view: PageView,
        pub requests: Vec<PageRequest>,
    }

    /// The texts that begin like this.
    pub fn texts_with<'a>(texts: &'a [(String, Rect)], start: &str) -> Vec<&'a str> {
        (texts.iter())
            .map(|(text, _)| text.as_str())
            .filter(|text| text.starts_with(start))
            .collect()
    }

    impl Shown {
        pub fn new(tab: DebugTab) -> Self {
            let ctx = egui::Context::default();
            configure(&ctx);
            Self {
                ctx,
                tab,
                state: OverlayState::default(),
                chosen: Vec::new(),
                pages: Pages::default(),
                page_view: PageView::default(),
                requests: Vec::new(),
            }
        }

        /// Draw a picture. Returns each text and where it is, the topmost last.
        pub fn run(&mut self, events: Vec<egui::Event>) -> Vec<(String, Rect)> {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(860.0, 600.0))),
                events,
                ..Default::default()
            };
            let mut asked = Asked::default();
            let before = self.page_view.clone();
            let mut output = self.ctx.run_ui(input, |ui| {
                asked.clear();
                self.page_view.clone_from(&before);
                let info = DebugInfo {
                    state: &self.state,
                    fps: 59.9,
                    frame_time_ms: 16.7,
                    surface_size: (1280, 720),
                    pointer: (3.0, 4.0),
                    gpu_cannot_time: false,
                    upscaler: "FSR 1",
                };
                let history = History::default();
                let mut view = ProfilerView::default();
                let view = (&mut view, &mut None);
                let pages = (&mut self.page_view, &self.pages);
                draw(ui, &mut self.tab, view, pages, &info, &history, &mut asked);
            });
            output.textures_delta.clear();
            self.requests.extend(asked.requests);
            for action in asked.actions {
                if let OverlayAction::SetToneMapping(index) = action {
                    self.chosen.push(index);
                    self.state.tone_mapping = index;
                }
            }
            output
                .shapes
                .iter()
                .filter_map(|clipped| match &clipped.shape {
                    Shape::Text(text) => Some((
                        text.galley.text().to_string(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    )),
                    _ => None,
                })
                .collect()
        }

        pub fn click(&mut self, pos: Pos2) {
            self.run(vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                self.run(vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                }]);
            }
            self.run(vec![]);
        }

        /// The places of a text, the topmost last.
        pub fn find(&mut self, text: &str) -> Vec<Rect> {
            let texts = self.run(vec![]);
            texts
                .into_iter()
                .filter(|(found, _)| found == text)
                .map(|(_, rect)| rect)
                .collect()
        }
    }

    #[test]
    fn the_overview_lists_the_state_and_every_tone_curve_can_be_chosen() {
        let names = ["Scene (khronos)", "standard", "khronos", "agx", "aces"];
        let mut shown = Shown::new(DebugTab::Overview);
        shown.state = OverlayState {
            scene_title: "Demo".into(),
            disk_bytes: 3 << 20,
            tone_mappings: names.map(String::from).to_vec(),
            ..Default::default()
        };
        shown.run(vec![]);
        for text in ["Demo", "59.9", "3 MB", "1280x720", "3, 4"] {
            assert_eq!(shown.find(text).len(), 1, "{text}");
        }
        for index in [2, 1, 4, 3, 0] {
            let current = names[shown.state.tone_mapping];
            let button = shown.find(current)[0];
            shown.click(button.center());
            let entry = *shown.find(names[index]).last().expect("the list is open");
            shown.click(entry.center());
            assert_eq!(shown.find(names[index]).len(), 1, "the list stayed open");
        }
        assert_eq!(shown.chosen, [2, 1, 4, 3, 0]);
        // A click elsewhere closes the list and chooses nothing
        let button = shown.find(names[0])[0];
        shown.click(button.center());
        shown.click(pos2(800.0, 580.0));
        assert_eq!(shown.find("agx").len(), 0);
        assert_eq!(shown.chosen.len(), 5);
        // Without curves, as before the first frame, there is no list
        shown.state.tone_mappings.clear();
        assert!(shown.find("tone curve").is_empty());
    }
}
