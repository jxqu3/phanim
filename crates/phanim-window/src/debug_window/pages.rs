//! The renderer, scene and memory tabs. Python collects what they show, a few times a second and
//! only for the tab that is open, see `phanimlib/scene/inspector.py`.

use std::collections::HashSet;

use egui::{RichText, ScrollArea, Ui};

use super::sections::find_gpu;
use super::table::{Column, ROW_HEIGHT, Row, Table};
use super::ui::value;

/// The numbers are hard to tell apart from far away, so tables get no wider than this.
const MOST_WIDTH: f32 = 640.0;

/// Something with a name and a value, and what it means.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fact {
    pub name: String,
    pub value: String,
    pub hint: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactGroup {
    pub title: String,
    pub facts: Vec<Fact>,
}

/// What a pass of the frame drew.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassCount {
    /// Under the name of the GPU timer.
    pub name: String,
    pub draws: u64,
    pub triangles: u64,
    pub vertices: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RendererPage {
    pub groups: Vec<FactGroup>,
    pub passes: Vec<PassCount>,
    /// Whether the commands of the scene were those of an earlier frame.
    pub reused_bundle: bool,
}

/// A row of the tree of mobjects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MobjectRow {
    pub id: u64,
    pub depth: u32,
    pub kind: String,
    /// What the scene calls it, if anything.
    pub name: String,
    pub parts: usize,
    pub points: usize,
    pub updaters: usize,
    pub is_drawn: bool,
    pub is_open: bool,
    /// Stands for this many more mobjects, and has nothing else to say then.
    pub more: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScenePage {
    pub facts: Vec<Fact>,
    pub rows: Vec<MobjectRow>,
    /// The search that the rows were found with.
    pub search: String,
}

/// What the allocations with one label take up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryPart {
    pub group: String,
    pub label: String,
    pub count: u32,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuMemory {
    /// The largest first.
    pub parts: Vec<MemoryPart>,
    pub used_bytes: u64,
    pub reserved_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryPage {
    pub facts: Vec<Fact>,
    /// What recorded frames take up, and what they may.
    pub recorded_bytes: u64,
    pub budget_bytes: u64,
    /// `None` if the graphics API does not tell.
    pub gpu: Option<GpuMemory>,
}

/// New content for one of the tabs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugPage {
    Renderer(RendererPage),
    Scene(ScenePage),
    Memory(MemoryPage),
}

/// What each of the tabs was given last.
#[derive(Debug, Default)]
pub(super) struct Pages {
    renderer: Option<RendererPage>,
    scene: Option<ScenePage>,
    memory: Option<MemoryPage>,
}

impl Pages {
    pub fn show(&mut self, page: DebugPage) {
        match page {
            DebugPage::Renderer(page) => self.renderer = Some(page),
            DebugPage::Scene(page) => self.scene = Some(page),
            DebugPage::Memory(page) => self.memory = Some(page),
        }
    }
}

/// What a tab asks Python for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PageRequest {
    /// Open or close a mobject of the tree.
    Toggle(u64),
    /// Look for mobjects by type and name. Nothing is the whole tree again.
    Search(String),
}

/// What the user chose to see.
#[derive(Clone, Debug, Default)]
pub(super) struct PageView {
    search: String,
    /// The groups of memory whose labels are shown.
    open_groups: HashSet<String>,
}

fn nothing_yet(ui: &mut Ui) {
    ui.label("Nothing has arrived yet. It comes with the next picture of the preview.");
}

fn facts(ui: &mut Ui, id: &str, facts: &[Fact]) {
    egui::Grid::new(("phanim_facts", id))
        .num_columns(2)
        .min_col_width(130.0)
        .spacing([24.0, 5.0])
        .show(ui, |ui| {
            for fact in facts {
                let mut name = ui.label(&fact.name);
                let mut shown = ui.label(value(&fact.value));
                if !fact.hint.is_empty() {
                    name = name.on_hover_text(&fact.hint);
                    shown = shown.on_hover_text(&fact.hint);
                }
                let _ = (name, shown);
                ui.end_row();
            }
        });
}

fn title(ui: &mut Ui, text: &str) {
    ui.add_space(8.0);
    ui.label(RichText::new(text).strong());
    ui.add_space(2.0);
}

/// A number in groups of three digits.
fn count_text(number: u64) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (place, digit) in digits.chars().enumerate() {
        if place > 0 && (digits.len() - place).is_multiple_of(3) {
            text.push(' ');
        }
        text.push(digit);
    }
    text
}

fn size_text(bytes: u64) -> String {
    let megabytes = bytes as f64 / (1024.0 * 1024.0);
    if megabytes >= 100.0 {
        format!("{megabytes:.0} MB")
    } else if megabytes >= 0.1 {
        format!("{megabytes:.1} MB")
    } else {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    }
}

// Renderer

pub(super) fn renderer(ui: &mut Ui, pages: &Pages, upscaler: &str) {
    let Some(page) = &pages.renderer else {
        return nothing_yet(ui);
    };
    ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        for (place, group) in page.groups.iter().enumerate() {
            title(ui, &group.title);
            facts(ui, &group.title, &group.facts);
            if place == 0 {
                // The window scales the picture, so Python does not know
                let upscaler = Fact {
                    name: "upscaler".into(),
                    value: upscaler.into(),
                    hint: "Enlarges the picture to the window if the render scale is below 100%."
                        .into(),
                };
                facts(ui, "upscaler", &[upscaler]);
            }
        }
        ui.add_space(10.0);
        ui.set_max_width(ui.available_width().min(MOST_WIDTH));
        ui.spacing_mut().item_spacing.y = 0.0;
        let table = Table {
            title: "Drawn in the last frame",
            columns: &[
                Column {
                    title: "draw calls",
                    width: 80.0,
                    hint: "Each has a cost of its own on the CPU. Neighboring mobjects of the \
                           same kind are drawn with one.",
                },
                Column {
                    title: "triangles",
                    width: 100.0,
                    hint: "Also those which end up off the screen or behind others.",
                },
                Column {
                    title: "vertices",
                    width: 100.0,
                    hint: "Surfaces and curves with a lower resolution have fewer.",
                },
            ],
        };
        table.header(ui);
        for pass in &page.passes {
            let section = find_gpu(&pass.name);
            let numbers = [pass.draws, pass.triangles, pass.vertices].map(count_text);
            let is_reused = pass.name == "scene" && page.reused_bundle;
            let row = Row {
                name: section.map_or(pass.name.as_str(), |section| section.title),
                note: if is_reused { "recorded before" } else { "" },
                cells: &numbers,
                hint: section.map_or("", |section| section.hint),
                ..Default::default()
            };
            table.row(ui, &pass.name, &row);
        }
        if page.passes.is_empty() {
            ui.label("Nothing.");
        }
        ui.add_space(6.0);
        ui.weak(if page.reused_bundle {
            "The draw calls of the scene are those of an earlier frame, as only numbers changed \
             since. That saves time on the CPU."
        } else {
            "The draw calls of the scene were recorded anew. That is needed while mobjects come, \
             go or change how they are drawn, and with ray tracing."
        });
    });
}

// Scene

pub(super) fn scene(
    ui: &mut Ui,
    pages: &Pages,
    view: &mut PageView,
    requests: &mut Vec<PageRequest>,
) {
    let Some(page) = &pages.scene else {
        return nothing_yet(ui);
    };
    facts(ui, "scene", &page.facts);
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let before = view.search.clone();
        ui.add(
            egui::TextEdit::singleline(&mut view.search)
                .hint_text("Search by type or name")
                .desired_width(260.0),
        );
        if !view.search.is_empty() && ui.button("Clear").clicked() {
            view.search.clear();
        }
        if view.search != before {
            requests.push(PageRequest::Search(view.search.clone()));
        }
    });
    ui.add_space(4.0);
    ui.spacing_mut().item_spacing.y = 0.0;
    let table = Table {
        title: "Mobjects",
        columns: &[
            Column {
                title: "points",
                width: 80.0,
                hint: "Of the mobject itself, without its parts.",
            },
            Column {
                title: "updaters",
                width: 70.0,
                hint: "Of the mobject itself. The profiler shows how long each takes.",
            },
            Column {
                title: "drawn",
                width: 60.0,
                hint: "Whether the GPU is asked to draw it, even if it is transparent or out of \
                       view. Groups and trackers have nothing to draw.",
            },
        ],
    };
    table.header(ui);
    if page.rows.is_empty() {
        ui.add_space(4.0);
        ui.label(if page.search.is_empty() {
            "There are no mobjects."
        } else {
            "No mobject has that in its type or name."
        });
    }
    ScrollArea::vertical().auto_shrink(false).show_rows(
        ui,
        ROW_HEIGHT,
        page.rows.len(),
        |ui, range| {
            for place in range {
                mobject_row(ui, &table, page, place, requests);
            }
        },
    );
}

fn mobject_row(
    ui: &mut Ui,
    table: &Table,
    page: &ScenePage,
    place: usize,
    requests: &mut Vec<PageRequest>,
) {
    let row = &page.rows[place];
    if row.more > 0 {
        let name = format!("{} more", count_text(row.more as u64));
        let shown = Row {
            depth: row.depth,
            name: &name,
            is_weak: true,
            hint: "Only the first of so many are listed. The search looks through all of them.",
            ..Default::default()
        };
        table.row(ui, place, &shown);
        return;
    }
    let mut kind = row.kind.clone();
    if row.parts > 0 {
        kind.push_str(&format!(" ({})", count_text(row.parts as u64)));
    }
    let some = |number: usize| match number {
        0 => String::new(),
        _ => count_text(number as u64),
    };
    let is_drawn = match (row.is_drawn, row.points) {
        (true, _) => "yes",
        (false, 0) => "",
        (false, _) => "no",
    };
    let shown = Row {
        depth: row.depth,
        // Those that were found are listed without what is below them
        open: (row.parts > 0 && page.search.is_empty()).then_some(row.is_open),
        name: &kind,
        note: &row.name,
        cells: &[some(row.points), some(row.updaters), is_drawn.into()],
        ..Default::default()
    };
    // One mobject can be a part of several, so the row's place belongs to it
    if table.row(ui, (row.id, row.depth, place), &shown).clicked() {
        requests.push(PageRequest::Toggle(row.id));
    }
}

// Memory

fn group_hint(group: &str) -> &'static str {
    match group {
        "mobjects" => "Points, colors and settings of all mobjects. It grows in steps.",
        "textures" => "Images, and the textures of models.",
        "frame targets" => {
            "Pictures of the size of the frame, which the scene and the effects are drawn into. \
             A lower render scale or fewer samples make them smaller."
        }
        "shadow maps" => "Grow with the resolution in enable_shadows, or with the PBR quality.",
        "voxels" => "Hold the light that bounces. A lower PBR quality or gi=False saves them.",
        "sky" => "The light of a skybox from all directions.",
        "ray tracing" => {
            "Copies of the ray-traced surfaces and their textures, in a form that rays can find."
        }
        "window" => "The controls over the preview, and the picture scaled to the window.",
        _ => "What wgpu needs by itself, frames on their way to the CPU, and small buffers.",
    }
}

pub(super) fn memory(ui: &mut Ui, pages: &Pages, view: &mut PageView) {
    let Some(page) = &pages.memory else {
        return nothing_yet(ui);
    };
    ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
        ui.set_max_width(ui.available_width().min(MOST_WIDTH));
        title(ui, "Recorded frames");
        let share = page.recorded_bytes as f32 / page.budget_bytes.max(1) as f32;
        let text = format!(
            "{} of {}",
            size_text(page.recorded_bytes),
            size_text(page.budget_bytes)
        );
        ui.add(egui::ProgressBar::new(share.min(1.0)).text(text))
            .on_hover_text(
                "What the timeline holds in memory, and timeline.memory_budget_mb. Past that, \
                 frames are compressed, and then moved to a temporary file.",
            );
        ui.add_space(4.0);
        facts(ui, "memory", &page.facts);

        ui.add_space(10.0);
        let Some(gpu) = &page.gpu else {
            title(ui, "GPU");
            ui.label("This graphics API does not tell how much memory is in use.");
            return;
        };
        ui.spacing_mut().item_spacing.y = 0.0;
        gpu_table(ui, gpu, view);
        ui.add_space(6.0);
        ui.weak(format!(
            "{} are reserved, as memory is taken in larger blocks. This window and the pictures \
             that wait for the screen are not included.",
            size_text(gpu.reserved_bytes)
        ));
    });
}

fn gpu_table(ui: &mut Ui, gpu: &GpuMemory, view: &mut PageView) {
    let table = Table {
        title: "GPU",
        columns: &[
            Column {
                title: "allocations",
                width: 90.0,
                hint: "How many buffers and textures there are.",
            },
            Column {
                title: "size",
                width: 110.0,
                hint: "The bar shows the share of all that is in use.",
            },
        ],
    };
    table.header(ui);
    let share = |bytes: u64| Some(bytes as f32 / gpu.used_bytes.max(1) as f32);
    let sum = |group: Option<&str>| {
        (gpu.parts.iter())
            .filter(|part| group.is_none_or(|group| part.group == group))
            .fold((0, 0), |(count, bytes), part| {
                (count + u64::from(part.count), bytes + part.bytes)
            })
    };
    let mut groups: Vec<(&str, u64, u64)> = Vec::new();
    for part in &gpu.parts {
        if !groups.iter().any(|(name, ..)| *name == part.group) {
            let (count, bytes) = sum(Some(&part.group));
            groups.push((&part.group, count, bytes));
        }
    }
    // The rest comes last, whatever its size
    groups.sort_by_key(|(name, _, bytes)| (*name == "other", std::cmp::Reverse(*bytes)));
    let (count, _) = sum(None);
    let total = Row {
        name: "in use",
        cells: &[count_text(count), size_text(gpu.used_bytes)],
        share: Some(1.0),
        ..Default::default()
    };
    table.row(ui, "in use", &total);
    for (name, count, bytes) in groups {
        let is_open = view.open_groups.contains(name);
        let row = Row {
            open: Some(is_open),
            name,
            cells: &[count_text(count), size_text(bytes)],
            share: share(bytes),
            hint: group_hint(name),
            ..Default::default()
        };
        if table.row(ui, name, &row).clicked() && !view.open_groups.remove(name) {
            view.open_groups.insert(name.to_string());
        }
        if !is_open {
            continue;
        }
        for part in gpu.parts.iter().filter(|part| part.group == name) {
            let row = Row {
                depth: 1,
                name: part.label.trim_start_matches("phanim "),
                cells: &[count_text(part.count.into()), size_text(part.bytes)],
                share: share(part.bytes),
                ..Default::default()
            };
            table.row(ui, &part.label, &row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DebugTab;
    use super::super::ui::tests::{Shown, texts_with};
    use super::*;

    fn mobject(id: u64, depth: u32, kind: &str, parts: usize) -> MobjectRow {
        MobjectRow {
            id,
            depth,
            kind: kind.into(),
            name: String::new(),
            parts,
            points: 0,
            updaters: 0,
            is_drawn: false,
            is_open: false,
            more: 0,
        }
    }

    #[test]
    fn a_click_asks_for_the_parts_of_a_mobject_and_typing_for_a_search() {
        let mut shown = Shown::new(DebugTab::Scene);
        assert_eq!(
            texts_with(&shown.run(vec![]), "Nothing has arrived").len(),
            1
        );
        let more = MobjectRow {
            more: 1200,
            ..mobject(0, 1, "", 0)
        };
        let rows = vec![mobject(7, 0, "VGroup", 1500), more, mobject(9, 0, "Dot", 0)];
        let page = ScenePage {
            rows: rows.clone(),
            ..Default::default()
        };
        shown.pages.show(DebugPage::Scene(page));
        assert_eq!(shown.find("1 200 more").len(), 1);
        // There is nothing to open in the last one
        for name in ["VGroup (1 500)", "Dot"] {
            let row = shown.find(name)[0];
            shown.click(row.center());
        }
        assert_eq!(shown.requests, [PageRequest::Toggle(7)]);

        let field = shown.find("Search by type or name")[0];
        shown.click(field.center());
        shown.run(vec![egui::Event::Text("dot".into())]);
        assert_eq!(shown.requests[1..], [PageRequest::Search("dot".into())]);
        // The parts of what was found are not listed
        shown.pages.show(DebugPage::Scene(ScenePage {
            rows,
            search: "dot".into(),
            ..Default::default()
        }));
        let row = shown.find("VGroup (1 500)")[0];
        shown.click(row.center());
        assert_eq!(shown.requests.len(), 2);
    }

    #[test]
    fn the_groups_of_gpu_memory_add_up_and_open() {
        let part = |group: &str, label: &str, megabytes: u64| MemoryPart {
            group: group.into(),
            label: label.into(),
            count: 2,
            bytes: megabytes << 20,
        };
        let mut shown = Shown::new(DebugTab::Memory);
        shown.pages.show(DebugPage::Memory(MemoryPage {
            gpu: Some(GpuMemory {
                parts: vec![
                    part("other", "Unlabeled buffer", 50),
                    part("textures", "phanim texture", 20),
                    part("voxels", "phanim voxel sums", 16),
                    part("voxels", "phanim voxel levels", 8),
                ],
                used_bytes: 94 << 20,
                reserved_bytes: 128 << 20,
            }),
            ..Default::default()
        }));
        assert_eq!(shown.find("94.0 MB").len(), 1);
        let places = ["voxels", "textures", "other"].map(|name| shown.find(name)[0]);
        assert!(places.is_sorted_by(|a, b| a.top() < b.top()));
        assert_eq!(shown.find("24.0 MB").len(), 1);
        assert!(shown.find("voxel sums").is_empty());
        shown.click(places[0].center());
        assert_eq!(shown.find("voxel sums").len(), 1);
        assert_eq!(shown.find("8.0 MB").len(), 1);
        shown.click(places[0].center());
        assert!(shown.find("voxel sums").is_empty());
    }

    #[test]
    fn passes_have_the_titles_of_the_profiler() {
        let mut shown = Shown::new(DebugTab::Renderer);
        let fact = |name: &str| Fact {
            name: name.into(),
            value: "640x360".into(),
            hint: String::new(),
        };
        shown.pages.show(DebugPage::Renderer(RendererPage {
            groups: vec![FactGroup {
                title: "Frame".into(),
                facts: vec![fact("size")],
            }],
            passes: vec![PassCount {
                name: "shadow".into(),
                draws: 12,
                triangles: 1_234_567,
                vertices: 3_703_701,
            }],
            reused_bundle: false,
        }));
        for text in ["640x360", "FSR 1", "1 234 567"] {
            assert_eq!(shown.find(text).len(), 1, "{text}");
        }
        assert_eq!(shown.find(find_gpu("shadow").unwrap().title).len(), 1);
    }
}
