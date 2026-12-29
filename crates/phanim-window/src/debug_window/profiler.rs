//! The profiler tab: a graph of recent frames, above a table for the CPU and one for the GPU.

use std::collections::HashSet;

use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Align2, Color32, FontId, Key, Layout, Mesh, Pos2, Rect, Sense, Shape, Stroke, Ui, pos2, vec2,
};

use super::history::{History, MAX_FRAMES, ProfileFrame, Roots};
use super::sections::{find_cpu, find_gpu, holds_own_names};
use super::stats::{FRAME_MS, Focus, Limit, Row, RowId, cpu_rows, gpu_rows};
use super::table::{INDENT, ROW_HEIGHT, fold_arrow};

// They stay apart for color-blind eyes, also on the dark background
const PLAYBACK: Color32 = Color32::from_rgb(57, 135, 229);
const BUILDING: Color32 = Color32::from_rgb(217, 89, 38);
const GPU: Color32 = Color32::from_rgb(25, 158, 112);
const WAITING: Color32 = Color32::from_gray(110);

const STRIP_HEIGHT: f32 = 64.0;
/// Below this width the tables are one below the other.
const SIDE_BY_SIDE: f32 = 760.0;
/// The share of the width which the CPU has then, as its names are longer.
const CPU_SHARE: f32 = 0.55;
/// The widths of the columns after the name.
const TIME_WIDTH: f32 = 58.0;
const SHARE_WIDTH: f32 = 54.0;
const CALLS_WIDTH: f32 = 44.0;
/// How far from the pointer a slow frame is found, as bars are hardly wider than a pixel.
const REACH: f32 = 2.5;
/// How long the numbers of the tables stay.
const NUMBERS_SECONDS: f64 = 0.25;

/// What a table is sorted by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Column {
    Shown,
    Average,
    Worst,
}

impl Column {
    fn of(self, row: &Row) -> f64 {
        match self {
            Self::Shown => row.shown.unwrap_or(0.0),
            Self::Average => row.average,
            Self::Worst => row.worst,
        }
    }
}

/// How one of the tables is shown.
#[derive(Clone, Debug, Default, PartialEq)]
struct TableView {
    /// The order of the frame if none.
    sort: Option<Column>,
    /// Rows which are not open or closed as they are at first.
    toggled: HashSet<RowId>,
}

impl TableView {
    fn is_open(&self, row: &Row) -> bool {
        row.parent.is_none() != self.toggled.contains(&row.id)
    }

    fn toggle(&mut self, id: RowId) {
        if !self.toggled.remove(&id) {
            self.toggled.insert(id);
        }
    }
}

/// What the user chose to see.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct ProfilerView {
    paused: bool,
    /// The number of the frame to show instead of the latest. The graph is paused then.
    picked: Option<u64>,
    cpu: TableView,
    gpu: TableView,
}

impl ProfilerView {
    pub fn is_paused(&self) -> bool {
        self.paused
    }

    fn pick(&mut self, frame: &ProfileFrame) {
        self.paused = true;
        self.picked = Some(frame.number);
    }

    fn go_live(&mut self) {
        self.paused = false;
        self.picked = None;
    }

    fn picked_place(&self, history: &History) -> Option<usize> {
        history.find(self.picked?)
    }

    /// The arrow keys go from a picked frame to the ones beside it.
    fn step(&mut self, ui: &Ui, history: &History) {
        let Some(place) = self.picked_place(history) else {
            return;
        };
        let pressed = |key| ui.input(|input| input.key_pressed(key));
        let frames = history.frames();
        if pressed(Key::ArrowLeft) && place > 0 {
            self.pick(&frames[place - 1]);
        } else if pressed(Key::ArrowRight) && place + 1 < frames.len() {
            self.pick(&frames[place + 1]);
        }
    }
}

/// What the tables show. It is worked out anew only a few times a second: that takes as long as
/// drawing it, and nobody can read faster.
pub(super) struct Numbers {
    /// What it was made of.
    revision: u64,
    paused: bool,
    picked: Option<u64>,
    /// In seconds, as egui counts them.
    made_at: f64,
    /// The number of the frame that is shown.
    frame: u64,
    /// Of that frame if it was picked, or else on average.
    roots: Roots,
    gpu_ms: Option<f64>,
    cpu_rows: Vec<Row>,
    gpu_rows: Vec<Row>,
}

impl Numbers {
    /// `None` if there is no frame.
    fn make(view: &ProfilerView, history: &History, now: f64) -> Option<Self> {
        let picked = view.picked_place(history);
        let focus = match picked {
            Some(place) => Focus::new(history, place),
            None => Focus::latest(history)?,
        };
        let frame = &history.frames()[focus.at];
        let (roots, gpu_ms) = if picked.is_some() {
            let is_timed = !frame.gpu.is_empty();
            (frame.roots, is_timed.then(|| frame.gpu_ms()))
        } else {
            (focus.average_roots(history), focus.average_gpu(history))
        };
        Some(Self {
            revision: history.revision,
            paused: view.paused,
            picked: view.picked,
            made_at: now,
            frame: frame.number,
            roots,
            gpu_ms,
            cpu_rows: cpu_rows(history, &focus),
            gpu_rows: gpu_rows(history, &focus),
        })
    }

    /// How many more seconds to show them, if they are to be replaced at all.
    fn seconds_left(&self, view: &ProfilerView, history: &History, now: f64) -> Option<f64> {
        if (self.paused, self.picked) != (view.paused, view.picked) {
            Some(0.0)
        } else if self.revision != history.revision {
            Some((self.made_at + NUMBERS_SECONDS - now).max(0.0))
        } else {
            None
        }
    }
}

pub(super) fn draw(
    ui: &mut Ui,
    view: &mut ProfilerView,
    numbers: &mut Option<Numbers>,
    history: &History,
    gpu_cannot_time: bool,
) {
    let before = view.clone();
    view.step(ui, history);
    let now = ui.input(|input| input.time);
    match numbers
        .as_ref()
        .map(|old| old.seconds_left(view, history, now))
    {
        Some(None) => {}
        Some(Some(left)) if left > 0.0 => {
            // The preview may have stopped by then, and so ask for no more pictures
            (ui.ctx()).request_repaint_after(std::time::Duration::from_secs_f64(left));
        }
        _ => *numbers = Numbers::make(view, history, now),
    }
    let shown = numbers.as_ref().and_then(|numbers| {
        let place = history.find(numbers.frame)?;
        Some((numbers, place))
    });
    let Some((numbers, shown)) = shown else {
        ui.label("No frame was drawn yet. A preview that stands still draws none.");
        return;
    };
    let is_picked = view.picked.is_some();

    toolbar(ui, view, numbers);
    ui.add_space(4.0);
    let cpu_graph = Graph {
        title: "CPU",
        parts: &[("playback", PLAYBACK), ("building ahead", BUILDING)],
        times: |frame| [frame.roots.playback, frame.roots.building],
    };
    cpu_graph.draw(ui, view, history, shown);
    if !gpu_cannot_time {
        let gpu_graph = Graph {
            title: "GPU",
            parts: &[],
            times: |frame| [frame.gpu_ms(), 0.0],
        };
        gpu_graph.draw(ui, view, history, shown);
    }
    ui.add_space(6.0);

    egui::ScrollArea::vertical()
        .auto_shrink(false)
        .show(ui, |ui| {
            let cpu = Table {
                title: "CPU",
                rows: &numbers.cpu_rows,
                whole: numbers.roots.total(),
                is_picked,
                has_calls: true,
            };
            let gpu = Table {
                title: "GPU",
                rows: &numbers.gpu_rows,
                whole: numbers.gpu_ms.unwrap_or(0.0),
                is_picked,
                has_calls: false,
            };
            let mut draw_gpu = |ui: &mut Ui| {
                if gpu_cannot_time {
                    ui.label("This GPU has no timestamps, so only the CPU can be measured.");
                } else if gpu.rows.is_empty() {
                    ui.label("The times of the GPU have not arrived yet.");
                } else {
                    gpu.draw(ui, &mut view.gpu);
                }
            };
            let width = ui.available_width();
            if width < SIDE_BY_SIDE {
                cpu.draw(ui, &mut view.cpu);
                ui.add_space(10.0);
                draw_gpu(ui);
                return;
            }
            let gap = 16.0;
            let cpu_width = (width - gap) * CPU_SHARE;
            ui.horizontal_top(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                let down = Layout::top_down(egui::Align::Min);
                ui.allocate_ui_with_layout(vec2(cpu_width, 0.0), down, |ui| {
                    cpu.draw(ui, &mut view.cpu);
                });
                let gpu_width = width - gap - cpu_width;
                ui.allocate_ui_with_layout(vec2(gpu_width, 0.0), down, draw_gpu);
            });
        });
    if *view != before {
        // What was clicked is only seen in the next picture
        ui.ctx().request_repaint();
    }
}

fn toolbar(ui: &mut Ui, view: &mut ProfilerView, numbers: &Numbers) {
    ui.horizontal(|ui| {
        let (text, hint) = if view.paused {
            ("Live", "Show the latest frames again.")
        } else {
            (
                "Pause",
                "Stop the graph, not the preview. A click on a bar does so too, and shows that \
                 frame.",
            )
        };
        let button = ui
            .add_sized([56.0, 20.0], egui::Button::new(text))
            .on_hover_text(hint);
        // The arrow keys go through the frames
        button.surrender_focus();
        if button.clicked() {
            if view.paused {
                view.go_live();
            } else {
                view.paused = true;
            }
        }
        if view.picked.is_some() {
            ui.strong(format!("frame {}", numbers.frame))
                .on_hover_text("The left and right arrow keys go to the frames beside it.");
        } else if view.paused {
            ui.strong("paused");
        }
        ui.add(egui::Label::new(limit_text(&numbers.roots, numbers.gpu_ms)).truncate());
    });
}

/// What limits the frame rate.
fn limit_text(roots: &Roots, gpu: Option<f64>) -> String {
    let (total, work) = (roots.total(), roots.work());
    let gpu = gpu.unwrap_or(0.0);
    match Limit::find(roots, (gpu > 0.0).then_some(gpu)) {
        Limit::Nothing => {
            "Limited by: neither the CPU nor the GPU, the preview is at full speed".to_string()
        }
        Limit::Waiting => format!(
            "Limited by: neither the CPU nor the GPU, {:.1} of {total:.1} ms are spent waiting",
            roots.waiting
        ),
        Limit::Playback => format!("Limited by: the CPU, with {work:.1} ms of work per frame"),
        Limit::Building => format!(
            "Limited by: the CPU, which builds the scene ahead for {:.1} ms per frame",
            roots.building
        ),
        Limit::Gpu => format!("Limited by: the GPU, with {gpu:.1} ms of work per frame"),
        Limit::Unknown => {
            format!("Limited by: not the CPU, with {work:.1} ms of work. The GPU has no times")
        }
    }
}

/// A bar for each frame that is kept, with the latest on the right.
struct Graph {
    title: &'static str,
    /// The names and colors of what a bar is made of, if it is more than one thing.
    parts: &'static [(&'static str, Color32)],
    times: fn(&ProfileFrame) -> [f64; 2],
}

impl Graph {
    fn draw(&self, ui: &mut Ui, view: &mut ProfilerView, history: &History, shown: usize) {
        let frames = history.frames();
        let bars: Vec<[f64; 2]> = frames.iter().map(self.times).collect();
        let totals: Vec<f64> = bars.iter().map(|[a, b]| a + b).collect();

        let width = ui.available_width();
        let (caption, _) = ui.allocate_exact_size(vec2(width, ROW_HEIGHT), Sense::hover());
        let (rect, response) =
            ui.allocate_exact_size(vec2(width, STRIP_HEIGHT), Sense::click_and_drag());
        let place_at = |at: Pos2| find_bar(rect, &totals, at.x);
        let hovered = response.hover_pos().and_then(place_at);
        if let Some(place) = response.interact_pointer_pos().and_then(place_at) {
            if response.dragged() {
                view.pick(&frames[place]);
            } else if response.clicked() {
                if view.picked == Some(frames[place].number) {
                    view.go_live();
                } else {
                    view.pick(&frames[place]);
                }
            }
        }

        let top = graph_top(&totals);
        self.draw_caption(ui, caption, frames, hovered.unwrap_or(shown));
        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
        painter.rect_filled(rect, 2.0, ui.visuals().extreme_bg_color);
        // One mesh, as there are more than a thousand rectangles
        let mut mesh = Mesh::default();
        let colors = match self.parts {
            [(_, first), (_, second)] => [*first, *second],
            _ => [GPU; 2],
        };
        let pixel = 1.0 / ui.ctx().pixels_per_point();
        let height = |ms: f64| (ms / top) as f32 * rect.height();
        for (place, times) in bars.iter().enumerate() {
            let x = bar_span(rect, bars.len(), place, pixel);
            let mut bottom = rect.bottom();
            for (ms, color) in times.iter().zip(colors) {
                let next = (bottom - height(*ms)).max(rect.top());
                if *ms > 0.0 {
                    let bar = Rect::from_min_max(pos2(x.min, next), pos2(x.max, bottom));
                    mesh.add_colored_rect(bar, color);
                }
                bottom = next;
            }
            if totals[place] > top {
                // It goes on past the graph
                let cap = Rect::from_x_y_ranges(x, rect.top()..=rect.top() + 2.0);
                mesh.add_colored_rect(cap, Color32::WHITE);
            }
        }
        painter.add(Shape::mesh(mesh));

        let font = FontId::monospace(10.0);
        for ms in [FRAME_MS, 2.0 * FRAME_MS] {
            if ms >= top {
                continue;
            }
            let y = painter.round_to_pixel_center(rect.bottom() - height(ms));
            let line = Stroke::new(1.0, Color32::from_white_alpha(60));
            painter.hline(rect.x_range(), y, line);
            // Below the line if there is no room above it
            let (y, align) = if y - rect.top() < 14.0 {
                (y + 1.0, Align2::LEFT_TOP)
            } else {
                (y - 1.0, Align2::LEFT_BOTTOM)
            };
            painter.text(
                pos2(rect.left() + 3.0, y),
                align,
                format!("{ms:.1} ms"),
                font.clone(),
                ui.visuals().text_color(),
            );
        }
        let mark = |place, alpha| {
            let x = bar_span(rect, bars.len(), place, pixel).center();
            let line = Stroke::new(1.0, Color32::from_white_alpha(alpha));
            painter.vline(painter.round_to_pixel_center(x), rect.y_range(), line);
        };
        if let Some(place) = hovered {
            mark(place, 110);
        }
        if view.picked.is_some() {
            mark(shown, 230);
        }
    }

    /// The title, what the colors mean, and the time of a frame.
    fn draw_caption(
        &self,
        ui: &Ui,
        rect: Rect,
        frames: &std::collections::VecDeque<ProfileFrame>,
        place: usize,
    ) {
        let painter = ui.painter();
        let font = FontId::proportional(12.5);
        let (strong, normal) = (ui.visuals().strong_text_color(), ui.visuals().text_color());
        let middle = rect.center().y;
        let mut x = rect.left();
        let title = Align2::LEFT_CENTER;
        x = (painter.text(pos2(x, middle), title, self.title, font.clone(), strong)).right();
        for (name, color) in self.parts {
            let square = Rect::from_center_size(pos2(x + 17.0, middle), vec2(8.0, 8.0));
            painter.rect_filled(square, 1.0, *color);
            let at = pos2(square.right() + 4.0, middle);
            x = (painter.text(at, title, *name, font.clone(), normal)).right();
        }
        let frame = &frames[place];
        let times = (self.times)(frame);
        let text = if self.parts.is_empty() && frame.gpu.is_empty() {
            format!("frame {}: not timed", frame.number)
        } else {
            format!("frame {}: {:.2} ms", frame.number, times[0] + times[1])
        };
        painter.text(
            rect.right_center(),
            Align2::RIGHT_CENTER,
            text,
            FontId::monospace(12.0),
            normal,
        );
    }
}

/// The time at the upper edge of a graph. The slowest 1% may go past it, so that one spike
/// does not flatten all others.
fn graph_top(totals: &[f64]) -> f64 {
    let mut sorted = totals.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let kept = (sorted.len() * 99).div_ceil(100);
    let slowest = (kept.checked_sub(1)).map_or(0.0, |place| sorted[place]);
    // The line at 60 fps is always there, to compare with
    1.1 * slowest.max(FRAME_MS)
}

/// Where a bar is from left to right, in whole pixels.
fn bar_span(rect: Rect, count: usize, place: usize, pixel: f32) -> egui::Rangef {
    let width = rect.width() / MAX_FRAMES as f32;
    let edge = |place: usize| {
        let x = rect.right() - (count - place) as f32 * width;
        (x / pixel).round() * pixel
    };
    let left = edge(place);
    egui::Rangef::new(left, edge(place + 1).max(left + pixel))
}

/// The slowest frame near a place in the graph.
fn find_bar(rect: Rect, totals: &[f64], x: f32) -> Option<usize> {
    let width = rect.width() / MAX_FRAMES as f32;
    let place = |x: f32| totals.len() as f32 - (rect.right() - x) / width;
    let first = place(x - REACH).floor().max(0.0) as usize;
    let end = place(x + REACH).ceil().clamp(0.0, totals.len() as f32) as usize;
    (first..end).max_by(|&a, &b| totals[a].total_cmp(&totals[b]))
}

struct Table<'a> {
    title: &'static str,
    rows: &'a [Row],
    /// The milliseconds which count as 100%.
    whole: f64,
    /// Whether the user picked the frame, instead of seeing the latest.
    is_picked: bool,
    has_calls: bool,
}

/// A row that can be seen, as those above it are open.
struct Visible {
    place: usize,
    depth: usize,
    color: Color32,
    /// Whether the scene chose its name.
    is_own: bool,
}

impl Table<'_> {
    fn draw(&self, ui: &mut Ui, view: &mut TableView) {
        ui.spacing_mut().item_spacing.y = 0.0;
        self.draw_header(ui, view);
        let mut visible = Vec::new();
        self.find_visible(view, None, 0, None, false, &mut visible);
        for row in visible {
            self.draw_row(ui, view, &row);
        }
    }

    /// The parts of a row in their order, each followed by its own if it is open.
    fn find_visible(
        &self,
        view: &TableView,
        parent: Option<RowId>,
        depth: usize,
        color: Option<Color32>,
        is_own: bool,
        visible: &mut Vec<Visible>,
    ) {
        let mut parts: Vec<usize> = (0..self.rows.len())
            .filter(|&place| self.rows[place].parent == parent)
            .collect();
        if let Some(column) = view.sort {
            let time = |place: usize| column.of(&self.rows[place]);
            parts.sort_by(|&a, &b| time(b).total_cmp(&time(a)));
        }
        for place in parts {
            let row = &self.rows[place];
            // As in the graph
            let color = color.unwrap_or(match (row.id, row.name.as_str()) {
                (RowId::Gpu(_), _) => GPU,
                (_, "building") => BUILDING,
                (_, "waiting") => WAITING,
                _ => PLAYBACK,
            });
            visible.push(Visible {
                place,
                depth,
                color,
                is_own,
            });
            if row.has_parts && view.is_open(row) {
                let is_own = is_own || (self.has_calls && holds_own_names(&row.name));
                self.find_visible(view, Some(row.id), depth + 1, Some(color), is_own, visible);
            }
        }
    }

    /// The right edges of the columns: shown, average, worst, share and calls.
    fn columns(&self, rect: Rect) -> [f32; 5] {
        let calls = rect.right() - 4.0;
        let share = if self.has_calls {
            calls - CALLS_WIDTH
        } else {
            calls
        };
        let worst = share - SHARE_WIDTH;
        [
            worst - 2.0 * TIME_WIDTH,
            worst - TIME_WIDTH,
            worst,
            share,
            calls,
        ]
    }

    fn draw_header(&self, ui: &mut Ui, view: &mut TableView) {
        let size = vec2(ui.available_width(), ROW_HEIGHT + 4.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let [shown, average, worst, share, calls] = self.columns(rect);
        let font = FontId::proportional(12.5);
        let shown_name = if self.is_picked { "frame" } else { "last" };
        let mut cell = |left: f32, right: f32, name: &str, sort, sorts: bool, hint: &str| {
            let cell = Rect::from_x_y_ranges(left..=right, rect.y_range());
            let sense = if sorts {
                Sense::click()
            } else {
                Sense::hover()
            };
            let id = ui.scope_id().with((self.title, name));
            let response = ui.interact(cell, id, sense).on_hover_text(hint);
            let is_title = name == self.title;
            let color = if is_title || view.sort == sort && sorts || response.hovered() && sorts {
                ui.visuals().strong_text_color()
            } else {
                ui.visuals().text_color()
            };
            let (at, align) = if is_title {
                (cell.left_center(), Align2::LEFT_CENTER)
            } else {
                (cell.right_center(), Align2::RIGHT_CENTER)
            };
            let text = ui.painter().text(at, align, name, font.clone(), color);
            if sorts && !is_title && view.sort == sort {
                let line = Stroke::new(1.0, color);
                ui.painter().hline(text.x_range(), text.bottom(), line);
            }
            if response.clicked() {
                // Another click on a column goes back to the order of the frame
                view.sort = if view.sort == sort { None } else { sort };
            }
        };
        let sorted = "Click to sort by it, and again for the order of the frame.";
        cell(
            rect.left(),
            shown - TIME_WIDTH,
            self.title,
            None,
            true,
            "Click for the order of the frame. All times are in milliseconds.",
        );
        let hint = if self.is_picked {
            format!("The time in the frame you picked. {sorted}")
        } else {
            format!("The time in the latest frame. {sorted}")
        };
        let column = Some(Column::Shown);
        cell(shown - TIME_WIDTH, shown, shown_name, column, true, &hint);
        let hint = format!("The average of the last second. {sorted}");
        let column = Some(Column::Average);
        cell(shown, average, "average", column, true, &hint);
        let hint = format!("The longest time in any frame of the graph. {sorted}");
        cell(average, worst, "worst", Some(Column::Worst), true, &hint);
        let hint = match (self.has_calls, self.is_picked) {
            (true, false) => "The share of the average time from one picture to the next.",
            (true, true) => "The share of the time since the picture before.",
            (false, false) => "The share of the average time of the GPU.",
            (false, true) => "The share of the GPU's time for this frame.",
        };
        cell(worst, share, "share", None, false, hint);
        if self.has_calls {
            let hint = "How often it ran in the frame. Rows of the same name are added up.";
            cell(share, calls, "calls", None, false, hint);
        }
        let line = Stroke::new(1.0, ui.visuals().weak_text_color());
        ui.painter().hline(rect.x_range(), rect.bottom(), line);
    }

    fn draw_row(&self, ui: &mut Ui, view: &mut TableView, visible: &Visible) {
        let row = &self.rows[visible.place];
        let size = vec2(ui.available_width(), ROW_HEIGHT);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        if !ui.is_rect_visible(rect) {
            return;
        }
        let sense = if row.has_parts {
            Sense::click()
        } else {
            Sense::hover()
        };
        // By its name, as its place may change during a click
        let response = ui.interact(rect, ui.scope_id().with(row.id), sense);
        if response.clicked() {
            view.toggle(row.id);
        }

        let painter = ui.painter();
        if response.hovered() {
            painter.rect_filled(rect, 2.0, Color32::from_white_alpha(12));
        }
        let [shown, average, worst, share, calls] = self.columns(rect);
        let middle = rect.center().y;
        let color = if row.shown.is_some() {
            ui.visuals().text_color()
        } else {
            // Only in an earlier frame
            ui.visuals().weak_text_color()
        };

        let left = rect.left() + INDENT * visible.depth as f32;
        if row.has_parts {
            let center = pos2(left + 5.0, middle);
            painter.add(fold_arrow(center, view.is_open(row), color));
        }
        let explained = match row.id {
            _ if visible.is_own => None,
            RowId::Cpu(_) => find_cpu(&row.name),
            RowId::Gpu(name) => find_gpu(name),
            RowId::Other(_) => None,
        };
        let title = explained.map_or(row.name.as_str(), |section| section.title);
        let left = left + INDENT;
        let mut job = LayoutJob::simple_singleline(title.into(), FontId::proportional(12.5), color);
        job.wrap = TextWrapping::truncate_at_width((shown - TIME_WIDTH - left).max(1.0));
        let galley = painter.layout_job(job);
        let is_cut = galley.elided;
        let at = pos2(left, middle - galley.size().y / 2.0);
        painter.galley(at, galley, color);

        let font = FontId::monospace(12.0);
        let write = |right: f32, text: String, color: Color32| {
            let at = pos2(right, middle);
            painter.text(at, Align2::RIGHT_CENTER, text, font.clone(), color);
        };
        let number = |right: f32, text: String| write(right, text, color);
        let shown_text = row.shown.map_or("-".into(), |ms| format!("{ms:.2}"));
        number(shown, shown_text);
        number(average, format!("{:.2}", row.average));
        number(worst, format!("{:.2}", row.worst));
        let ms = if self.is_picked {
            row.shown.unwrap_or(0.0)
        } else {
            row.average
        };
        if self.whole > 0.0 {
            let part = (ms / self.whole).clamp(0.0, 1.0);
            let bar = Rect::from_min_max(
                pos2(worst + 10.0, rect.top() + 3.0),
                pos2(share, rect.bottom() - 3.0),
            );
            painter.rect_filled(bar, 1.0, Color32::from_white_alpha(10));
            let filled = bar.with_max_x(bar.left() + bar.width() * part as f32);
            painter.rect_filled(filled, 1.0, visible.color.gamma_multiply(0.55));
            let text = format!("{:.0}%", 100.0 * part);
            write(share - 3.0, text, ui.visuals().strong_text_color());
        }
        if self.has_calls && row.calls > 0 {
            number(calls, row.calls.to_string());
        }

        let hint = match row.id {
            RowId::Other(_) => Some("What the parts above do not cover."),
            _ => explained.map(|section| section.hint),
        };
        if hint.is_some() || is_cut {
            response.on_hover_ui_at_pointer(|ui| {
                ui.set_max_width(340.0);
                ui.strong(title);
                if let Some(hint) = hint {
                    ui.label(hint);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::stats::tests::example_history;
    use super::*;
    use crate::overlay::configure;
    use egui::{Event, PointerButton};

    struct Shown {
        ctx: egui::Context,
        view: ProfilerView,
        numbers: Option<Numbers>,
        history: History,
        width: f32,
    }

    impl Shown {
        fn new(width: f32) -> Self {
            let ctx = egui::Context::default();
            configure(&ctx);
            Self {
                ctx,
                view: ProfilerView::default(),
                numbers: None,
                history: example_history(100),
                width,
            }
        }

        /// Draw a picture as the window does. Returns each text and where it is.
        fn run(&mut self, events: Vec<Event>) -> Vec<(String, Rect)> {
            let size = vec2(self.width, 700.0);
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
                events,
                ..Default::default()
            };
            let mut view = self.view.clone();
            let mut output = self.ctx.run_ui(input, |ui| {
                view.clone_from(&self.view);
                egui::CentralPanel::default().show(ui, |ui| {
                    draw(ui, &mut view, &mut self.numbers, &self.history, false)
                });
            });
            output.textures_delta.clear();
            self.history.paused = view.is_paused();
            self.view = view;
            (output.shapes.iter())
                .filter_map(|clipped| match &clipped.shape {
                    Shape::Text(text) => Some((
                        text.galley.text().to_string(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    )),
                    _ => None,
                })
                .collect()
        }

        fn click(&mut self, pos: Pos2) {
            self.run(vec![Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                self.run(vec![Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                }]);
            }
            // Away from everything, so that no tooltip is among the texts
            self.run(vec![Event::PointerMoved(pos2(self.width - 1.0, 699.0))]);
            self.run(vec![]);
        }

        fn press(&mut self, key: Key) {
            self.run(vec![Event::Key {
                key,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: Default::default(),
            }]);
        }

        fn find(&mut self, text: &str) -> Option<Rect> {
            let texts = self.run(vec![]);
            (texts.into_iter())
                .find(|(found, _)| found == text)
                .map(|(_, rect)| rect)
        }

        /// The middle of a bar of the CPU's graph, which is below the word "playback".
        fn bar(&mut self, place: usize) -> Pos2 {
            let margin = egui::Frame::central_panel(&self.ctx.global_style()).inner_margin;
            let caption = self.find("building ahead").expect("the legend");
            let left = f32::from(margin.left);
            let right = self.width - f32::from(margin.right);
            let rect = Rect::from_x_y_ranges(left..=right, 0.0..=1.0);
            let x = bar_span(rect, self.history.frames().len(), place, 1.0).center();
            pos2(x, caption.bottom() + STRIP_HEIGHT / 2.0)
        }
    }

    #[test]
    fn a_click_picks_a_spike_and_another_goes_back() {
        let mut shown = Shown::new(900.0);
        shown.run(vec![]);
        // Beside the slow frame 60, whose bar is thin
        let spike = shown.bar(61);
        shown.click(spike);
        assert_eq!(shown.view.picked, Some(60));
        assert!(shown.view.is_paused());
        assert!(shown.find("frame 60").is_some());
        shown.press(Key::ArrowRight);
        assert_eq!(shown.view.picked, Some(61));
        shown.press(Key::ArrowLeft);
        shown.click(spike);
        assert_eq!(shown.view, ProfilerView::default());
        // Without a frame, a pause still stops the graph, until "Live"
        let button = shown.find("Pause").unwrap().center();
        shown.click(button);
        assert!(shown.history.paused && shown.view.picked.is_none());
        let button = shown.find("Live").unwrap().center();
        shown.click(button);
        assert!(!shown.history.paused);
        // The empty part of the graph has nothing to pick
        let mut empty = shown.bar(0);
        empty.x = 100.0;
        shown.click(empty);
        assert!(!shown.view.is_paused());
    }

    #[test]
    fn the_numbers_of_a_running_preview_stay_long_enough_to_read() {
        let mut shown = Shown::new(900.0);
        shown.run(vec![]);
        shown.history.add(vec![], ProfileFrame::new(100, vec![]));
        shown
            .history
            .add_gpu(100, vec![("scene", 1.0), ("present/window", 1.0)]);
        shown.run(vec![]);
        assert_eq!(shown.numbers.as_ref().unwrap().frame, 99);
        // egui counts a 60th of a second for each run
        for _ in 0..20 {
            shown.run(vec![]);
        }
        assert_eq!(shown.numbers.as_ref().unwrap().frame, 100);
    }

    #[test]
    fn rows_fold_open_down_to_the_updaters() {
        let mut shown = Shown::new(900.0);
        shown.run(vec![]);
        assert!(shown.find("swarm on Dot").is_none());
        let updaters = shown.find("updaters").unwrap().center();
        shown.click(updaters);
        assert!(shown.find("swarm on Dot").is_some());
        shown.click(updaters);
        assert!(shown.find("swarm on Dot").is_none());
        // GPU sections have a name that says something
        assert!(shown.find("shadow maps").is_some());
        assert!(shown.find("shadow").is_none());
    }

    #[test]
    fn a_table_can_be_sorted_by_time() {
        let mut shown = Shown::new(900.0);
        let order = |shown: &mut Shown| {
            let mut tops = ["shadow maps", "scene", "effects"].map(|name| {
                let rect = shown.find(name).expect(name);
                (rect.top() as i32, name)
            });
            tops.sort();
            tops.map(|(_, name)| name)
        };
        shown.run(vec![]);
        let in_frame = ["shadow maps", "scene", "effects"];
        assert_eq!(order(&mut shown), in_frame);
        let texts = shown.run(vec![]);
        // The GPU's comes after the CPU's
        let average = texts.iter().rfind(|(text, _)| text == "average").unwrap();
        shown.click(average.1.center());
        assert_eq!(shown.view.gpu.sort, Some(Column::Average));
        assert_eq!(order(&mut shown), ["scene", "shadow maps", "effects"]);
        shown.click(average.1.center());
        assert_eq!(order(&mut shown), in_frame);
    }

    #[test]
    fn the_tables_are_below_each_other_in_a_narrow_window() {
        for (width, is_beside) in [(900.0, true), (500.0, false)] {
            let mut shown = Shown::new(width);
            shown.run(vec![]);
            let (cpu, gpu) = (shown.find("waiting"), shown.find("scene"));
            let (cpu, gpu) = (cpu.unwrap(), gpu.unwrap());
            assert_eq!(gpu.left() > cpu.right(), is_beside);
            assert_eq!(gpu.top() > cpu.bottom(), !is_beside);
        }
    }

    #[test]
    fn one_spike_does_not_flatten_the_graph() {
        let mut totals = vec![20.0; 600];
        totals[300] = 900.0;
        assert_eq!(graph_top(&totals), 22.0);
        assert_eq!(graph_top(&[1.0]), 1.1 * FRAME_MS);
    }
}
