//! Rows with a name on the left and numbers on the right, as the tabs besides the profiler use.

use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Align2, AsIdSalt, Color32, FontId, Pos2, Rect, Response, Sense, Shape, Stroke, TextFormat, Ui,
    pos2, vec2,
};

pub(super) const ROW_HEIGHT: f32 = 18.0;
pub(super) const INDENT: f32 = 14.0;

/// A column after the name.
pub(super) struct Column {
    pub title: &'static str,
    pub width: f32,
    pub hint: &'static str,
}

pub(super) struct Table<'a> {
    pub title: &'a str,
    pub columns: &'a [Column],
}

#[derive(Default)]
pub(super) struct Row<'a> {
    pub depth: u32,
    /// Whether it is open, for rows that can be.
    pub open: Option<bool>,
    pub name: &'a str,
    /// More about it, less visible.
    pub note: &'a str,
    /// One for each column.
    pub cells: &'a [String],
    pub is_weak: bool,
    /// How much of the last column is filled, from 0 to 1.
    pub share: Option<f32>,
    pub hint: &'a str,
}

impl Table<'_> {
    /// The right edge of each column.
    fn edges(&self, rect: Rect) -> Vec<f32> {
        let widths = self.columns.iter().map(|column| column.width);
        let mut right = rect.right() - 4.0 - widths.clone().sum::<f32>();
        widths
            .map(|width| {
                right += width;
                right
            })
            .collect()
    }

    pub fn header(&self, ui: &mut Ui) {
        let size = vec2(ui.available_width(), ROW_HEIGHT + 4.0);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let font = FontId::proportional(12.5);
        let strong = ui.visuals().strong_text_color();
        let middle = rect.left_center();
        (ui.painter()).text(
            middle,
            Align2::LEFT_CENTER,
            self.title,
            font.clone(),
            strong,
        );
        for (column, right) in self.columns.iter().zip(self.edges(rect)) {
            let cell = Rect::from_x_y_ranges(right - column.width..=right, rect.y_range());
            let id = ui.scope_id().with((self.title, column.title));
            (ui.interact(cell, id, Sense::hover())).on_hover_text(column.hint);
            let color = ui.visuals().text_color();
            let (at, align) = (cell.right_center(), Align2::RIGHT_CENTER);
            (ui.painter()).text(at, align, column.title, font.clone(), color);
        }
        let line = Stroke::new(1.0, ui.visuals().weak_text_color());
        ui.painter().hline(rect.x_range(), rect.bottom(), line);
    }

    /// Draw a row. A click on it only counts if it can be opened.
    pub fn row(&self, ui: &mut Ui, id: impl AsIdSalt, row: &Row) -> Response {
        let size = vec2(ui.available_width(), ROW_HEIGHT);
        let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
        let sense = if row.open.is_some() {
            Sense::click()
        } else {
            Sense::hover()
        };
        let response = ui.interact(rect, ui.scope_id().with((self.title, id)), sense);
        if !ui.is_rect_visible(rect) {
            return response;
        }
        let painter = ui.painter();
        if response.hovered() {
            painter.rect_filled(rect, 2.0, Color32::from_white_alpha(12));
        }
        let weak = ui.visuals().weak_text_color();
        let color = if row.is_weak {
            weak
        } else {
            ui.visuals().text_color()
        };
        let middle = rect.center().y;
        let edges = self.edges(rect);
        let numbers_start = (edges.first().zip(self.columns.first()))
            .map_or(rect.right(), |(right, column)| right - column.width);

        let left = rect.left() + INDENT * row.depth as f32;
        if let Some(is_open) = row.open {
            painter.add(fold_arrow(pos2(left + 5.0, middle), is_open, color));
        }
        let left = left + INDENT;
        let mut job = LayoutJob::default();
        let format = |color| TextFormat::simple(FontId::proportional(12.5), color);
        job.append(row.name, 0.0, format(color));
        if !row.note.is_empty() {
            job.append(row.note, 8.0, format(weak));
        }
        job.wrap = TextWrapping::truncate_at_width((numbers_start - left - 6.0).max(1.0));
        let galley = painter.layout_job(job);
        let is_cut = galley.elided;
        painter.galley(pos2(left, middle - galley.size().y / 2.0), galley, color);

        if let (Some(share), Some(right), Some(column)) =
            (row.share, edges.last(), self.columns.last())
        {
            let bar = Rect::from_min_max(
                pos2(right - column.width + 10.0, rect.top() + 3.0),
                pos2(*right, rect.bottom() - 3.0),
            );
            painter.rect_filled(bar, 1.0, Color32::from_white_alpha(10));
            let filled = bar.with_max_x(bar.left() + bar.width() * share.clamp(0.0, 1.0));
            painter.rect_filled(
                filled,
                1.0,
                Color32::from_rgb(57, 135, 229).gamma_multiply(0.55),
            );
        }
        let inset = if row.share.is_some() { 3.0 } else { 0.0 };
        for (place, (text, right)) in row.cells.iter().zip(&edges).enumerate() {
            let is_last = place + 1 == edges.len();
            let at = pos2(right - if is_last { inset } else { 0.0 }, middle);
            let font = FontId::monospace(12.0);
            painter.text(at, Align2::RIGHT_CENTER, text, font, color);
        }
        if row.hint.is_empty() && !is_cut {
            return response;
        }
        response.on_hover_ui_at_pointer(|ui| {
            ui.set_max_width(340.0);
            ui.strong(row.name);
            for text in [row.note, row.hint] {
                if !text.is_empty() {
                    ui.label(text);
                }
            }
        })
    }
}

pub(super) fn fold_arrow(center: Pos2, is_open: bool, color: Color32) -> Shape {
    let corners = if is_open {
        [vec2(-4.0, -2.0), vec2(4.0, -2.0), vec2(0.0, 3.0)]
    } else {
        [vec2(-2.0, -4.0), vec2(3.0, 0.0), vec2(-2.0, 4.0)]
    };
    let points = corners.map(|corner| center + corner).to_vec();
    Shape::convex_polygon(points, color, Stroke::NONE)
}
