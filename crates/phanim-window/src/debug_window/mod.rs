//! The debug window, which `F12` opens beside the preview.
//!
//! Its events and layout run on the preview's thread, which must never wait for it. So a thread
//! of its own paints it, see [`painter`]. It shows what it was last given, also while Python is
//! busy.
//!
//! Layout lives in [`ui`], and that of the profiler in [`profiler`], which shows the numbers of
//! [`stats`] under the names of [`sections`]. The tabs after it are in [`pages`].

mod history;
mod pages;
mod painter;
mod profiler;
mod sections;
mod stats;
mod table;
mod ui;

use std::sync::Arc;
use std::time::{Duration, Instant};

use winit::dpi::{LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowId};

use crate::math::{MonitorArea, place_beside};
use crate::overlay::{OverlayAction, OverlayState, configure};
use crate::presenter::OpenDevice;
pub use history::{CpuTime, History, ProfileFrame, SectionName};
pub use pages::{
    DebugPage, Fact, FactGroup, GpuMemory, MemoryPage, MemoryPart, MobjectRow, PageRequest,
    PassCount, RendererPage, ScenePage,
};
use pages::{PageView, Pages};
pub use painter::DebugDevice;
use painter::{PaintThread, Picture};
use profiler::{Numbers, ProfilerView};

const DEFAULT_SIZE: (u32, u32) = (960, 640);
const MIN_SIZE: (u32, u32) = (320, 200);
/// The least time between two pictures of this window.
const DRAW_INTERVAL: Duration = Duration::from_millis(33);

/// What the window shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DebugTab {
    #[default]
    Overview,
    Profiler,
    Renderer,
    Scene,
    Memory,
}

impl DebugTab {
    pub const ALL: [Self; 5] = [
        Self::Overview,
        Self::Profiler,
        Self::Renderer,
        Self::Scene,
        Self::Memory,
    ];

    /// Name used by the Python event payload.
    pub fn name(self) -> &'static str {
        match self {
            Self::Overview => "overview",
            Self::Profiler => "profiler",
            Self::Renderer => "renderer",
            Self::Scene => "scene",
            Self::Memory => "memory",
        }
    }

    fn title(self) -> &'static str {
        match self {
            Self::Overview => "Overview",
            Self::Profiler => "Profiler",
            Self::Renderer => "Renderer",
            Self::Scene => "Scene",
            Self::Memory => "Memory",
        }
    }
}

/// What the preview knows and this window shows.
pub struct DebugInfo<'a> {
    pub state: &'a OverlayState,
    pub fps: f32,
    pub frame_time_ms: f32,
    /// The size of the preview in pixels.
    pub surface_size: (u32, u32),
    /// The last place of the pointer in the preview.
    pub pointer: (f64, f64),
    /// Whether the GPU turned out to have no timestamps.
    pub gpu_cannot_time: bool,
    /// How the picture is scaled to the window.
    pub upscaler: &'static str,
}

/// What the widgets of the window ask for.
#[derive(Debug, Default)]
pub struct Asked {
    pub actions: Vec<OverlayAction>,
    pub requests: Vec<PageRequest>,
}

impl Asked {
    fn clear(&mut self) {
        self.actions.clear();
        self.requests.clear();
    }
}

/// Where the window was when it was closed.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    position: PhysicalPosition<i32>,
    size: PhysicalSize<u32>,
}

pub struct DebugWindow {
    painter: PaintThread,
    ctx: egui::Context,
    input: egui_winit::State,
    tab: DebugTab,
    history: History,
    profiler: ProfilerView,
    /// What the profiler's tables showed last.
    numbers: Option<Numbers>,
    pages: Pages,
    page_view: PageView,
    /// When to draw next, if anything asked for it.
    due: Option<Instant>,
    last_draw: Option<Instant>,
    window: Arc<Window>,
}

impl DebugWindow {
    /// Open the window beside the preview, or where it was before.
    pub fn open(
        active: &ActiveEventLoop,
        preview: &Window,
        instance: &wgpu::Instance,
        open_device: OpenDevice,
        kept_device: DebugDevice,
        max_texture_side: usize,
        placement: Option<Placement>,
    ) -> Result<Self, String> {
        let mut attributes = Window::default_attributes()
            .with_title("Phanim debug")
            .with_min_inner_size(LogicalSize::new(MIN_SIZE.0, MIN_SIZE.1))
            // The keyboard stays with the preview
            .with_active(false);
        attributes = match placement {
            Some(placement) => attributes
                .with_inner_size(placement.size)
                .with_position(placement.position),
            None => {
                let size = LogicalSize::new(DEFAULT_SIZE.0, DEFAULT_SIZE.1)
                    .to_physical::<u32>(preview.scale_factor());
                let attributes = attributes.with_inner_size(size);
                match find_place(preview, (size.width, size.height)) {
                    Some((x, y)) => attributes.with_position(PhysicalPosition::new(x, y)),
                    None => attributes,
                }
            }
        };
        if preview.fullscreen().is_some() {
            attributes = keep_in_front(attributes, preview);
        }
        let window = Arc::new(
            active
                .create_window(attributes)
                .map_err(|e| format!("failed to create the debug window: {e}"))?,
        );
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("failed to create the debug window's surface: {e}"))?;
        let size = window.inner_size();
        let painter = PaintThread::start(
            instance.clone(),
            surface,
            (size.width, size.height),
            open_device,
            kept_device,
        )?;

        let ctx = egui::Context::default();
        configure(&ctx);
        // Those of the profiler are long, and should not flicker by on the way to a row
        ctx.global_style_mut(|style| style.interaction.tooltip_delay = 0.4);
        let input = egui_winit::State::new(
            ctx.clone(),
            egui::ViewportId::ROOT,
            &*window,
            Some(window.scale_factor() as f32),
            None,
            Some(max_texture_side),
        );
        Ok(Self {
            painter,
            ctx,
            input,
            tab: DebugTab::default(),
            history: History::default(),
            profiler: ProfilerView::default(),
            numbers: None,
            pages: Pages::default(),
            page_view: PageView::default(),
            due: Some(Instant::now()),
            last_draw: None,
            window,
        })
    }

    pub fn id(&self) -> WindowId {
        self.window.id()
    }

    pub fn history(&mut self) -> &mut History {
        &mut self.history
    }

    pub fn show_page(&mut self, page: DebugPage) {
        self.pages.show(page);
    }

    pub fn tab(&self) -> DebugTab {
        self.tab
    }

    /// Where the window is, unless it is minimized and so has no place.
    pub fn placement(&self) -> Option<Placement> {
        let size = self.window.inner_size();
        if self.window.is_minimized() == Some(true) || size.width == 0 || size.height == 0 {
            return None;
        }
        let position = self.window.outer_position().ok()?;
        Some(Placement { position, size })
    }

    /// Feed one winit event of this window to its interface.
    pub fn on_window_event(&mut self, event: &WindowEvent) {
        let response = self.input.on_window_event(&self.window, event);
        if response.repaint
            || matches!(
                event,
                WindowEvent::RedrawRequested | WindowEvent::Resized(_)
            )
        {
            self.request_draw();
        }
    }

    /// Draw again soon, as there is something new to show.
    pub fn request_draw(&mut self) {
        self.draw_after(Duration::ZERO);
    }

    fn draw_after(&mut self, delay: Duration) {
        // egui asks for no picture at all with an endless delay
        let Some(wanted) = Instant::now().checked_add(delay) else {
            return;
        };
        let at = next_draw(wanted, self.last_draw);
        self.due = Some(self.due.map_or(at, |due| due.min(at)));
    }

    /// When to call [`Self::draw`], if there is anything to draw.
    pub fn due(&self) -> Option<Instant> {
        self.due
    }

    /// Draw the window. Returns what its widgets ask for.
    pub fn draw(&mut self, info: &DebugInfo) -> Result<Asked, String> {
        self.due = None;
        self.last_draw = Some(Instant::now());
        if !self.painter.is_ready()? {
            // Its thread is still busy with the last picture, so try again later
            self.request_draw();
            return Ok(Asked::default());
        }
        let size = self.window.inner_size();
        let raw_input = self.input.take_egui_input(&self.window);
        if size.width == 0 || size.height == 0 {
            // Minimized. Showing it again asks for a picture.
            return Ok(Asked::default());
        }

        let mut asked = Asked::default();
        let mut tab = self.tab;
        let mut profiler = self.profiler.clone();
        let mut page_view = self.page_view.clone();
        let output = self.ctx.run_ui(raw_input, |ui| {
            // A discarded pass runs this closure again; keep only the final pass's intents.
            asked.clear();
            profiler.clone_from(&self.profiler);
            page_view.clone_from(&self.page_view);
            ui::draw(
                ui,
                &mut tab,
                (&mut profiler, &mut self.numbers),
                (&mut page_view, &self.pages),
                info,
                &self.history,
                &mut asked,
            );
        });
        self.tab = tab;
        self.history.paused = profiler.is_paused();
        self.profiler = profiler;
        self.page_view = page_view;
        if let Some(viewport) = output.viewport_output.get(&egui::ViewportId::ROOT) {
            self.draw_after(viewport.repaint_delay);
        }
        let egui::FullOutput {
            platform_output,
            textures_delta,
            shapes,
            pixels_per_point,
            ..
        } = output;
        self.input
            .handle_platform_output(&self.window, platform_output);
        let primitives = self.ctx.tessellate(shapes, pixels_per_point);
        self.painter.paint(Picture {
            primitives,
            textures_delta,
            pixels_per_point,
            size: (size.width, size.height),
        });
        Ok(asked)
    }
}

/// When a picture may be drawn that is wanted at a time, so that not too many are.
fn next_draw(wanted: Instant, last_draw: Option<Instant>) -> Instant {
    last_draw.map_or(wanted, |last| wanted.max(last + DRAW_INTERVAL))
}

fn find_place(preview: &Window, size: (u32, u32)) -> Option<(i32, i32)> {
    let monitor = preview.current_monitor()?;
    let (at, extent) = (monitor.position(), monitor.size());
    let monitor = MonitorArea {
        left: at.x,
        top: at.y,
        width: extent.width,
        height: extent.height,
    };
    let (at, extent) = (preview.outer_position().ok()?, preview.outer_size());
    let preview = MonitorArea {
        left: at.x,
        top: at.y,
        width: extent.width,
        height: extent.height,
    };
    Some(place_beside(monitor, preview, size))
}

/// Keep the window in front of a preview which fills the screen.
fn keep_in_front(
    attributes: winit::window::WindowAttributes,
    preview: &Window,
) -> winit::window::WindowAttributes {
    #[cfg(target_os = "windows")]
    {
        use winit::platform::windows::WindowAttributesExtWindows;
        use winit::raw_window_handle::{HasWindowHandle, RawWindowHandle};
        if let Ok(handle) = preview.window_handle()
            && let RawWindowHandle::Win32(handle) = handle.as_raw()
        {
            return attributes.with_owner_window(handle.hwnd.get());
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = preview;
    attributes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_keep_their_distance_but_are_not_put_off() {
        let start = Instant::now();
        let soon = start + Duration::from_millis(5);
        let later = start + Duration::from_secs(1);
        assert_eq!(next_draw(soon, None), soon);
        assert_eq!(next_draw(soon, Some(start)), start + DRAW_INTERVAL);
        assert_eq!(next_draw(later, Some(start)), later);
    }
}
