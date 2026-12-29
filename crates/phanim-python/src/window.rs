//! PyO3 bindings for the phase 5 Rust window host and pure window helpers.

use phanim_render::timing::{GpuTimer, WhenBusy};
use phanim_render::wgpu;
use phanim_window::debug_window::{
    CpuTime, DebugPage, Fact, FactGroup, GpuMemory, MemoryPage, MemoryPart, MobjectRow,
    PageRequest, PassCount, ProfileFrame, RendererPage, ScenePage, SectionName,
};
use phanim_window::host::{WindowHost, WindowOptions};
use phanim_window::input::{HostEvent, translate_key_name};
use phanim_window::math::{
    MonitorArea, clamp_monitor_index, default_size, logical_area, position_from_string,
    select_surface_format_names,
};
use phanim_window::model::WindowModel;
use phanim_window::overlay::{OverlayState, Toggle};
use phanim_window::presenter::{GpuTimes, PresentTimer};
use phanim_window::scaler::{ScalerShaders, Upscaler};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use crate::bridge::catch_string;

fn event_payload(py: Python<'_>, event: &HostEvent) -> PyResult<(String, Py<PyDict>)> {
    let dict = PyDict::new(py);
    let kind = match event {
        HostEvent::PointerMove {
            x,
            y,
            buttons,
            modifiers,
        } => {
            dict.set_item("x", *x)?;
            dict.set_item("y", *y)?;
            dict.set_item("buttons", buttons.clone())?;
            dict.set_item("modifiers", modifiers.clone())?;
            "pointer_move"
        }
        HostEvent::PointerDown {
            x,
            y,
            button,
            modifiers,
        } => {
            dict.set_item("x", *x)?;
            dict.set_item("y", *y)?;
            dict.set_item("button", *button)?;
            dict.set_item("modifiers", modifiers.clone())?;
            "pointer_down"
        }
        HostEvent::PointerUp {
            x,
            y,
            button,
            modifiers,
        } => {
            dict.set_item("x", *x)?;
            dict.set_item("y", *y)?;
            dict.set_item("button", *button)?;
            dict.set_item("modifiers", modifiers.clone())?;
            "pointer_up"
        }
        HostEvent::Wheel { x, y, dx, dy } => {
            dict.set_item("x", *x)?;
            dict.set_item("y", *y)?;
            dict.set_item("dx", *dx)?;
            dict.set_item("dy", *dy)?;
            "wheel"
        }
        HostEvent::KeyDown { key, modifiers } => {
            dict.set_item("key", key)?;
            dict.set_item("modifiers", modifiers.clone())?;
            "key_down"
        }
        HostEvent::KeyUp { key, modifiers } => {
            dict.set_item("key", key)?;
            dict.set_item("modifiers", modifiers.clone())?;
            "key_up"
        }
        HostEvent::Resize { width, height } => {
            dict.set_item("width", *width)?;
            dict.set_item("height", *height)?;
            "resize"
        }
        HostEvent::OverlayAction(action) => {
            dict.set_item("action", action.name())?;
            dict.set_item("value", action.value())?;
            "overlay_action"
        }
        HostEvent::DebugView(tab) => {
            dict.set_item("tab", tab.map(|tab| tab.name()))?;
            "debug_view"
        }
        HostEvent::PageRequest(request) => {
            match request {
                PageRequest::Toggle(mobject) => dict.set_item("toggle", *mobject)?,
                PageRequest::Search(text) => dict.set_item("search", text)?,
            }
            "page_request"
        }
        HostEvent::Wake => "wake",
        HostEvent::Close => "close",
    };
    Ok((kind.to_string(), dict.unbind()))
}

/// `(name, value, hint)`.
type ParsedFact = (String, String, String);

fn make_facts(facts: Vec<ParsedFact>) -> Vec<Fact> {
    (facts.into_iter())
        .map(|(name, value, hint)| Fact { name, value, hint })
        .collect()
}

/// `_Row` of phanimlib/scene/inspector.py.
#[derive(FromPyObject)]
struct ParsedMobject {
    id: u64,
    depth: u32,
    kind: String,
    name: String,
    parts: usize,
    points: usize,
    updaters: usize,
    is_drawn: bool,
    is_open: bool,
    more: usize,
}

/// The uses, used bytes and reserved bytes of `RustRenderer.memory_report`.
type ParsedMemory = (Vec<(String, String, u32, u64)>, u64, u64);

/// Lets the window use the renderer's timer.
struct WindowTimer(GpuTimer);

impl PresentTimer for WindowTimer {
    fn start(&mut self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, frame: u64) {
        self.0.start(device, encoder, frame);
    }

    fn mark(&mut self, encoder: &mut wgpu::CommandEncoder, label: &'static str) {
        self.0.mark(encoder, label);
    }

    fn finish(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.0.finish(encoder);
    }

    fn submitted(&mut self) {
        self.0.submitted();
    }

    fn take(&mut self, device: &wgpu::Device) -> Vec<(u64, GpuTimes)> {
        // Without times the rest of the frame is still worth showing
        self.0.take(device).unwrap_or_default()
    }
}

fn make_present_timer(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Box<dyn PresentTimer>> {
    let timer = GpuTimer::new(device, queue, WhenBusy::Skip)?;
    Some(Box::new(WindowTimer(timer)))
}

#[pyclass(module = "phanimlib._phanim", name = "RustWindow")]
pub struct RustWindow {
    host: Option<WindowHost>,
}

#[pymethods]
impl RustWindow {
    #[new]
    #[pyo3(signature = (
        shader_source, upscale_source, title="Phanim", position_string="OO", monitor_index=0,
        full_screen=false, size=None, position=None, wait=true, upscaler="bilinear",
        upscale_sharpness=1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        shader_source: String,
        upscale_source: String,
        title: &str,
        position_string: &str,
        monitor_index: usize,
        full_screen: bool,
        size: Option<(u32, u32)>,
        position: Option<(i32, i32)>,
        wait: bool,
        upscaler: &str,
        upscale_sharpness: f64,
    ) -> PyResult<Self> {
        let options = WindowOptions {
            title: title.to_string(),
            position_string: position_string.to_string(),
            monitor_index,
            full_screen,
            size,
            position,
            shaders: ScalerShaders {
                present: shader_source,
                upscale: upscale_source,
            },
            upscaler: Upscaler::from_settings(upscaler, upscale_sharpness)
                .map_err(PyValueError::new_err)?,
            open_device: phanim_render::open_device,
            make_timer: make_present_timer,
        };
        let host = catch_string(|| {
            if wait {
                WindowHost::new(options)
            } else {
                WindowHost::start(options)
            }
        })?;
        Ok(Self { host: Some(host) })
    }

    /// Finish the window/GPU setup started with `wait=false`.
    fn wait_ready(&mut self) -> PyResult<()> {
        let host = self
            .host
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("window has been destroyed"))?;
        catch_string(|| host.wait_ready())
    }

    fn show(&self) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.show())
    }

    fn hide(&self) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.hide())
    }

    fn set_title(&self, title: String) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.set_title(title))
    }

    fn focus(&self) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.focus())
    }

    fn poll_events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let host = self.host()?;
        let events = host.poll_events();
        let items = PyList::empty(py);
        for event in &events {
            let payload = event_payload(py, event)?;
            items.append(payload)?;
        }
        Ok(items)
    }

    fn physical_size(&self) -> PyResult<(u32, u32)> {
        Ok(self.host()?.physical_size())
    }

    fn logical_size(&self) -> PyResult<(u32, u32)> {
        Ok(self.host()?.logical_size())
    }

    #[getter]
    fn is_closing(&self) -> PyResult<bool> {
        Ok(self.host()?.is_closing())
    }

    fn title(&self) -> PyResult<String> {
        Ok(self.host()?.title())
    }

    #[pyo3(signature = (
        visible=false, playing=false, current_time=0.0, total_time=0.0, progress=0.0,
        segments=Vec::new(), slides=Vec::new(), frame_index=-1, frame_count=0,
        ray_tracing=false, scene_title=String::new(), toggles_visible=false,
        ray_tracing_toggle=(true, false), effects_toggle=(true, false),
        render_scale=1.0, tone_mappings=Vec::new(), tone_mapping=0,
        video_extent=(1.0, 1.0), building=false, memory_bytes=0, disk_bytes=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_overlay_state(
        &self,
        visible: bool,
        playing: bool,
        current_time: f64,
        total_time: f64,
        progress: f64,
        segments: Vec<f64>,
        slides: Vec<f64>,
        frame_index: i64,
        frame_count: i64,
        ray_tracing: bool,
        scene_title: String,
        toggles_visible: bool,
        ray_tracing_toggle: (bool, bool),
        effects_toggle: (bool, bool),
        render_scale: f64,
        tone_mappings: Vec<String>,
        tone_mapping: usize,
        video_extent: (f64, f64),
        building: bool,
        memory_bytes: u64,
        disk_bytes: u64,
    ) -> PyResult<()> {
        let host = self.host()?;
        let toggle = |(enabled, available)| Toggle { enabled, available };
        let state = OverlayState {
            visible,
            playing,
            current_time,
            total_time,
            progress,
            segments,
            slides,
            frame_index,
            frame_count,
            ray_tracing,
            scene_title,
            building,
            memory_bytes,
            disk_bytes,
            toggles_visible,
            ray_tracing_toggle: toggle(ray_tracing_toggle),
            effects_toggle: toggle(effects_toggle),
            render_scale,
            tone_mappings,
            tone_mapping,
            video_extent,
        };
        catch_string(|| host.set_overlay_state(state))
    }

    fn present_rgba(&self, width: u32, height: u32, rgba: &Bound<'_, PyBytes>) -> PyResult<()> {
        let host = self.host()?;
        let bytes = rgba.as_bytes().to_vec();
        catch_string(|| host.present_rgba(width, height, bytes))
    }

    /// Time the next present on the GPU, as part of the frame with this number.
    fn time_present(&self, frame: u64) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.time_present(frame))
    }

    /// Milliseconds the last present took on the CPU: `(interface, encoding, waiting)`.
    fn present_times(&self) -> PyResult<(f64, f64, f64)> {
        let times = self.host()?.present_times();
        Ok((times.interface, times.encoding, times.waiting))
    }

    /// Give the debug window a frame of the profiler: the `(parent, name)` of sections which
    /// it does not know yet, and `(section, milliseconds, calls)` for those in the frame.
    fn add_profile(
        &self,
        number: u64,
        names: Vec<(Option<u32>, String)>,
        times: Vec<(u32, f64, u32)>,
    ) -> PyResult<()> {
        let host = self.host()?;
        let names = (names.into_iter())
            .map(|(parent, name)| SectionName { parent, name })
            .collect();
        let cpu = (times.into_iter())
            .map(|(section, ms, calls)| CpuTime { section, ms, calls })
            .collect();
        catch_string(|| host.add_profile(names, ProfileFrame::new(number, cpu)))
    }

    /// Fill the renderer tab of the debug window: groups of `(name, value, hint)`, and what
    /// `RustRenderer.draw_stats` returned.
    fn show_renderer(
        &self,
        groups: Vec<(String, Vec<ParsedFact>)>,
        passes: Vec<(String, u64, u64, u64)>,
        reused_bundle: bool,
    ) -> PyResult<()> {
        let groups = (groups.into_iter())
            .map(|(title, facts)| FactGroup {
                title,
                facts: make_facts(facts),
            })
            .collect();
        let passes = (passes.into_iter())
            .map(|(name, draws, triangles, vertices)| PassCount {
                name,
                draws,
                triangles,
                vertices,
            })
            .collect();
        self.show_page(DebugPage::Renderer(RendererPage {
            groups,
            passes,
            reused_bundle,
        }))
    }

    /// Fill the scene tab of the debug window.
    fn show_scene(
        &self,
        facts: Vec<ParsedFact>,
        rows: Vec<ParsedMobject>,
        search: String,
    ) -> PyResult<()> {
        let rows = (rows.into_iter())
            .map(|row| MobjectRow {
                id: row.id,
                depth: row.depth,
                kind: row.kind,
                name: row.name,
                parts: row.parts,
                points: row.points,
                updaters: row.updaters,
                is_drawn: row.is_drawn,
                is_open: row.is_open,
                more: row.more,
            })
            .collect();
        self.show_page(DebugPage::Scene(ScenePage {
            facts: make_facts(facts),
            rows,
            search,
        }))
    }

    /// Fill the memory tab of the debug window.
    fn show_memory(
        &self,
        facts: Vec<ParsedFact>,
        recorded_bytes: u64,
        budget_bytes: u64,
        gpu: Option<ParsedMemory>,
    ) -> PyResult<()> {
        let gpu = gpu.map(|(parts, used_bytes, reserved_bytes)| GpuMemory {
            parts: (parts.into_iter())
                .map(|(group, label, count, bytes)| MemoryPart {
                    group,
                    label,
                    count,
                    bytes,
                })
                .collect(),
            used_bytes,
            reserved_bytes,
        });
        self.show_page(DebugPage::Memory(MemoryPage {
            facts: make_facts(facts),
            recorded_bytes,
            budget_bytes,
            gpu,
        }))
    }

    fn destroy(&mut self) {
        if let Some(mut host) = self.host.take() {
            host.close();
        }
    }
}

impl RustWindow {
    pub(crate) fn host(&self) -> PyResult<&WindowHost> {
        self.host
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("window has been destroyed"))
    }

    fn show_page(&self, page: DebugPage) -> PyResult<()> {
        let host = self.host()?;
        catch_string(|| host.show_page(page))
    }
}

#[pyclass(module = "phanimlib._phanim", name = "RustWindowModel")]
pub struct RustWindowModel {
    model: WindowModel,
}

#[pymethods]
impl RustWindowModel {
    #[new]
    fn new(title: &str, width: u32, height: u32) -> Self {
        Self {
            model: WindowModel::new(title, (width, height)),
        }
    }

    fn set_title(&mut self, title: String) -> String {
        self.model.set_title(title)
    }

    #[getter]
    fn title(&self) -> &str {
        &self.model.title
    }

    fn hide(&mut self) {
        self.model.hide();
    }

    fn show(&mut self) {
        self.model.show();
    }

    fn close(&mut self) {
        self.model.close();
    }

    fn resize(&mut self, logical: (u32, u32), physical: (u32, u32)) -> bool {
        self.model.resize(logical, physical)
    }

    fn should_present(&self) -> bool {
        self.model.should_present()
    }

    #[getter]
    fn logical_size(&self) -> (u32, u32) {
        self.model.logical_size
    }

    #[getter]
    fn physical_size(&self) -> (u32, u32) {
        self.model.physical_size
    }

    #[getter]
    fn closed(&self) -> bool {
        self.model.closed
    }

    #[getter]
    fn hidden(&self) -> bool {
        self.model.hidden
    }
}

#[pyfunction]
pub fn window_position_from_string(
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    window_width: u32,
    window_height: u32,
    position_string: &str,
) -> PyResult<(i32, i32)> {
    let area = MonitorArea {
        left,
        top,
        width,
        height,
    };
    catch_string(|| position_from_string(area, (window_width, window_height), position_string))
}

#[pyfunction]
pub fn window_default_size(
    width: u32,
    height: u32,
    full_screen: bool,
    aspect_ratio: f64,
) -> (u32, u32) {
    default_size(
        MonitorArea {
            left: 0,
            top: 0,
            width,
            height,
        },
        full_screen,
        aspect_ratio,
    )
}

#[pyfunction]
pub fn window_clamp_monitor_index(count: usize, index: usize) -> Option<usize> {
    clamp_monitor_index(count, index)
}

#[pyfunction]
pub fn window_logical_area(
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    scale_factor: f64,
) -> (i32, i32, u32, u32) {
    let area = logical_area(x, y, width, height, scale_factor);
    (area.left, area.top, area.width, area.height)
}

#[pyfunction]
#[pyo3(signature = (key, text=None))]
pub fn window_translate_key(key: &str, text: Option<&str>) -> Option<String> {
    translate_key_name(key, text)
}

#[pyfunction]
pub fn window_select_surface_format(formats: Vec<String>) -> Option<String> {
    select_surface_format_names(&formats)
}
