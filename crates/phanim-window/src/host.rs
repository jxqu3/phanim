//! Window host: winit event loop thread, input queue and presentation commands.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::{LogicalPosition, PhysicalPosition, PhysicalSize};
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::ModifiersState;
use winit::window::{Fullscreen, Window, WindowId};

use crate::debug_window::{
    DebugDevice, DebugInfo, DebugPage, DebugWindow, Placement, ProfileFrame, SectionName,
};
use crate::input::{
    HeldKeys, HostEvent, SceneButtons, is_debug_key, logical_size_from_physical, mouse_button_code,
    translate_key_event, translate_modifiers, wheel_units,
};
use crate::math::{
    MonitorArea, clamp_monitor_index, default_size, monitor_containing, position_from_string,
};
use crate::overlay::OverlayState;
use crate::presenter::{GpuTimes, MakeTimer, OpenDevice, PresentTimes, Presenter, WgpuPresenter};
use crate::scaler::{ScalerShaders, Upscaler};

const DEFAULT_ASPECT_RATIO: f64 = 16.0 / 9.0;

#[derive(Clone, Debug)]
pub struct WindowOptions {
    pub title: String,
    pub position_string: String,
    pub monitor_index: usize,
    pub full_screen: bool,
    pub size: Option<(u32, u32)>,
    pub position: Option<(i32, i32)>,
    pub shaders: ScalerShaders,
    pub upscaler: Upscaler,
    pub open_device: OpenDevice,
    pub make_timer: MakeTimer,
}

#[derive(Clone, Debug, Default)]
pub struct HostStatus {
    pub model: WindowModelState,
    pub exists: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct WindowModelState {
    pub title: String,
    pub logical_size: (u32, u32),
    pub physical_size: (u32, u32),
    pub hidden: bool,
    pub closed: bool,
}

impl Default for WindowModelState {
    fn default() -> Self {
        Self {
            title: String::new(),
            logical_size: (0, 0),
            physical_size: (0, 0),
            hidden: true,
            closed: false,
        }
    }
}

enum UserEvent {
    Wake,
}

enum Command {
    Show,
    Hide,
    SetTitle(String),
    Focus,
    SetOverlay(OverlayState),
    /// Time the next present, as part of the frame with this number.
    TimePresent(u64),
    AddProfile {
        names: Vec<SectionName>,
        frame: ProfileFrame,
    },
    AddGpuTimes(Vec<(u64, GpuTimes)>),
    ShowPage(DebugPage),
    Present {
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        done: Sender<Result<(), String>>,
    },
    /// Present a texture that already lives on the window's device.
    PresentTexture {
        view: wgpu::TextureView,
        done: Sender<Result<(), String>>,
    },
    /// Hand the renderer the device the surface and overlay use.
    RenderDevice {
        done: Sender<Result<(wgpu::Device, wgpu::Queue), String>>,
    },
    Close,
}

/// The window size once it is ready to present, or why it could not start.
type ReadyResult = Result<(u32, u32), String>;

struct Shared {
    events: Mutex<VecDeque<HostEvent>>,
    status: Mutex<HostStatus>,
    present_times: Mutex<PresentTimes>,
}

struct App {
    options: WindowOptions,
    commands: Receiver<Command>,
    proxy: EventLoopProxy<UserEvent>,
    shared: Arc<Shared>,
    window: Option<Arc<Window>>,
    presenter: Option<WgpuPresenter>,
    modifiers: ModifiersState,
    cursor: (f64, f64),
    buttons: Vec<u32>,
    scene_buttons: SceneButtons,
    held_keys: HeldKeys,
    debug: Option<DebugWindow>,
    /// Where the debug window was when it was last closed.
    debug_placement: Option<Placement>,
    debug_device: DebugDevice,
    ready_tx: Option<Sender<ReadyResult>>,
}

/// Which of the two windows an event is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Preview,
    Debug,
}

/// Late events of a debug window that is closed by now are for neither.
fn find_target(id: WindowId, preview: Option<WindowId>, debug: Option<WindowId>) -> Option<Target> {
    if preview == Some(id) {
        Some(Target::Preview)
    } else if debug == Some(id) {
        Some(Target::Debug)
    } else {
        None
    }
}

impl App {
    fn push_event(&self, event: HostEvent) {
        if let Ok(mut events) = self.shared.events.lock() {
            events.push_back(event);
        }
    }

    fn update_status(&self, update: impl FnOnce(&mut WindowModelState)) {
        if let Ok(mut status) = self.shared.status.lock() {
            update(&mut status.model);
        }
    }

    fn sync_model(&self, logical: (u32, u32), physical: (u32, u32)) {
        self.update_status(|model| {
            model.logical_size = logical;
            model.physical_size = physical;
        });
    }

    fn handle_commands(&mut self, active: &ActiveEventLoop) {
        while let Ok(command) = self.commands.try_recv() {
            match command {
                Command::Show => {
                    if let Some(window) = &self.window {
                        window.set_visible(true);
                    }
                    self.update_status(|model| model.hidden = false);
                }
                Command::Hide => {
                    if let Some(window) = &self.window {
                        window.set_visible(false);
                    }
                    self.update_status(|model| model.hidden = true);
                }
                Command::SetTitle(title) => {
                    if let Some(window) = &self.window {
                        window.set_title(&title);
                    }
                    self.update_status(|model| model.title = title);
                }
                Command::Focus => {
                    if let Some(window) = &self.window {
                        window.focus_window();
                    }
                }
                Command::SetOverlay(state) => {
                    if let Some(presenter) = &mut self.presenter {
                        presenter.set_overlay_state(state);
                    }
                    if let Some(debug) = &mut self.debug {
                        debug.request_draw();
                    }
                }
                Command::TimePresent(frame) => {
                    if let Some(presenter) = &mut self.presenter {
                        presenter.time_next(frame);
                    }
                }
                Command::AddProfile { names, frame } => {
                    if let Some(debug) = &mut self.debug {
                        debug.history().add(names, frame);
                        debug.request_draw();
                    }
                }
                Command::AddGpuTimes(frames) => self.add_gpu_times(frames),
                Command::ShowPage(page) => {
                    if let Some(debug) = &mut self.debug {
                        debug.show_page(page);
                        debug.request_draw();
                    }
                }
                Command::Present {
                    width,
                    height,
                    rgba,
                    done,
                } => {
                    let result = match (&mut self.presenter, &self.window) {
                        (Some(presenter), Some(window)) => {
                            let size = window.inner_size();
                            if width == 0 || height == 0 || size.width == 0 || size.height == 0 {
                                Ok(())
                            } else {
                                presenter.present_rgba(width, height, &rgba)
                            }
                        }
                        _ => Err("window presenter is not ready".to_string()),
                    };
                    self.finish_present(result, done);
                }
                Command::PresentTexture { view, done } => {
                    let result = match &mut self.presenter {
                        Some(presenter) => presenter.present_texture(&view),
                        None => Err("window presenter is not ready".to_string()),
                    };
                    self.finish_present(result, done);
                }
                Command::RenderDevice { done } => {
                    let result = match &self.presenter {
                        Some(presenter) => Ok((presenter.device(), presenter.queue())),
                        None => Err("window presenter is not ready".to_string()),
                    };
                    let _ = done.send(result);
                }
                Command::Close => {
                    self.debug = None;
                    if let Some(window) = &self.window {
                        window.set_visible(false);
                    }
                    self.update_status(|model| {
                        model.closed = true;
                        model.hidden = true;
                    });
                    active.exit();
                }
            }
        }
    }

    /// Report overlay intents and the present result after either present path.
    fn finish_present(&mut self, result: Result<(), String>, done: Sender<Result<(), String>>) {
        let actions = self
            .presenter
            .as_mut()
            .map(WgpuPresenter::take_overlay_actions)
            .unwrap_or_default();
        for action in actions {
            self.push_event(HostEvent::OverlayAction(action));
        }
        if self
            .presenter
            .as_ref()
            .is_some_and(WgpuPresenter::overlay_wants_repaint)
        {
            self.push_event(HostEvent::Wake);
        }
        if let Some(debug) = &mut self.debug {
            debug.request_draw();
        }
        if let Some(presenter) = &self.presenter
            && let Ok(mut times) = self.shared.present_times.lock()
        {
            *times = presenter.times();
        }
        let _ = done.send(result);
    }

    fn add_gpu_times(&mut self, frames: Vec<(u64, GpuTimes)>) {
        if let Some(debug) = &mut self.debug
            && !frames.is_empty()
        {
            for (number, times) in frames {
                debug.history().add_gpu(number, times);
            }
            debug.request_draw();
        }
    }

    fn toggle_debug(&mut self, active: &ActiveEventLoop) {
        if self.debug.is_some() {
            self.close_debug();
            return;
        }
        let (Some(window), Some(presenter)) = (&self.window, &self.presenter) else {
            return;
        };
        match DebugWindow::open(
            active,
            window,
            presenter.instance(),
            self.options.open_device,
            self.debug_device.clone(),
            presenter.device().limits().max_texture_dimension_2d as usize,
            self.debug_placement,
        ) {
            Ok(debug) => {
                self.push_event(HostEvent::DebugView(Some(debug.tab())));
                self.debug = Some(debug);
            }
            // The preview works without it
            Err(error) => eprintln!("{error}"),
        }
    }

    fn close_debug(&mut self) {
        if let Some(debug) = self.debug.take() {
            self.debug_placement = debug.placement().or(self.debug_placement);
            self.push_event(HostEvent::DebugView(None));
        }
    }

    /// Draw the debug window if it is time to. Returns when it wants to be drawn next.
    fn draw_debug(&mut self) -> Option<Instant> {
        if let Some(presenter) = &mut self.presenter {
            let frames = presenter.take_gpu_times();
            self.add_gpu_times(frames);
        }
        let (Some(debug), Some(presenter)) = (&mut self.debug, &self.presenter) else {
            return None;
        };
        if debug.due().is_none_or(|due| due > Instant::now()) {
            return debug.due();
        }
        let overlay = presenter.overlay();
        let tab = debug.tab();
        let result = debug.draw(&DebugInfo {
            state: overlay.state(),
            fps: overlay.fps(),
            frame_time_ms: overlay.frame_time_ms(),
            surface_size: presenter.target_size(),
            pointer: self.cursor,
            gpu_cannot_time: presenter.cannot_time(),
            upscaler: presenter.upscaler_name(),
        });
        let (due, new_tab) = (debug.due(), debug.tab());
        if new_tab != tab {
            self.push_event(HostEvent::DebugView(Some(new_tab)));
        }
        match result {
            Ok(asked) => {
                for action in asked.actions {
                    self.push_event(HostEvent::OverlayAction(action));
                }
                for request in asked.requests {
                    self.push_event(HostEvent::PageRequest(request));
                }
                due
            }
            Err(error) => {
                eprintln!("{error}");
                self.close_debug();
                None
            }
        }
    }

    fn create_window(&mut self, active: &ActiveEventLoop) -> Result<(), String> {
        let monitors: Vec<_> = active.available_monitors().collect();
        let areas: Vec<MonitorArea> = monitors
            .iter()
            .map(|handle| {
                let pos = handle.position();
                let size = handle.size();
                MonitorArea {
                    left: pos.x,
                    top: pos.y,
                    width: size.width,
                    height: size.height,
                }
            })
            .collect();
        let scales: Vec<f64> = monitors
            .iter()
            .map(|handle| handle.scale_factor())
            .collect();
        let primary_area = active.primary_monitor().map(|handle| {
            let pos = handle.position();
            let size = handle.size();
            MonitorArea {
                left: pos.x,
                top: pos.y,
                width: size.width,
                height: size.height,
            }
        });
        let primary_index = primary_area
            .and_then(|area| areas.iter().position(|candidate| *candidate == area))
            .unwrap_or(0);
        let initial_index = if self.options.monitor_index > 0 {
            clamp_monitor_index(monitors.len(), self.options.monitor_index).unwrap_or(primary_index)
        } else {
            primary_index
        };
        let initial_area = areas
            .get(initial_index)
            .copied()
            .unwrap_or_else(MonitorArea::fallback);
        let initial_scale = scales.get(initial_index).copied().unwrap_or(1.0);
        let initial_size = match self.options.size {
            Some((width, height)) => physical_size_from_logical(width, height, initial_scale),
            None => default_size(initial_area, false, DEFAULT_ASPECT_RATIO),
        };
        let initial_position =
            position_from_string(initial_area, initial_size, &self.options.position_string)?;
        let title = if self.options.title.is_empty() {
            "Phanim".to_string()
        } else {
            self.options.title.clone()
        };
        let attributes = Window::default_attributes()
            .with_title(title.clone())
            .with_inner_size(PhysicalSize::new(initial_size.0, initial_size.1))
            .with_position(PhysicalPosition::new(
                initial_position.0,
                initial_position.1,
            ))
            .with_visible(false);
        let window = active
            .create_window(attributes)
            .map_err(|e| format!("failed to create window: {e}"))?;
        // Use the monitor under the pointer by default, and fall back to the primary monitor.
        let cursor = cursor_screen_position();
        let target_index = if self.options.monitor_index > 0 {
            clamp_monitor_index(monitors.len(), self.options.monitor_index).unwrap_or(primary_index)
        } else if let Some((x, y)) = cursor {
            monitor_containing(&areas, x, y).unwrap_or(primary_index)
        } else {
            primary_index
        };
        let target_area = areas
            .get(target_index)
            .copied()
            .unwrap_or_else(MonitorArea::fallback);
        let target_scale = scales.get(target_index).copied().unwrap_or(1.0);
        let target_size = match self.options.size {
            Some((width, height)) => physical_size_from_logical(width, height, target_scale),
            None => default_size(target_area, self.options.full_screen, DEFAULT_ASPECT_RATIO),
        };
        let physical = window
            .request_inner_size(PhysicalSize::new(target_size.0, target_size.1))
            .unwrap_or_else(|| window.inner_size());
        if let Some((x, y)) = self.options.position {
            window.set_outer_position(LogicalPosition::new(x as f64, y as f64));
        } else {
            let outer = window.outer_size();
            let inner = window.inner_size();
            let extra_width = outer.width.saturating_sub(inner.width);
            let extra_height = outer.height.saturating_sub(inner.height);
            let outer_size = (
                target_size.0.saturating_add(extra_width),
                target_size.1.saturating_add(extra_height),
            );
            let position =
                position_from_string(target_area, outer_size, &self.options.position_string)?;
            window.set_outer_position(PhysicalPosition::new(position.0, position.1));
        }
        if self.options.full_screen {
            window.set_fullscreen(Some(Fullscreen::Borderless(
                monitors.get(target_index).cloned(),
            )));
        }
        let logical = logical_size_from_physical(physical, target_scale);
        let shared_window = Arc::new(window);
        let presenter = WgpuPresenter::new(
            shared_window.clone(),
            &self.options.shaders,
            self.options.upscaler,
            self.options.open_device,
            self.options.make_timer,
        )?;
        self.window = Some(shared_window);
        self.presenter = Some(presenter);
        self.update_status(|model| {
            model.title = title;
            model.logical_size = logical;
            model.physical_size = (physical.width, physical.height);
            model.hidden = true;
            model.closed = false;
        });
        if let Ok(mut status) = self.shared.status.lock() {
            status.exists = true;
        }
        if let Some(tx) = self.ready_tx.take() {
            let _ = tx.send(Ok(logical));
        }
        Ok(())
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, active: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.create_window(active)
        {
            if let Ok(mut status) = self.shared.status.lock() {
                status.error = Some(error.clone());
            }
            if let Some(tx) = self.ready_tx.take() {
                let _ = tx.send(Err(error));
            }
            active.exit();
        }
    }

    fn user_event(&mut self, active: &ActiveEventLoop, _event: UserEvent) {
        self.handle_commands(active);
    }

    fn window_event(&mut self, active: &ActiveEventLoop, window_id: WindowId, event: WindowEvent) {
        let target = find_target(
            window_id,
            self.window.as_ref().map(|window| window.id()),
            self.debug.as_ref().map(DebugWindow::id),
        );
        if target.is_some() && is_debug_key(&event) {
            self.toggle_debug(active);
            return;
        }
        match target {
            Some(Target::Preview) => {}
            Some(Target::Debug) => {
                if matches!(event, WindowEvent::CloseRequested) {
                    self.close_debug();
                } else if let Some(debug) = &mut self.debug {
                    debug.on_window_event(&event);
                }
                return;
            }
            None => return,
        }
        let scale_factor = self
            .window
            .as_ref()
            .map(|window| window.scale_factor())
            .unwrap_or(1.0);
        let consumed = self
            .presenter
            .as_mut()
            .is_some_and(|presenter| presenter.on_window_event(&event));
        if consumed && is_pointer_event(&event) {
            // The overlay swallowed the event, but the scene still has to draw
            // a frame for the widget to react.
            self.push_event(HostEvent::Wake);
        }
        match event {
            WindowEvent::CloseRequested => {
                self.push_event(HostEvent::Close);
                self.update_status(|model| {
                    model.closed = true;
                    model.hidden = true;
                });
                active.exit();
            }
            WindowEvent::Resized(size) => {
                let logical = logical_size_from_physical(size, scale_factor);
                if let Some(presenter) = &mut self.presenter {
                    presenter.resize(size.width, size.height);
                }
                self.sync_model(logical, (size.width, size.height));
                self.push_event(HostEvent::Resize {
                    width: logical.0,
                    height: logical.1,
                });
            }
            WindowEvent::ScaleFactorChanged {
                inner_size_writer, ..
            } => {
                let _ = inner_size_writer;
                if let Some(window) = &self.window {
                    let physical = window.inner_size();
                    if let Some(presenter) = &mut self.presenter {
                        presenter.resize(physical.width, physical.height);
                    }
                    let logical = logical_size_from_physical(physical, scale_factor);
                    self.sync_model(logical, (physical.width, physical.height));
                    self.push_event(HostEvent::Resize {
                        width: logical.0,
                        height: logical.1,
                    });
                }
            }
            WindowEvent::ModifiersChanged(modifiers) => {
                self.modifiers = modifiers.state();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = (
                    position.x / scale_factor.max(1.0e-6),
                    position.y / scale_factor.max(1.0e-6),
                );
                if consumed {
                    return;
                }
                self.push_event(HostEvent::PointerMove {
                    x: self.cursor.0,
                    y: self.cursor.1,
                    buttons: self.buttons.clone(),
                    modifiers: translate_modifiers(self.modifiers),
                });
            }
            WindowEvent::CursorLeft { .. } => {
                // Draw once more, so that nothing in the overlay stays hovered.
                self.push_event(HostEvent::Wake);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let code = mouse_button_code(button);
                let modifiers = translate_modifiers(self.modifiers);
                match state {
                    ElementState::Pressed => {
                        if !self.buttons.contains(&code) {
                            self.buttons.push(code);
                        }
                        if self.scene_buttons.press(code, consumed) {
                            self.push_event(HostEvent::PointerDown {
                                x: self.cursor.0,
                                y: self.cursor.1,
                                button: code,
                                modifiers,
                            });
                        }
                    }
                    ElementState::Released => {
                        self.buttons.retain(|pressed| *pressed != code);
                        if self.scene_buttons.release(code, consumed) {
                            self.push_event(HostEvent::PointerUp {
                                x: self.cursor.0,
                                y: self.cursor.1,
                                button: code,
                                modifiers,
                            });
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if consumed {
                    return;
                }
                let (dx, dy) = wheel_units(delta);
                self.push_event(HostEvent::Wheel {
                    x: self.cursor.0,
                    y: self.cursor.1,
                    dx,
                    dy,
                });
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let code = event.physical_key;
                let name = translate_key_event(&event);
                let modifiers = translate_modifiers(self.modifiers);
                match event.state {
                    ElementState::Pressed => {
                        let Some(key) = name else { return };
                        if let Some(key) = self.held_keys.press(code, &key) {
                            let modifiers = modifiers.clone();
                            self.push_event(HostEvent::KeyUp { key, modifiers });
                        }
                        self.push_event(HostEvent::KeyDown { key, modifiers });
                    }
                    ElementState::Released => {
                        if let Some(key) = self.held_keys.release(code, name) {
                            self.push_event(HostEvent::KeyUp { key, modifiers });
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, active: &ActiveEventLoop) {
        self.handle_commands(active);
        active.set_control_flow(match self.draw_debug() {
            Some(due) => ControlFlow::WaitUntil(due),
            None => ControlFlow::Wait,
        });
    }

    fn exiting(&mut self, _active: &ActiveEventLoop) {
        self.debug = None;
        self.update_status(|model| {
            model.closed = true;
            model.hidden = true;
        });
        if let Ok(mut status) = self.shared.status.lock() {
            status.model.closed = true;
        }
    }
}

fn cursor_screen_position() -> Option<(f64, f64)> {
    #[cfg(target_os = "windows")]
    {
        use mouse_position::mouse_position::Mouse;
        if let Mouse::Position { x, y } = Mouse::get_mouse_position() {
            return Some((x as f64, y as f64));
        }
    }
    None
}

/// Input the overlay is allowed to take away from the scene.
fn is_pointer_event(event: &WindowEvent) -> bool {
    matches!(
        event,
        WindowEvent::CursorMoved { .. }
            | WindowEvent::MouseInput { .. }
            | WindowEvent::MouseWheel { .. }
    )
}

fn physical_size_from_logical(width: u32, height: u32, scale_factor: f64) -> (u32, u32) {
    let scale = if scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    (
        (width as f64 * scale).round().max(1.0) as u32,
        (height as f64 * scale).round().max(1.0) as u32,
    )
}

fn build_event_loop() -> Result<EventLoop<UserEvent>, String> {
    #[cfg(target_os = "windows")]
    {
        use winit::platform::windows::EventLoopBuilderExtWindows;
        let mut builder = EventLoop::<UserEvent>::with_user_event();
        builder.with_any_thread(true);
        builder
            .build()
            .map_err(|e| format!("failed to create winit event loop: {e}"))
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(
            "the Rust window host currently requires the Windows any-thread event loop; other platforms need a main-thread pump"
                .to_string(),
        )
    }
}

pub struct WindowHost {
    shared: Arc<Shared>,
    proxy: EventLoopProxy<UserEvent>,
    commands: Sender<Command>,
    thread: Option<JoinHandle<()>>,
    // A Receiver is Send but not Sync, and the Python host exposes this type
    // through `&self` methods, so it has to live behind a Mutex.
    ready: Mutex<Option<Receiver<ReadyResult>>>,
}

impl WindowHost {
    /// Create the window and wait until it is ready to present.
    pub fn new(options: WindowOptions) -> Result<Self, String> {
        let mut host = Self::start(options)?;
        host.wait_ready()?;
        Ok(host)
    }

    /// Spawn the window thread and return before the window and its GPU
    /// resources exist. Call [`WindowHost::wait_ready`] before using it.
    pub fn start(options: WindowOptions) -> Result<Self, String> {
        let (command_tx, command_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let (proxy_tx, proxy_rx) = mpsc::channel();
        let shared = Arc::new(Shared {
            events: Mutex::new(VecDeque::new()),
            status: Mutex::new(HostStatus::default()),
            present_times: Mutex::new(PresentTimes::default()),
        });
        let thread_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("phanim-window".to_string())
            .spawn(move || {
                let event_loop = match build_event_loop() {
                    Ok(event_loop) => event_loop,
                    Err(error) => {
                        if let Ok(mut status) = thread_shared.status.lock() {
                            status.error = Some(error.clone());
                        }
                        let _ = ready_tx.send(Err(error));
                        return;
                    }
                };
                let proxy = event_loop.create_proxy();
                let _ = proxy_tx.send(proxy.clone());
                let mut app = App {
                    options,
                    commands: command_rx,
                    proxy: proxy.clone(),
                    shared: thread_shared,
                    window: None,
                    presenter: None,
                    modifiers: ModifiersState::empty(),
                    cursor: (0.0, 0.0),
                    buttons: Vec::new(),
                    scene_buttons: SceneButtons::default(),
                    held_keys: HeldKeys::default(),
                    debug: None,
                    debug_placement: None,
                    debug_device: DebugDevice::default(),
                    ready_tx: Some(ready_tx),
                };
                let _ = app.proxy.send_event(UserEvent::Wake);
                if let Err(error) = event_loop.run_app(&mut app)
                    && let Ok(mut status) = app.shared.status.lock()
                {
                    status.error = Some(format!("window event loop failed: {error}"));
                }
            })
            .map_err(|e| format!("failed to start window thread: {e}"))?;
        let proxy = match proxy_rx.recv() {
            Ok(proxy) => proxy,
            Err(_) => {
                let _ = thread.join();
                return Err(shared
                    .status
                    .lock()
                    .ok()
                    .and_then(|status| status.error.clone())
                    .unwrap_or_else(|| {
                        "window thread stopped before creating an event loop".to_string()
                    }));
            }
        };
        Ok(Self {
            shared,
            proxy,
            commands: command_tx,
            thread: Some(thread),
            ready: Mutex::new(Some(ready_rx)),
        })
    }

    /// Block until the window thread has created the window and its presenter.
    /// Idempotent: a host that is already ready returns immediately.
    pub fn wait_ready(&mut self) -> Result<(), String> {
        let ready_rx = self.ready.lock().ok().and_then(|mut ready| ready.take());
        let Some(ready_rx) = ready_rx else {
            return Ok(());
        };
        match ready_rx.recv() {
            Ok(Ok(_)) => Ok(()),
            Ok(Err(error)) => {
                if let Some(thread) = self.thread.take() {
                    let _ = thread.join();
                }
                Err(error)
            }
            Err(_) => {
                if let Some(thread) = self.thread.take() {
                    let _ = thread.join();
                }
                Err("window thread stopped before creating a window".to_string())
            }
        }
    }

    /// Send a command to the window thread. It does nothing once the window is closed, which
    /// can happen at any time in the middle of a frame.
    fn send(&self, command: Command) -> Result<(), String> {
        let is_sent =
            self.commands.send(command).is_ok() && self.proxy.send_event(UserEvent::Wake).is_ok();
        if is_sent || self.is_closed() {
            Ok(())
        } else {
            Err("window host has stopped".to_string())
        }
    }

    /// Wait until a frame is presented, or until the window is closed.
    fn wait_presented(&self, done: Receiver<Result<(), String>>) -> Result<(), String> {
        match done.recv() {
            Ok(result) => result,
            Err(_) if self.is_closed() => Ok(()),
            Err(_) => Err("window host stopped while presenting".to_string()),
        }
    }

    /// Whether the window was closed, not whether its thread failed.
    fn is_closed(&self) -> bool {
        (self.shared.status.lock()).is_ok_and(|status| status.model.closed)
    }

    pub fn poll_events(&self) -> Vec<HostEvent> {
        self.shared
            .events
            .lock()
            .map(|mut events| events.drain(..).collect())
            .unwrap_or_default()
    }

    pub fn physical_size(&self) -> (u32, u32) {
        self.shared
            .status
            .lock()
            .map(|status| status.model.physical_size)
            .unwrap_or((0, 0))
    }

    pub fn logical_size(&self) -> (u32, u32) {
        self.shared
            .status
            .lock()
            .map(|status| status.model.logical_size)
            .unwrap_or((0, 0))
    }

    pub fn is_closing(&self) -> bool {
        self.shared
            .status
            .lock()
            .map(|status| status.model.closed || status.error.is_some())
            .unwrap_or(true)
    }

    pub fn title(&self) -> String {
        self.shared
            .status
            .lock()
            .map(|status| status.model.title.clone())
            .unwrap_or_default()
    }

    pub fn show(&self) -> Result<(), String> {
        self.send(Command::Show)
    }

    pub fn hide(&self) -> Result<(), String> {
        self.send(Command::Hide)
    }

    pub fn set_title(&self, title: impl Into<String>) -> Result<(), String> {
        self.send(Command::SetTitle(title.into()))
    }

    pub fn focus(&self) -> Result<(), String> {
        self.send(Command::Focus)
    }

    /// Push a timeline snapshot to the interactive overlay.
    pub fn set_overlay_state(&self, state: OverlayState) -> Result<(), String> {
        self.send(Command::SetOverlay(state))
    }

    /// Time the next present on the GPU, as part of the frame with this number.
    pub fn time_present(&self, frame: u64) -> Result<(), String> {
        self.send(Command::TimePresent(frame))
    }

    /// What the last present took on the CPU.
    pub fn present_times(&self) -> PresentTimes {
        (self.shared.present_times.lock())
            .map(|times| *times)
            .unwrap_or_default()
    }

    /// Give the debug window the CPU times of a frame, and the sections it is the first to have.
    pub fn add_profile(&self, names: Vec<SectionName>, frame: ProfileFrame) -> Result<(), String> {
        self.send(Command::AddProfile { names, frame })
    }

    /// Give the debug window GPU times of earlier frames.
    pub fn add_gpu_times(&self, frames: Vec<(u64, GpuTimes)>) -> Result<(), String> {
        self.send(Command::AddGpuTimes(frames))
    }

    /// Give one of the debug window's tabs something new to show.
    pub fn show_page(&self, page: DebugPage) -> Result<(), String> {
        self.send(Command::ShowPage(page))
    }

    pub fn present_rgba(&self, width: u32, height: u32, rgba: Vec<u8>) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let (done_tx, done_rx) = mpsc::channel();
        self.send(Command::Present {
            width,
            height,
            rgba,
            done: done_tx,
        })?;
        self.wait_presented(done_rx)
    }

    /// Present a texture that already lives on the window's device, without
    /// copying the frame back to the CPU first.
    pub fn present_texture(&self, view: wgpu::TextureView) -> Result<(), String> {
        let (done_tx, done_rx) = mpsc::channel();
        self.send(Command::PresentTexture {
            view,
            done: done_tx,
        })?;
        self.wait_presented(done_rx)
    }

    /// The device and queue the surface and overlay use, so a renderer can
    /// draw into the same device and present directly.
    pub fn render_device(&self) -> Result<(wgpu::Device, wgpu::Queue), String> {
        let (done_tx, done_rx) = mpsc::channel();
        self.send(Command::RenderDevice { done: done_tx })?;
        done_rx
            .recv()
            .map_err(|_| "window host stopped while sharing its device".to_string())?
    }

    pub fn close(&mut self) {
        if let Some(thread) = self.thread.take() {
            let _ = self.send(Command::Close);
            let _ = thread.join();
        }
    }
}

impl Drop for WindowHost {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_of_a_closed_debug_window_do_not_reach_the_preview() {
        let [preview, debug] = [1, 2].map(WindowId::from);
        let find = |id, open: bool| find_target(id, Some(preview), open.then_some(debug));
        assert_eq!(find(preview, true), Some(Target::Preview));
        assert_eq!(find(debug, true), Some(Target::Debug));
        assert_eq!(find(debug, false), None);
    }
}
