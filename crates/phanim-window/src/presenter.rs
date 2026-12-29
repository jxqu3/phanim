//! Present pass: uploads a finished RGBA frame and draws it onto a surface.

use std::sync::Arc;
use std::time::Instant;

use wgpu::{
    BindGroup, CurrentSurfaceTexture, Device, LoadOp, Operations, RenderPassColorAttachment,
    RenderPassDescriptor, StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration,
    TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
};
use winit::event::WindowEvent;
use winit::window::Window;

use crate::math::select_surface_format;
use crate::overlay::{FsrStatus, InteractiveOverlay, OverlayAction, OverlayState, Toggle};
use crate::scaler::{FrameScaler, ScalerShaders, Upscaler, needs_upscaling};

/// Opens the device to draw with, for a given surface. The renderer draws with it too and
/// knows what it needs, but this crate does not depend on the renderer's.
pub type OpenDevice = fn(
    &wgpu::Instance,
    Option<&Surface<'_>>,
) -> Result<(wgpu::Adapter, Device, wgpu::Queue), String>;

/// Times what the GPU does for a present. The renderer has the timer, but this crate does not
/// depend on the renderer's.
pub trait PresentTimer {
    fn start(&mut self, device: &Device, encoder: &mut wgpu::CommandEncoder, frame: u64);
    /// End the section called `label`.
    fn mark(&mut self, encoder: &mut wgpu::CommandEncoder, label: &'static str);
    fn finish(&mut self, encoder: &mut wgpu::CommandEncoder);
    fn submitted(&mut self);
    /// The frames whose times have arrived since the last call, without waiting.
    fn take(&mut self, device: &Device) -> Vec<(u64, GpuTimes)>;
}

/// Sections and their milliseconds.
pub type GpuTimes = Vec<(&'static str, f64)>;

/// Makes a timer, unless the device cannot time.
pub type MakeTimer = fn(&Device, &wgpu::Queue) -> Option<Box<dyn PresentTimer>>;

/// What a present took on the CPU, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PresentTimes {
    pub interface: f64,
    pub encoding: f64,
    /// For the screen and for the GPU.
    pub waiting: f64,
}

fn milliseconds(from: Instant, to: Instant) -> f64 {
    to.duration_since(from).as_secs_f64() * 1e3
}

/// Owns only the present pass and surface target. Creation, focus and size live
/// in the window host.
pub trait Presenter {
    fn resize(&mut self, width: u32, height: u32);
    fn present_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) -> Result<(), String>;
    fn present_texture(&mut self, view: &TextureView) -> Result<(), String>;
    fn target_size(&self) -> (u32, u32);
}

pub struct WgpuPresenter {
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    instance: wgpu::Instance,
    device: Device,
    queue: wgpu::Queue,
    scaler: FrameScaler,
    frame_texture: Option<(u32, u32, wgpu::Texture, TextureView, BindGroup)>,
    window: Arc<Window>,
    overlay: InteractiveOverlay,
    make_timer: MakeTimer,
    timer: Option<Box<dyn PresentTimer>>,
    /// Whether no timer could be made, as the GPU has no timestamps.
    cannot_time: bool,
    /// The number of the frame presented next, if its GPU times are wanted.
    timed_frame: Option<u64>,
    times: PresentTimes,
}

impl WgpuPresenter {
    pub fn new(
        window: Arc<Window>,
        shaders: &ScalerShaders,
        upscaler: Upscaler,
        open_device: OpenDevice,
        make_timer: MakeTimer,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(window.clone()),
        ));
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("failed to create window surface: {e}"))?;
        let (adapter, device, queue) = open_device(&instance, Some(&surface))?;
        let caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&caps.formats)
            .ok_or_else(|| "window surface has no supported format".to_string())?;
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);
        let config = SurfaceConfiguration {
            usage: TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: caps
                .present_modes
                .iter()
                .copied()
                .find(|mode| *mode == wgpu::PresentMode::Fifo)
                .unwrap_or(caps.present_modes[0]),
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let scaler = FrameScaler::new(&device, format, shaders, upscaler);
        let overlay = InteractiveOverlay::new(&device, format, &window);
        Ok(Self {
            surface,
            config,
            instance,
            device,
            queue,
            scaler,
            frame_texture: None,
            window,
            overlay,
            make_timer,
            timer: None,
            cannot_time: false,
            timed_frame: None,
            times: PresentTimes::default(),
        })
    }

    /// The device the surface and overlay are drawn with, cloned for a renderer
    /// that wants to present its output directly instead of copying it back.
    pub fn device(&self) -> Device {
        self.device.clone()
    }

    pub fn queue(&self) -> wgpu::Queue {
        self.queue.clone()
    }

    /// For the surface of another window.
    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    pub fn overlay(&self) -> &InteractiveOverlay {
        &self.overlay
    }

    fn ensure_frame_texture(&mut self, width: u32, height: u32) {
        if let Some((w, h, _, _, _)) = &self.frame_texture
            && *w == width
            && *h == height
        {
            return;
        }
        let texture = self.device.create_texture(&TextureDescriptor {
            label: Some("phanim present frame"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        let bind_group = self.scaler.bind(&self.device, &view);
        self.frame_texture = Some((width, height, texture, view, bind_group));
    }
}

impl Presenter for WgpuPresenter {
    fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if self.config.width != width || self.config.height != height {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    fn present_rgba(&mut self, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let expected = width as usize * height as usize * 4;
        if rgba.len() != expected {
            return Err(format!(
                "frame is {} bytes, expected {expected} for {width}x{height} RGBA",
                rgba.len()
            ));
        }
        self.ensure_frame_texture(width, height);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.frame_texture.as_ref().unwrap().2,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let bind_group = self.frame_texture.as_ref().unwrap().4.clone();
        self.present_bind_group(&bind_group, (width, height))
    }

    fn present_texture(&mut self, view: &TextureView) -> Result<(), String> {
        let bind_group = self.scaler.bind(&self.device, view);
        let size = (view.texture().width(), view.texture().height());
        self.present_bind_group(&bind_group, size)
    }

    fn target_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}

impl WgpuPresenter {
    /// Draw the prepared frame texture and the overlay onto the surface.
    fn present_bind_group(
        &mut self,
        bind_group: &BindGroup,
        frame_size: (u32, u32),
    ) -> Result<(), String> {
        let started = Instant::now();
        self.times = PresentTimes::default();
        let timed_frame = self.timed_frame.take();
        if timed_frame.is_none() {
            self.timer = None;
        } else if self.timer.is_none() {
            self.timer = (self.make_timer)(&self.device, &self.queue);
            self.cannot_time = self.timer.is_none();
        }
        self.overlay.note_present();
        let overlay_ready = self.overlay.prepare(
            &self.device,
            &self.queue,
            &self.window,
            (self.config.width, self.config.height),
            FsrStatus {
                toggle: Toggle {
                    enabled: self.scaler.fsr(),
                    available: needs_upscaling(frame_size, (self.config.width, self.config.height)),
                },
                sharpness: self.scaler.sharpness(),
            },
        );
        // The scaler lives here, so its settings are applied here. The action still
        // goes to Python, which draws the next frame.
        for action in self.overlay.actions() {
            match action {
                OverlayAction::SetFsr(enabled) => self.scaler.set_fsr(&self.device, *enabled),
                OverlayAction::SetSharpness(sharpness) => {
                    self.scaler.set_sharpness(&self.device, *sharpness);
                }
                _ => {}
            }
        }
        let interface_done = Instant::now();
        let frame = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => {
                frame
            }
            CurrentSurfaceTexture::Lost | CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    CurrentSurfaceTexture::Success(frame)
                    | CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    other => return Err(format!("window surface unavailable: {other:?}")),
                }
            }
            CurrentSurfaceTexture::Timeout | CurrentSurfaceTexture::Occluded => return Ok(()),
            other => {
                return Err(format!(
                    "failed to acquire window surface texture: {other:?}"
                ));
            }
        };
        let acquired = Instant::now();
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phanim present encoder"),
            });
        if let (Some(timer), Some(number)) = (&mut self.timer, timed_frame) {
            timer.start(&self.device, &mut encoder, number);
        }
        self.scaler.prepare(
            &self.device,
            &mut encoder,
            bind_group,
            frame_size,
            (frame.texture.width(), frame.texture.height()),
        );
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "present/upscale");
        }
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim present pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::BLACK),
                        store: StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            self.scaler.draw(&mut pass, bind_group);
            if overlay_ready {
                self.overlay.render(&mut pass);
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "present/window");
            timer.finish(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(timer) = &mut self.timer {
            timer.submitted();
        }
        let encoded = Instant::now();
        self.queue.present(frame);
        self.times = PresentTimes {
            interface: milliseconds(started, interface_done),
            encoding: milliseconds(acquired, encoded),
            waiting: milliseconds(interface_done, acquired) + milliseconds(encoded, Instant::now()),
        };
        Ok(())
    }

    /// Time the next present on the GPU, as part of the frame with this number.
    pub fn time_next(&mut self, frame: u64) {
        self.timed_frame = Some(frame);
    }

    /// The GPU times which have arrived since the last call, with their frames.
    pub fn take_gpu_times(&mut self) -> Vec<(u64, GpuTimes)> {
        match &mut self.timer {
            Some(timer) => timer.take(&self.device),
            None => Vec::new(),
        }
    }

    /// Whether GPU times were asked for, but the GPU has none.
    pub fn cannot_time(&self) -> bool {
        self.cannot_time
    }

    /// How a frame smaller than the window is scaled up to it.
    pub fn upscaler_name(&self) -> &'static str {
        if self.scaler.fsr() {
            "FSR 1"
        } else {
            "bilinear"
        }
    }

    /// What the last present took on the CPU.
    pub fn times(&self) -> PresentTimes {
        self.times
    }

    /// Replace the timeline snapshot shown by the overlay.
    pub fn set_overlay_state(&mut self, state: OverlayState) {
        self.overlay.set_state(state);
    }

    /// Drain widget intents produced by the last overlay frame.
    pub fn take_overlay_actions(&mut self) -> Vec<OverlayAction> {
        self.overlay.take_actions()
    }

    /// Whether the overlay needs another frame, even without new input.
    pub fn overlay_wants_repaint(&self) -> bool {
        self.overlay.wants_repaint()
    }

    /// Feed a winit event to the overlay. Returns whether it wants the event.
    pub fn on_window_event(&mut self, event: &WindowEvent) -> bool {
        self.overlay.on_window_event(&self.window, event)
    }
}
