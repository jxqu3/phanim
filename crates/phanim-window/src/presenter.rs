//! Present pass: uploads a finished RGBA frame and draws it onto a surface.

use std::sync::Arc;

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

/// The explicit opt-in wgpu requires before a device may request an
/// experimental feature such as `EXPERIMENTAL_RAY_QUERY`.
#[allow(unsafe_code)]
fn experimental_features() -> wgpu::ExperimentalFeatures {
    // SAFETY: this only acknowledges wgpu's experimental-feature contract.
    // The feature itself is requested solely when the adapter reports it.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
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
    device: Device,
    queue: wgpu::Queue,
    scaler: FrameScaler,
    frame_texture: Option<(u32, u32, wgpu::Texture, TextureView, BindGroup)>,
    window: Arc<Window>,
    overlay: InteractiveOverlay,
}

impl WgpuPresenter {
    pub fn new(
        window: Arc<Window>,
        shaders: &ScalerShaders,
        upscaler: Upscaler,
    ) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(window.clone()),
        ));
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| format!("failed to create window surface: {e}"))?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| format!("failed to request window adapter: {e}"))?;
        // The renderer shares this device, so request hardware ray queries
        // here too when the adapter reports them (an experimental wgpu feature
        // needs the explicit opt-in token).
        let ray_query = adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("phanim window"),
            // Timestamp queries are for the renderer's opt-in GPU timing.
            required_features: (adapter.features()
                & (wgpu::Features::TIMESTAMP_QUERY
                    | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS))
                | if ray_query {
                    wgpu::Features::EXPERIMENTAL_RAY_QUERY
                } else {
                    wgpu::Features::empty()
                },
            // The default limits leave the acceleration structure counts at
            // zero, so ray tracing has to ask for the adapter's own limits.
            required_limits: if ray_query {
                adapter.limits()
            } else {
                wgpu::Limits::default()
            },
            experimental_features: if ray_query {
                experimental_features()
            } else {
                wgpu::ExperimentalFeatures::disabled()
            },
            ..Default::default()
        }))
        .map_err(|e| format!("failed to request window device: {e}"))?;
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
            device,
            queue,
            scaler,
            frame_texture: None,
            window,
            overlay,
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
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("phanim present encoder"),
            });
        self.scaler.prepare(
            &self.device,
            &mut encoder,
            bind_group,
            frame_size,
            (frame.texture.width(), frame.texture.height()),
        );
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
        self.queue.submit([encoder.finish()]);
        self.queue.present(frame);
        Ok(())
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
