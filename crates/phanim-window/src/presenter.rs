//! Present pass: uploads a finished RGBA frame and draws it onto a surface.

use std::sync::Arc;

use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BlendState, ColorTargetState, ColorWrites, CurrentSurfaceTexture, Device, FilterMode,
    FragmentState, LoadOp, MultisampleState, Operations, PipelineLayoutDescriptor, PrimitiveState,
    PrimitiveTopology, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StoreOp, Surface, SurfaceColorSpace, SurfaceConfiguration,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, VertexState,
};
use winit::event::WindowEvent;
use winit::window::Window;

use crate::math::select_surface_format;
use crate::overlay::{InteractiveOverlay, OverlayAction, OverlayState};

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
    pipeline: RenderPipeline,
    layout: BindGroupLayout,
    sampler: wgpu::Sampler,
    frame_texture: Option<(u32, u32, wgpu::Texture, TextureView, BindGroup)>,
    window: Arc<Window>,
    overlay: InteractiveOverlay,
}

impl WgpuPresenter {
    pub fn new(window: Arc<Window>, shader_source: &str) -> Result<Self, String> {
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

        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim present layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim present sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("phanim present shader"),
            source: ShaderSource::Wgsl(shader_source.into()),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("phanim present pipeline"),
            layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim present pipeline layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            })),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::REPLACE),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let overlay = InteractiveOverlay::new(&device, format, &window);
        Ok(Self {
            surface,
            config,
            device,
            queue,
            pipeline,
            layout,
            sampler,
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
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phanim present bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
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
        self.present_bind_group(&bind_group)
    }

    fn present_texture(&mut self, view: &TextureView) -> Result<(), String> {
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("phanim present texture bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.present_bind_group(&bind_group)
    }

    fn target_size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }
}

impl WgpuPresenter {
    /// Draw the prepared frame texture and the overlay onto the surface.
    fn present_bind_group(&mut self, bind_group: &BindGroup) -> Result<(), String> {
        self.overlay.note_present();
        let overlay_ready = self.overlay.prepare(
            &self.device,
            &self.queue,
            &self.window,
            (self.config.width, self.config.height),
        );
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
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

    /// Feed a winit event to the overlay. Returns whether it wants the event.
    pub fn on_window_event(&mut self, event: &WindowEvent) -> bool {
        self.overlay.on_window_event(&self.window, event)
    }
}
