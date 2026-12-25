//! Draws a finished frame at a window's size, with a choice of upscaler.

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BlendState, Color, ColorTargetState,
    ColorWrites, CommandEncoder, Device, Extent3d, FilterMode, FragmentState, LoadOp,
    MultisampleState, Operations, PipelineCompilationOptions, PipelineLayout,
    PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology, RenderPass,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StoreOp, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDimension, VertexState,
};

const STRETCHED_FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

/// How a frame smaller than the window is scaled up to it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Upscaler {
    /// FSR 1 rather than a bilinear stretch.
    pub fsr: bool,
    /// How much of its full sharpening FSR applies, from 0 to 1.
    pub sharpness: f64,
}

impl Upscaler {
    /// Read the window settings `upscaler` and `upscale_sharpness`.
    pub fn from_settings(name: &str, sharpness: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&sharpness) {
            return Err(format!(
                "upscale_sharpness must be between 0 and 1, not {sharpness}"
            ));
        }
        let fsr = match name {
            "bilinear" => false,
            "fsr" => true,
            _ => {
                return Err(format!(
                    "upscaler must be 'bilinear' or 'fsr', not '{name}'"
                ));
            }
        };
        Ok(Self { fsr, sharpness })
    }
}

/// The WGSL the scaler compiles: `present.wgsl` and `upscale.wgsl`.
#[derive(Clone, Debug, Default)]
pub struct ScalerShaders {
    pub present: String,
    pub upscale: String,
}

struct Fsr {
    shader: ShaderModule,
    easu: RenderPipeline,
    rcas: RenderPipeline,
    /// The stretched frame, which the sharpening pass reads.
    stretched: Option<(TextureView, BindGroup)>,
}

pub struct FrameScaler {
    layout: BindGroupLayout,
    sampler: Sampler,
    bilinear: RenderPipeline,
    pipeline_layout: PipelineLayout,
    format: TextureFormat,
    upscale_source: String,
    upscaler: Upscaler,
    /// Compiled the first time FSR is turned on.
    fsr: Option<Fsr>,
}

impl FrameScaler {
    /// `format` is the format of what `draw` draws onto.
    pub fn new(
        device: &Device,
        format: TextureFormat,
        shaders: &ScalerShaders,
        upscaler: Upscaler,
    ) -> Self {
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim present layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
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
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim present pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let bilinear = make_pipeline(
            device,
            &pipeline_layout,
            &make_module(device, "phanim present shader", &shaders.present),
            "fs_main",
            format,
            &[],
        );
        let mut scaler = Self {
            layout,
            sampler,
            bilinear,
            pipeline_layout,
            format,
            upscale_source: shaders.upscale.clone(),
            upscaler,
            fsr: None,
        };
        scaler.set_fsr(device, upscaler.fsr);
        scaler
    }

    pub fn fsr(&self) -> bool {
        self.upscaler.fsr
    }

    /// Choose between FSR and the bilinear stretch, from the next `prepare` on.
    pub fn set_fsr(&mut self, device: &Device, enabled: bool) {
        self.upscaler.fsr = enabled;
        if !enabled || self.fsr.is_some() {
            return;
        }
        let shader = make_module(device, "phanim upscale shader", &self.upscale_source);
        self.fsr = Some(Fsr {
            easu: make_pipeline(
                device,
                &self.pipeline_layout,
                &shader,
                "fs_easu",
                STRETCHED_FORMAT,
                &[],
            ),
            rcas: self.make_rcas(device, &shader),
            shader,
            stretched: None,
        });
    }

    pub fn sharpness(&self) -> f64 {
        self.upscaler.sharpness
    }

    /// Change how much FSR sharpens, from 0 to 1, from the next `draw` on.
    pub fn set_sharpness(&mut self, device: &Device, sharpness: f64) {
        self.upscaler.sharpness = sharpness.clamp(0.0, 1.0);
        // The sharpness is compiled in, so only the pass that reads it is rebuilt.
        let rcas = self
            .fsr
            .as_ref()
            .map(|fsr| self.make_rcas(device, &fsr.shader));
        if let (Some(fsr), Some(rcas)) = (&mut self.fsr, rcas) {
            fsr.rcas = rcas;
        }
    }

    fn make_rcas(&self, device: &Device, shader: &ShaderModule) -> RenderPipeline {
        make_pipeline(
            device,
            &self.pipeline_layout,
            shader,
            "fs_rcas",
            self.format,
            &[("SHARPNESS", self.upscaler.sharpness)],
        )
    }

    /// Bind a frame for `prepare` and `draw`.
    pub fn bind(&self, device: &Device, frame: &TextureView) -> BindGroup {
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim present bind group"),
            layout: &self.layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(frame),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Record what has to happen before the pass that `draw` is called in.
    /// Sizes are in pixels; `frame` must have been bound with `bind`.
    pub fn prepare(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        frame: &BindGroup,
        frame_size: (u32, u32),
        target_size: (u32, u32),
    ) {
        if self.fsr.is_none() {
            return;
        }
        if !self.upscaler.fsr || !needs_upscaling(frame_size, target_size) {
            if let Some(fsr) = &mut self.fsr {
                fsr.stretched = None;
            }
            return;
        }
        let current = self
            .fsr
            .as_ref()
            .and_then(|fsr| fsr.stretched.as_ref())
            .map(|(view, _)| (view.texture().width(), view.texture().height()));
        let replacement = (current != Some(target_size)).then(|| {
            let view = make_stretched_view(device, target_size);
            let bind_group = self.bind(device, &view);
            (view, bind_group)
        });
        let Some(fsr) = &mut self.fsr else { return };
        if replacement.is_some() {
            fsr.stretched = replacement;
        }
        let Some((view, _)) = &fsr.stretched else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim upscale pass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&fsr.easu);
        pass.set_bind_group(0, frame, &[]);
        pass.draw(0..3, 0..1);
    }

    /// Fill the pass's target with the frame given to the last `prepare`.
    pub fn draw(&self, pass: &mut RenderPass<'_>, frame: &BindGroup) {
        let stretched = self
            .fsr
            .as_ref()
            .and_then(|fsr| Some((&fsr.rcas, &fsr.stretched.as_ref()?.1)));
        let (pipeline, bind_group) = stretched.unwrap_or((&self.bilinear, frame));
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Whether a frame has to grow to fill the target. One that shrinks in either
/// direction is left to the bilinear filter.
pub(crate) fn needs_upscaling(frame: (u32, u32), target: (u32, u32)) -> bool {
    frame != target && frame.0 <= target.0 && frame.1 <= target.1
}

fn make_module(device: &Device, label: &str, source: &str) -> ShaderModule {
    device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(source.into()),
    })
}

fn make_stretched_view(device: &Device, (width, height): (u32, u32)) -> TextureView {
    device
        .create_texture(&TextureDescriptor {
            label: Some("phanim upscaled frame"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: STRETCHED_FORMAT,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

fn make_pipeline(
    device: &Device,
    layout: &PipelineLayout,
    module: &ShaderModule,
    fragment_entry: &str,
    format: TextureFormat,
    constants: &[(&str, f64)],
) -> RenderPipeline {
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim present pipeline"),
        layout: Some(layout),
        vertex: VertexState {
            module,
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
            module,
            entry_point: Some(fragment_entry),
            compilation_options: PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            targets: &[Some(ColorTargetState {
                format,
                blend: Some(BlendState::REPLACE),
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_name_an_upscaler_and_bound_its_sharpness() {
        assert_eq!(
            Upscaler::from_settings("bilinear", 0.5),
            Ok(Upscaler {
                fsr: false,
                sharpness: 0.5
            })
        );
        assert_eq!(
            Upscaler::from_settings("fsr", 1.0),
            Ok(Upscaler {
                fsr: true,
                sharpness: 1.0
            })
        );
        assert!(Upscaler::from_settings("dlss", 0.5).is_err());
        assert!(Upscaler::from_settings("fsr", 1.5).is_err());
        assert!(Upscaler::from_settings("fsr", f64::NAN).is_err());
    }

    #[test]
    fn fsr_can_be_switched_while_running() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let shaders = ScalerShaders {
            present: include_str!("../../../phanimlib/shaders/present.wgsl").to_string(),
            upscale: include_str!("../../../phanimlib/shaders/upscale.wgsl").to_string(),
        };
        let upscaler = Upscaler::from_settings("bilinear", 0.5).unwrap();
        let mut scaler = FrameScaler::new(&device, STRETCHED_FORMAT, &shaders, upscaler);
        let frame = scaler.bind(&device, &make_stretched_view(&device, (32, 32)));
        let target = make_stretched_view(&device, (64, 64));
        for enabled in [false, true, false, true] {
            scaler.set_fsr(&device, enabled);
            scaler.set_sharpness(&device, if enabled { 0.8 } else { 0.2 });
            let mut encoder = device.create_command_encoder(&Default::default());
            scaler.prepare(&device, &mut encoder, &frame, (32, 32), (64, 64));
            let stretched = scaler
                .fsr
                .as_ref()
                .is_some_and(|fsr| fsr.stretched.is_some());
            assert_eq!(stretched, enabled);
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &target,
                        resolve_target: None,
                        ops: Operations::default(),
                        depth_slice: None,
                    })],
                    ..Default::default()
                });
                scaler.draw(&mut pass, &frame);
            }
            queue.submit([encoder.finish()]);
        }
    }

    #[test]
    fn a_frame_of_the_window_size_is_shown_pixel_for_pixel() {
        // 256 bytes a row, as a copy to a buffer needs, and an odd height
        const SIZE: (u32, u32) = (64, 37);
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let shaders = ScalerShaders {
            present: include_str!("../../../phanimlib/shaders/present.wgsl").to_string(),
            upscale: include_str!("../../../phanimlib/shaders/upscale.wgsl").to_string(),
        };
        let extent = Extent3d {
            width: SIZE.0,
            height: SIZE.1,
            depth_or_array_layers: 1,
        };
        let layout = wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * SIZE.0),
            rows_per_image: Some(SIZE.1),
        };
        let texture = |usage| {
            device.create_texture(&TextureDescriptor {
                label: None,
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: STRETCHED_FORMAT,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        // Neighboring texels differ a lot, so any resampling would show
        let pixels: Vec<u8> = (0..SIZE.0 * SIZE.1)
            .flat_map(|i| {
                [
                    (i * 97 % 256) as u8,
                    (i * 151 % 256) as u8,
                    (i * 211 % 256) as u8,
                    255,
                ]
            })
            .collect();
        let source = texture(TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST);
        queue.write_texture(source.as_image_copy(), &pixels, layout, extent);
        let target = texture(TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC);
        let target_view = target.create_view(&Default::default());

        for name in ["bilinear", "fsr"] {
            let upscaler = Upscaler::from_settings(name, 1.0).unwrap();
            let mut scaler = FrameScaler::new(&device, STRETCHED_FORMAT, &shaders, upscaler);
            let frame = scaler.bind(&device, &source.create_view(&Default::default()));
            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: pixels.len() as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = device.create_command_encoder(&Default::default());
            scaler.prepare(&device, &mut encoder, &frame, SIZE, SIZE);
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &target_view,
                        resolve_target: None,
                        ops: Operations::default(),
                        depth_slice: None,
                    })],
                    ..Default::default()
                });
                scaler.draw(&mut pass, &frame);
            }
            encoder.copy_texture_to_buffer(
                target.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout,
                },
                extent,
            );
            queue.submit([encoder.finish()]);
            readback
                .slice(..)
                .map_async(wgpu::MapMode::Read, |result| result.unwrap());
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let shown = readback.slice(..).get_mapped_range().unwrap().to_vec();
            assert!(shown == pixels, "{name} changed the frame");
        }
    }

    #[test]
    fn only_a_growing_frame_is_upscaled() {
        assert!(needs_upscaling((67, 50), (100, 75)));
        assert!(needs_upscaling((100, 50), (100, 75)));
        assert!(!needs_upscaling((100, 75), (100, 75)));
        assert!(!needs_upscaling((200, 150), (100, 75)));
        assert!(!needs_upscaling((50, 100), (100, 75)));
    }
}
