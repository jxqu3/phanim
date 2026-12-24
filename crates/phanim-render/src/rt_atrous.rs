//! Variance-guided à-trous denoiser for ray-traced frames
//! (`postprocess/rt_atrous.wgsl`, which describes the steps).

use std::collections::HashMap;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferDescriptor, BufferUsages,
    Color, CommandEncoder, Device, Extent3d, LoadOp, Operations, PipelineLayout,
    PipelineLayoutDescriptor, Queue, RenderPassColorAttachment, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, RenderPipeline, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

use crate::pipeline::{
    GI_MASK_BIT, GI_TARGET_FORMAT, HDR_COLOR_FORMAT, PipelineState,
    build_postprocess_pipeline_entry, depth_stencil_state,
};
use crate::targets::{NoiseTargets, RenderTargets};
use crate::temporal::TemporalHistory;

pub const MAX_ATROUS_LEVELS: u32 = 5;

#[derive(Clone, Copy, Debug)]
pub(crate) struct AtrousSettings {
    pub strength: f32,
    pub levels: u32,
    pub noise_sigma: f32,
    pub firefly_clamp: bool,
}

/// Targets and bind groups for one frame size and format.
struct AtrousTargets {
    targets_generation: u64,
    format: TextureFormat,
    _textures: Vec<Texture>,
    mask: TextureView,
    guide: TextureView,
    ping: [TextureView; 2],
    /// Reads the mask.
    guide_group: BindGroup,
    /// Reads the undenoised frame.
    source_group: BindGroup,
    /// Reads each of the `ping` targets.
    ping_groups: [BindGroup; 2],
}

pub(crate) struct AtrousDenoiser {
    module: ShaderModule,
    layout: BindGroupLayout,
    pipeline_layout: PipelineLayout,
    pipelines: HashMap<(&'static str, TextureFormat, u32), RenderPipeline>,
    params: Buffer,
    targets: Option<AtrousTargets>,
}

impl AtrousDenoiser {
    pub fn new(device: &Device, source: String) -> Self {
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type| BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        // The average of a temporal history is 32-bit, which cannot be filtered.
        let color = texture(TextureSampleType::Float { filterable: false });
        let uniform = BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim rt atrous layout"),
            entries: &[
                entry(0, color),
                entry(1, color),
                entry(2, color),
                entry(3, texture(TextureSampleType::Depth)),
                entry(4, uniform),
                entry(5, uniform),
                entry(6, color),
                entry(7, color),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim rt atrous pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        Self {
            module: device.create_shader_module(ShaderModuleDescriptor {
                label: Some("phanim rt atrous shader"),
                source: ShaderSource::Wgsl(source.into()),
            }),
            layout,
            pipeline_layout,
            pipelines: HashMap::new(),
            params: device.create_buffer(&BufferDescriptor {
                label: Some("phanim rt atrous params"),
                size: 16,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            targets: None,
        }
    }

    /// `samples` is only above 1 for the stencil-tested mask.
    fn pipeline(
        &mut self,
        device: &Device,
        entry: &'static str,
        format: TextureFormat,
        samples: u32,
    ) -> RenderPipeline {
        let (module, layout) = (&self.module, &self.pipeline_layout);
        self.pipelines
            .entry((entry, format, samples))
            .or_insert_with(|| {
                let stencil =
                    (entry == "fs_mask").then(|| depth_stencil_state(PipelineState::GI_COMPOSITE));
                build_postprocess_pipeline_entry(
                    device, layout, module, entry, format, samples, stencil,
                )
            })
            .clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_group(
        &self,
        device: &Device,
        input: &TextureView,
        source: &TextureView,
        guide: &TextureView,
        depth: &TextureView,
        frame_uniforms: &Buffer,
        noise: &NoiseTargets,
    ) -> BindGroup {
        let view = |binding, view| BindGroupEntry {
            binding,
            resource: BindingResource::TextureView(view),
        };
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim rt atrous bg"),
            layout: &self.layout,
            entries: &[
                view(0, input),
                view(1, source),
                view(2, guide),
                view(3, depth),
                BindGroupEntry {
                    binding: 4,
                    resource: self.params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: frame_uniforms.as_entire_binding(),
                },
                view(6, &noise.noise.view),
                view(7, &noise.unshadowed.view),
            ],
        })
    }

    fn ensure_targets(
        &mut self,
        device: &Device,
        targets: &RenderTargets,
        source: &TextureView,
        depth: &TextureView,
        frame_uniforms: &Buffer,
        noise: &NoiseTargets,
    ) {
        if self.targets.as_ref().is_some_and(|current| {
            current.targets_generation == targets.generation && current.format == targets.format
        }) {
            return;
        }
        let mut textures = Vec::with_capacity(4);
        let mut make = |label: &str, format| {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width: targets.width.max(1),
                    height: targets.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            textures.push(texture);
            view
        };
        // The mask shares the multisampled scene target, hence its format.
        let mask = make("phanim rt atrous mask", targets.format);
        let guide = make("phanim rt atrous guide", GI_TARGET_FORMAT);
        let ping = [
            make("phanim rt atrous ping", GI_TARGET_FORMAT),
            make("phanim rt atrous pong", GI_TARGET_FORMAT),
        ];
        let group = |input: &TextureView, guide: &TextureView| {
            self.bind_group(device, input, source, guide, depth, frame_uniforms, noise)
        };
        self.targets = Some(AtrousTargets {
            targets_generation: targets.generation,
            format: targets.format,
            // The guide is this step's output, so bind the mask in its place.
            guide_group: group(&mask, &mask),
            source_group: group(source, &guide),
            ping_groups: [group(&ping[0], &guide), group(&ping[1], &guide)],
            _textures: textures,
            mask,
            guide,
            ping,
        });
    }

    /// Denoise `source` into `output`, averaging it with earlier frames first if
    /// there is a history. Overwrites the multisampled scene color, whose resolved
    /// content the caller has as `source`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        settings: AtrousSettings,
        depth: &TextureView,
        frame_uniforms: &Buffer,
        source: &TextureView,
        output: &TextureView,
        temporal: Option<&mut TemporalHistory>,
    ) -> Result<(), String> {
        let params = [
            settings.strength.clamp(0.0, 1.0),
            settings.noise_sigma.clamp(0.0, 16.0),
            f32::from(settings.firefly_clamp),
            f32::from(targets.format == HDR_COLOR_FORMAT),
        ];
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let noise = targets.noise.as_ref().ok_or("rt noise targets missing")?;
        self.ensure_targets(device, targets, source, depth, frame_uniforms, noise);

        let samples = targets.samples.max(1);
        let mask_pipeline = self.pipeline(device, "fs_mask", targets.format, samples);
        let [guide, firefly, detail, variance, atrous] = [
            "fs_guide",
            "fs_firefly",
            "fs_detail",
            "fs_variance",
            "fs_atrous",
        ]
        .map(|entry| self.pipeline(device, entry, GI_TARGET_FORMAT, 1));
        let composite = self.pipeline(device, "fs_composite", targets.format, 1);
        let own = self.targets.as_ref().ok_or("rt atrous targets missing")?;

        {
            let (view, resolve_target) = if samples > 1 {
                (&targets.color_view, Some(&own.mask))
            } else {
                (&own.mask, None)
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim rt atrous mask"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &targets.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_stencil_reference(GI_MASK_BIT);
            pass.set_pipeline(&mask_pipeline);
            // `fs_mask` reads nothing, but the shared layout wants a group.
            pass.set_bind_group(0, &own.ping_groups[0], &[]);
            pass.draw(0..3, 0..1);
        }

        let step = |encoder: &mut CommandEncoder,
                    pipeline: &RenderPipeline,
                    group: &BindGroup,
                    view: &TextureView,
                    level: u32| {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim rt atrous step"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            // The instance index is the level, or tells `fs_variance` of an average.
            pass.draw(0..3, level..level + 1);
        };
        step(encoder, &guide, &own.guide_group, &own.guide, 0);
        step(encoder, &firefly, &own.source_group, &own.ping[0], 0);
        // The noise of an averaged pixel shrinks with its frames, so the longer it has
        // been averaged, the less the levels blur it. The average holds that count, and
        // stands in for the source where the steps need it.
        let averaged = temporal.map(|temporal| {
            let average = temporal.accumulate(device, encoder, &own.ping[0], &own.guide);
            let group = |input: &TextureView| {
                let (guide, depth) = (&own.guide, depth);
                self.bind_group(device, input, &average, guide, depth, frame_uniforms, noise)
            };
            [group(&average), group(&own.ping[1])]
        });
        let is_averaged = u32::from(averaged.is_some());
        let [detail_group, variance_group] = match &averaged {
            Some([detail, variance]) => [detail, variance],
            None => [&own.ping_groups[0], &own.ping_groups[1]],
        };
        step(encoder, &detail, detail_group, &own.ping[1], 0);
        step(
            encoder,
            &variance,
            variance_group,
            &own.ping[0],
            is_averaged,
        );
        let mut current = 0;
        for level in 0..settings.levels.clamp(1, MAX_ATROUS_LEVELS) {
            step(
                encoder,
                &atrous,
                &own.ping_groups[current],
                &own.ping[1 - current],
                level,
            );
            current = 1 - current;
        }
        step(encoder, &composite, &own.ping_groups[current], output, 0);
        Ok(())
    }
}
