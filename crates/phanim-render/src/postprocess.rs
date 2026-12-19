//! Post-processing chains recorded into one command encoder.

use std::collections::HashMap;
use std::path::Path;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBinding, BufferDescriptor, BufferUsages, Color, CommandEncoder, Device, Extent3d,
    FilterMode, LoadOp, MipmapFilterMode, Operations, PipelineLayout, PipelineLayoutDescriptor,
    Queue, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
    StoreOp, Texture, TextureDescriptor, TextureDimension, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor,
};

use crate::pipeline::{COLOR_FORMAT, build_postprocess_pipeline};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::targets::RenderTargets;

#[derive(Clone, Debug)]
pub enum EffectDesc {
    Bloom {
        intensity: f32,
        threshold: f32,
        radius: f32,
        resolution_scale: u32,
    },
    Shader {
        wgsl_code: String,
        helper_functions: String,
        params: [f32; 4],
    },
}

struct BloomSlot {
    generation: u64,
    resolution_scale: u32,
    width: u32,
    height: u32,
    _bright_texture: Texture,
    bright_view: TextureView,
    _blur_texture: Texture,
    blur_view: TextureView,
}

struct PassResources {
    params_buffer: Buffer,
    blur_params: Buffer,
    composite_params: Buffer,
}

struct BloomBindGroups {
    bright: BindGroup,
    blur: BindGroup,
    composite: BindGroup,
}

/// Bind groups for one effect index. They stay valid while the target views
/// and the bloom slot views keep the same generation.
struct PassBindGroups {
    shader_generation: u64,
    bloom_target_generation: u64,
    bloom_slot_generation: u64,
    bloom: Option<BloomBindGroups>,
    shader: Option<BindGroup>,
}

impl PassBindGroups {
    fn new() -> Self {
        Self {
            shader_generation: 0,
            bloom_target_generation: 0,
            bloom_slot_generation: 0,
            bloom: None,
            shader: None,
        }
    }
}

pub struct PostProcessCache {
    single_layout: BindGroupLayout,
    composite_layout: BindGroupLayout,
    single_pipeline_layout: PipelineLayout,
    sampler: Sampler,
    bright_pipeline: RenderPipeline,
    blur_pipeline: RenderPipeline,
    composite_pipeline: RenderPipeline,
    custom_template: String,
    custom_pipelines: HashMap<String, RenderPipeline>,
    bloom_slots: Vec<Option<BloomSlot>>,
    next_bloom_generation: u64,
    pass_resources: Vec<PassResources>,
    pass_bind_groups: Vec<PassBindGroups>,
}

fn uniform_buffer(device: &Device, label: &str) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl PostProcessCache {
    pub fn new(device: &Device, shader_dir: &Path) -> Result<Self, String> {
        let bright_source = read_shader_file("postprocess/bright.wgsl", shader_dir)?;
        let blur_source = read_shader_file("postprocess/blur.wgsl", shader_dir)?;
        let composite_source = read_shader_file("postprocess/composite.wgsl", shader_dir)?;
        let custom_template = read_shader_file("postprocess/shader_postprocess.wgsl", shader_dir)?;
        for source in [&bright_source, &blur_source, &composite_source] {
            validate_wgsl(source)?;
        }

        let single_entries = [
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
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let single_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim postprocess single layout"),
            entries: &single_entries,
        });
        let composite_entries = [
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
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Sampler(SamplerBindingType::Filtering),
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 3,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let composite_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim postprocess composite layout"),
            entries: &composite_entries,
        });
        let single_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim postprocess single pipeline layout"),
            bind_group_layouts: &[Some(&single_layout)],
            immediate_size: 0,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim postprocess sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let module = |source: &str| {
            device.create_shader_module(ShaderModuleDescriptor {
                label: Some("phanim postprocess shader"),
                source: ShaderSource::Wgsl(source.into()),
            })
        };
        let bright_pipeline =
            build_postprocess_pipeline(device, &single_pipeline_layout, &module(&bright_source));
        let blur_pipeline =
            build_postprocess_pipeline(device, &single_pipeline_layout, &module(&blur_source));
        let composite_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim postprocess composite pipeline layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let composite_pipeline = build_postprocess_pipeline(
            device,
            &composite_pipeline_layout,
            &module(&composite_source),
        );
        Ok(Self {
            single_layout,
            composite_layout,
            single_pipeline_layout,
            sampler,
            bright_pipeline,
            blur_pipeline,
            composite_pipeline,
            custom_template,
            custom_pipelines: HashMap::new(),
            bloom_slots: Vec::new(),
            next_bloom_generation: 0,
            pass_resources: Vec::new(),
            pass_bind_groups: Vec::new(),
        })
    }

    fn ensure_params(&mut self, device: &Device, index: usize) {
        while self.pass_resources.len() <= index {
            self.pass_resources.push(PassResources {
                params_buffer: uniform_buffer(device, "phanim postprocess params"),
                blur_params: uniform_buffer(device, "phanim bloom blur params"),
                composite_params: uniform_buffer(device, "phanim bloom composite params"),
            });
            self.pass_bind_groups.push(PassBindGroups::new());
        }
    }

    fn ensure_bloom_slot(
        &mut self,
        device: &Device,
        index: usize,
        width: u32,
        height: u32,
        resolution_scale: u32,
    ) {
        let scale = resolution_scale.max(1);
        let need = match self.bloom_slots.get(index).and_then(Option::as_ref) {
            Some(slot) => {
                slot.resolution_scale != scale || slot.width != width || slot.height != height
            }
            None => true,
        };
        if need {
            let bw = (width / scale).max(1);
            let bh = (height / scale).max(1);
            let usage = TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING;
            let make = |label: &str| {
                device.create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: bw,
                        height: bh,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: COLOR_FORMAT,
                    usage,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                })
            };
            let bright_texture = make("phanim bloom bright");
            let blur_texture = make("phanim bloom blur");
            let bright_view = bright_texture.create_view(&TextureViewDescriptor::default());
            let blur_view = blur_texture.create_view(&TextureViewDescriptor::default());
            self.next_bloom_generation += 1;
            let slot = BloomSlot {
                generation: self.next_bloom_generation,
                resolution_scale: scale,
                width,
                height,
                _bright_texture: bright_texture,
                bright_view,
                _blur_texture: blur_texture,
                blur_view,
            };
            while self.bloom_slots.len() <= index {
                self.bloom_slots.push(None);
            }
            self.bloom_slots[index] = Some(slot);
        }
    }

    fn custom_pipeline(
        &mut self,
        device: &Device,
        wgsl_code: &str,
        helpers: &str,
    ) -> Result<RenderPipeline, String> {
        let source = self
            .custom_template
            .replace("///// INSERT POSTPROCESS FUNCTIONS HERE /////", helpers)
            .replace("///// INSERT POSTPROCESS COLOR HERE /////", wgsl_code);
        if let Some(pipeline) = self.custom_pipelines.get(&source) {
            return Ok(pipeline.clone());
        }
        validate_wgsl(&source)?;
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("phanim postprocess shader"),
            source: ShaderSource::Wgsl(source.clone().into()),
        });
        let pipeline = build_postprocess_pipeline(device, &self.single_pipeline_layout, &module);
        self.custom_pipelines
            .insert(source.clone(), pipeline.clone());
        Ok(pipeline)
    }

    /// Record the post-processing chain into `encoder`. If the chain is empty,
    /// nothing is recorded and the output remains the scene color texture.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        effects: &[EffectDesc],
    ) -> Result<(), String> {
        if effects.is_empty() {
            return Ok(());
        }
        let width = targets.width;
        let height = targets.height;
        let effect_count = effects.len();
        for (index, effect) in effects.iter().enumerate() {
            if let EffectDesc::Bloom {
                resolution_scale, ..
            } = effect
            {
                self.ensure_bloom_slot(device, index, width, height, *resolution_scale);
            }
            self.ensure_params(device, index);
        }
        for (index, effect) in effects.iter().enumerate() {
            let source_view = if index == 0 {
                targets
                    .resolve_view
                    .clone()
                    .unwrap_or_else(|| targets.color_view.clone())
            } else {
                targets.post_output_view(index - 1, effect_count).clone()
            };
            let output_view = targets.post_output_view(index, effect_count).clone();
            match effect {
                EffectDesc::Bloom {
                    intensity,
                    threshold,
                    radius,
                    ..
                } => {
                    let (slot_generation, bright_view, blur_view) = {
                        let slot = self.bloom_slots[index]
                            .as_ref()
                            .ok_or("bloom slot missing")?;
                        (
                            slot.generation,
                            slot.bright_view.clone(),
                            slot.blur_view.clone(),
                        )
                    };
                    let resources = &self.pass_resources[index];
                    queue.write_buffer(
                        &resources.params_buffer,
                        0,
                        bytemuck::cast_slice(&[*threshold, 0.0, 0.0, 0.0]),
                    );
                    queue.write_buffer(
                        &resources.blur_params,
                        0,
                        bytemuck::cast_slice(&[1.0, 0.0, *radius, 0.0]),
                    );
                    queue.write_buffer(
                        &resources.composite_params,
                        0,
                        bytemuck::cast_slice(&[*intensity, *radius, 0.0, 0.0]),
                    );
                    let cache = &mut self.pass_bind_groups[index];
                    if cache.bloom.is_none()
                        || cache.bloom_target_generation != targets.generation
                        || cache.bloom_slot_generation != slot_generation
                    {
                        let bright_bg = device.create_bind_group(&BindGroupDescriptor {
                            label: Some("phanim bloom bright bg"),
                            layout: &self.single_layout,
                            entries: &[
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::TextureView(&source_view),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Sampler(&self.sampler),
                                },
                                BindGroupEntry {
                                    binding: 2,
                                    resource: BindingResource::Buffer(BufferBinding {
                                        buffer: &resources.params_buffer,
                                        offset: 0,
                                        size: None,
                                    }),
                                },
                            ],
                        });
                        let blur_bg = device.create_bind_group(&BindGroupDescriptor {
                            label: Some("phanim bloom blur bg"),
                            layout: &self.single_layout,
                            entries: &[
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::TextureView(&bright_view),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Sampler(&self.sampler),
                                },
                                BindGroupEntry {
                                    binding: 2,
                                    resource: BindingResource::Buffer(BufferBinding {
                                        buffer: &resources.blur_params,
                                        offset: 0,
                                        size: None,
                                    }),
                                },
                            ],
                        });
                        let composite_bg = device.create_bind_group(&BindGroupDescriptor {
                            label: Some("phanim bloom composite bg"),
                            layout: &self.composite_layout,
                            entries: &[
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::TextureView(&source_view),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::TextureView(&blur_view),
                                },
                                BindGroupEntry {
                                    binding: 2,
                                    resource: BindingResource::Sampler(&self.sampler),
                                },
                                BindGroupEntry {
                                    binding: 3,
                                    resource: BindingResource::Buffer(BufferBinding {
                                        buffer: &resources.composite_params,
                                        offset: 0,
                                        size: None,
                                    }),
                                },
                            ],
                        });
                        cache.bloom = Some(BloomBindGroups {
                            bright: bright_bg,
                            blur: blur_bg,
                            composite: composite_bg,
                        });
                        cache.bloom_target_generation = targets.generation;
                        cache.bloom_slot_generation = slot_generation;
                    }
                    let bloom_bgs = cache.bloom.as_ref().unwrap();
                    let mut clear_pass =
                        |view: &TextureView, pipeline: &RenderPipeline, bg: &wgpu::BindGroup| {
                            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                                label: Some("phanim bloom pass"),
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
                            pass.set_bind_group(0, bg, &[]);
                            pass.draw(0..3, 0..1);
                        };
                    clear_pass(&bright_view, &self.bright_pipeline, &bloom_bgs.bright);
                    clear_pass(&blur_view, &self.blur_pipeline, &bloom_bgs.blur);
                    clear_pass(&output_view, &self.composite_pipeline, &bloom_bgs.composite);
                }
                EffectDesc::Shader {
                    wgsl_code,
                    helper_functions,
                    params,
                } => {
                    let pipeline = self.custom_pipeline(device, wgsl_code, helper_functions)?;
                    let resources = &self.pass_resources[index];
                    queue.write_buffer(&resources.params_buffer, 0, bytemuck::cast_slice(params));
                    let cache = &mut self.pass_bind_groups[index];
                    if cache.shader.is_none() || cache.shader_generation != targets.generation {
                        let bind_group = device.create_bind_group(&BindGroupDescriptor {
                            label: Some("phanim postprocess bg"),
                            layout: &self.single_layout,
                            entries: &[
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::TextureView(&source_view),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Sampler(&self.sampler),
                                },
                                BindGroupEntry {
                                    binding: 2,
                                    resource: BindingResource::Buffer(BufferBinding {
                                        buffer: &resources.params_buffer,
                                        offset: 0,
                                        size: None,
                                    }),
                                },
                            ],
                        });
                        cache.shader = Some(bind_group);
                        cache.shader_generation = targets.generation;
                    }
                    let bind_group = cache.shader.as_ref().unwrap();
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("phanim postprocess"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &output_view,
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
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.draw(0..3, 0..1);
                }
            }
        }
        Ok(())
    }
}
