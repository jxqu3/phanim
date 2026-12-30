//! Post-processing chains recorded into one command encoder.

use std::collections::HashMap;
use std::path::Path;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, Buffer, BufferBinding, BufferDescriptor, BufferUsages,
    Color, CommandEncoder, Device, Extent3d, FilterMode, LoadOp, MipmapFilterMode, Operations,
    PipelineLayout, PipelineLayoutDescriptor, Queue, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderModule, ShaderModuleDescriptor, ShaderSource,
    ShaderStages, StoreOp, Texture, TextureDescriptor, TextureDimension, TextureSampleType,
    TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

use crate::pipeline::{
    COLOR_FORMAT, FRAME_UNIFORM_SIZE, GI_DEPTH_FORMAT, SCENE_FORMAT,
    build_blended_postprocess_pipeline, build_depth_resolve_pipeline,
    build_postprocess_pipeline_entry, build_postprocess_pipeline_with,
};
use crate::rt_atrous::{AtrousDenoiser, AtrousSettings};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::targets::RenderTargets;
use crate::temporal::TemporalHistory;
use crate::timing::GpuTimer;

#[derive(Clone, Debug, PartialEq)]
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
        /// Whether it takes linear light, before the tone curve, instead of the
        /// picture after it.
        linear: bool,
    },
    /// The variance-guided denoiser for ray-traced PBR output. It is inserted
    /// by the renderer when ray tracing is active, or moved to the front when
    /// the scene supplies one to tune it.
    RtAtrous {
        strength: f32,
        levels: u32,
        noise_sigma: f32,
        firefly_clamp: bool,
    },
    /// The tone curve. Every frame has one.
    Display {
        /// A `TONE_MAPPING_*` constant of tonemap.wgsl.
        tone_mapping: u32,
        exposure: f32,
        transparent: bool,
    },
    /// Follows the curve on a transparent background: writes RGBA8 colors that are not
    /// multiplied by alpha.
    StraightAlpha,
}

/// The custom shaders of a frame, in order. All past the last share its name.
const SHADER_LABELS: [&str; 6] = [
    "post/shader 1",
    "post/shader 2",
    "post/shader 3",
    "post/shader 4",
    "post/shader 5",
    "post/more shaders",
];

impl EffectDesc {
    /// What its GPU time is called. `shaders` counts the custom ones up to and with this one.
    fn timing_label(&self, shaders: usize) -> &'static str {
        match self {
            Self::Bloom { .. } => "post/bloom",
            Self::Shader { .. } => SHADER_LABELS[shaders.clamp(1, SHADER_LABELS.len()) - 1],
            Self::RtAtrous { .. } => "post/denoise",
            Self::Display { .. } => "post/tone curve",
            Self::StraightAlpha => "post/alpha",
        }
    }

    pub fn default_rt_denoise() -> Self {
        Self::RtAtrous {
            strength: 1.0,
            levels: 2,
            noise_sigma: 3.0,
            firefly_clamp: true,
        }
    }

    /// Whether this is the ray tracing denoiser.
    pub fn is_rt_denoise(&self) -> bool {
        matches!(self, Self::RtAtrous { .. })
    }

    pub fn rt_denoise_active(&self) -> bool {
        match self {
            Self::RtAtrous {
                strength, levels, ..
            } => *strength > 0.0 && *levels > 0,
            _ => false,
        }
    }

    /// Whether this works on the picture that the tone curve makes.
    pub fn follows_curve(&self) -> bool {
        matches!(self, Self::Shader { linear: false, .. })
    }

    pub fn is_depth_reader(&self) -> bool {
        self.is_rt_denoise()
    }
}

/// The brightest first, each half the size of the one before.
struct BloomSlot {
    generation: u64,
    resolution_scale: u32,
    width: u32,
    height: u32,
    levels: Vec<TextureView>,
}

struct GiDepth {
    width: u32,
    height: u32,
    _texture: Texture,
    view: TextureView,
}

struct PassResources {
    params_buffer: Buffer,
}

struct BloomBindGroups {
    bright: BindGroup,
    /// For reading each level.
    levels: Vec<BindGroup>,
    composite: BindGroup,
}

/// Bind groups for one effect index. They stay valid while the target views
/// and the auxiliary slot views keep the same generation.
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

#[derive(Clone)]
struct BloomPipelines {
    bright: RenderPipeline,
    down: RenderPipeline,
    up: RenderPipeline,
    composite: RenderPipeline,
}

/// How wide the glow is at a radius of 1, as a standard deviation relative to the frame
/// height: a radius of 10 keeps the 7.5 pixels it had at 1080p.
const BLOOM_SPREAD: f32 = 0.75 / 1080.0;
/// How the glow is shared between that width, twice, four times it and so on.
const BLOOM_OCTAVES: [f32; 4] = [0.55, 0.25, 0.13, 0.07];

/// How many levels a bloom of this first size can have.
fn bloom_level_count(width: u32, height: u32) -> u32 {
    (width.min(height) / 4).max(1).ilog2() + 1
}

/// How much each level counts, up to the last one that does. They add up to 1.
///
/// The variance of level `n`, once blended back up, is `(0.806 * 4^n - 0.222) * scale^2`
/// pixels, from the filters of bloom.wgsl. A width between two levels mixes both in the
/// shares that give its variance. The glow therefore is as wide at every resolution, and
/// changes smoothly while the radius is animated.
fn bloom_level_weights(radius: f32, height: u32, scale: u32, count: u32) -> Vec<f32> {
    let mut weights = vec![0.0; count as usize];
    let sigma = radius.max(0.0) * BLOOM_SPREAD * height as f32 / scale as f32;
    let widest = 4f32.powi(count as i32 - 1);
    for (octave, share) in BLOOM_OCTAVES.iter().enumerate() {
        let variance = sigma * sigma * 4f32.powi(octave as i32);
        let size = ((variance + 0.222) / 0.806).clamp(1.0, widest);
        let level = (size.log2() / 2.0).floor();
        let above = (size / 4f32.powf(level) - 1.0) / 3.0;
        let level = level as usize;
        weights[level] += share * (1.0 - above);
        if let Some(next) = weights.get_mut(level + 1) {
            *next += share * above;
        }
    }
    let used = weights.iter().rposition(|weight| *weight > 0.0);
    weights.truncate(used.map_or(1, |last| last + 1));
    weights
}

/// The WGSL of the built-in passes.
#[derive(PartialEq)]
struct PassSources {
    bloom: String,
    custom_template: String,
    rt_atrous: String,
    display: String,
    depth_resolve: String,
    depth_copy: String,
}

impl PassSources {
    fn read(shader_dir: &Path) -> Result<Self, String> {
        let read = |name: &str| read_shader_file(&format!("postprocess/{name}.wgsl"), shader_dir);
        let gi_common = read("gi_common")?;
        Ok(Self {
            bloom: read("bloom")?,
            custom_template: read("shader_postprocess")?,
            rt_atrous: with_gi_common(&read("rt_atrous")?, &gi_common),
            display: read("display")?,
            depth_resolve: read("depth_resolve")?,
            depth_copy: read("depth_copy")?,
        })
    }

    /// Check the passes, apart from the template, which is checked with an effect in it.
    fn validate(&self) -> Result<(), String> {
        [
            &self.bloom,
            &self.rt_atrous,
            &self.display,
            &self.depth_resolve,
            &self.depth_copy,
        ]
        .into_iter()
        .try_for_each(|source| validate_wgsl(source))
    }
}

pub struct PostProcessCache {
    sources: PassSources,
    single_layout: BindGroupLayout,
    composite_layout: BindGroupLayout,
    depth_resolve_layout: BindGroupLayout,
    depth_copy_layout: BindGroupLayout,
    single_pipeline_layout: PipelineLayout,
    composite_pipeline_layout: PipelineLayout,
    depth_resolve_pipeline_layout: PipelineLayout,
    depth_copy_pipeline_layout: PipelineLayout,
    sampler: Sampler,
    bloom_module: ShaderModule,
    bloom_pipelines: Option<BloomPipelines>,
    custom_pipelines: HashMap<(String, wgpu::TextureFormat), RenderPipeline>,
    /// Those of before the last reload, kept for effects which did not change.
    previous_custom_pipelines: HashMap<(String, wgpu::TextureFormat), RenderPipeline>,
    display_module: ShaderModule,
    /// By fragment entry, sample count, format and whether the pass has a depth buffer.
    display_pipelines: HashMap<(&'static str, wgpu::TextureFormat), RenderPipeline>,
    depth_resolve_module: ShaderModule,
    depth_copy_module: ShaderModule,
    depth_resolve_pipeline: Option<RenderPipeline>,
    depth_copy_pipeline: Option<RenderPipeline>,
    gi_frame_buffer: Buffer,
    bloom_slots: Vec<Option<BloomSlot>>,
    next_bloom_generation: u64,
    rt_atrous: AtrousDenoiser,
    gi_depth: Option<GiDepth>,
    pass_resources: Vec<PassResources>,
    pass_bind_groups: Vec<PassBindGroups>,
}

fn uniform_buffer_size(device: &Device, label: &str, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform_buffer(device: &Device, label: &str) -> Buffer {
    uniform_buffer_size(device, label, 16)
}

/// Insert the shared screen-space GI helpers into a GI shader.
fn with_gi_common(source: &str, common: &str) -> String {
    source.replace("///// INSERT GI COMMON /////", common)
}

impl PostProcessCache {
    pub fn new(device: &Device, shader_dir: &Path) -> Result<Self, String> {
        Self::with_sources(device, PassSources::read(shader_dir)?)
    }

    /// Pick up edited shaders, and drop the custom effects not used since the last call.
    ///
    /// A shader which does not compile is an error, and leaves everything as it was.
    pub fn reload(&mut self, device: &Device, shader_dir: &Path) -> Result<(), String> {
        let sources = PassSources::read(shader_dir)?;
        if sources != self.sources {
            sources.validate()?;
            *self = Self::with_sources(device, sources)?;
        } else if !self.custom_pipelines.is_empty() {
            self.previous_custom_pipelines = std::mem::take(&mut self.custom_pipelines);
        }
        Ok(())
    }

    fn with_sources(device: &Device, sources: PassSources) -> Result<Self, String> {
        let single_entries = [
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
        let mut composite_entries = single_entries.to_vec();
        composite_entries.push(BindGroupLayoutEntry {
            binding: 3,
            ..single_entries[0]
        });
        let composite_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim postprocess composite layout"),
            entries: &composite_entries,
        });
        let depth_resolve_entries = [BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension: TextureViewDimension::D2,
                multisampled: true,
            },
            count: None,
        }];
        let depth_resolve_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim gi depth resolve layout"),
            entries: &depth_resolve_entries,
        });
        let depth_copy_entries = [BindGroupLayoutEntry {
            binding: 0,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Depth,
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }];
        let depth_copy_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim depth copy layout"),
            entries: &depth_copy_entries,
        });
        let single_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim postprocess single pipeline layout"),
            bind_group_layouts: &[Some(&single_layout)],
            immediate_size: 0,
        });
        let composite_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim postprocess composite pipeline layout"),
            bind_group_layouts: &[Some(&composite_layout)],
            immediate_size: 0,
        });
        let depth_resolve_pipeline_layout =
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim gi depth resolve pipeline layout"),
                bind_group_layouts: &[Some(&depth_resolve_layout)],
                immediate_size: 0,
            });
        let depth_copy_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim depth copy pipeline layout"),
            bind_group_layouts: &[Some(&depth_copy_layout)],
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
        // Pipelines are built on first use (see the ensure_* methods) so a
        // launch does not pay for effects the scene never enables. The shader
        // modules stay eager: wgpu validates them here, which keeps bad WGSL
        // an early error.
        let bloom_module = module(&sources.bloom);
        let display_module = module(&sources.display);
        let depth_resolve_module = module(&sources.depth_resolve);
        let depth_copy_module = module(&sources.depth_copy);
        let gi_frame_buffer = uniform_buffer_size(
            device,
            "phanim gi frame uniforms",
            FRAME_UNIFORM_SIZE as u64,
        );
        Ok(Self {
            single_layout,
            composite_layout,
            depth_resolve_layout,
            depth_copy_layout,
            single_pipeline_layout,
            composite_pipeline_layout,
            depth_resolve_pipeline_layout,
            depth_copy_pipeline_layout,
            sampler,
            bloom_module,
            bloom_pipelines: None,
            custom_pipelines: HashMap::new(),
            previous_custom_pipelines: HashMap::new(),
            display_module,
            display_pipelines: HashMap::new(),
            depth_resolve_module,
            depth_copy_module,
            depth_resolve_pipeline: None,
            depth_copy_pipeline: None,
            gi_frame_buffer,
            bloom_slots: Vec::new(),
            next_bloom_generation: 0,
            rt_atrous: AtrousDenoiser::new(device, sources.rt_atrous.clone()),
            gi_depth: None,
            pass_resources: Vec::new(),
            pass_bind_groups: Vec::new(),
            sources,
        })
    }

    fn ensure_params(&mut self, device: &Device, index: usize) {
        while self.pass_resources.len() <= index {
            self.pass_resources.push(PassResources {
                params_buffer: uniform_buffer(device, "phanim postprocess params"),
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
        scale: u32,
    ) {
        if let Some(Some(slot)) = self.bloom_slots.get(index)
            && (slot.resolution_scale, slot.width, slot.height) == (scale, width, height)
        {
            return;
        }
        let first = ((width / scale).max(1), (height / scale).max(1));
        let levels = (0..bloom_level_count(first.0, first.1))
            .map(|level| {
                device
                    .create_texture(&TextureDescriptor {
                        label: Some("phanim bloom level"),
                        size: Extent3d {
                            width: (first.0 >> level).max(1),
                            height: (first.1 >> level).max(1),
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: TextureDimension::D2,
                        format: SCENE_FORMAT,
                        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    })
                    .create_view(&TextureViewDescriptor::default())
            })
            .collect();
        self.next_bloom_generation += 1;
        while self.bloom_slots.len() <= index {
            self.bloom_slots.push(None);
        }
        self.bloom_slots[index] = Some(BloomSlot {
            generation: self.next_bloom_generation,
            resolution_scale: scale,
            width,
            height,
            levels,
        });
    }

    fn ensure_gi_depth(&mut self, device: &Device, width: u32, height: u32) {
        let need = match &self.gi_depth {
            Some(depth) => depth.width != width || depth.height != height,
            None => true,
        };
        if need {
            let texture = device.create_texture(&TextureDescriptor {
                label: Some("phanim gi depth"),
                size: Extent3d {
                    width: width.max(1),
                    height: height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: GI_DEPTH_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = texture.create_view(&TextureViewDescriptor::default());
            self.gi_depth = Some(GiDepth {
                width,
                height,
                _texture: texture,
                view,
            });
        }
    }

    fn ensure_bloom_pipelines(&mut self, device: &Device) -> BloomPipelines {
        let module = &self.bloom_module;
        self.bloom_pipelines
            .get_or_insert_with(|| {
                let pass = |layout, entry, blend| {
                    build_blended_postprocess_pipeline(
                        device,
                        layout,
                        module,
                        entry,
                        SCENE_FORMAT,
                        1,
                        None,
                        blend,
                    )
                };
                // The blend constant is the share of what is there already
                let weighted = BlendComponent {
                    src_factor: BlendFactor::OneMinusConstant,
                    dst_factor: BlendFactor::Constant,
                    operation: BlendOperation::Add,
                };
                let weighted = BlendState {
                    color: weighted,
                    alpha: weighted,
                };
                BloomPipelines {
                    bright: pass(&self.single_pipeline_layout, "fs_bright", None),
                    down: pass(&self.single_pipeline_layout, "fs_down", None),
                    up: pass(&self.single_pipeline_layout, "fs_up", Some(weighted)),
                    composite: pass(&self.composite_pipeline_layout, "fs_composite", None),
                }
            })
            .clone()
    }

    /// Record one bloom effect.
    #[allow(clippy::too_many_arguments)]
    fn record_bloom(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        index: usize,
        intensity: f32,
        threshold: f32,
        radius: f32,
        source_view: &TextureView,
        output_view: &TextureView,
    ) -> Result<(), String> {
        let pipelines = self.ensure_bloom_pipelines(device);
        let slot = self.bloom_slots[index]
            .as_ref()
            .ok_or("bloom slot missing")?;
        let scale = slot.resolution_scale;
        let weights = bloom_level_weights(radius, targets.height, scale, slot.levels.len() as u32);
        let params = &self.pass_resources[index].params_buffer;
        queue.write_buffer(
            params,
            0,
            bytemuck::cast_slice(&[threshold, intensity, scale as f32, 0.0]),
        );
        let cache = &mut self.pass_bind_groups[index];
        if cache.bloom.is_none()
            || cache.bloom_target_generation != targets.generation
            || cache.bloom_slot_generation != slot.generation
        {
            let group = |layout, source, scene: Option<&TextureView>| {
                let mut entries = vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(source),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&self.sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: params.as_entire_binding(),
                    },
                ];
                entries.extend(scene.map(|view| BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(view),
                }));
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some("phanim bloom bg"),
                    layout,
                    entries: &entries,
                })
            };
            cache.bloom = Some(BloomBindGroups {
                bright: group(&self.single_layout, source_view, None),
                levels: slot
                    .levels
                    .iter()
                    .map(|level| group(&self.single_layout, level, None))
                    .collect(),
                composite: group(&self.composite_layout, &slot.levels[0], Some(source_view)),
            });
            cache.bloom_target_generation = targets.generation;
            cache.bloom_slot_generation = slot.generation;
        }
        let groups = cache.bloom.as_ref().unwrap();
        // `kept` is the share of the target's content in the result. None clears it.
        let mut draw = |view: &TextureView, pipeline, group: &BindGroup, kept: Option<f32>| {
            let load = match kept {
                Some(_) => LoadOp::Load,
                None => LoadOp::Clear(Color::TRANSPARENT),
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim bloom pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if let Some(kept) = kept {
                let kept = f64::from(kept);
                pass.set_blend_constant(Color {
                    r: kept,
                    g: kept,
                    b: kept,
                    a: kept,
                });
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        };
        draw(&slot.levels[0], &pipelines.bright, &groups.bright, None);
        for level in 1..weights.len() {
            let from = &groups.levels[level - 1];
            draw(&slot.levels[level], &pipelines.down, from, None);
        }
        // Each level is mixed with all smaller ones by its share of their weight, which
        // gives every level its own weight in the end
        let mut below = weights[weights.len() - 1];
        for level in (1..weights.len()).rev() {
            let weight = weights[level - 1];
            below += weight;
            let from = &groups.levels[level];
            draw(
                &slot.levels[level - 1],
                &pipelines.up,
                from,
                Some(weight / below),
            );
        }
        draw(output_view, &pipelines.composite, &groups.composite, None);
        Ok(())
    }

    fn ensure_depth_resolve_pipeline(&mut self, device: &Device) -> RenderPipeline {
        if let Some(pipeline) = &self.depth_resolve_pipeline {
            return pipeline.clone();
        }
        let pipeline = build_depth_resolve_pipeline(
            device,
            &self.depth_resolve_pipeline_layout,
            &self.depth_resolve_module,
        );
        self.depth_resolve_pipeline = Some(pipeline.clone());
        pipeline
    }

    fn ensure_depth_copy_pipeline(&mut self, device: &Device) -> RenderPipeline {
        if let Some(pipeline) = &self.depth_copy_pipeline {
            return pipeline.clone();
        }
        let pipeline = build_depth_resolve_pipeline(
            device,
            &self.depth_copy_pipeline_layout,
            &self.depth_copy_module,
        );
        self.depth_copy_pipeline = Some(pipeline.clone());
        pipeline
    }

    fn display_pipeline(
        &mut self,
        device: &Device,
        entry: &'static str,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        let key = (entry, format);
        if let Some(pipeline) = self.display_pipelines.get(&key) {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_entry(
            device,
            &self.single_pipeline_layout,
            &self.display_module,
            entry,
            format,
            1,
            None,
        );
        self.display_pipelines.insert(key, pipeline.clone());
        pipeline
    }

    fn custom_pipeline(
        &mut self,
        device: &Device,
        wgsl_code: &str,
        helpers: &str,
        format: wgpu::TextureFormat,
    ) -> Result<RenderPipeline, String> {
        let source = self
            .sources
            .custom_template
            .replace("///// INSERT POSTPROCESS FUNCTIONS HERE /////", helpers)
            .replace("///// INSERT POSTPROCESS COLOR HERE /////", wgsl_code);
        let key = (source.clone(), format);
        if let Some(pipeline) = self.custom_pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        if let Some(pipeline) = self.previous_custom_pipelines.remove(&key) {
            self.custom_pipelines.insert(key, pipeline.clone());
            return Ok(pipeline);
        }
        validate_wgsl(&source)?;
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("phanim postprocess shader"),
            source: ShaderSource::Wgsl(source.clone().into()),
        });
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.single_pipeline_layout,
            &module,
            format,
            1,
            None,
        );
        self.custom_pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// Record the post-processing chain into `encoder`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        effects: &[EffectDesc],
        frame_uniforms: &[u8],
        mut temporal: Option<&mut TemporalHistory>,
        mut timer: Option<&mut GpuTimer>,
    ) -> Result<(), String> {
        let mut mark = |encoder: &mut CommandEncoder, part| {
            if let Some(timer) = &mut timer {
                timer.mark(encoder, part);
            }
        };
        let width = targets.width;
        let height = targets.height;
        // RT denoise reads depth and the frame uniforms, so it needs the MSAA
        // depth resolve before the effect chain runs.
        let has_depth_reader = effects.iter().any(EffectDesc::is_depth_reader);
        let has_rt_denoise = effects.iter().any(EffectDesc::is_rt_denoise);
        if has_depth_reader {
            if frame_uniforms.len() != FRAME_UNIFORM_SIZE {
                return Err(format!(
                    "frame uniforms have {} bytes, expected {FRAME_UNIFORM_SIZE}",
                    frame_uniforms.len()
                ));
            }
            queue.write_buffer(&self.gi_frame_buffer, 0, frame_uniforms);
            if targets.samples > 1 {
                self.ensure_gi_depth(device, width, height);
                let depth_view = self
                    .gi_depth
                    .as_ref()
                    .ok_or("gi depth target missing")?
                    .view
                    .clone();
                let source_bg = device.create_bind_group(&BindGroupDescriptor {
                    label: Some("phanim gi depth resolve bg"),
                    layout: &self.depth_resolve_layout,
                    entries: &[BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&targets.depth_sample_view),
                    }],
                });
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("phanim gi depth resolve"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let pipeline = self.ensure_depth_resolve_pipeline(device);
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &source_bg, &[]);
                pass.draw(0..3, 0..1);
            } else if has_rt_denoise {
                // The denoise pass tests the PBR stencil mask in the scene
                // depth-stencil attachment, so it reads depth from a copy to
                // avoid sampling the texture in the same pass.
                self.ensure_gi_depth(device, width, height);
                let depth_view = self
                    .gi_depth
                    .as_ref()
                    .ok_or("rt denoise depth target missing")?
                    .view
                    .clone();
                let source_bg = device.create_bind_group(&BindGroupDescriptor {
                    label: Some("phanim depth copy bg"),
                    layout: &self.depth_copy_layout,
                    entries: &[BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&targets.depth_sample_view),
                    }],
                });
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("phanim depth copy"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth_view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(1.0),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                let pipeline = self.ensure_depth_copy_pipeline(device);
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &source_bg, &[]);
                pass.draw(0..3, 0..1);
            }
            mark(encoder, "post/depth");
        }
        for (index, effect) in effects.iter().enumerate() {
            match effect {
                EffectDesc::Bloom {
                    resolution_scale, ..
                } => {
                    self.ensure_bloom_slot(
                        device,
                        index,
                        width,
                        height,
                        (*resolution_scale).max(1),
                    );
                }
                EffectDesc::Shader { .. }
                | EffectDesc::RtAtrous { .. }
                | EffectDesc::Display { .. }
                | EffectDesc::StraightAlpha => {}
            }
            self.ensure_params(device, index);
        }
        let mut shaders = 0;
        for (index, effect) in effects.iter().enumerate() {
            let source_view = if index == 0 {
                targets
                    .resolve_view
                    .clone()
                    .unwrap_or_else(|| targets.color_view.clone())
            } else {
                targets.post_output_view(index - 1).clone()
            };
            let output_view = targets.post_output_view(index).clone();
            match effect {
                EffectDesc::Bloom {
                    intensity,
                    threshold,
                    radius,
                    ..
                } => {
                    self.record_bloom(
                        device,
                        queue,
                        encoder,
                        targets,
                        index,
                        *intensity,
                        *threshold,
                        *radius,
                        &source_view,
                        &output_view,
                    )?;
                }
                EffectDesc::RtAtrous {
                    strength,
                    levels,
                    noise_sigma,
                    firefly_clamp,
                } => {
                    let depth = self.gi_depth.as_ref().ok_or("rt atrous depth missing")?;
                    self.rt_atrous.record(
                        device,
                        queue,
                        encoder,
                        targets,
                        AtrousSettings {
                            strength: *strength,
                            levels: *levels,
                            noise_sigma: *noise_sigma,
                            firefly_clamp: *firefly_clamp,
                        },
                        &depth.view,
                        &self.gi_frame_buffer,
                        &source_view,
                        &output_view,
                        temporal.as_deref_mut(),
                    )?;
                }
                EffectDesc::Shader { .. } | EffectDesc::StraightAlpha => {
                    let (pipeline, params) = if let EffectDesc::Shader {
                        wgsl_code,
                        helper_functions,
                        params,
                        linear,
                    } = effect
                    {
                        let format = if *linear { SCENE_FORMAT } else { COLOR_FORMAT };
                        let pipeline =
                            self.custom_pipeline(device, wgsl_code, helper_functions, format)?;
                        (pipeline, *params)
                    } else {
                        let pipeline = self.display_pipeline(device, "fs_straight", COLOR_FORMAT);
                        (pipeline, [0.0; 4])
                    };
                    let resources = &self.pass_resources[index];
                    queue.write_buffer(&resources.params_buffer, 0, bytemuck::cast_slice(&params));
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
                EffectDesc::Display {
                    tone_mapping,
                    exposure,
                    transparent,
                } => {
                    let pipeline =
                        self.display_pipeline(device, "fs_curve", targets.layout.curve_format());
                    let resources = &self.pass_resources[index];
                    queue.write_buffer(
                        &resources.params_buffer,
                        0,
                        bytemuck::cast_slice(&[
                            *exposure,
                            *tone_mapping as f32,
                            f32::from(*transparent),
                            0.0,
                        ]),
                    );
                    let cache = &mut self.pass_bind_groups[index];
                    if cache.shader.is_none() || cache.shader_generation != targets.generation {
                        let bind_group = device.create_bind_group(&BindGroupDescriptor {
                            label: Some("phanim display bg"),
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
                        label: Some("phanim display"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: &targets.curve_view,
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
                    pass.set_bind_group(0, bind_group, &[]);
                    pass.set_pipeline(&pipeline);
                    pass.draw(0..3, 0..1);
                }
            }
            if matches!(effect, EffectDesc::Shader { .. }) {
                shaders += 1;
            }
            mark(encoder, effect.timing_label(shaders));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_postprocess_shaders() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("phanimlib")
            .join("shaders");
        let common = read_shader_file("postprocess/gi_common.wgsl", &dir).unwrap();
        for file in [
            "postprocess/bloom.wgsl",
            "postprocess/shader_postprocess.wgsl",
            "postprocess/rt_atrous.wgsl",
            "postprocess/rt_accumulate.wgsl",
            "postprocess/display.wgsl",
            "postprocess/depth_resolve.wgsl",
            "postprocess/depth_copy.wgsl",
        ] {
            let source = with_gi_common(
                &read_shader_file(file, &dir).unwrap_or_else(|e| panic!("{file}: {e}")),
                &common,
            );
            validate_wgsl(&source).unwrap_or_else(|e| panic!("{file}: {e}"));
        }
    }

    /// The standard deviation of the glow, relative to the frame height.
    fn spread(radius: f32, height: u32, scale: u32) -> f32 {
        let first = height / scale;
        let weights = bloom_level_weights(radius, height, scale, bloom_level_count(first, first));
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let variance: f32 = (0..)
            .zip(&weights)
            .map(|(level, weight)| weight * (0.806 * 4f32.powi(level) - 0.222))
            .sum();
        variance.sqrt() * scale as f32 / height as f32
    }

    #[test]
    fn bloom_is_as_wide_at_every_resolution() {
        for radius in [9.0, 10.0, 14.0] {
            let expected = spread(radius, 1080, 2);
            for (height, scale) in [(360, 2), (720, 2), (2160, 2), (1080, 1), (1080, 3)] {
                let found = spread(radius, height, scale);
                assert!(
                    (found / expected - 1.0).abs() < 0.02,
                    "{radius} {height} {scale}"
                );
            }
        }
        // Up to where the levels run out
        assert!(spread(20.0, 1080, 2) > 1.9 * spread(10.0, 1080, 2));
        for (radius, height) in [(0.1, 8), (1e6, 1080), (10.0, 1)] {
            spread(radius, height, 1);
        }
    }
}
