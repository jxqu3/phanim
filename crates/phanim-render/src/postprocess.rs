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
    COLOR_FORMAT, FRAME_UNIFORM_SIZE, GI_DEPTH_FORMAT, GI_MASK_BIT, GI_TARGET_FORMAT,
    PipelineState, SCENE_FORMAT, build_blended_postprocess_pipeline, build_depth_resolve_pipeline,
    build_postprocess_pipeline_entry, build_postprocess_pipeline_with, depth_stencil_state,
};
use crate::rt_atrous::{AtrousDenoiser, AtrousSettings};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::targets::RenderTargets;
use crate::temporal::TemporalHistory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GiKind {
    Ssgi,
    Ssao,
}

#[derive(Clone, Debug)]
pub enum EffectDesc {
    Bloom {
        intensity: f32,
        threshold: f32,
        radius: f32,
        resolution_scale: u32,
    },
    Gi {
        kind: GiKind,
        radius: f32,
        intensity: f32,
        ao_intensity: f32,
        sample_count: u32,
        half_resolution: bool,
        denoise_steps: u32,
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

impl EffectDesc {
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

    pub fn is_gi(&self) -> bool {
        matches!(self, Self::Gi { .. })
    }

    /// Whether this works on the picture that the tone curve makes.
    pub fn follows_curve(&self) -> bool {
        matches!(self, Self::Shader { linear: false, .. })
    }

    pub fn is_depth_reader(&self) -> bool {
        self.is_gi() || self.is_rt_denoise()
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

struct GiSlot {
    generation: u64,
    width: u32,
    height: u32,
    _textures: Vec<Texture>,
    /// 0 = accumulated raw GI, 1 and 2 = denoise ping-pong targets.
    views: Vec<TextureView>,
}

struct GiDepth {
    width: u32,
    height: u32,
    _texture: Texture,
    view: TextureView,
}

struct PassResources {
    params_buffer: Buffer,
    gi_params: Buffer,
}

struct BloomBindGroups {
    bright: BindGroup,
    /// For reading each level.
    levels: Vec<BindGroup>,
    composite: BindGroup,
}

struct GiBindGroups {
    targets_generation: u64,
    slot_generation: u64,
    denoise_steps: u32,
    accumulate: BindGroup,
    /// One blur input bind group for each GiSlot view (raw, ping, pong).
    blurs: Vec<BindGroup>,
    composite: BindGroup,
    copy: BindGroup,
}

/// Bind groups for one effect index. They stay valid while the target views
/// and the auxiliary slot views keep the same generation.
struct PassBindGroups {
    shader_generation: u64,
    bloom_target_generation: u64,
    bloom_slot_generation: u64,
    bloom: Option<BloomBindGroups>,
    shader: Option<BindGroup>,
    gi: Option<GiBindGroups>,
}

impl PassBindGroups {
    fn new() -> Self {
        Self {
            shader_generation: 0,
            bloom_target_generation: 0,
            bloom_slot_generation: 0,
            bloom: None,
            shader: None,
            gi: None,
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
    gi_accumulate: String,
    gi_blur: String,
    gi_composite: String,
    rt_atrous: String,
    copy: String,
    display: String,
    depth_resolve: String,
    depth_copy: String,
}

impl PassSources {
    fn read(shader_dir: &Path) -> Result<Self, String> {
        let read = |name: &str| read_shader_file(&format!("postprocess/{name}.wgsl"), shader_dir);
        let gi_common = read("gi_common")?;
        let read_gi = |name: &str| Ok::<_, String>(with_gi_common(&read(name)?, &gi_common));
        Ok(Self {
            bloom: read("bloom")?,
            custom_template: read("shader_postprocess")?,
            gi_accumulate: read_gi("ssgi_accumulate")?,
            gi_blur: read_gi("ssgi_blur")?,
            gi_composite: read("ssgi_composite")?,
            rt_atrous: read_gi("rt_atrous")?,
            copy: read("copy")?,
            display: read("display")?,
            depth_resolve: read("depth_resolve")?,
            depth_copy: read("depth_copy")?,
        })
    }

    /// Check the passes, apart from the template, which is checked with an effect in it.
    fn validate(&self) -> Result<(), String> {
        [
            &self.bloom,
            &self.gi_accumulate,
            &self.gi_blur,
            &self.gi_composite,
            &self.rt_atrous,
            &self.copy,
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
    gi_layout: BindGroupLayout,
    gi_composite_layout: BindGroupLayout,
    depth_resolve_layout: BindGroupLayout,
    depth_copy_layout: BindGroupLayout,
    single_pipeline_layout: PipelineLayout,
    composite_pipeline_layout: PipelineLayout,
    gi_pipeline_layout: PipelineLayout,
    gi_composite_pipeline_layout: PipelineLayout,
    depth_resolve_pipeline_layout: PipelineLayout,
    depth_copy_pipeline_layout: PipelineLayout,
    sampler: Sampler,
    bloom_module: ShaderModule,
    bloom_pipelines: Option<BloomPipelines>,
    custom_pipelines: HashMap<(String, wgpu::TextureFormat), RenderPipeline>,
    /// Those of before the last reload, kept for effects which did not change.
    previous_custom_pipelines: HashMap<(String, wgpu::TextureFormat), RenderPipeline>,
    gi_accumulate_module: ShaderModule,
    gi_blur_module: ShaderModule,
    gi_accumulate_pipeline: Option<RenderPipeline>,
    gi_blur_pipeline: Option<RenderPipeline>,
    gi_composite_module: ShaderModule,
    gi_composite_pipelines: HashMap<(u32, wgpu::TextureFormat), RenderPipeline>,
    copy_module: ShaderModule,
    copy_pipelines: HashMap<(u32, wgpu::TextureFormat), RenderPipeline>,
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
    gi_slots: Vec<Option<GiSlot>>,
    next_gi_generation: u64,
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

fn make_gi_target(device: &Device, label: &str, width: u32, height: u32) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: GI_TARGET_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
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
        let gi_entries = [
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
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Depth,
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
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
            BindGroupLayoutEntry {
                binding: 4,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        let gi_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim gi layout"),
            entries: &gi_entries,
        });
        let gi_composite_entries = [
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
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::D2,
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
        let gi_composite_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim gi composite layout"),
            entries: &gi_composite_entries,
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
        let gi_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim gi pipeline layout"),
            bind_group_layouts: &[Some(&gi_layout)],
            immediate_size: 0,
        });
        let gi_composite_pipeline_layout =
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim gi composite pipeline layout"),
                bind_group_layouts: &[Some(&gi_composite_layout)],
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
        let gi_accumulate_module = module(&sources.gi_accumulate);
        let gi_blur_module = module(&sources.gi_blur);
        let gi_composite_module = module(&sources.gi_composite);
        let copy_module = module(&sources.copy);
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
            gi_layout,
            gi_composite_layout,
            depth_resolve_layout,
            depth_copy_layout,
            single_pipeline_layout,
            composite_pipeline_layout,
            gi_pipeline_layout,
            gi_composite_pipeline_layout,
            depth_resolve_pipeline_layout,
            depth_copy_pipeline_layout,
            sampler,
            bloom_module,
            bloom_pipelines: None,
            custom_pipelines: HashMap::new(),
            previous_custom_pipelines: HashMap::new(),
            gi_accumulate_module,
            gi_blur_module,
            gi_accumulate_pipeline: None,
            gi_blur_pipeline: None,
            gi_composite_module,
            gi_composite_pipelines: HashMap::new(),
            display_module,
            display_pipelines: HashMap::new(),
            copy_module,
            copy_pipelines: HashMap::new(),
            depth_resolve_module,
            depth_copy_module,
            depth_resolve_pipeline: None,
            depth_copy_pipeline: None,
            gi_frame_buffer,
            bloom_slots: Vec::new(),
            next_bloom_generation: 0,
            gi_slots: Vec::new(),
            next_gi_generation: 0,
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
                gi_params: uniform_buffer_size(device, "phanim gi params", 32),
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

    fn ensure_gi_slot(
        &mut self,
        device: &Device,
        index: usize,
        width: u32,
        height: u32,
        half_resolution: bool,
    ) {
        let scale = if half_resolution { 2 } else { 1 };
        let gw = width.div_ceil(scale).max(1);
        let gh = height.div_ceil(scale).max(1);
        let need = match self.gi_slots.get(index).and_then(Option::as_ref) {
            Some(slot) => slot.width != gw || slot.height != gh,
            None => true,
        };
        if need {
            let mut textures = Vec::with_capacity(3);
            let mut views = Vec::with_capacity(3);
            for (label, _) in [
                ("phanim gi raw", 0),
                ("phanim gi denoise a", 1),
                ("phanim gi denoise b", 2),
            ] {
                let texture = make_gi_target(device, label, gw, gh);
                let view = texture.create_view(&TextureViewDescriptor::default());
                textures.push(texture);
                views.push(view);
            }
            self.next_gi_generation += 1;
            let slot = GiSlot {
                generation: self.next_gi_generation,
                width: gw,
                height: gh,
                _textures: textures,
                views,
            };
            while self.gi_slots.len() <= index {
                self.gi_slots.push(None);
            }
            self.gi_slots[index] = Some(slot);
        }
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

    fn ensure_gi_accumulate_pipeline(&mut self, device: &Device) -> RenderPipeline {
        if let Some(pipeline) = &self.gi_accumulate_pipeline {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.gi_pipeline_layout,
            &self.gi_accumulate_module,
            GI_TARGET_FORMAT,
            1,
            None,
        );
        self.gi_accumulate_pipeline = Some(pipeline.clone());
        pipeline
    }

    fn ensure_gi_blur_pipeline(&mut self, device: &Device) -> RenderPipeline {
        if let Some(pipeline) = &self.gi_blur_pipeline {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.gi_pipeline_layout,
            &self.gi_blur_module,
            GI_TARGET_FORMAT,
            1,
            None,
        );
        self.gi_blur_pipeline = Some(pipeline.clone());
        pipeline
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

    fn copy_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        let key = (samples, format);
        if let Some(pipeline) = self.copy_pipelines.get(&key) {
            return pipeline.clone();
        }
        let module = self.copy_module.clone();
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.single_pipeline_layout,
            &module,
            format,
            samples,
            None,
        );
        self.copy_pipelines.insert(key, pipeline.clone());
        pipeline
    }

    fn masked_composite_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        let key = (samples, format);
        if let Some(pipeline) = self.gi_composite_pipelines.get(&key) {
            return pipeline.clone();
        }
        let module = self.gi_composite_module.clone();
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.gi_composite_pipeline_layout,
            &module,
            format,
            samples,
            Some(depth_stencil_state(PipelineState::GI_COMPOSITE)),
        );
        self.gi_composite_pipelines.insert(key, pipeline.clone());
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
    ) -> Result<(), String> {
        let width = targets.width;
        let height = targets.height;
        // GI and RT denoise both read depth and the frame uniforms, so both
        // need the MSAA depth resolve before the effect chain runs.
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
                EffectDesc::Gi {
                    half_resolution, ..
                } => {
                    self.ensure_gi_slot(device, index, width, height, *half_resolution);
                }
                EffectDesc::Shader { .. }
                | EffectDesc::RtAtrous { .. }
                | EffectDesc::Display { .. }
                | EffectDesc::StraightAlpha => {}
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
                EffectDesc::Gi {
                    kind,
                    radius,
                    intensity,
                    ao_intensity,
                    sample_count,
                    half_resolution,
                    denoise_steps,
                } => {
                    self.record_gi(
                        device,
                        queue,
                        encoder,
                        targets,
                        index,
                        *kind,
                        *radius,
                        *intensity,
                        *ao_intensity,
                        *sample_count,
                        *half_resolution,
                        *denoise_steps,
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
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gi(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        index: usize,
        kind: GiKind,
        radius: f32,
        intensity: f32,
        ao_intensity: f32,
        sample_count: u32,
        half_resolution: bool,
        denoise_steps: u32,
        source_view: &TextureView,
        output_view: &TextureView,
    ) -> Result<(), String> {
        let mode = match kind {
            GiKind::Ssgi => 0.0,
            GiKind::Ssao => 1.0,
        };
        let ao = match kind {
            GiKind::Ssgi => ao_intensity,
            GiKind::Ssao => 0.0,
        };
        let params: [f32; 8] = [
            radius,
            intensity,
            ao,
            mode,
            sample_count as f32,
            denoise_steps as f32,
            if half_resolution { 1.0 } else { 0.0 },
            0.0,
        ];
        queue.write_buffer(
            &self.pass_resources[index].gi_params,
            0,
            bytemuck::cast_slice(&params),
        );
        let copy_pipeline = self.copy_pipeline(device, targets.samples, SCENE_FORMAT);
        let composite_pipeline =
            self.masked_composite_pipeline(device, targets.samples, SCENE_FORMAT);
        let accumulate_pipeline = self.ensure_gi_accumulate_pipeline(device);
        let blur_pipeline = self.ensure_gi_blur_pipeline(device);
        let (slot_generation, slot_views) = {
            let slot = self
                .gi_slots
                .get(index)
                .and_then(Option::as_ref)
                .ok_or("gi slot missing")?;
            (slot.generation, slot.views.clone())
        };
        let depth_view = if targets.samples > 1 {
            self.gi_depth
                .as_ref()
                .ok_or("gi depth target missing")?
                .view
                .clone()
        } else {
            targets.depth_sample_view.clone()
        };

        let needs_bind_groups = match &self.pass_bind_groups[index].gi {
            Some(groups) => {
                groups.targets_generation != targets.generation
                    || groups.slot_generation != slot_generation
                    || groups.denoise_steps != denoise_steps
            }
            None => true,
        };
        if needs_bind_groups {
            let resources = &self.pass_resources[index];
            let make_gi_bg = |label: &str, image: &TextureView| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.gi_layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::TextureView(image),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(&self.sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::TextureView(&depth_view),
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Buffer(BufferBinding {
                                buffer: &resources.gi_params,
                                offset: 0,
                                size: None,
                            }),
                        },
                        BindGroupEntry {
                            binding: 4,
                            resource: BindingResource::Buffer(BufferBinding {
                                buffer: &self.gi_frame_buffer,
                                offset: 0,
                                size: None,
                            }),
                        },
                    ],
                })
            };
            let accumulate = make_gi_bg("phanim gi accumulate bg", source_view);
            let blurs = slot_views
                .iter()
                .map(|view| make_gi_bg("phanim gi blur bg", view))
                .collect();
            let final_view = if denoise_steps == 0 {
                &slot_views[0]
            } else if (denoise_steps - 1).is_multiple_of(2) {
                &slot_views[1]
            } else {
                &slot_views[2]
            };
            let composite = device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim gi composite bg"),
                layout: &self.gi_composite_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(source_view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(final_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(&self.sampler),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer(BufferBinding {
                            buffer: &resources.gi_params,
                            offset: 0,
                            size: None,
                        }),
                    },
                ],
            });
            let copy = device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim gi copy bg"),
                layout: &self.single_layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(source_view),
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
            self.pass_bind_groups[index].gi = Some(GiBindGroups {
                targets_generation: targets.generation,
                slot_generation,
                denoise_steps,
                accumulate,
                blurs,
                composite,
                copy,
            });
        }

        let groups = self.pass_bind_groups[index]
            .gi
            .as_ref()
            .ok_or("gi bind groups missing")?;
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim gi accumulate"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &slot_views[0],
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
            pass.set_pipeline(&accumulate_pipeline);
            pass.set_bind_group(0, &groups.accumulate, &[]);
            pass.draw(0..3, 0..1);
        }
        let mut blur_source = 0usize;
        for step in 0..denoise_steps {
            let destination = if step % 2 == 0 { 1 } else { 2 };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim gi blur"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &slot_views[destination],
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
            pass.set_pipeline(&blur_pipeline);
            pass.set_bind_group(0, &groups.blurs[blur_source], &[]);
            pass.draw(0..3, 0..1);
            blur_source = destination;
        }

        let target_is_msaa = targets.samples > 1;
        let copy_target = if target_is_msaa {
            &targets.color_view
        } else {
            output_view
        };
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim gi copy"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: copy_target,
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
            pass.set_pipeline(&copy_pipeline);
            pass.set_bind_group(0, &groups.copy, &[]);
            pass.draw(0..3, 0..1);
        }
        let resolve_target = if target_is_msaa {
            Some(output_view)
        } else {
            None
        };
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim gi composite"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: copy_target,
                    depth_slice: None,
                    resolve_target,
                    ops: Operations {
                        load: LoadOp::Load,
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
            pass.set_pipeline(&composite_pipeline);
            pass.set_bind_group(0, &groups.composite, &[]);
            pass.draw(0..3, 0..1);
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
            "postprocess/ssgi_accumulate.wgsl",
            "postprocess/ssgi_blur.wgsl",
            "postprocess/ssgi_composite.wgsl",
            "postprocess/rt_atrous.wgsl",
            "postprocess/rt_accumulate.wgsl",
            "postprocess/display.wgsl",
            "postprocess/copy.wgsl",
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
