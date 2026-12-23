//! Post-processing chains recorded into one command encoder.

use std::collections::HashMap;
use std::path::Path;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBinding, BufferDescriptor, BufferUsages, Color, CommandEncoder, Device, Extent3d,
    FilterMode, LoadOp, MipmapFilterMode, Operations, PipelineLayout, PipelineLayoutDescriptor,
    Queue, RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipeline, Sampler, SamplerBindingType, SamplerDescriptor, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StoreOp, Texture, TextureDescriptor,
    TextureDimension, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension,
};

use crate::pipeline::{
    COLOR_FORMAT, FRAME_UNIFORM_SIZE, GI_DEPTH_FORMAT, GI_MASK_BIT, GI_TARGET_FORMAT,
    PipelineState, build_depth_resolve_pipeline, build_postprocess_pipeline_entry,
    build_postprocess_pipeline_with, depth_stencil_state,
};
use crate::renderer::{DrawBatch, record_batches};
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
    },
    /// Internal edge-aware spatial filter for ray-traced PBR output. It is
    /// inserted by the renderer when ray tracing is active, or moved to the
    /// front when the scene supplies one to tune it.
    RtDenoise {
        strength: f32,
        passes: u32,
        radius: u32,
        color_sigma: f32,
        spatial_sigma: f32,
        color_floor: f32,
    },
    /// The variance-guided alternative to `RtDenoise`, chosen by the scene.
    RtAtrous {
        strength: f32,
        levels: u32,
        noise_sigma: f32,
        firefly_clamp: bool,
    },
    /// Internal final pass for HDR frames: tone map PBR pixels and copy the
    /// rest unchanged into the RGBA8 output.
    Display { exposure: f32 },
}

impl EffectDesc {
    pub fn default_rt_denoise() -> Self {
        Self::RtDenoise {
            strength: 1.0,
            passes: 1,
            radius: 2,
            color_sigma: 0.15,
            spatial_sigma: 1.3,
            color_floor: 0.0,
        }
    }

    /// Whether this is one of the ray tracing denoisers.
    pub fn is_rt_denoise(&self) -> bool {
        matches!(self, Self::RtDenoise { .. } | Self::RtAtrous { .. })
    }

    pub fn rt_denoise_active(&self) -> bool {
        match self {
            Self::RtDenoise {
                strength,
                passes,
                radius,
                ..
            } => *strength > 0.0 && *passes > 0 && *radius > 0,
            Self::RtAtrous {
                strength, levels, ..
            } => *strength > 0.0 && *levels > 0,
            _ => false,
        }
    }

    pub fn is_gi(&self) -> bool {
        matches!(self, Self::Gi { .. })
    }

    pub fn is_depth_reader(&self) -> bool {
        self.is_gi() || self.is_rt_denoise()
    }
}

struct BloomSlot {
    generation: u64,
    resolution_scale: u32,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    _bright_texture: Texture,
    bright_view: TextureView,
    _blur_texture: Texture,
    blur_view: TextureView,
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
    blur_params: Buffer,
    composite_params: Buffer,
    gi_params: Buffer,
}

struct BloomBindGroups {
    bright: BindGroup,
    blur: BindGroup,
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

struct RtDenoiseSlot {
    generation: u64,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    _textures: Vec<Texture>,
    views: Vec<TextureView>,
}

struct RtDenoiseBindGroups {
    targets_generation: u64,
    slot_generation: u64,
    /// Denoise bind groups for the scene source and each ping-pong view.
    denoise: Vec<BindGroup>,
    /// Copy bind groups for the scene source and each ping-pong view.
    copy: Vec<BindGroup>,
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
    rt_denoise: Option<RtDenoiseBindGroups>,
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
            rt_denoise: None,
        }
    }
}

pub struct PostProcessCache {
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
    bright_module: ShaderModule,
    blur_module: ShaderModule,
    composite_module: ShaderModule,
    bright_pipelines: HashMap<wgpu::TextureFormat, RenderPipeline>,
    blur_pipelines: HashMap<wgpu::TextureFormat, RenderPipeline>,
    composite_pipelines: HashMap<wgpu::TextureFormat, RenderPipeline>,
    custom_template: String,
    custom_pipelines: HashMap<(String, wgpu::TextureFormat), RenderPipeline>,
    gi_accumulate_module: ShaderModule,
    gi_blur_module: ShaderModule,
    gi_accumulate_pipeline: Option<RenderPipeline>,
    gi_blur_pipeline: Option<RenderPipeline>,
    gi_composite_module: ShaderModule,
    gi_composite_pipelines: HashMap<(u32, wgpu::TextureFormat), RenderPipeline>,
    copy_module: ShaderModule,
    copy_pipelines: HashMap<(u32, wgpu::TextureFormat), RenderPipeline>,
    rt_denoise_module: ShaderModule,
    rt_denoise_pipelines: HashMap<(u32, wgpu::TextureFormat), RenderPipeline>,
    display_module: ShaderModule,
    /// (sample count, tone map vs passthrough).
    display_pipelines: HashMap<(u32, bool), RenderPipeline>,
    depth_resolve_module: ShaderModule,
    depth_copy_module: ShaderModule,
    depth_resolve_pipeline: Option<RenderPipeline>,
    depth_copy_pipeline: Option<RenderPipeline>,
    gi_frame_buffer: Buffer,
    bloom_slots: Vec<Option<BloomSlot>>,
    next_bloom_generation: u64,
    gi_slots: Vec<Option<GiSlot>>,
    next_gi_generation: u64,
    rt_denoise_slots: Vec<Option<RtDenoiseSlot>>,
    next_rt_denoise_generation: u64,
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
        let bright_source = read_shader_file("postprocess/bright.wgsl", shader_dir)?;
        let blur_source = read_shader_file("postprocess/blur.wgsl", shader_dir)?;
        let composite_source = read_shader_file("postprocess/composite.wgsl", shader_dir)?;
        let custom_template = read_shader_file("postprocess/shader_postprocess.wgsl", shader_dir)?;
        let gi_common = read_shader_file("postprocess/gi_common.wgsl", shader_dir)?;
        let gi_accumulate_source = with_gi_common(
            &read_shader_file("postprocess/ssgi_accumulate.wgsl", shader_dir)?,
            &gi_common,
        );
        let gi_blur_source = with_gi_common(
            &read_shader_file("postprocess/ssgi_blur.wgsl", shader_dir)?,
            &gi_common,
        );
        let gi_composite_source = read_shader_file("postprocess/ssgi_composite.wgsl", shader_dir)?;
        let rt_denoise_source = with_gi_common(
            &read_shader_file("postprocess/rt_denoise.wgsl", shader_dir)?,
            &gi_common,
        );
        let rt_atrous_source = with_gi_common(
            &read_shader_file("postprocess/rt_atrous.wgsl", shader_dir)?,
            &gi_common,
        );
        let copy_source = read_shader_file("postprocess/copy.wgsl", shader_dir)?;
        let display_source = read_shader_file("postprocess/display.wgsl", shader_dir)?;
        let depth_resolve_source = read_shader_file("postprocess/depth_resolve.wgsl", shader_dir)?;
        let depth_copy_source = read_shader_file("postprocess/depth_copy.wgsl", shader_dir)?;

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
        let composite_entries = [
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
        let bright_module = module(&bright_source);
        let blur_module = module(&blur_source);
        let composite_module = module(&composite_source);
        let gi_accumulate_module = module(&gi_accumulate_source);
        let gi_blur_module = module(&gi_blur_source);
        let gi_composite_module = module(&gi_composite_source);
        let rt_denoise_module = module(&rt_denoise_source);
        let copy_module = module(&copy_source);
        let display_module = module(&display_source);
        let depth_resolve_module = module(&depth_resolve_source);
        let depth_copy_module = module(&depth_copy_source);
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
            bright_module,
            blur_module,
            composite_module,
            bright_pipelines: HashMap::new(),
            blur_pipelines: HashMap::new(),
            composite_pipelines: HashMap::new(),
            custom_template,
            custom_pipelines: HashMap::new(),
            gi_accumulate_module,
            gi_blur_module,
            gi_accumulate_pipeline: None,
            gi_blur_pipeline: None,
            gi_composite_module,
            gi_composite_pipelines: HashMap::new(),
            rt_denoise_module,
            rt_denoise_pipelines: HashMap::new(),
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
            rt_denoise_slots: Vec::new(),
            next_rt_denoise_generation: 0,
            rt_atrous: AtrousDenoiser::new(device, rt_atrous_source),
            gi_depth: None,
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
        resolution_scale: u32,
        format: wgpu::TextureFormat,
    ) {
        let scale = resolution_scale.max(1);
        let need = match self.bloom_slots.get(index).and_then(Option::as_ref) {
            Some(slot) => {
                slot.resolution_scale != scale
                    || slot.width != width
                    || slot.height != height
                    || slot.format != format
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
                    format,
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
                format,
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

    fn ensure_rt_denoise_slot(
        &mut self,
        device: &Device,
        index: usize,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) {
        let need = match self.rt_denoise_slots.get(index).and_then(Option::as_ref) {
            Some(slot) => slot.width != width || slot.height != height || slot.format != format,
            None => true,
        };
        if need {
            let mut textures = Vec::with_capacity(2);
            let mut views = Vec::with_capacity(2);
            for label in ["phanim rt denoise ping a", "phanim rt denoise ping b"] {
                let texture = device.create_texture(&TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        width: width.max(1),
                        height: height.max(1),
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
                views.push(view);
            }
            self.next_rt_denoise_generation += 1;
            let slot = RtDenoiseSlot {
                generation: self.next_rt_denoise_generation,
                width,
                height,
                format,
                _textures: textures,
                views,
            };
            while self.rt_denoise_slots.len() <= index {
                self.rt_denoise_slots.push(None);
            }
            self.rt_denoise_slots[index] = Some(slot);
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

    fn ensure_bright_pipeline(
        &mut self,
        device: &Device,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        if let Some(pipeline) = self.bright_pipelines.get(&format) {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.single_pipeline_layout,
            &self.bright_module,
            format,
            1,
            None,
        );
        self.bright_pipelines.insert(format, pipeline.clone());
        pipeline
    }

    fn ensure_blur_pipeline(
        &mut self,
        device: &Device,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        if let Some(pipeline) = self.blur_pipelines.get(&format) {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.single_pipeline_layout,
            &self.blur_module,
            format,
            1,
            None,
        );
        self.blur_pipelines.insert(format, pipeline.clone());
        pipeline
    }

    fn ensure_composite_pipeline(
        &mut self,
        device: &Device,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        if let Some(pipeline) = self.composite_pipelines.get(&format) {
            return pipeline.clone();
        }
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.composite_pipeline_layout,
            &self.composite_module,
            format,
            1,
            None,
        );
        self.composite_pipelines.insert(format, pipeline.clone());
        pipeline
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

    fn rt_denoise_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        format: wgpu::TextureFormat,
    ) -> RenderPipeline {
        let key = (samples, format);
        if let Some(pipeline) = self.rt_denoise_pipelines.get(&key) {
            return pipeline.clone();
        }
        let module = self.rt_denoise_module.clone();
        let pipeline = build_postprocess_pipeline_with(
            device,
            &self.gi_pipeline_layout,
            &module,
            format,
            samples,
            Some(depth_stencil_state(PipelineState::GI_COMPOSITE)),
        );
        self.rt_denoise_pipelines.insert(key, pipeline.clone());
        pipeline
    }

    fn display_pipeline(
        &mut self,
        device: &Device,
        samples: u32,
        tone_map: bool,
    ) -> RenderPipeline {
        let key = (samples, tone_map);
        if let Some(pipeline) = self.display_pipelines.get(&key) {
            return pipeline.clone();
        }
        let module = self.display_module.clone();
        let state = if tone_map {
            PipelineState::GI_COMPOSITE
        } else {
            PipelineState::DISPLAY_LEGACY
        };
        let pipeline = build_postprocess_pipeline_entry(
            device,
            &self.single_pipeline_layout,
            &module,
            if tone_map {
                "fs_tone"
            } else {
                "fs_passthrough"
            },
            COLOR_FORMAT,
            samples,
            Some(depth_stencil_state(state)),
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
            .custom_template
            .replace("///// INSERT POSTPROCESS FUNCTIONS HERE /////", helpers)
            .replace("///// INSERT POSTPROCESS COLOR HERE /////", wgsl_code);
        let key = (source.clone(), format);
        if let Some(pipeline) = self.custom_pipelines.get(&key) {
            return Ok(pipeline.clone());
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

    /// Record the post-processing chain into `encoder`. If the chain is empty,
    /// nothing is recorded and the output remains the scene color texture.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        effects: &[EffectDesc],
        frame_uniforms: &[u8],
        overlay_batches: &[DrawBatch],
        frame_bind_group: &BindGroup,
        mut temporal: Option<&mut TemporalHistory>,
    ) -> Result<(), String> {
        if effects.is_empty() {
            return Ok(());
        }
        let width = targets.width;
        let height = targets.height;
        let effect_count = effects.len();
        let format = targets.format;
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
                    self.ensure_bloom_slot(device, index, width, height, *resolution_scale, format);
                }
                EffectDesc::Gi {
                    half_resolution, ..
                } => {
                    self.ensure_gi_slot(device, index, width, height, *half_resolution);
                }
                EffectDesc::Shader { .. }
                | EffectDesc::RtDenoise { .. }
                | EffectDesc::RtAtrous { .. }
                | EffectDesc::Display { .. } => {}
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
                    let bright_pipeline = self.ensure_bright_pipeline(device, format);
                    let blur_pipeline = self.ensure_blur_pipeline(device, format);
                    let composite_pipeline = self.ensure_composite_pipeline(device, format);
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
                    clear_pass(&bright_view, &bright_pipeline, &bloom_bgs.bright);
                    clear_pass(&blur_view, &blur_pipeline, &bloom_bgs.blur);
                    clear_pass(&output_view, &composite_pipeline, &bloom_bgs.composite);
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
                EffectDesc::RtDenoise {
                    strength,
                    passes,
                    radius,
                    color_sigma,
                    spatial_sigma,
                    color_floor,
                } => {
                    self.record_rt_denoise(
                        device,
                        queue,
                        encoder,
                        targets,
                        index,
                        *strength,
                        *passes,
                        *radius,
                        *color_sigma,
                        *spatial_sigma,
                        *color_floor,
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
                EffectDesc::Shader {
                    wgsl_code,
                    helper_functions,
                    params,
                } => {
                    let pipeline =
                        self.custom_pipeline(device, wgsl_code, helper_functions, format)?;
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
                EffectDesc::Display { exposure } => {
                    let tone_pipeline = self.display_pipeline(device, targets.samples, true);
                    let legacy_pipeline = self.display_pipeline(device, targets.samples, false);
                    let resources = &self.pass_resources[index];
                    queue.write_buffer(
                        &resources.params_buffer,
                        0,
                        bytemuck::cast_slice(&[*exposure, 0.0, 0.0, 0.0]),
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
                    let (color_view, resolve_target) = if targets.samples > 1 {
                        (
                            targets
                                .display_msaa_view
                                .as_ref()
                                .ok_or("display MSAA target missing")?,
                            Some(&targets.output_view),
                        )
                    } else {
                        (&targets.output_view, None)
                    };
                    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                        label: Some("phanim display"),
                        color_attachments: &[Some(RenderPassColorAttachment {
                            view: color_view,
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
                    pass.set_bind_group(0, bind_group, &[]);
                    // Non-PBR pixels are already display-referred.
                    pass.set_pipeline(&legacy_pipeline);
                    pass.draw(0..3, 0..1);
                    pass.set_pipeline(&tone_pipeline);
                    pass.draw(0..3, 0..1);
                    // Fixed-in-frame overlays are composited after tone
                    // mapping, in display space, instead of blending against
                    // linear radiance in the HDR scene pass. Their material
                    // pipelines expect the frame bind group at group 0.
                    if !overlay_batches.is_empty() {
                        pass.set_bind_group(0, frame_bind_group, &[]);
                        record_batches(&mut pass, overlay_batches, None);
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rt_denoise(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        index: usize,
        strength: f32,
        passes: u32,
        radius: u32,
        color_sigma: f32,
        spatial_sigma: f32,
        color_floor: f32,
        source_view: &TextureView,
        output_view: &TextureView,
    ) -> Result<(), String> {
        let passes = passes.clamp(1, 4) as usize;
        let params: [f32; 8] = [
            strength.clamp(0.0, 1.0),
            color_sigma.clamp(0.005, 2.0),
            spatial_sigma.clamp(0.25, 8.0),
            color_floor.clamp(0.0, 1.0),
            radius.clamp(1, 4) as f32,
            0.0,
            0.0,
            0.0,
        ];
        queue.write_buffer(
            &self.pass_resources[index].gi_params,
            0,
            bytemuck::cast_slice(&params),
        );
        queue.write_buffer(
            &self.pass_resources[index].params_buffer,
            0,
            bytemuck::cast_slice(&[0.0f32; 4]),
        );
        let pipeline = self.rt_denoise_pipeline(device, targets.samples, targets.format);
        let copy_pipeline = self.copy_pipeline(device, targets.samples, targets.format);
        let depth_view = self
            .gi_depth
            .as_ref()
            .ok_or("rt denoise depth target missing")?
            .view
            .clone();
        let (slot_generation, slot_views) = if passes > 1 {
            self.ensure_rt_denoise_slot(
                device,
                index,
                targets.width,
                targets.height,
                targets.format,
            );
            let slot = self.rt_denoise_slots[index]
                .as_ref()
                .ok_or("rt denoise slot missing")?;
            (slot.generation, slot.views.clone())
        } else {
            (0, Vec::new())
        };
        let needs_bind_groups = match &self.pass_bind_groups[index].rt_denoise {
            Some(groups) => {
                groups.targets_generation != targets.generation
                    || groups.slot_generation != slot_generation
                    || groups.denoise.len() != 1 + slot_views.len()
            }
            None => true,
        };
        if needs_bind_groups {
            let resources = &self.pass_resources[index];
            let make_denoise = |label: &str, view: &TextureView| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.gi_layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::TextureView(view),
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
            let make_copy = |label: &str, view: &TextureView| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some(label),
                    layout: &self.single_layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::TextureView(view),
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
                })
            };
            let mut denoise = vec![make_denoise("phanim rt denoise source bg", source_view)];
            let mut copy = vec![make_copy("phanim rt denoise source copy bg", source_view)];
            for (slot_index, view) in slot_views.iter().enumerate() {
                denoise.push(make_denoise(
                    &format!("phanim rt denoise ping {slot_index} bg"),
                    view,
                ));
                copy.push(make_copy(
                    &format!("phanim rt denoise ping {slot_index} copy bg"),
                    view,
                ));
            }
            self.pass_bind_groups[index].rt_denoise = Some(RtDenoiseBindGroups {
                targets_generation: targets.generation,
                slot_generation,
                denoise,
                copy,
            });
        }
        let groups = self.pass_bind_groups[index]
            .rt_denoise
            .as_ref()
            .ok_or("rt denoise bind groups missing")?;
        let target_is_msaa = targets.samples > 1;
        for pass_index in 0..passes {
            let is_last = pass_index + 1 == passes;
            let bg_index = if pass_index == 0 {
                0
            } else {
                1 + (pass_index - 1) % 2
            };
            let pass_target = if is_last {
                output_view
            } else {
                &slot_views[pass_index % 2]
            };
            let (copy_target, resolve_target) = if target_is_msaa {
                (&targets.color_view, Some(pass_target))
            } else {
                (pass_target, None)
            };
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("phanim rt denoise copy"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: copy_target,
                        depth_slice: None,
                        resolve_target,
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
                pass.set_bind_group(0, &groups.copy[bg_index], &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("phanim rt denoise"),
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
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &groups.denoise[bg_index], &[]);
                pass.draw(0..3, 0..1);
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
        let copy_pipeline = self.copy_pipeline(device, targets.samples, targets.format);
        let composite_pipeline =
            self.masked_composite_pipeline(device, targets.samples, targets.format);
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
            "postprocess/bright.wgsl",
            "postprocess/blur.wgsl",
            "postprocess/composite.wgsl",
            "postprocess/shader_postprocess.wgsl",
            "postprocess/ssgi_accumulate.wgsl",
            "postprocess/ssgi_blur.wgsl",
            "postprocess/ssgi_composite.wgsl",
            "postprocess/rt_denoise.wgsl",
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
}
