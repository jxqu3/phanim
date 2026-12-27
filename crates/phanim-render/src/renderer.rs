//! The engine renderer: display list, shared buffers, render bundles,
//! targets, post-processing and readback.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBinding, BufferBindingType, BufferDescriptor, BufferUsages, Color,
    CommandEncoderDescriptor, CompareFunction, DynamicOffset, Extent3d, FilterMode, IndexFormat,
    LoadOp, MipmapFilterMode, Operations, RenderBundle, RenderBundleDepthStencil,
    RenderBundleDescriptor, RenderBundleEncoder, RenderBundleEncoderDescriptor, RenderPass,
    RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    RenderPipeline, Sampler, SamplerDescriptor, ShaderStages, StoreOp, Texture, TextureDescriptor,
    TextureDimension, TextureUsages, TextureView, TextureViewDescriptor,
};

use crate::acceleration::{
    AccelerationBudget, AccelerationStats, AccelerationStructures, RT_TEXTURE_SLOTS, RtTextureSlot,
    SurfaceSource,
};
use crate::brdf_table::BrdfTable;
use crate::environment::{Environment, EnvironmentInput};
use crate::material::{DrawingKind, Material, MaterialDesc, ShaderCaches, make_ray_tracing_layout};
use crate::pipeline::{
    DEPTH_STENCIL_FORMAT, FRAME_UNIFORM_SIZE, GI_MASK_BIT, PipelineState, SCENE_FORMAT,
    SHADOW_DEPTH_FORMAT,
};
use crate::postprocess::{EffectDesc, PostProcessCache};
use crate::readback::{ReadbackRing, ReadbackScratch, padded_row, read_output_rgba};
use crate::resources::{ResourceStore, RtAtlas, TextureKind, TextureUpload};
use crate::screen_gi::{ScreenGi, ScreenGiInput};
use crate::shadow_mips::{ShadowMips, create_nearest_depths, level_view};
use crate::shared_buffer::SharedBuffer;
use crate::surface::{SurfaceOrder, order_surface};
use crate::targets::{RenderTargets, TargetLayout};
use crate::temporal::{DrawHistory, TemporalDraw, TemporalHistory};
use crate::timing::GpuTimer;
use crate::voxels::{VoxelInput, Voxels};
use phanim_core::transform::{IDENTITY, Model};

const FRAMES_BEFORE_BUNDLING: u32 = 2;
const DEFAULT_UNIFORM_BLOCKS: u64 = 256;
const DEFAULT_RECORDS: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BufferKey {
    Uniform(u32),
    Data(u32),
}

fn rt_texture_slot_index(name: &str) -> Option<usize> {
    match name {
        "BaseColorTexture" => Some(0),
        "MetallicRoughnessTexture" => Some(1),
        "NormalTexture" => Some(2),
        "EmissiveTexture" => Some(3),
        "OcclusionTexture" => Some(4),
        _ => None,
    }
}

fn rt_wrap_mode(token: &str) -> f32 {
    match token.trim() {
        "repeat" => 1.0,
        "mirror" => 2.0,
        _ => 0.0,
    }
}

fn rt_wrap_modes(wrap: &str) -> (f32, f32) {
    match wrap.split_once(',') {
        Some((wrap_u, wrap_v)) => (rt_wrap_mode(wrap_u), rt_wrap_mode(wrap_v)),
        None => (rt_wrap_mode(wrap), rt_wrap_mode(wrap)),
    }
}

pub struct TextureInput<'a> {
    pub key: &'a str,
    pub kind: TextureKind,
    pub version: u64,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub pixels: Option<&'a [u8]>,
}

impl TextureInput<'_> {
    fn upload(&self, mips: bool) -> TextureUpload {
        TextureUpload {
            key: self.key.to_string(),
            kind: self.kind,
            version: self.version,
            width: self.width,
            height: self.height,
            layers: self.layers,
            mips: mips && self.kind == TextureKind::default(),
        }
    }
}

pub struct DrawInput<'a> {
    pub id: u64,
    pub material_key: &'a str,
    pub data: Option<&'a [u8]>,
    pub data_version: u64,
    pub uniforms: Option<&'a [u8]>,
    pub uniform_version: u64,
    pub depth_test: bool,
    pub stroke_behind: bool,
    pub fill_group: Option<u64>,
    pub sort_to_camera: bool,
    pub z_index: f64,
    pub texture_filter: &'a str,
    pub texture_wrap: &'a str,
    pub textures: Vec<TextureInput<'a>>,
    /// Whether this drawing asked for hardware ray tracing (a ray-tracing
    /// `PBRGroup` on supported hardware).
    pub ray_tracing: bool,
}

/// How many shadow maps there are, one for each `PBR_LIGHTS` of pbr.wgsl.
pub const SHADOW_LAYERS: usize = 3;

pub struct ShadowLight<'a> {
    /// Which layer of the shadow map is this light's.
    pub layer: usize,
    /// The frame uniforms with the light's own `shadow_view_proj`.
    pub frame_uniforms: &'a [u8],
    /// Hash of that matrix and of `soft`. The layer is not drawn again while
    /// this and the shadow draws are unchanged.
    pub key: u64,
    /// Whether the light has a radius, so that its shadows read the smaller levels.
    pub soft: bool,
}

pub struct FrameInput<'a> {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// Linear light, multiplied by the alpha that follows it.
    pub background: [f32; 4],
    pub frame_uniforms: &'a [u8],
    /// The block of `lighting_uniforms.wgsl`, which Python lays out.
    pub lighting_uniforms: &'a [u8],
    /// The sky that lights PBR surfaces, if any.
    pub environment: Option<EnvironmentInput<'a>>,
    pub effects: Vec<EffectDesc>,
    pub draws: Vec<DrawInput<'a>>,
    pub bundle: bool,
    pub together: bool,
    /// The lights that cast shadows. No light of a frame is listed twice.
    pub shadow_lights: Vec<ShadowLight<'a>>,
    pub shadow_resolution: u32,
    /// What to find out on the screen before the scene is drawn, if anything.
    pub screen_gi: Option<ScreenGiInput>,
    /// The volume in which light bounces, if any. It needs `screen_gi` too.
    pub voxels: Option<VoxelInput<'a>>,
    /// The tone curve, a `TONE_MAPPING_*` constant of tonemap.wgsl.
    pub tone_mapping: u32,
    /// What light is multiplied by before the tone curve.
    pub exposure: f32,
    /// Asks for motion data and frame history, see `temporal.rs`. A changed
    /// value drops the history, as after a timeline seek.
    pub history_epoch: Option<u64>,
}

struct DrawState {
    material_key: String,
    data: Vec<u8>,
    /// The records of the last frame, and what is known of it, for the
    /// temporal pass. Kept up only on frames with a history.
    previous_data: Vec<u8>,
    previous_model: Model,
    history: DrawHistory,
    data_version: u64,
    data_version_seen: u64,
    uniforms: Vec<u8>,
    uniform_version: u64,
    uniform_version_seen: u64,
    uniform_offset: u64,
    data_offset: u64,
    data_repeats: usize,
    records: usize,
    depth_test: bool,
    stroke_behind: bool,
    fill_group: Option<u64>,
    has_fill: bool,
    sort_to_camera: bool,
    repeats_uniforms: bool,
    invalidated: bool,
    surface_order: SurfaceOrder,
    ordered: bool,
    order_count: u32,
    texture_keys: Vec<String>,
    texture_versions: Vec<u64>,
    texture_signature: String,
    own_bind_group: Option<BindGroup>,
}

impl DrawState {
    fn new(input: &DrawInput) -> Self {
        Self {
            material_key: input.material_key.to_string(),
            data: Vec::new(),
            previous_data: Vec::new(),
            previous_model: IDENTITY,
            history: DrawHistory::None,
            data_version: input.data_version,
            data_version_seen: 0,
            uniforms: Vec::new(),
            uniform_version: input.uniform_version,
            uniform_version_seen: 0,
            uniform_offset: u64::MAX,
            data_offset: u64::MAX,
            data_repeats: 0,
            records: 0,
            depth_test: false,
            stroke_behind: false,
            fill_group: None,
            has_fill: false,
            sort_to_camera: false,
            repeats_uniforms: false,
            invalidated: true,
            surface_order: SurfaceOrder::new(),
            ordered: false,
            order_count: 0,
            texture_keys: Vec::new(),
            texture_versions: Vec::new(),
            texture_signature: String::new(),
            own_bind_group: None,
        }
    }

    fn is_fixed_in_frame(&self, material: &Material) -> bool {
        material
            .uniform_layout
            .field("is_fixed_in_frame")
            .and_then(|field| self.uniforms.get(field.offset..field.offset + 4))
            .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5)
    }
}

struct BundlingState {
    allowed: bool,
    bundle: Option<RenderBundle>,
    settled: u32,
    stale: bool,
    /// Whether the cached bundle was recorded for a frame with GI effects.
    gi_active: bool,
}

impl BundlingState {
    fn new(allowed: bool) -> Self {
        Self {
            allowed,
            bundle: None,
            settled: 0,
            stale: true,
            gi_active: false,
        }
    }

    fn invalidate(&mut self) {
        self.stale = true;
    }
}

struct DrawBatch {
    uniform_bg: BindGroup,
    uniform_offset: DynamicOffset,
    resource_bg: BindGroup,
    data_offset: DynamicOffset,
    passes: Vec<PassDraw>,
    ray_tracing: bool,
}

struct PassDraw {
    pipeline: RenderPipeline,
    vertices: u32,
    indexed: Option<(Buffer, u32)>,
    stencil_reference: u32,
}

/// A surface in one of the passes ahead of the scene, the shadow maps and the prepass.
struct SurfaceDraw {
    pipeline: RenderPipeline,
    uniform_bg: BindGroup,
    uniform_offset: DynamicOffset,
    resource_bg: BindGroup,
    data_offset: DynamicOffset,
    vertices: u32,
}

/// One light's part of the shadow map, and what it is drawn with.
struct ShadowLayer {
    view: TextureView,
    /// What the smaller levels are drawn with, made when a light needs them.
    level_passes: Option<Vec<(TextureView, BindGroup)>>,
    frame_buffer: Buffer,
    bind_group: BindGroup,
    signature: u64,
}

fn create_frame_buffer(device: &wgpu::Device) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("phanim frame uniforms"),
        size: FRAME_UNIFORM_SIZE as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// The bind group of passes that read no more of the frame than its uniforms.
fn create_shadow_frame_bind_group(
    device: &wgpu::Device,
    layout: &BindGroupLayout,
    frame_buffer: &Buffer,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("phanim shadow frame bind group"),
        layout,
        entries: &[BindGroupEntry {
            binding: 0,
            resource: frame_buffer.as_entire_binding(),
        }],
    })
}

/// The map of all lights, and a view of the whole of it.
fn create_shadow_target(device: &wgpu::Device, size: u32) -> (Texture, TextureView) {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("phanim shadow map"),
        size: Extent3d {
            width: size.max(1),
            height: size.max(1),
            depth_or_array_layers: SHADOW_LAYERS as u32,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: SHADOW_DEPTH_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = texture.create_view(&TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    (texture, view)
}

fn create_lighting_buffer(device: &wgpu::Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("phanim lighting uniforms"),
        size,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[allow(clippy::too_many_arguments)]
fn create_frame_bind_group(
    device: &wgpu::Device,
    layout: &BindGroupLayout,
    frame_buffer: &Buffer,
    shadow_samplers: &[Sampler; 2],
    shadow_view: &TextureView,
    shadow_nearest: &Texture,
    brdf_table: &BrdfTable,
    lighting_buffer: &Buffer,
    environment: &Environment,
    screen_gi: &ScreenGi,
    voxels: &Voxels,
) -> BindGroup {
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("phanim frame bind group"),
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: frame_buffer,
                    offset: 0,
                    size: None,
                }),
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(&shadow_samplers[0]),
            },
            BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(shadow_view),
            },
            BindGroupEntry {
                binding: 3,
                resource: BindingResource::TextureView(&brdf_table.view),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::Sampler(&brdf_table.sampler),
            },
            BindGroupEntry {
                binding: 5,
                resource: lighting_buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 6,
                resource: environment.diffuse.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 7,
                resource: BindingResource::TextureView(&environment.view),
            },
            BindGroupEntry {
                binding: 8,
                resource: BindingResource::Sampler(&shadow_samplers[1]),
            },
            BindGroupEntry {
                binding: 9,
                resource: BindingResource::TextureView(&shadow_nearest.create_view(
                    &TextureViewDescriptor {
                        dimension: Some(wgpu::TextureViewDimension::D2Array),
                        ..Default::default()
                    },
                )),
            },
            BindGroupEntry {
                binding: 10,
                resource: BindingResource::TextureView(screen_gi.visibility()),
            },
            BindGroupEntry {
                binding: 11,
                resource: BindingResource::TextureView(screen_gi.normals()),
            },
            BindGroupEntry {
                binding: 12,
                resource: BindingResource::TextureView(voxels.bounced()),
            },
        ],
    })
}

pub(crate) trait Recorder {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline);
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]);
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat);
    fn set_stencil_reference(&mut self, reference: u32);
    fn draw(&mut self, vertices: u32);
    fn draw_indexed(&mut self, indices: u32);
}

impl Recorder for RenderPass<'_> {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        RenderPass::set_pipeline(self, pipeline);
    }
    fn set_stencil_reference(&mut self, reference: u32) {
        RenderPass::set_stencil_reference(self, reference);
    }
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]) {
        RenderPass::set_bind_group(self, index, bind_group, offsets);
    }
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat) {
        RenderPass::set_index_buffer(self, buffer.slice(..), format);
    }
    fn draw(&mut self, vertices: u32) {
        RenderPass::draw(self, 0..vertices, 0..1);
    }
    fn draw_indexed(&mut self, indices: u32) {
        RenderPass::draw_indexed(self, 0..indices, 0, 0..1);
    }
}

impl Recorder for RenderBundleEncoder<'_> {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        RenderBundleEncoder::set_pipeline(self, pipeline);
    }
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]) {
        RenderBundleEncoder::set_bind_group(self, index, bind_group, offsets);
    }
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat) {
        RenderBundleEncoder::set_index_buffer(self, buffer.slice(..), format);
    }
    fn set_stencil_reference(&mut self, _reference: u32) {
        // Bundle pipelines take the stencil reference from the pass that executes them.
    }
    fn draw(&mut self, vertices: u32) {
        RenderBundleEncoder::draw(self, 0..vertices, 0..1);
    }
    fn draw_indexed(&mut self, indices: u32) {
        RenderBundleEncoder::draw_indexed(self, 0..indices, 0, 0..1);
    }
}

pub struct Renderer {
    /// Kept alive for the device's lifetime. Empty when the renderer shares a
    /// window's device: the device handle keeps the adapter and instance alive.
    _instance: Option<wgpu::Instance>,
    _adapter: Option<wgpu::Adapter>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    shader_dir: PathBuf,
    frame_layout: BindGroupLayout,
    shadow_frame_layout: BindGroupLayout,
    frame_buffer: Buffer,
    frame_bind_group: BindGroup,
    shadow_frame_bind_group: BindGroup,
    frame_uniforms: Vec<u8>,
    brdf_table: BrdfTable,
    lighting_buffer: Buffer,
    lighting_uniforms: Vec<u8>,
    environment: Environment,
    /// Comparing one texel of the shadow map, and four with a blend.
    shadow_samplers: [Sampler; 2],
    /// The nearest depths of areas of the shadow map, for soft shadows.
    shadow_nearest: Texture,
    /// Built with the first soft shadow.
    shadow_mips: Option<ShadowMips>,
    shadow_view: TextureView,
    shadow_size: u32,
    shadow_layers: [ShadowLayer; SHADOW_LAYERS],
    shadow_batches: Vec<SurfaceDraw>,
    screen_gi: ScreenGi,
    voxels: Voxels,
    /// What Python has yet to tell the user, see `take_warnings`.
    warnings: Vec<String>,
    mobject_layout: BindGroupLayout,
    ray_tracing_layout: Option<BindGroupLayout>,
    ray_tracing_bind_group: Option<BindGroup>,
    rt_atlas: RtAtlas,
    rt_atlas_sampler: Sampler,
    _rt_dummy_texture: Texture,
    rt_dummy_view: TextureView,
    shared_resource_layout: BindGroupLayout,
    caches: ShaderCaches,
    materials: HashMap<String, Material>,
    shared_buffers: HashMap<BufferKey, SharedBuffer>,
    resources: ResourceStore,
    targets: RenderTargets,
    post: PostProcessCache,
    draws: HashMap<u64, DrawState>,
    ordered_ids: Vec<u64>,
    previous_order: Vec<u64>,
    runs: Vec<Vec<usize>>,
    run_lengths: Vec<usize>,
    bundling: BundlingState,
    samples: u32,
    ray_tracing_supported: bool,
    acceleration: Option<AccelerationStructures>,
    /// Present only while frames ask for a history.
    temporal: Option<TemporalHistory>,
    /// Present only while GPU timing is switched on.
    timer: Option<GpuTimer>,
    rebinds: u64,
    readback_rings: HashMap<u64, ReadbackRing>,
    next_ring: u64,
    readback_scratch: ReadbackScratch,
}

impl Renderer {
    pub fn new(shader_dir: PathBuf, bundle: bool) -> Result<Self, String> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let (_, device, queue) = crate::device::open_device(&instance, None)?;
        Self::with_device(shader_dir, bundle, device, queue)
    }

    /// Build a renderer on an existing device, for a window whose presenter
    /// owns one. Capabilities are read from the device itself, so sharing a
    /// device which did not request ray queries reports them as unavailable.
    pub fn with_device(
        shader_dir: PathBuf,
        bundle: bool,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Result<Self, String> {
        let ray_tracing_supported = device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

        let lighting_block = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let frame_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim frame layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX_FRAGMENT,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                lighting_block(5),
                lighting_block(6),
                BindGroupLayoutEntry {
                    binding: 7,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 8,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 9,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 10,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 11,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 12,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let frame_buffer = create_frame_buffer(&device);
        let shadow_samplers = [FilterMode::Nearest, FilterMode::Linear].map(|filter| {
            device.create_sampler(&SamplerDescriptor {
                label: Some("phanim shadow sampler"),
                address_mode_u: AddressMode::ClampToEdge,
                address_mode_v: AddressMode::ClampToEdge,
                address_mode_w: AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: MipmapFilterMode::Nearest,
                lod_min_clamp: 0.0,
                lod_max_clamp: 32.0,
                compare: Some(CompareFunction::LessEqual),
                anisotropy_clamp: 1,
                border_color: None,
            })
        });
        let shadow_frame_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim shadow frame layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shadow_frame_bind_group =
            create_shadow_frame_bind_group(&device, &shadow_frame_layout, &frame_buffer);
        let (shadow_texture, shadow_view) = create_shadow_target(&device, 1);
        let shadow_nearest = create_nearest_depths(&device, 1);
        let shadow_layers = std::array::from_fn(|layer| {
            let frame_buffer = create_frame_buffer(&device);
            ShadowLayer {
                view: level_view(&shadow_texture, layer, 0),
                level_passes: None,
                bind_group: create_shadow_frame_bind_group(
                    &device,
                    &shadow_frame_layout,
                    &frame_buffer,
                ),
                frame_buffer,
                signature: u64::MAX,
            }
        });
        let brdf_table = BrdfTable::new(&device, &queue, &shader_dir)?;
        let environment = Environment::new(&device, &shader_dir)?;
        let screen_gi = ScreenGi::new(&device);
        let voxels = Voxels::new(&device);
        // Takes its real size with the first frame
        let lighting_buffer = create_lighting_buffer(&device, 16);
        let frame_bind_group = create_frame_bind_group(
            &device,
            &frame_layout,
            &frame_buffer,
            &shadow_samplers,
            &shadow_view,
            &shadow_nearest,
            &brdf_table,
            &lighting_buffer,
            &environment,
            &screen_gi,
            &voxels,
        );
        let mobject_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim mobject layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let shared_resource_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim shared resource layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let ray_tracing_layout = ray_tracing_supported.then(|| make_ray_tracing_layout(&device));
        let rt_atlas_sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim rt atlas sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            address_mode_w: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Nearest,
            lod_min_clamp: 0.0,
            lod_max_clamp: 0.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        let rt_dummy_texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim rt dummy texture"),
            size: Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &rt_dummy_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: Some(1),
            },
            Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let rt_dummy_view = rt_dummy_texture.create_view(&TextureViewDescriptor {
            label: Some("phanim rt dummy view"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let targets = RenderTargets::empty(&device);
        let post = PostProcessCache::new(&device, &shader_dir)?;
        Ok(Self {
            _instance: None,
            _adapter: None,
            device,
            queue,
            shader_dir,
            frame_layout,
            shadow_frame_layout,
            frame_buffer,
            frame_bind_group,
            shadow_frame_bind_group,
            frame_uniforms: vec![0u8; FRAME_UNIFORM_SIZE],
            brdf_table,
            lighting_buffer,
            lighting_uniforms: Vec::new(),
            environment,
            shadow_samplers,
            shadow_nearest,
            shadow_mips: None,
            shadow_view,
            shadow_size: 1,
            shadow_layers,
            shadow_batches: Vec::new(),
            screen_gi,
            voxels,
            warnings: Vec::new(),
            mobject_layout,
            ray_tracing_layout,
            ray_tracing_bind_group: None,
            rt_atlas: RtAtlas::new(),
            rt_atlas_sampler,
            _rt_dummy_texture: rt_dummy_texture,
            rt_dummy_view,
            shared_resource_layout,
            caches: ShaderCaches::new(),
            materials: HashMap::new(),
            shared_buffers: HashMap::new(),
            resources: ResourceStore::new(),
            targets,
            post,
            draws: HashMap::new(),
            ordered_ids: Vec::new(),
            previous_order: Vec::new(),
            runs: Vec::new(),
            run_lengths: Vec::new(),
            bundling: BundlingState::new(bundle),
            samples: 1,
            ray_tracing_supported,
            acceleration: ray_tracing_supported
                .then(|| AccelerationStructures::new(AccelerationBudget::default())),
            temporal: None,
            timer: None,
            rebinds: 0,
            readback_rings: HashMap::new(),
            next_ring: 1,
            readback_scratch: ReadbackScratch::new(),
        })
    }

    pub fn new_generation(&mut self) -> Result<(), String> {
        self.caches.new_generation();
        // Material keys are regenerated by the Python bridge after a reload, so
        // keeping the old entries would leak their pipelines and shader modules.
        self.materials.clear();
        self.draws.clear();
        self.bundling.invalidate();
        self.forget_shadows();
        self.shadow_mips = None;
        self.ray_tracing_bind_group = None;
        self.temporal = None;
        if let Some(acceleration) = &mut self.acceleration {
            acceleration.clear();
        }
        self.environment.reload(&self.shader_dir)?;
        self.screen_gi.reload(&self.shader_dir)?;
        self.voxels.reload(&self.shader_dir)?;
        self.post.reload(&self.device, &self.shader_dir)?;
        self.brdf_table
            .reload(&self.device, &self.queue, &self.shader_dir)
    }

    /// Whether this renderer's device has hardware ray queries enabled.
    pub fn ray_tracing_supported(&self) -> bool {
        self.ray_tracing_supported
    }

    /// The name of the GPU this renderer draws with.
    pub fn adapter_name(&self) -> String {
        self.device.adapter_info().name
    }

    /// Time the GPU sections of each following frame. Returns whether timing is
    /// on, which it cannot be without the device's timestamp features.
    pub fn set_gpu_timing(&mut self, enabled: bool) -> bool {
        let supported = self
            .device
            .features()
            .contains(crate::timing::TIMING_FEATURES);
        if !(enabled && supported) {
            self.timer = None;
        } else if self.timer.is_none() {
            self.timer = Some(GpuTimer::new(&self.device));
        }
        self.timer.is_some()
    }

    /// Wait for the last frame and return `(section, milliseconds)` pairs:
    /// `accel`, `shadow`, `sky` (on frames that draw it again), `voxels` (on frames that
    /// fill them again), `prepass` and `ao` (on frames with ambient occlusion), `cones` (on
    /// frames with voxels), `scene`, `temporal`
    /// (on frames with a history) and `post` (which holds the RT denoise).
    /// Empty while timing is off.
    pub fn gpu_timings(&self) -> Result<Vec<(&'static str, f64)>, String> {
        match &self.timer {
            Some(timer) => timer.read(&self.device, self.queue.get_timestamp_period()),
            None => Ok(Vec::new()),
        }
    }

    /// Acceleration structure counts from the last frame, or `None` when the
    /// device has no ray-query support.
    pub fn acceleration_stats(&self) -> Option<AccelerationStats> {
        self.acceleration
            .as_ref()
            .map(AccelerationStructures::stats)
    }

    pub fn drop_images(&mut self) {
        self.resources.clear();
        self.rt_atlas = RtAtlas::new();
        self.bundling.invalidate();
        for state in self.draws.values_mut() {
            state.texture_signature.clear();
            state.texture_keys.clear();
            state.texture_versions.clear();
            state.own_bind_group = None;
            state.invalidated = true;
        }
    }

    pub fn register_material(&mut self, desc: MaterialDesc) -> Result<(), String> {
        let key = desc.key.clone();
        let material = Material::build(
            &self.device,
            desc,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_layout,
            &self.mobject_layout,
            self.ray_tracing_layout.as_ref(),
        )?;
        self.materials.insert(key, material);
        self.bundling.invalidate();
        for state in self.draws.values_mut() {
            state.invalidated = true;
            state.texture_signature.clear();
        }
        Ok(())
    }

    fn ensure_buffer(&mut self, key: BufferKey) -> Result<(), String> {
        if self.shared_buffers.contains_key(&key) {
            return Ok(());
        }
        let (layout, usage, alignment, capacity) = match key {
            BufferKey::Uniform(size) => (
                self.mobject_layout.clone(),
                BufferUsages::UNIFORM,
                self.device.limits().min_uniform_buffer_offset_alignment as u64,
                DEFAULT_UNIFORM_BLOCKS * size as u64,
            ),
            BufferKey::Data(size) => (
                self.shared_resource_layout.clone(),
                BufferUsages::STORAGE,
                self.device.limits().min_storage_buffer_offset_alignment as u64,
                DEFAULT_RECORDS * size as u64,
            ),
        };
        self.shared_buffers.insert(
            key,
            SharedBuffer::new(layout, usage, alignment.max(1), capacity.max(1)),
        );
        Ok(())
    }

    /// Draw every shadow map again in the next frame that reads it.
    fn forget_shadows(&mut self) {
        for layer in &mut self.shadow_layers {
            layer.signature = u64::MAX;
        }
    }

    fn ensure_shadow_target(&mut self, shadows: bool, resolution: u32) -> Result<(), String> {
        // Never ask the device for a texture larger than it supports.
        let limit = self.device.limits().max_texture_dimension_2d;
        let desired = if shadows {
            resolution.clamp(1, limit)
        } else {
            1
        };
        if desired == self.shadow_size {
            return Ok(());
        }
        let (texture, view) = create_shadow_target(&self.device, desired);
        for (index, layer) in self.shadow_layers.iter_mut().enumerate() {
            layer.view = level_view(&texture, index, 0);
            layer.level_passes = None;
        }
        self.shadow_nearest = create_nearest_depths(&self.device, desired);
        self.shadow_view = view;
        self.shadow_size = desired;
        // The texture is new and empty, so whatever it held before is gone:
        // force the next shadow pass to redraw it, even if the light and the
        // casters are unchanged (for example when shadows are turned off and on
        // again).
        self.forget_shadows();
        self.rebind_frame();
        Ok(())
    }

    /// Bind what every shader reads again, after one of its textures or buffers was replaced.
    fn rebind_frame(&mut self) {
        self.frame_bind_group = create_frame_bind_group(
            &self.device,
            &self.frame_layout,
            &self.frame_buffer,
            &self.shadow_samplers,
            &self.shadow_view,
            &self.shadow_nearest,
            &self.brdf_table,
            &self.lighting_buffer,
            &self.environment,
            &self.screen_gi,
            &self.voxels,
        );
        self.voxels.frame_bind_group = None;
        self.bundling.invalidate();
    }

    fn write_lighting_uniforms(&mut self, uniforms: &[u8]) {
        if self.lighting_uniforms == uniforms {
            return;
        }
        if self.lighting_buffer.size() != uniforms.len() as u64 {
            self.lighting_buffer = create_lighting_buffer(&self.device, uniforms.len() as u64);
            self.rebind_frame();
        }
        self.lighting_uniforms = uniforms.to_vec();
        self.queue.write_buffer(&self.lighting_buffer, 0, uniforms);
    }

    pub fn render_frame(&mut self, frame: &FrameInput) -> Result<Vec<String>, String> {
        if frame.frame_uniforms.len() != FRAME_UNIFORM_SIZE {
            return Err(format!(
                "frame uniforms have {} bytes, expected {FRAME_UNIFORM_SIZE}",
                frame.frame_uniforms.len()
            ));
        }
        for light in &frame.shadow_lights {
            if light.layer >= SHADOW_LAYERS || light.frame_uniforms.len() != FRAME_UNIFORM_SIZE {
                return Err("the view of a shadow map does not fit the renderer".to_string());
            }
        }
        if let Some(input) = &frame.voxels {
            input.check()?;
        }
        self.ensure_shadow_target(!frame.shadow_lights.is_empty(), frame.shadow_resolution)?;
        let width = frame.width.max(1);
        let height = frame.height.max(1);
        let samples = frame.samples.max(1);
        // Ray-traced frames get an internal edge-aware denoise chain before
        // user post-processing. An explicit RTDenoise in the effect list
        // configures it and is moved to the front; without one the defaults
        // are inserted. A disabled denoise leaves the raw ray-traced output,
        // and non-RT frames keep their exact effect chain and output.
        let ray_tracing_active = frame.draws.iter().any(|input| {
            self.materials
                .get(input.material_key)
                .is_some_and(|material| material.desc.ray_tracing)
        });
        let explicit_denoise = frame
            .effects
            .iter()
            .find(|effect| effect.is_rt_denoise())
            .cloned();
        let mut effects: Vec<EffectDesc> = if ray_tracing_active {
            let selected = explicit_denoise.unwrap_or_else(EffectDesc::default_rt_denoise);
            let mut combined = Vec::with_capacity(frame.effects.len() + 2);
            if selected.rt_denoise_active() {
                combined.push(selected);
            }
            combined.extend(
                frame
                    .effects
                    .iter()
                    .filter(|effect| !effect.is_rt_denoise())
                    .cloned(),
            );
            combined
        } else {
            frame
                .effects
                .iter()
                .filter(|effect| !effect.is_rt_denoise())
                .cloned()
                .collect()
        };
        let transparent = frame.background[3] < 1.0;
        let picture_effects: Vec<EffectDesc> = effects
            .extract_if(.., |effect| effect.follows_curve())
            .collect();
        let curve = effects.len();
        effects.push(EffectDesc::Display {
            tone_mapping: frame.tone_mapping,
            exposure: frame.exposure,
            transparent,
        });
        if transparent {
            effects.push(EffectDesc::StraightAlpha);
        }
        effects.extend(picture_effects);
        // The à-trous denoiser reads more than colors, see `NoiseTargets`.
        let noise = effects
            .iter()
            .any(|effect| matches!(effect, EffectDesc::RtAtrous { .. }));
        if noise {
            for input in &frame.draws {
                if let Some(material) = self.materials.get_mut(input.material_key) {
                    material.ensure_noise_module(&mut self.caches);
                }
            }
        }
        let layout = TargetLayout {
            width,
            height,
            samples,
            effect_count: effects.len(),
            curve,
            transparent,
            noise,
        };
        if self.targets.layout != layout {
            self.targets = RenderTargets::new(&self.device, layout);
        }
        if self.samples != samples {
            self.bundling.invalidate();
        }
        self.samples = samples;
        self.bundling.allowed = frame.bundle;

        if self.frame_uniforms.as_slice() != frame.frame_uniforms {
            self.frame_uniforms.clear();
            self.frame_uniforms.extend_from_slice(frame.frame_uniforms);
            self.queue
                .write_buffer(&self.frame_buffer, 0, &self.frame_uniforms);
        }

        self.write_lighting_uniforms(frame.lighting_uniforms);

        let new_views = self.screen_gi.prepare(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_buffer,
            frame.screen_gi.as_ref(),
            (width, height),
        )?;
        let new_voxel_view = self.voxels.prepare(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_buffer,
            frame.voxels.as_ref(),
            &self.screen_gi,
            new_views,
        )?;
        if new_views || new_voxel_view {
            self.rebind_frame();
        }

        if let Some(epoch) = frame.history_epoch {
            if self.temporal.is_none() {
                self.temporal = Some(TemporalHistory::new(
                    &self.device,
                    &self.shader_dir,
                    width,
                    height,
                )?);
            }
            if let Some(temporal) = &mut self.temporal {
                temporal.begin(&self.device, width, height, epoch);
            }
        } else {
            self.temporal = None;
        }

        // Update cached arrays for active drawings.
        for input in &frame.draws {
            let drawn_before = self.draws.contains_key(&input.id);
            let state = self
                .draws
                .entry(input.id)
                .or_insert_with(|| DrawState::new(input));
            let material_changed = state.material_key != input.material_key;
            if material_changed {
                state.material_key.clear();
                state.material_key.push_str(input.material_key);
            }
            // A new material means new pipelines, which a cached render bundle
            // cannot pick up. This is the per-frame reset of the flag; the first
            // walk below adds the depth-test change and everything settled there.
            state.invalidated = material_changed;
            state.sort_to_camera = input.sort_to_camera;
            state.history = if drawn_before && !material_changed {
                DrawHistory::Still
            } else {
                DrawHistory::None
            };
            let material = self.materials.get(input.material_key);
            let styled = material.is_some_and(|material| material.styled_vertices);
            if let Some(material) = material {
                state.previous_model = material.model(&state.uniforms);
            }
            if let Some(bytes) = input.uniforms
                && (state.uniform_version != input.uniform_version
                    || state.uniforms.len() != bytes.len())
            {
                state.uniform_version = input.uniform_version;
                // A style's parameters are uniforms, and so is a grid's shape.
                if styled
                    || material.is_some_and(|material| {
                        material.resolution(bytes) != material.resolution(&state.uniforms)
                    })
                {
                    state.history = DrawHistory::None;
                }
                state.uniforms.clear();
                state.uniforms.extend_from_slice(bytes);
            }
            if let Some(bytes) = input.data
                && (state.data_version != input.data_version || state.data.len() != bytes.len())
            {
                state.data_version = input.data_version;
                if self.temporal.is_some() {
                    std::mem::swap(&mut state.data, &mut state.previous_data);
                    if styled || state.previous_data.len() != bytes.len() {
                        state.history = DrawHistory::None;
                    } else if state.history == DrawHistory::Still {
                        state.history = DrawHistory::Moved;
                    }
                }
                state.data.clear();
                state.data.extend_from_slice(bytes);
            }
            if state.history != DrawHistory::Moved {
                state.previous_data = Vec::new();
            }
        }

        // Stable order by z_index (only sorting when the input is not ascending).
        let mut order: Vec<usize> = (0..frame.draws.len()).collect();
        let mut ascending = true;
        let mut prev_z = f64::NEG_INFINITY;
        for input in &frame.draws {
            if input.z_index < prev_z {
                ascending = false;
            }
            prev_z = input.z_index;
        }
        if !ascending {
            order.sort_by(|&a, &b| {
                frame.draws[a]
                    .z_index
                    .partial_cmp(&frame.draws[b].z_index)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        let ordered_ids: Vec<u64> = order.iter().map(|&i| frame.draws[i].id).collect();
        if ordered_ids != self.previous_order {
            self.bundling.invalidate();
            self.previous_order.clear();
            self.previous_order.extend_from_slice(&ordered_ids);
        }
        self.ordered_ids = ordered_ids;

        // Ray-traced materials bind the TLAS at group 3 and those bind groups
        // change with the acceleration structures, so a cached render bundle
        // cannot be reused while any of them is active.
        if ray_tracing_active {
            self.bundling.allowed = false;
            self.bundling.invalidate();
        }

        for buffer in self.shared_buffers.values_mut() {
            buffer.reset();
        }

        let rebinds_before = self.rebinds;
        let mut regroup = false;
        let mut any_invalidated = false;

        // First walk: claims, uniform writes and per-drawing settling.
        for &index in &order {
            let input = &frame.draws[index];
            let material_key = input.material_key;
            let Some(material) = self.materials.get(material_key) else {
                return Err(format!("material '{material_key}' is not registered"));
            };
            let uniform_size = material.desc.uniform_size as usize;
            let drawing_kind = material.desc.kind;
            if self
                .draws
                .get(&input.id)
                .map(|s| s.uniforms.len())
                .unwrap_or(0)
                != uniform_size
            {
                return Err(format!(
                    "drawing {} uniforms are {} bytes, material expects {uniform_size}",
                    input.id,
                    self.draws
                        .get(&input.id)
                        .map(|s| s.uniforms.len())
                        .unwrap_or(0)
                ));
            }
            self.ensure_buffer(BufferKey::Uniform(uniform_size as u32))?;

            {
                let state = self.draws.get_mut(&input.id).unwrap();
                state.invalidated |= input.depth_test != state.depth_test;
                state.depth_test = input.depth_test;
                let version_changed = state.uniform_version != state.uniform_version_seen;
                state.uniform_version_seen = state.uniform_version;
                let buffer = self
                    .shared_buffers
                    .get_mut(&BufferKey::Uniform(uniform_size as u32))
                    .unwrap();
                let (offset, rebind) = buffer.claim(&self.device, uniform_size as u64);
                if rebind {
                    self.rebinds += 1;
                }
                let moved = offset != state.uniform_offset;
                if version_changed || moved {
                    buffer.put(offset, &state.uniforms, 0, 0);
                }
                state.invalidated |= moved;
                state.uniform_offset = offset;
                if version_changed {
                    regroup = true;
                }
                if drawing_kind == DrawingKind::Surface {
                    let camera = camera_position(&self.frame_uniforms);
                    let material = self.materials.get(material_key).unwrap();
                    let (ordered, count) = order_surface(
                        &self.device,
                        &self.queue,
                        material,
                        &state.data,
                        state.data_version,
                        &state.uniforms,
                        state.sort_to_camera,
                        camera,
                        &mut state.surface_order,
                    );
                    let changed = ordered != state.ordered || count != state.order_count;
                    state.invalidated |= changed;
                    state.ordered = ordered;
                    state.order_count = count;
                }
            }
            if drawing_kind == DrawingKind::Vector {
                let state = self.draws.get_mut(&input.id).unwrap();
                let changed = input.stroke_behind != state.stroke_behind
                    || input.fill_group != state.fill_group;
                state.invalidated |= changed;
                state.stroke_behind = input.stroke_behind;
                state.fill_group = input.fill_group;
                let material = self.materials.get(material_key).unwrap();
                let has_fill = material.has_fill(&state.uniforms);
                if has_fill != state.has_fill {
                    state.invalidated = true;
                    state.has_fill = has_fill;
                }
            }
            if self
                .draws
                .get(&input.id)
                .map(|s| s.invalidated)
                .unwrap_or(false)
            {
                any_invalidated = true;
            }
        }

        // Realize textures.
        let mut active_texture_keys = HashSet::new();
        for &index in &order {
            let input = &frame.draws[index];
            let mut keys = Vec::new();
            let mut versions = Vec::new();
            let mips = self.reads_mips(input);
            for texture in &input.textures {
                let entry = self.resources.upload_texture(
                    &self.device,
                    &self.queue,
                    &texture.upload(mips),
                    texture.pixels,
                )?;
                keys.push(texture.key.to_string());
                versions.push(entry.version);
                active_texture_keys.insert(texture.key.to_string());
            }
            self.resources
                .sampler(&self.device, input.texture_filter, input.texture_wrap, mips)?;
            let state = self.draws.get_mut(&input.id).unwrap();
            state.texture_keys = keys;
            state.texture_versions = versions;
        }
        // After the draws, since a sky that is drawn too comes with its pixels there
        if let Some(sky) = &frame.environment {
            for texture in &sky.textures {
                self.resources.upload_texture(
                    &self.device,
                    &self.queue,
                    &texture.upload(false),
                    texture.pixels,
                )?;
                active_texture_keys.insert(texture.key.to_string());
            }
            self.resources
                .sampler(&self.device, sky.texture_filter, sky.texture_wrap, false)?;
            let material = self
                .materials
                .get(sky.material_key)
                .ok_or_else(|| "the material of the sky is not registered".to_string())?;
            let new_view = self.environment.prepare(
                &self.device,
                &self.queue,
                &mut self.caches,
                sky,
                material,
                &self.resources,
                &self.frame_uniforms,
                &self.shadow_frame_layout,
                &self.mobject_layout,
            )?;
            if new_view {
                self.rebind_frame();
            }
        }
        self.resources.draw_mips(
            &self.device,
            &self.queue,
            &self.shader_dir,
            &mut self.caches,
        )?;
        let evicted_textures = self.resources.remove_unused(&active_texture_keys);
        if !evicted_textures.is_empty() {
            for state in self.draws.values_mut() {
                if state
                    .texture_keys
                    .iter()
                    .any(|key| evicted_textures.contains(key))
                {
                    state.texture_signature.clear();
                    state.own_bind_group = None;
                    state.invalidated = true;
                    any_invalidated = true;
                }
            }
        }

        // Group runs when needed. A run merges neighbours only while their uniforms
        // repeat, so the comparison is refreshed before every rebuild of the runs.
        // Depth testing, stroke order, fill groups and materials also decide what may
        // merge. A change to one of those only marks the draw invalidated, and the
        // bundle is not marked stale until after this point.
        if self.bundling.stale || regroup || any_invalidated {
            self.update_repeats(frame, &order)?;
            self.group_draws(frame, &order)?;
            let lengths: Vec<usize> = self.runs.iter().map(Vec::len).collect();
            if lengths != self.run_lengths {
                self.bundling.invalidate();
            }
            self.run_lengths = lengths;
        }

        // Write records for each run's leader (and members of a run).
        let runs = self.runs.clone();
        let ordered = self.ordered_ids.clone();
        for run in runs {
            let leader_id = ordered[run[0]];
            let leader_input = &frame.draws[order[run[0]]];
            let Some(material) = self.materials.get(leader_input.material_key) else {
                return Err("leader material missing".to_string());
            };
            let record_size = material.desc.record_size as usize;
            let records_between = material.desc.records_between as usize;
            if record_size == 0 {
                continue;
            }
            self.ensure_buffer(BufferKey::Data(record_size as u32))?;
            let sizes: Vec<usize> = run
                .iter()
                .map(|&member_index| {
                    let id = ordered[member_index];
                    self.draws
                        .get(&id)
                        .map(|s| s.data.len() / record_size)
                        .unwrap_or(0)
                })
                .collect();
            let records = if run.len() == 1 {
                sizes[0]
            } else {
                sizes.iter().sum::<usize>() + records_between * (run.len() - 1)
            };
            let bytes_len = records * record_size;
            let (offset, rebind) = {
                let buffer = self
                    .shared_buffers
                    .get_mut(&BufferKey::Data(record_size as u32))
                    .ok_or_else(|| "data buffer missing".to_string())?;
                let (offset, rebind) = buffer.claim(&self.device, bytes_len as u64);
                (offset, rebind)
            };
            if rebind {
                self.rebinds += 1;
            }
            if run.len() == 1 {
                let state = self.draws.get_mut(&leader_id).unwrap();
                let moved = offset != state.data_offset || records != state.records;
                if state.data_version != state.data_version_seen || moved {
                    // Take the bytes for the upload instead of cloning the
                    // whole vertex buffer, and put them back afterwards.
                    let data = std::mem::take(&mut state.data);
                    let buffer = self
                        .shared_buffers
                        .get_mut(&BufferKey::Data(record_size as u32))
                        .unwrap();
                    buffer.put(offset, &data, 0, 0);
                    state.data = data;
                }
                state.data_version_seen = state.data_version;
                state.data_offset = offset;
                state.data_repeats = 0;
                state.records = records;
                if moved {
                    state.invalidated = true;
                    any_invalidated = true;
                }
            } else {
                let mut at = offset;
                let last = run.len() - 1;
                for (position, &member_index) in run.iter().enumerate() {
                    let member_id = ordered[member_index];
                    let repeats = if position == last { 0 } else { records_between };
                    let state = self.draws.get_mut(&member_id).unwrap();
                    if state.data_version != state.data_version_seen
                        || at != state.data_offset
                        || repeats != state.data_repeats
                    {
                        let data = std::mem::take(&mut state.data);
                        let buffer = self
                            .shared_buffers
                            .get_mut(&BufferKey::Data(record_size as u32))
                            .unwrap();
                        buffer.put(at, &data, record_size, repeats);
                        state.data = data;
                    }
                    state.data_version_seen = state.data_version;
                    state.data_offset = at;
                    state.data_repeats = repeats;
                    at += ((sizes[position] + records_between) * record_size) as u64;
                }
                let leader = self.draws.get_mut(&leader_id).unwrap();
                let moved = offset != leader.data_offset || records != leader.records;
                leader.data_offset = offset;
                leader.records = records;
                if moved {
                    leader.invalidated = true;
                    any_invalidated = true;
                }
            }
        }

        // Upload shared buffers.
        let buffer_keys: Vec<BufferKey> = self.shared_buffers.keys().copied().collect();
        for key in buffer_keys {
            let buffer = self.shared_buffers.get_mut(&key).unwrap();
            if buffer.upload(&self.queue, &self.device) {
                self.rebinds += 1;
                any_invalidated = true;
            }
        }
        if self.rebinds != rebinds_before {
            any_invalidated = true;
        }

        // Build per-mobject texture bind groups after the shared data windows settle.
        for &index in &order {
            let input = &frame.draws[index];
            let (keys, versions, signature_old) = {
                let state = self.draws.get(&input.id).unwrap();
                (
                    state.texture_keys.clone(),
                    state.texture_versions.clone(),
                    state.texture_signature.clone(),
                )
            };
            if keys.is_empty() {
                continue;
            }
            let data_size = self
                .materials
                .get(input.material_key)
                .map(|m| m.desc.record_size)
                .ok_or_else(|| "material missing for textured drawing".to_string())?;
            let shared = self
                .shared_buffers
                .get(&BufferKey::Data(data_size))
                .ok_or_else(|| "data buffer missing for textured material".to_string())?;
            // A texture is replaced when it gets smaller levels for another drawing
            let levels: u32 = keys
                .iter()
                .filter_map(|key| self.resources.textures.get(key))
                .map(|texture| texture.texture.mip_level_count())
                .sum();
            let mips = self.reads_mips(input);
            let signature = format!(
                "{}|{}|{mips}|{levels}|{}|{}|{}",
                input.texture_filter,
                input.texture_wrap,
                keys.join(","),
                versions
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
                shared.generation
            );
            let needs_new = signature != signature_old
                || self
                    .draws
                    .get(&input.id)
                    .map(|s| s.own_bind_group.is_none())
                    .unwrap_or(true);
            if !needs_new {
                continue;
            }
            let data_buffer = shared
                .buffer
                .as_ref()
                .ok_or_else(|| "data buffer not allocated".to_string())?;
            let sampler_key =
                ResourceStore::sampler_key(input.texture_filter, input.texture_wrap, mips);
            let sampler = self
                .resources
                .samplers
                .get(&sampler_key)
                .ok_or_else(|| "sampler missing".to_string())?;
            let mut entries = vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer: data_buffer,
                    offset: 0,
                    size: std::num::NonZeroU64::new(shared.window.max(1)),
                }),
            }];
            entries.push(BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler),
            });
            let mut views = Vec::new();
            for key in &keys {
                let texture = self
                    .resources
                    .textures
                    .get(key)
                    .ok_or_else(|| format!("texture '{key}' missing"))?;
                views.push(texture.view.clone());
            }
            for (offset, view) in views.iter().enumerate() {
                entries.push(BindGroupEntry {
                    binding: 2 + offset as u32,
                    resource: BindingResource::TextureView(view),
                });
            }
            let material = self.materials.get(input.material_key).unwrap();
            let bind_group = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim resource bind group"),
                layout: &material.resource_layout,
                entries: &entries,
            });
            let state = self.draws.get_mut(&input.id).unwrap();
            state.own_bind_group = Some(bind_group);
            state.texture_signature = signature;
            state.invalidated = true;
            any_invalidated = true;
        }

        if any_invalidated {
            self.bundling.invalidate();
        }

        // Every stencil state uses the same reference value (the GI mask bit),
        // so a pre-recorded render bundle is still valid on masked frames. The
        // bundle only has to be re-recorded when the mask turns on or off,
        // because the extra depth-tested fill mask pass is part of the batch
        // list.
        let gi_active = effects.iter().any(EffectDesc::is_depth_reader);
        if self.bundling.gi_active != gi_active {
            self.bundling.gi_active = gi_active;
            self.bundling.invalidate();
        }
        if self.bundling.stale {
            self.bundling.stale = false;
            self.bundling.settled = 0;
            self.bundling.bundle = None;
        } else {
            self.bundling.settled += 1;
        }
        let mut batches = None;
        if self.bundling.bundle.is_none() {
            let main = self.build_draw_batches(gi_active)?;
            if self.bundling.allowed && self.bundling.settled >= FRAMES_BEFORE_BUNDLING {
                self.bundling.bundle = Some(self.record_bundle(&main));
            }
            batches = Some(main);
        }
        // A shadow map only depends on its light and the shadow-casting
        // draws, not on the camera, so skip the pass (and the per-vertex
        // opacity scan) while that signature is unchanged. The map persists
        // between frames and the signature covers the light matrix, the
        // resolution and every draw's data/uniform versions.
        let mut redrawn_shadows = Vec::new();
        if !frame.shadow_lights.is_empty() {
            self.ensure_shadow_pipelines(frame)?;
            let casters = shadow_signature(frame, &order, &self.materials);
            for light in &frame.shadow_lights {
                let layer = &mut self.shadow_layers[light.layer];
                let signature = casters ^ light.key;
                if layer.signature != signature {
                    layer.signature = signature;
                    self.queue
                        .write_buffer(&layer.frame_buffer, 0, light.frame_uniforms);
                    redrawn_shadows.push((light.layer, light.soft));
                }
            }
            self.ensure_shadow_levels(&redrawn_shadows)?;
        }
        if !redrawn_shadows.is_empty() {
            self.shadow_batches = self.build_surface_draws(frame, &order, shadow_pipeline);
        }
        let mut prepass_draws = Vec::new();
        if self.screen_gi.is_active() {
            self.ensure_prepass_pipelines(frame)?;
            prepass_draws = self.build_surface_draws(frame, &order, |material, _| {
                material.prepass_pipeline.as_ref()
            });
        }

        // The volume is kept likewise. Its light changes with the shadows too.
        let mut voxel_draws = None;
        if let Some(input) = frame.voxels.as_ref().filter(|_| self.voxels.is_active()) {
            self.ensure_voxel_pipelines(frame)?;
            let (surfaces, reads_time) = self.voxel_signature(frame, &order);
            if self.voxels.needs_filling(input, surfaces, reads_time) {
                self.queue
                    .write_buffer(&self.voxels.frame_buffer, 0, input.frame_uniforms);
                if self.voxels.frame_bind_group.is_none() {
                    self.voxels.frame_bind_group = Some(create_frame_bind_group(
                        &self.device,
                        &self.frame_layout,
                        &self.voxels.frame_buffer,
                        &self.shadow_samplers,
                        &self.shadow_view,
                        &self.shadow_nearest,
                        &self.brdf_table,
                        &self.lighting_buffer,
                        &self.environment,
                        &self.screen_gi,
                        &self.voxels,
                    ));
                }
                voxel_draws = Some(self.build_surface_draws(frame, &order, |material, _| {
                    material.voxel_pipeline.as_ref()
                }));
            }
        }

        // Hardware ray tracing only sees depth-tested, non-fixed 3D surfaces
        // which asked for it through a ray-tracing group. Alpha-transparent
        // surfaces stay in the TLAS so shadow and AO rays can attenuate through
        // them; the hit shaders pass through them by transmittance. The
        // acceleration structures are refreshed from the display list before
        // the frame is encoded.
        if self.acceleration.is_some() {
            let mut eligible = Vec::new();
            for &index in &order {
                let input = &frame.draws[index];
                if !input.ray_tracing || !input.depth_test {
                    continue;
                }
                let Some(material) = self.materials.get(input.material_key) else {
                    continue;
                };
                if material.desc.kind != DrawingKind::Surface {
                    continue;
                }
                let Some(state) = self.draws.get(&input.id) else {
                    continue;
                };
                let record_size = material.desc.record_size as usize;
                if record_size == 0 || state.data.is_empty() {
                    continue;
                }
                if let Some(field) = material.uniform_layout.field("is_fixed_in_frame") {
                    let at = field.offset;
                    if at + 4 <= state.uniforms.len()
                        && f32::from_le_bytes(state.uniforms[at..at + 4].try_into().unwrap()) > 0.5
                    {
                        continue;
                    }
                }
                // The PBR model flag is the snapshot-consistent truth: the
                // group binding stack is bookkeeping and may lag a timeline
                // seek.
                let legacy = material
                    .uniform_layout
                    .field("pbr_params")
                    .is_some_and(|field| {
                        let at = field.offset + 12;
                        at + 4 <= state.uniforms.len()
                            && f32::from_le_bytes(state.uniforms[at..at + 4].try_into().unwrap())
                                <= 0.5
                    });
                if legacy {
                    continue;
                }
                if material.point_offset.is_none() {
                    continue;
                }
                eligible.push(index);
            }
            // Pack every texture used by an eligible surface into the shared
            // RT atlas before building the per-instance slots that point into
            // it.
            let mut atlas_entries = Vec::new();
            for &index in &eligible {
                let input = &frame.draws[index];
                let Some(material) = self.materials.get(input.material_key) else {
                    continue;
                };
                let Some(state) = self.draws.get(&input.id) else {
                    continue;
                };
                for (texture_index, key) in state.texture_keys.iter().enumerate() {
                    let Some(name) = material.desc.texture_names.get(texture_index) else {
                        continue;
                    };
                    if rt_texture_slot_index(name).is_none() {
                        continue;
                    }
                    let Some(texture_input) = input.textures.get(texture_index) else {
                        continue;
                    };
                    if texture_input.kind != TextureKind::default() {
                        continue;
                    }
                    let Some(texture) = self.resources.textures.get(key) else {
                        continue;
                    };
                    atlas_entries.push((
                        key.clone(),
                        texture.width,
                        texture.height,
                        texture.version,
                    ));
                }
            }
            let max_dimension = self.device.limits().max_texture_dimension_2d;
            self.rt_atlas
                .prepare(&self.device, &atlas_entries, max_dimension);
            let mut sources = Vec::new();
            for &index in &eligible {
                let input = &frame.draws[index];
                let Some(material) = self.materials.get(input.material_key) else {
                    continue;
                };
                let Some(state) = self.draws.get(&input.id) else {
                    continue;
                };
                let record_size = material.desc.record_size as usize;
                let Some(point_offset) = material.point_offset else {
                    continue;
                };
                let layout = crate::acceleration::SurfaceRecordLayout {
                    record_size,
                    point_offset,
                    normal_offset: material
                        .data_layout
                        .field("normal")
                        .map(|field| field.offset),
                    color_offset: material.data_layout.field("rgba").map(|field| field.offset),
                    opacity_offset: material
                        .data_layout
                        .field("opacity")
                        .map(|field| field.offset),
                    uv_offset: material
                        .data_layout
                        .field("im_coords")
                        .map(|field| field.offset),
                };
                let mut rt_material = material.rt_material(&state.uniforms);
                let (wrap_u, wrap_v) = rt_wrap_modes(input.texture_wrap);
                for (texture_index, key) in state.texture_keys.iter().enumerate() {
                    let Some(name) = material.desc.texture_names.get(texture_index) else {
                        continue;
                    };
                    let Some(slot) = rt_texture_slot_index(name) else {
                        continue;
                    };
                    if slot >= RT_TEXTURE_SLOTS {
                        continue;
                    }
                    let Some(texture_input) = input.textures.get(texture_index) else {
                        continue;
                    };
                    if texture_input.kind != TextureKind::default() {
                        continue;
                    }
                    if slot == 0
                        && self
                            .resources
                            .textures
                            .get(key)
                            .is_some_and(|texture| !texture.opaque)
                    {
                        rt_material.flags[2] = 1.0;
                    }
                    if let Some(rect) = self.rt_atlas.rect_uv(key) {
                        let layer = self.rt_atlas.layer(key).unwrap_or(0) as f32;
                        rt_material.textures[slot] = RtTextureSlot {
                            rect,
                            flags: [1.0, wrap_u, wrap_v, layer],
                        };
                    } else if self.resources.textures.contains_key(key) {
                        // The draw supplies a texture for this slot, but the
                        // atlas could not pack it. Mark it missing so shaders
                        // do not fall back to the material's raw factors (for
                        // example a white emissive factor).
                        rt_material.textures[slot] = RtTextureSlot {
                            rect: [0.0; 4],
                            flags: [0.0, wrap_u, wrap_v, -1.0],
                        };
                    }
                }
                sources.push(SurfaceSource {
                    model: material.model(&state.uniforms),
                    draw_id: input.id,
                    data_version: state.data_version,
                    data: &state.data,
                    layout,
                    resolution: material.resolution(&state.uniforms),
                    closed_axes: material.closed_axes(&state.uniforms),
                    material: rt_material,
                });
            }
            if let Some(acceleration) = self.acceleration.as_mut() {
                if ray_tracing_active {
                    acceleration.ensure_tlas(&self.device);
                }
                acceleration.update(&self.device, &self.queue, &sources);
                // Tell each surface whether it is open, as rays which hit it know already
                for &index in &eligible {
                    let input = &frame.draws[index];
                    let (Some(material), Some(state)) = (
                        self.materials.get(input.material_key),
                        self.draws.get(&input.id),
                    ) else {
                        continue;
                    };
                    let size = state.uniforms.len() as u32;
                    if let Some(field) = material.uniform_layout.field("pbr_light_options")
                        && let Some(buffer) = self.shared_buffers.get_mut(&BufferKey::Uniform(size))
                    {
                        let open = f32::from(acceleration.is_open(input.id));
                        let at = state.uniform_offset + field.offset as u64 + 12;
                        buffer.amend(&self.queue, at, &open.to_le_bytes());
                    }
                }
            }
        }

        let background = frame.background;
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("phanim frame"),
            });
        if let Some(timer) = &mut self.timer {
            timer.start(&mut encoder);
        }
        self.rt_atlas.encode_copies(&mut encoder, &self.resources);
        if let Some(acceleration) = self.acceleration.as_mut() {
            acceleration.encode(&self.device, &mut encoder);
        }
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "accel");
        }
        let rt_atlas_view = self
            .rt_atlas
            .view
            .clone()
            .unwrap_or_else(|| self.rt_dummy_view.clone());
        let rt_atlas_sampler = self.rt_atlas_sampler.clone();
        let bind_group = if ray_tracing_active {
            match (
                self.ray_tracing_layout.as_ref(),
                self.acceleration.as_ref().and_then(|a| a.tlas()),
                self.acceleration.as_ref().and_then(|a| a.rt_buffers()),
            ) {
                (Some(layout), Some(tlas), Some(buffers)) => {
                    Some(self.device.create_bind_group(&BindGroupDescriptor {
                        label: Some("phanim ray tracing bind group"),
                        layout,
                        entries: &[
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::AccelerationStructure(tlas),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.vertices,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.indices,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 3,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.instances,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 4,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.ranges,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 5,
                                resource: BindingResource::Sampler(&rt_atlas_sampler),
                            },
                            BindGroupEntry {
                                binding: 6,
                                resource: BindingResource::TextureView(&rt_atlas_view),
                            },
                            BindGroupEntry {
                                binding: 7,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.emitters,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                            BindGroupEntry {
                                binding: 8,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: buffers.emitter_triangles,
                                    offset: 0,
                                    size: None,
                                }),
                            },
                        ],
                    }))
                }
                _ => {
                    return Err(
                        "ray tracing material requires an acceleration structure, but none is \
                         available"
                            .to_string(),
                    );
                }
            }
        } else {
            None
        };
        self.ray_tracing_bind_group = bind_group;
        // The pass runs even when nothing casts, since its clear is what
        // removes the shadows of casters that have left the scene.
        for &(layer, soft) in &redrawn_shadows {
            let layer = &self.shadow_layers[layer];
            let shadow_depth = RenderPassDepthStencilAttachment {
                view: &layer.view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim shadows"),
                color_attachments: &[],
                depth_stencil_attachment: Some(shadow_depth),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &layer.bind_group, &[]);
            record_surface_draws(&mut pass, &self.shadow_batches, 1);
            drop(pass);
            if let (true, Some(mips), Some(passes)) = (soft, &self.shadow_mips, &layer.level_passes)
            {
                mips.encode(&mut encoder, passes);
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "shadow");
        }
        let drew_sky = self
            .environment
            .encode(&mut encoder, &self.shadow_frame_bind_group);
        if let Some(timer) = self.timer.as_mut().filter(|_| drew_sky) {
            timer.mark(&mut encoder, "sky");
        }
        if let (Some(draws), Some(bind_group)) = (&voxel_draws, &self.voxels.frame_bind_group) {
            self.voxels.encode_volume(&mut encoder, |pass| {
                pass.set_bind_group(0, bind_group, &[]);
                // One instance for each axis
                record_surface_draws(pass, draws, 3);
            });
            if let Some(timer) = &mut self.timer {
                timer.mark(&mut encoder, "voxels");
            }
        }
        if self.screen_gi.is_active() {
            self.screen_gi.encode_prepass(&mut encoder, |pass| {
                pass.set_bind_group(0, &self.shadow_frame_bind_group, &[]);
                record_surface_draws(pass, &prepass_draws, 1);
            });
            if let Some(timer) = &mut self.timer {
                timer.mark(&mut encoder, "prepass");
            }
            self.screen_gi.encode_visibility(&mut encoder);
            if let Some(timer) = &mut self.timer {
                timer.mark(&mut encoder, "ao");
            }
            if self.voxels.is_active() {
                self.voxels.encode_cones(&mut encoder);
                if let Some(timer) = &mut self.timer {
                    timer.mark(&mut encoder, "cones");
                }
            }
        }
        {
            let mut attachments = vec![Some(RenderPassColorAttachment {
                view: self.targets.drawn_view(),
                depth_slice: None,
                resolve_target: self.targets.resolve_view.as_ref(),
                ops: Operations {
                    load: LoadOp::Clear(Color {
                        r: background[0] as f64,
                        g: background[1] as f64,
                        b: background[2] as f64,
                        a: background[3] as f64,
                    }),
                    store: StoreOp::Store,
                },
            })];
            if let Some(targets) = &self.targets.noise {
                for target in [&targets.noise, &targets.unshadowed] {
                    let multisampled = target.multisample_view.as_ref();
                    attachments.push(Some(RenderPassColorAttachment {
                        view: multisampled.unwrap_or(&target.view),
                        depth_slice: None,
                        resolve_target: multisampled.map(|_| &target.view),
                        ops: Operations {
                            load: LoadOp::Clear(Color::TRANSPARENT),
                            store: if multisampled.is_some() {
                                StoreOp::Discard
                            } else {
                                StoreOp::Store
                            },
                        },
                    }));
                }
            }
            let depth = RenderPassDepthStencilAttachment {
                view: &self.targets.depth_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: Some(Operations {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Store,
                }),
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim scene"),
                color_attachments: &attachments,
                depth_stencil_attachment: Some(depth),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &self.frame_bind_group, &[]);
            pass.set_stencil_reference(GI_MASK_BIT);
            if let Some(bundle) = &self.bundling.bundle {
                pass.execute_bundles([bundle]);
            } else if let Some(batches) = batches.as_deref() {
                record_batches(&mut pass, batches, self.ray_tracing_bind_group.as_ref());
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "scene");
        }
        if let Some(mut temporal) = self.temporal.take() {
            self.ensure_temporal_pipelines(frame, &temporal)?;
            let draws = self.build_temporal_draws(frame, &order);
            temporal.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &self.shadow_frame_bind_group,
                &self.frame_uniforms,
                &draws,
            );
            self.temporal = Some(temporal);
            if let Some(timer) = &mut self.timer {
                timer.mark(&mut encoder, "temporal");
            }
        }
        self.post.record(
            &self.device,
            &self.queue,
            &mut encoder,
            &self.targets,
            &effects,
            frame.frame_uniforms,
            self.temporal.as_mut(),
        )?;
        if let Some(timer) = &mut self.timer {
            timer.mark(&mut encoder, "post");
            timer.finish(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(temporal) = &mut self.temporal {
            temporal.finish(&self.frame_uniforms);
        }

        // Drop state for drawings no longer present.
        let active_inputs: HashSet<u64> = frame.draws.iter().map(|i| i.id).collect();
        self.draws.retain(|id, _| active_inputs.contains(id));
        Ok(evicted_textures)
    }

    /// Whether each draw's uniform block is shared with its neighbour in the buffer,
    /// which is what lets a run draw several records with one uniform offset.
    fn update_repeats(&mut self, frame: &FrameInput, order: &[usize]) -> Result<(), String> {
        let mut matching: HashMap<u32, Vec<bool>> = HashMap::new();
        let mut repeats_updates: Vec<(u64, bool)> = Vec::with_capacity(order.len());
        for &index in order {
            let input = &frame.draws[index];
            let uniform_size = self
                .materials
                .get(input.material_key)
                .map(|m| m.desc.uniform_size)
                .ok_or_else(|| format!("material '{}' is not registered", input.material_key))?;
            let claims = matching.entry(uniform_size).or_insert_with(|| {
                self.shared_buffers
                    .get(&BufferKey::Uniform(uniform_size))
                    .map(SharedBuffer::matching_claims)
                    .unwrap_or_default()
            });
            let state = self.draws.get(&input.id).unwrap();
            let buffer = self
                .shared_buffers
                .get(&BufferKey::Uniform(uniform_size))
                .unwrap();
            let window = buffer.window.max(1);
            let claim_index = (state.uniform_offset / window) as usize;
            let repeats = claims.get(claim_index).copied().unwrap_or(false);
            repeats_updates.push((input.id, repeats));
        }
        for (id, repeats) in repeats_updates {
            if let Some(state) = self.draws.get_mut(&id) {
                state.repeats_uniforms = repeats;
            }
        }
        Ok(())
    }

    fn group_draws(&mut self, frame: &FrameInput, order: &[usize]) -> Result<(), String> {
        let count = self.ordered_ids.len();
        if !frame.together {
            self.runs = (0..count).map(|index| vec![index]).collect();
            return Ok(());
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut current: Vec<usize> = Vec::new();
        for index in 0..count {
            if current.is_empty() {
                current.push(index);
                continue;
            }
            let prev_index = *current.last().unwrap();
            if self.can_follow(prev_index, index, frame, order)? {
                current.push(index);
            } else {
                runs.push(std::mem::take(&mut current));
                current.push(index);
            }
        }
        if !current.is_empty() {
            runs.push(current);
        }
        self.runs = runs;
        Ok(())
    }

    fn can_follow(
        &self,
        previous_index: usize,
        current_index: usize,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<bool, String> {
        let prev_id = self.ordered_ids[previous_index];
        let curr_id = self.ordered_ids[current_index];
        let prev = self
            .draws
            .get(&prev_id)
            .ok_or_else(|| "previous draw state missing".to_string())?;
        let curr = self
            .draws
            .get(&curr_id)
            .ok_or_else(|| "current draw state missing".to_string())?;
        let prev_input = &frame.draws[order[previous_index]];
        let curr_input = &frame.draws[order[current_index]];
        let curr_material = self
            .materials
            .get(curr_input.material_key)
            .ok_or_else(|| "current material missing".to_string())?;
        if !curr_material.desc.merges
            || prev_input.material_key != curr_input.material_key
            || !curr.repeats_uniforms
            || curr.depth_test != prev.depth_test
        {
            return Ok(false);
        }
        if curr_material.desc.kind == DrawingKind::Vector {
            if curr.stroke_behind != prev.stroke_behind {
                return Ok(false);
            }
            if curr.has_fill || prev.has_fill {
                return Ok(curr.fill_group.is_some() && curr.fill_group == prev.fill_group);
            }
        }
        Ok(true)
    }

    fn build_draw_batches(&mut self, gi_active: bool) -> Result<Vec<DrawBatch>, String> {
        let runs = self.runs.clone();
        let ordered = self.ordered_ids.clone();
        let samples = self.samples;
        let mut batches = Vec::with_capacity(runs.len());
        for run in runs {
            let leader_id = ordered[run[0]];
            let needs = {
                let state = self
                    .draws
                    .get(&leader_id)
                    .ok_or_else(|| "leader state missing".to_string())?;
                let material = self
                    .materials
                    .get(&state.material_key)
                    .ok_or_else(|| "leader material missing".to_string())?;
                let uniform_bg = self
                    .shared_buffers
                    .get(&BufferKey::Uniform(material.desc.uniform_size))
                    .and_then(|b| b.bind_group.clone())
                    .ok_or_else(|| "uniform bind group missing".to_string())?;
                let resource_bg = if let Some(own) = &state.own_bind_group {
                    own.clone()
                } else {
                    self.shared_buffers
                        .get(&BufferKey::Data(material.desc.record_size))
                        .and_then(|b| b.bind_group.clone())
                        .ok_or_else(|| "resource bind group missing".to_string())?
                };
                // What is fixed in frame is drawn at the frame plane. Its
                // depth must not pollute the buffer GI rays read.
                let fixed_in_frame = state.is_fixed_in_frame(material);
                (
                    state.uniform_offset,
                    state.data_offset,
                    state.records,
                    state.depth_test,
                    state.stroke_behind,
                    state.has_fill,
                    state.ordered,
                    state.order_count,
                    state.surface_order.buffer.clone(),
                    state.material_key.clone(),
                    uniform_bg,
                    resource_bg,
                    fixed_in_frame,
                )
            };
            let (
                uniform_offset,
                data_offset,
                records,
                depth_test,
                stroke_behind,
                has_fill,
                ordered_surface,
                order_count,
                order_buffer,
                material_key,
                uniform_bg,
                resource_bg,
                fixed_in_frame,
            ) = needs;
            let mut passes: Vec<PassDraw> = Vec::new();
            let material = self
                .materials
                .get(&material_key)
                .ok_or_else(|| "leader material missing".to_string())?;
            // Anything 2D that is fixed in frame is drawn at the frame plane, which is
            // not where its pixels appear. Keep it out of the depth buffer so it
            // does not block GI rays (or later world draws). Surfaces keep their
            // depth so a fixed 3D object can still occlude itself.
            let writes_depth = !fixed_in_frame || material.desc.kind == DrawingKind::Surface;
            let overlay_state = |state: PipelineState| {
                if writes_depth {
                    state
                } else {
                    state.without_depth_write()
                }
            };
            let has_noise = self.targets.noise.is_some();
            match material.desc.kind {
                DrawingKind::Generic => {
                    let vertices = material.desc.vertex_count(records as u32);
                    let main_state = overlay_state(if material.desc.gi_mask {
                        PipelineState::PBR_MASK.resolved(depth_test)
                    } else {
                        PipelineState::CLEAR_GI_MASK.resolved(depth_test)
                    });
                    add_pass(
                        &mut self.caches,
                        &self.device,
                        material,
                        &mut passes,
                        "main",
                        main_state,
                        vertices,
                        samples,
                        SCENE_FORMAT,
                        has_noise,
                    )?;
                }
                DrawingKind::Surface => {
                    let main_state = if material.desc.gi_mask {
                        PipelineState::PBR_MASK.resolved(depth_test)
                    } else {
                        PipelineState::CLEAR_GI_MASK.resolved(depth_test)
                    };
                    if ordered_surface {
                        if let Some(buffer) = order_buffer {
                            add_pass(
                                &mut self.caches,
                                &self.device,
                                material,
                                &mut passes,
                                "main",
                                main_state,
                                order_count,
                                samples,
                                SCENE_FORMAT,
                                has_noise,
                            )?;
                            if let Some(last) = passes.last_mut() {
                                last.indexed = Some((buffer, order_count));
                            }
                        }
                    } else {
                        let vertices = material.desc.vertex_count(records as u32);
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "main",
                            main_state,
                            vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                    }
                }
                DrawingKind::Vector => {
                    let curves = records as u32 / 2;
                    let fill_vertices = 6 * curves;
                    let stroke_verts_per_curve =
                        material.stroke_verts_per_curve.ok_or_else(|| {
                            "a vector material is missing its stroke shader".to_string()
                        })?;
                    let stroke_vertices = stroke_verts_per_curve * curves;
                    let border_vertices = stroke_verts_per_curve * (curves + 1);
                    if stroke_behind {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "stroke",
                            overlay_state(PipelineState::STROKE.resolved(depth_test)),
                            stroke_vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                    }
                    if has_fill {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "fill",
                            PipelineState::WINDING_COUNT,
                            fill_vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "border",
                            overlay_state(PipelineState::FILL_BORDER.resolved(depth_test)),
                            border_vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "fill",
                            overlay_state(PipelineState::WINDING_COVER.resolved(depth_test)),
                            fill_vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                        if gi_active {
                            // The cover pass only resets the winding bits, so
                            // clear the GI mask over the visible fill interior
                            // here, with a depth test, instead.
                            add_pass(
                                &mut self.caches,
                                &self.device,
                                material,
                                &mut passes,
                                "fill",
                                PipelineState::GI_MASK_CLEAR.resolved(depth_test),
                                fill_vertices,
                                samples,
                                SCENE_FORMAT,
                                has_noise,
                            )?;
                        }
                    }
                    if !stroke_behind {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "stroke",
                            overlay_state(PipelineState::STROKE.resolved(depth_test)),
                            stroke_vertices,
                            samples,
                            SCENE_FORMAT,
                            has_noise,
                        )?;
                    }
                }
            }
            if passes.is_empty() {
                continue;
            }
            batches.push(DrawBatch {
                uniform_bg,
                uniform_offset: uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: data_offset as DynamicOffset,
                passes,
                ray_tracing: material.desc.ray_tracing,
            });
        }
        Ok(batches)
    }

    /// Get ready to draw the smaller levels of these layers, if they are soft.
    fn ensure_shadow_levels(&mut self, layers: &[(usize, bool)]) -> Result<(), String> {
        for &(index, _) in layers.iter().filter(|(_, soft)| *soft) {
            if self.shadow_mips.is_none() {
                let mips = ShadowMips::new(&self.device, &self.shader_dir, &mut self.caches)?;
                self.shadow_mips = Some(mips);
                for layer in &mut self.shadow_layers {
                    layer.level_passes = None;
                }
            }
            let layer = &mut self.shadow_layers[index];
            if let (Some(mips), None) = (&self.shadow_mips, &layer.level_passes) {
                let nearest = &self.shadow_nearest;
                layer.level_passes = Some(mips.passes(&self.device, &layer.view, nearest, index));
            }
        }
        Ok(())
    }

    fn ensure_shadow_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            let (Some(material), Some(state)) = (
                material.filter(|m| m.desc.kind == DrawingKind::Surface),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            material.ensure_shadow_pipelines(
                &self.device,
                &self.shader_dir,
                &mut self.caches,
                &self.shadow_frame_layout,
                &self.mobject_layout,
                &state.uniforms,
            )?;
        }
        Ok(())
    }

    fn ensure_prepass_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                material.ensure_prepass_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.shadow_frame_layout,
                    &self.mobject_layout,
                )?;
            }
        }
        Ok(())
    }

    fn ensure_voxel_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        let Some(store_layout) = &self.voxels.store_layout else {
            return Ok(());
        };
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                self.warnings.extend(material.ensure_voxel_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.frame_layout,
                    &self.mobject_layout,
                    store_layout,
                    &self.voxels.store_source,
                )?);
            }
        }
        Ok(())
    }

    /// Whether a drawing reads smaller levels of its textures: surfaces do, which may be far
    /// away, unless they were asked to show the texels as they are.
    fn reads_mips(&self, input: &DrawInput) -> bool {
        input.texture_filter == "linear"
            && self
                .materials
                .get(input.material_key)
                .is_some_and(|material| material.desc.kind == DrawingKind::Surface)
    }

    /// Hash of all that decides which light the surfaces of a voxel volume send out, but for
    /// the uniforms of the pass itself, and whether any of them reads the time.
    fn voxel_signature(&self, frame: &FrameInput, order: &[usize]) -> (u64, bool) {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let mut reads_time = false;
        shadow_signature(frame, order, &self.materials).hash(&mut hasher);
        for light in &frame.shadow_lights {
            (light.layer, light.key).hash(&mut hasher);
        }
        for &index in order {
            let input = &frame.draws[index];
            let Some(material) = self.materials.get(input.material_key) else {
                continue;
            };
            if !input.depth_test || material.voxel_pipeline.is_none() {
                continue;
            }
            input.id.hash(&mut hasher);
            input.data_version.hash(&mut hasher);
            input.uniform_version.hash(&mut hasher);
            input.material_key.hash(&mut hasher);
            for texture in &input.textures {
                (texture.key, texture.version).hash(&mut hasher);
            }
            reads_time |= material.voxels_read_time;
        }
        (hasher.finish(), reads_time)
    }

    /// Whether light can bounce in a voxel volume on this GPU.
    pub fn voxels_supported(&self) -> bool {
        self.voxels.store_layout.is_some()
    }

    /// Bytes on the GPU of the voxel volume, 0 if the last frame had none.
    pub fn voxel_bytes(&self) -> u64 {
        self.voxels.bytes()
    }

    /// What went wrong in the last frames without stopping them, once.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
    }

    /// List what a pass ahead of the scene draws: every opaque, depth-tested,
    /// non-fixed-in-frame surface which `pipeline` has one for, with no sorting (depth
    /// order does not matter).
    fn build_surface_draws(
        &self,
        frame: &FrameInput,
        order: &[usize],
        pipeline: impl for<'a> Fn(&'a Material, &[u8]) -> Option<&'a RenderPipeline>,
    ) -> Vec<SurfaceDraw> {
        let mut draws = Vec::new();
        for &index in order {
            let input = &frame.draws[index];
            if !input.depth_test {
                continue;
            }
            let Some(material) = self.materials.get(input.material_key) else {
                continue;
            };
            if material.desc.kind != DrawingKind::Surface {
                continue;
            }
            let Some(state) = self.draws.get(&input.id) else {
                continue;
            };
            let Some(pipeline) = pipeline(material, &state.uniforms).cloned() else {
                continue;
            };
            let record_size = material.desc.record_size as usize;
            if record_size == 0 {
                continue;
            }
            let records = state.data.len() / record_size;
            if records == 0 || !state.surface_order.opaque() {
                continue;
            }
            if let Some(field) = material.uniform_layout.field("is_fixed_in_frame") {
                let at = field.offset;
                if at + 4 <= state.uniforms.len() {
                    let fixed = f32::from_le_bytes(state.uniforms[at..at + 4].try_into().unwrap());
                    if fixed > 0.5 {
                        continue;
                    }
                }
            }
            let uniform_size = material.desc.uniform_size;
            let Some(uniform_bg) = self
                .shared_buffers
                .get(&BufferKey::Uniform(uniform_size))
                .and_then(|buffer| buffer.bind_group.clone())
            else {
                continue;
            };
            let resource_bg = if let Some(own) = &state.own_bind_group {
                own.clone()
            } else {
                match self
                    .shared_buffers
                    .get(&BufferKey::Data(material.desc.record_size))
                    .and_then(|buffer| buffer.bind_group.clone())
                {
                    Some(group) => group,
                    None => continue,
                }
            };
            draws.push(SurfaceDraw {
                pipeline,
                uniform_bg,
                uniform_offset: state.uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: state.data_offset as DynamicOffset,
                vertices: material.desc.vertex_count(records as u32),
            });
        }
        draws
    }

    fn ensure_temporal_pipelines(
        &mut self,
        frame: &FrameInput,
        temporal: &TemporalHistory,
    ) -> Result<(), String> {
        for input in &frame.draws {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                material.ensure_temporal_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.shadow_frame_layout,
                    &self.mobject_layout,
                    &temporal.layout,
                )?;
            }
        }
        Ok(())
    }

    /// List the temporal pass's draws: every depth-tested surface that is not
    /// fixed in frame, transparent ones included, since those write depth too.
    fn build_temporal_draws(&self, frame: &FrameInput, order: &[usize]) -> Vec<TemporalDraw<'_>> {
        let mut draws = Vec::new();
        for &index in order {
            let input = &frame.draws[index];
            if !input.depth_test {
                continue;
            }
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            let (Some(pipeline), Some(point_offset)) =
                (material.temporal_pipeline.clone(), material.point_offset)
            else {
                continue;
            };
            let fixed = material
                .uniform_layout
                .field("is_fixed_in_frame")
                .and_then(|field| state.uniforms.get(field.offset..field.offset + 4))
                .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5);
            let record_size = material.desc.record_size as usize;
            if fixed || record_size == 0 || state.data.len() < record_size {
                continue;
            }
            let bind_group = |key| {
                self.shared_buffers
                    .get(&key)
                    .and_then(|buffer| buffer.bind_group.clone())
            };
            let resource_bg = state
                .own_bind_group
                .clone()
                .or_else(|| bind_group(BufferKey::Data(material.desc.record_size)));
            let (Some(uniform_bg), Some(resource_bg)) = (
                bind_group(BufferKey::Uniform(material.desc.uniform_size)),
                resource_bg,
            ) else {
                continue;
            };
            let records = (state.data.len() / record_size) as u32;
            draws.push(TemporalDraw {
                pipeline,
                uniform_bg,
                uniform_offset: state.uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: state.data_offset as DynamicOffset,
                vertices: material.desc.vertex_count(records),
                history: state.history,
                previous_model: state.previous_model,
                previous_data: &state.previous_data,
                record_size,
                point_offset,
            });
        }
        draws
    }

    fn record_bundle(&self, batches: &[DrawBatch]) -> RenderBundle {
        let mut encoder =
            self.device
                .create_render_bundle_encoder(&RenderBundleEncoderDescriptor {
                    label: Some("phanim bundle"),
                    color_formats: &[Some(SCENE_FORMAT)],
                    depth_stencil: Some(RenderBundleDepthStencil {
                        format: DEPTH_STENCIL_FORMAT,
                        depth_read_only: false,
                        stencil_read_only: false,
                    }),
                    sample_count: self.samples,
                    multiview: None,
                });
        encoder.set_bind_group(0, &self.frame_bind_group, &[]);
        record_batches(&mut encoder, batches, None);
        encoder.finish(&RenderBundleDescriptor {
            label: Some("phanim bundle"),
        })
    }

    /// The final output texture view, for a presenter that shares this device.
    pub fn output_view(&self) -> wgpu::TextureView {
        self.targets.output_view.clone()
    }

    pub fn get_frame_bytes(&mut self) -> Result<Vec<u8>, String> {
        read_output_rgba(
            &self.device,
            &self.queue,
            &self.targets.output_texture,
            &mut self.readback_scratch,
        )
    }

    /// Read back a texture of the last frame's motion data or history, as its
    /// width, height and bytes. `None` if the frame had none.
    /// `"noise"` and `"unshadowed"` (see `NoiseTargets`), `"visibility"` (see
    /// `screen_gi.rs`) and `"bounced"` (see `voxels.rs`) need no history. The rows of those with one channel are padded to
    /// four bytes.
    pub fn temporal_buffer(&self, name: &str) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let texture = match (name, &self.temporal) {
            ("noise", _) => self.targets.noise.as_ref().map(|own| &own.noise.texture),
            ("unshadowed", _) => self
                .targets
                .noise
                .as_ref()
                .map(|own| &own.unshadowed.texture),
            ("visibility", _) => self
                .screen_gi
                .is_active()
                .then(|| self.screen_gi.visibility().texture()),
            ("bounced", _) => self
                .voxels
                .is_active()
                .then(|| self.voxels.bounced().texture()),
            (_, Some(temporal)) => temporal.texture(name)?,
            _ => None,
        };
        let Some(texture) = texture else {
            return Ok(None);
        };
        let mut scratch = ReadbackScratch::new();
        let bytes = read_output_rgba(&self.device, &self.queue, texture, &mut scratch)?;
        Ok(Some((texture.width(), texture.height(), bytes)))
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Whether the device can draw a frame of this size and read it back.
    pub fn frame_fits(&self, width: u32, height: u32) -> bool {
        let limits = self.device.limits();
        width.max(height) <= limits.max_texture_dimension_2d
            && u64::from(padded_row(width)) * u64::from(height) <= limits.max_buffer_size
    }

    /// Run one color pass onto a new texture and read it back. `before` records
    /// what comes ahead of the pass. The second value is the GPU time of both
    /// in milliseconds, if the device has timestamps.
    pub fn draw_offscreen<T>(
        &self,
        (width, height): (u32, u32),
        before: impl FnOnce(&wgpu::Device, &mut wgpu::CommandEncoder) -> T,
        draw: impl FnOnce(&T, &mut wgpu::RenderPass<'_>),
    ) -> Result<(Vec<u8>, Option<f64>), String> {
        if width == 0 || height == 0 || !self.frame_fits(width, height) {
            return Err(format!("cannot draw a frame of {width}x{height} pixels"));
        }
        let texture = crate::targets::make_target_texture(
            &self.device,
            width,
            height,
            1,
            crate::pipeline::COLOR_FORMAT,
        );
        let view = texture.create_view(&Default::default());
        let mut timer = self
            .device
            .features()
            .contains(crate::timing::TIMING_FEATURES)
            .then(|| GpuTimer::new(&self.device));
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("phanim offscreen"),
            });
        if let Some(timer) = &mut timer {
            timer.start(&mut encoder);
        }
        let state = before(&self.device, &mut encoder);
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim offscreen"),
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
            draw(&state, &mut pass);
        }
        if let Some(timer) = &mut timer {
            timer.mark(&mut encoder, "offscreen");
            timer.finish(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        let ms = match &timer {
            Some(timer) => timer
                .read(&self.device, self.queue.get_timestamp_period())?
                .first()
                .map(|(_, ms)| *ms),
            None => None,
        };
        let mut scratch = ReadbackScratch::new();
        let bytes = read_output_rgba(&self.device, &self.queue, &texture, &mut scratch)?;
        Ok((bytes, ms))
    }

    pub fn create_readback_ring(&mut self, width: u32, height: u32, behind: usize) -> u64 {
        let id = self.next_ring;
        self.next_ring += 1;
        let ring = ReadbackRing::new(&self.device, width, height, behind);
        self.readback_rings.insert(id, ring);
        id
    }

    pub fn readback_send(&mut self, id: u64) -> Result<Option<Vec<u8>>, String> {
        let ring = self
            .readback_rings
            .get_mut(&id)
            .ok_or_else(|| format!("readback ring {id} not found"))?;
        if ring.width != self.targets.output_texture.width()
            || ring.height != self.targets.output_texture.height()
        {
            return Err(format!(
                "readback ring is {}x{} but output is {}x{}",
                ring.width,
                ring.height,
                self.targets.output_texture.width(),
                self.targets.output_texture.height()
            ));
        }
        let texture = &self.targets.output_texture;
        ring.send(&self.device, &self.queue, texture)
    }

    pub fn readback_drain(&mut self, id: u64) -> Result<Vec<Vec<u8>>, String> {
        let ring = self
            .readback_rings
            .get_mut(&id)
            .ok_or_else(|| format!("readback ring {id} not found"))?;
        ring.drain(&self.device)
    }

    pub fn drop_readback_ring(&mut self, id: u64) {
        self.readback_rings.remove(&id);
    }

    pub fn drawing_info(&self, id: u64) -> Option<(bool, u32)> {
        self.draws
            .get(&id)
            .map(|state| (state.ordered, state.order_count))
    }

    /// Drop cached surface orders (used by tests that force re-sorting).
    pub fn clear_surface_cache(&mut self) {
        for state in self.draws.values_mut() {
            state.surface_order.clear_cache();
        }
        self.bundling.invalidate();
    }
}

#[allow(clippy::too_many_arguments)]
fn add_pass(
    caches: &mut ShaderCaches,
    device: &wgpu::Device,
    material: &Material,
    passes: &mut Vec<PassDraw>,
    module: &str,
    state: PipelineState,
    vertices: u32,
    samples: u32,
    format: wgpu::TextureFormat,
    has_noise: bool,
) -> Result<(), String> {
    if vertices == 0 {
        return Ok(());
    }
    let pipeline = caches.pipeline(device, material, module, state, samples, format, has_noise)?;
    passes.push(PassDraw {
        pipeline,
        vertices,
        indexed: None,
        stencil_reference: state.stencil_reference,
    });
    Ok(())
}

fn record_batches<R: Recorder>(
    recorder: &mut R,
    batches: &[DrawBatch],
    ray_tracing_bind_group: Option<&BindGroup>,
) {
    for batch in batches {
        recorder.set_bind_group(1, &batch.uniform_bg, &[batch.uniform_offset]);
        recorder.set_bind_group(2, &batch.resource_bg, &[batch.data_offset]);
        if batch.ray_tracing
            && let Some(group) = ray_tracing_bind_group
        {
            recorder.set_bind_group(3, group, &[]);
        }
        for pass in &batch.passes {
            recorder.set_pipeline(&pass.pipeline);
            recorder.set_stencil_reference(pass.stencil_reference);
            if let Some((buffer, indices)) = &pass.indexed {
                recorder.set_index_buffer(buffer, IndexFormat::Uint32);
                recorder.draw_indexed(*indices);
            } else {
                recorder.draw(pass.vertices);
            }
        }
    }
}

fn record_surface_draws(pass: &mut RenderPass<'_>, draws: &[SurfaceDraw], instances: u32) {
    for draw in draws {
        pass.set_pipeline(&draw.pipeline);
        pass.set_bind_group(1, &draw.uniform_bg, &[draw.uniform_offset]);
        pass.set_bind_group(2, &draw.resource_bg, &[draw.data_offset]);
        pass.draw(0..draw.vertices, 0..instances);
    }
}

/// What a surface casts its shadow with, unless it was told not to.
fn shadow_pipeline<'a>(material: &'a Material, uniforms: &[u8]) -> Option<&'a RenderPipeline> {
    let casts = material
        .uniform_layout
        .field("pbr_light_options")
        // The second component is cast_shadows
        .and_then(|field| uniforms.get(field.offset + 4..field.offset + 8))
        .is_none_or(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5);
    material.shadow_pipeline_for(uniforms).filter(|_| casts)
}

fn camera_position(frame_uniforms: &[u8]) -> [f32; 3] {
    if frame_uniforms.len() < 92 {
        return [0.0; 3];
    }
    let read =
        |offset: usize| f32::from_le_bytes(frame_uniforms[offset..offset + 4].try_into().unwrap());
    [read(80), read(84), read(88)]
}

/// Hash of everything the shadow passes read besides the light's matrix: the set of
/// shadow-casting draws with their data, uniform and texture versions. The camera is
/// deliberately absent, so moving it does not trigger a shadow redraw, unless
/// a style moves vertices by a frame uniform.
fn shadow_signature(
    frame: &FrameInput,
    order: &[usize],
    materials: &HashMap<String, Material>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    frame.shadow_resolution.hash(&mut hasher);
    for &index in order {
        let input = &frame.draws[index];
        if !input.depth_test {
            continue;
        }
        let Some(material) = materials.get(input.material_key) else {
            continue;
        };
        if material.desc.kind != DrawingKind::Surface || material.shadow_pipeline.is_none() {
            continue;
        }
        input.id.hash(&mut hasher);
        input.data_version.hash(&mut hasher);
        input.uniform_version.hash(&mut hasher);
        input.material_key.hash(&mut hasher);
        for texture in &input.textures {
            (texture.key, texture.version).hash(&mut hasher);
        }
        if material.shadow_reads_frame {
            frame.frame_uniforms.hash(&mut hasher);
        }
    }
    hasher.finish()
}
