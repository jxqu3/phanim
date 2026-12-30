//! The engine renderer: what it is given and keeps, and readback. `frame/` draws the frames.

use std::collections::HashMap;
use std::path::PathBuf;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBinding, BufferBindingType, BufferDescriptor, BufferUsages, CommandEncoderDescriptor,
    CompareFunction, Extent3d, FilterMode, LoadOp, MipmapFilterMode, Operations,
    RenderPassColorAttachment, RenderPassDescriptor, Sampler, SamplerDescriptor, ShaderStages,
    StoreOp, Texture, TextureDescriptor, TextureDimension, TextureUsages, TextureView,
    TextureViewDescriptor,
};

use crate::acceleration::{AccelerationBudget, AccelerationStats, AccelerationStructures};
use crate::brdf_table::BrdfTable;
use crate::device::LossWatch;
use crate::environment::{Environment, EnvironmentInput};
use crate::frame::{BundlingState, DrawState, DrawStats, Group, SurfaceDraw};
use crate::glass::{Glass, GlassViews};
use crate::material::{Material, MaterialDesc, ShaderCaches, make_ray_tracing_layout};
use crate::memory::MemoryReport;
use crate::pipeline::{FRAME_UNIFORM_SIZE, SHADOW_DEPTH_FORMAT, SceneExtra};
use crate::postprocess::{EffectDesc, PostProcessCache};
use crate::readback::{ReadbackRing, ReadbackScratch, padded_row, read_output_rgba};
use crate::reflections::Reflections;
use crate::resources::{ResourceStore, RtAtlas, TextureKind, TextureUpload};
use crate::screen_gi::{ScreenGi, ScreenGiInput};
use crate::screen_shadows::ScreenShadows;
use crate::shadow_mips::{ShadowMips, create_nearest_depths, level_view};
use crate::shadow_tints::ShadowTints;
use crate::shared_buffer::SharedBuffer;
use crate::targets::RenderTargets;
use crate::temporal::TemporalHistory;
use crate::timing::{CpuTimer, GpuTimer, Section, WhenBusy, whole_sections};
use crate::voxels::{VoxelInput, Voxels};

const DEFAULT_UNIFORM_BLOCKS: u64 = 256;
const DEFAULT_RECORDS: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum BufferKey {
    Uniform(u32),
    Data(u32),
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
    pub(crate) fn upload(&self, mips: bool) -> TextureUpload {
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
    /// The members of that block in WGSL.
    pub lighting_members: &'a str,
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
    /// Whether opaque PBR surfaces reflect what is on the screen and in the voxels. Not in frames
    /// with ray tracing.
    pub reflections: bool,
    /// How often glass may take a new look at what was drawn before it, so that it shows the glass
    /// behind it. Each look costs a blurred copy of the picture.
    pub glass_layers: u32,
    /// The tone curve, a `TONE_MAPPING_*` constant of tonemap.wgsl.
    pub tone_mapping: u32,
    /// What light is multiplied by before the tone curve.
    pub exposure: f32,
    /// Asks for motion data and frame history, see `temporal.rs`. A changed
    /// value drops the history, as after a timeline seek.
    pub history_epoch: Option<u64>,
}

/// One light's part of the shadow map, and what it is drawn with.
pub(crate) struct ShadowLayer {
    pub(crate) view: TextureView,
    /// What the smaller levels are drawn with, made when a light needs them.
    pub(crate) level_passes: Option<Vec<(TextureView, BindGroup)>>,
    pub(crate) frame_buffer: Buffer,
    pub(crate) bind_group: BindGroup,
    pub(crate) signature: u64,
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

/// All layers of a texture, also if it has only one.
pub(crate) fn array_view(texture: &Texture) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_frame_bind_group(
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
    shadow_tints: &ShadowTints,
    glass: Option<&GlassViews>,
) -> BindGroup {
    // See inserts/glass.wgsl
    let screen = match glass {
        Some(glass) => [glass.picture, glass.nearest, glass.far_side],
        None => [
            screen_gi.visibility(),
            screen_gi.normals(),
            voxels.bounced(),
        ],
    };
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
                resource: BindingResource::TextureView(&array_view(shadow_nearest)),
            },
            BindGroupEntry {
                binding: 10,
                resource: BindingResource::TextureView(screen[0]),
            },
            BindGroupEntry {
                binding: 11,
                resource: BindingResource::TextureView(screen[1]),
            },
            BindGroupEntry {
                binding: 12,
                resource: BindingResource::TextureView(screen[2]),
            },
            BindGroupEntry {
                binding: 13,
                resource: BindingResource::TextureView(voxels.levels()),
            },
            BindGroupEntry {
                binding: 14,
                resource: voxels.grid().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 15,
                resource: BindingResource::Sampler(voxels.sampler()),
            },
            BindGroupEntry {
                binding: 16,
                resource: voxels.lamps.buffer().as_entire_binding(),
            },
            BindGroupEntry {
                binding: 17,
                resource: BindingResource::TextureView(screen_gi.shadows()),
            },
            BindGroupEntry {
                binding: 18,
                resource: BindingResource::TextureView(&shadow_tints.view),
            },
        ],
    })
}

pub struct Renderer {
    /// Kept alive for the device's lifetime. Empty when the renderer shares a
    /// window's device: the device handle keeps the adapter and instance alive.
    _instance: Option<wgpu::Instance>,
    _adapter: Option<wgpu::Adapter>,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) shader_dir: PathBuf,
    pub(crate) frame_layout: BindGroupLayout,
    pub(crate) shadow_frame_layout: BindGroupLayout,
    pub(crate) frame_buffer: Buffer,
    pub(crate) frame_bind_group: BindGroup,
    pub(crate) shadow_frame_bind_group: BindGroup,
    pub(crate) frame_uniforms: Vec<u8>,
    pub(crate) brdf_table: BrdfTable,
    pub(crate) lighting_buffer: Buffer,
    pub(crate) lighting_uniforms: Vec<u8>,
    pub(crate) environment: Environment,
    /// Comparing one texel of the shadow map, and four with a blend.
    pub(crate) shadow_samplers: [Sampler; 2],
    /// The nearest depths of areas of the shadow map, for soft shadows.
    pub(crate) shadow_nearest: Texture,
    /// Built with the first soft shadow.
    pub(crate) shadow_mips: Option<ShadowMips>,
    pub(crate) shadow_view: TextureView,
    pub(crate) shadow_size: u32,
    pub(crate) shadow_layers: [ShadowLayer; SHADOW_LAYERS],
    pub(crate) shadow_batches: Vec<SurfaceDraw>,
    pub(crate) screen_gi: ScreenGi,
    /// Built when a frame first needs it.
    pub(crate) screen_shadows: Option<ScreenShadows>,
    pub(crate) voxels: Voxels,
    pub(crate) reflections: Reflections,
    pub(crate) glass: Glass,
    /// The frame bind group for glass, made when it is needed.
    pub(crate) glass_bind_group: Option<BindGroup>,
    /// What is drawn after the scene pass of this frame, see `frame/see_through.rs`.
    pub(crate) groups: Vec<Group>,
    pub(crate) shadow_tints: ShadowTints,
    pub(crate) tint_batches: Vec<SurfaceDraw>,
    /// Whether anything casts such a shadow.
    pub(crate) has_tints: bool,
    /// What Python has yet to tell the user, see `take_warnings`.
    pub(crate) warnings: Vec<String>,
    pub(crate) mobject_layout: BindGroupLayout,
    pub(crate) ray_tracing_layout: Option<BindGroupLayout>,
    pub(crate) ray_tracing_bind_group: Option<BindGroup>,
    pub(crate) rt_atlas: RtAtlas,
    pub(crate) rt_atlas_sampler: Sampler,
    _rt_dummy_texture: Texture,
    pub(crate) rt_dummy_view: TextureView,
    pub(crate) shared_resource_layout: BindGroupLayout,
    pub(crate) caches: ShaderCaches,
    pub(crate) materials: HashMap<String, Material>,
    pub(crate) shared_buffers: HashMap<BufferKey, SharedBuffer>,
    pub(crate) resources: ResourceStore,
    pub(crate) targets: RenderTargets,
    pub(crate) post: PostProcessCache,
    pub(crate) draws: HashMap<u64, DrawState>,
    pub(crate) ordered_ids: Vec<u64>,
    pub(crate) runs: Vec<Vec<usize>>,
    pub(crate) run_lengths: Vec<usize>,
    pub(crate) bundling: BundlingState,
    pub(crate) samples: u32,
    /// What the last scene pass drew besides colors.
    pub(crate) extra: SceneExtra,
    pub(crate) ray_tracing_supported: bool,
    pub(crate) acceleration: Option<AccelerationStructures>,
    /// Present only while frames ask for a history.
    pub(crate) temporal: Option<TemporalHistory>,
    /// Present only while GPU timing is switched on.
    pub(crate) timer: Option<GpuTimer>,
    cpu_timer: Option<CpuTimer>,
    pub(crate) draw_stats: DrawStats,
    /// Told apart by it when their times arrive, see [`Self::take_gpu_timings`].
    pub(crate) frame_number: u64,
    pub(crate) readback_rings: HashMap<u64, ReadbackRing>,
    pub(crate) next_ring: u64,
    pub(crate) readback_scratch: ReadbackScratch,
    pub(crate) loss: LossWatch,
}

impl Renderer {
    pub fn new(shader_dir: PathBuf, bundle: bool) -> Result<Self, String> {
        let (device, queue) = crate::device::renderer_device()?;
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
        let loss = LossWatch::of(&device);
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
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 11,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 12,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 13,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                lighting_block(14),
                BindGroupLayoutEntry {
                    binding: 15,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                lighting_block(16),
                BindGroupLayoutEntry {
                    binding: 17,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 18,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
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
        let voxels = Voxels::new(&device, &queue);
        let shadow_tints = ShadowTints::new(&device, 1);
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
            &shadow_tints,
            None,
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
            screen_shadows: None,
            voxels,
            reflections: Reflections::default(),
            glass: Glass::default(),
            glass_bind_group: None,
            groups: Vec::new(),
            shadow_tints,
            tint_batches: Vec::new(),
            has_tints: false,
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
            runs: Vec::new(),
            run_lengths: Vec::new(),
            bundling: BundlingState::new(bundle),
            samples: 1,
            extra: SceneExtra::Nothing,
            ray_tracing_supported,
            acceleration: ray_tracing_supported
                .then(|| AccelerationStructures::new(AccelerationBudget::default())),
            temporal: None,
            timer: None,
            cpu_timer: None,
            draw_stats: DrawStats::default(),
            frame_number: 0,
            readback_rings: HashMap::new(),
            next_ring: 1,
            readback_scratch: ReadbackScratch::new(),
            loss,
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
        if let Some(shadows) = &self.screen_shadows
            && !shadows.is_current(&self.shader_dir)?
        {
            self.screen_shadows = None;
        }
        self.voxels.reload(&self.shader_dir)?;
        self.reflections.reload(&self.shader_dir)?;
        self.glass.reload(&self.shader_dir)?;
        self.glass_bind_group = None;
        self.post.reload(&self.device, &self.shader_dir)?;
        self.brdf_table
            .reload(&self.device, &self.queue, &self.shader_dir)
    }

    /// Whether this renderer's device has hardware ray queries enabled.
    pub fn ray_tracing_supported(&self) -> bool {
        self.ray_tracing_supported
    }

    /// How much the last frame drew.
    pub fn draw_stats(&self) -> &DrawStats {
        &self.draw_stats
    }

    /// How many lamps lit surfaces directly in the last frame.
    pub fn lamp_count(&self) -> usize {
        self.voxels.lamps.count()
    }

    /// What takes up the memory of the GPU, along with that of a window which shares the device.
    pub fn memory_report(&self) -> Option<MemoryReport> {
        MemoryReport::of(&self.device)
    }

    /// The name of the GPU this renderer draws with.
    pub fn adapter_name(&self) -> String {
        self.device.adapter_info().name
    }

    /// The graphics API it is reached through, such as `Vulkan`.
    pub fn backend_name(&self) -> String {
        match self.device.adapter_info().backend {
            wgpu::Backend::Dx12 => "DirectX 12".to_string(),
            other => format!("{other:?}"),
        }
    }

    /// Time the GPU sections of each following frame. Returns whether timing is
    /// on, which it cannot be without the device's timestamp features.
    pub fn set_gpu_timing(&mut self, wanted: Option<WhenBusy>) -> bool {
        if wanted != self.timer.as_ref().map(GpuTimer::when_busy) {
            self.timer = wanted.and_then(|busy| GpuTimer::new(&self.device, &self.queue, busy));
        }
        self.timer.is_some()
    }

    /// The number that the times of the next frame are given with.
    pub fn set_frame_number(&mut self, number: u64) {
        self.frame_number = number;
    }

    /// The frames whose GPU times have arrived, with their parts (`post/bloom`). Never waits.
    pub fn take_gpu_timings(&mut self) -> Result<Vec<(u64, Vec<Section>)>, String> {
        match &mut self.timer {
            Some(timer) => timer.take(&self.device),
            None => Ok(Vec::new()),
        }
    }

    /// Time the stages of each following frame on the CPU.
    pub fn set_cpu_timing(&mut self, enabled: bool) {
        self.cpu_timer = enabled.then(CpuTimer::new);
    }

    /// Start timing a frame, for callers with work of their own ahead of `render_frame`.
    pub fn start_laps(&mut self) {
        if let Some(timer) = &mut self.cpu_timer {
            timer.start();
        }
    }

    /// End a stage of the frame, while timing is on.
    pub fn lap(&mut self, stage: &'static str) {
        if let Some(timer) = &mut self.cpu_timer {
            timer.lap(stage);
        }
    }

    /// The stages of the last frame and their milliseconds. Empty while timing is off.
    pub fn cpu_timings(&self) -> &[Section] {
        self.cpu_timer.as_ref().map_or(&[], CpuTimer::laps)
    }

    /// Wait for the last frame and return `(section, milliseconds)` pairs:
    /// `accel`, `shadow`, `sky` (on frames that draw it again), `voxels` (on frames that
    /// fill them again), `prepass` and `ao` (on frames with ambient occlusion), `soft`
    /// (on those that also have shadow maps), `lamps` (on frames that light with some
    /// directly), `cones` (on frames with voxels), `depth` (on frames with ambient occlusion), `scene`,
    /// `reflections` (on frames that have some), `glass` (likewise), `temporal` (on frames with a history) and `post` (which holds the RT denoise).
    /// Empty while timing is off.
    pub fn gpu_timings(&mut self) -> Result<Vec<Section>, String> {
        match &mut self.timer {
            Some(timer) => Ok(whole_sections(&timer.read_last(&self.device)?)),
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
            state.texture_signature.clear();
        }
        Ok(())
    }

    pub(crate) fn ensure_buffer(&mut self, key: BufferKey) -> Result<(), String> {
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
    pub(crate) fn forget_shadows(&mut self) {
        for layer in &mut self.shadow_layers {
            layer.signature = u64::MAX;
        }
    }

    pub(crate) fn ensure_shadow_target(
        &mut self,
        shadows: bool,
        resolution: u32,
    ) -> Result<(), String> {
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
    pub(crate) fn rebind_frame(&mut self) {
        self.frame_bind_group = self.make_frame_bind_group(None);
        self.glass_bind_group = None;
        self.voxels.forget_bind_groups();
        self.bundling.invalidate();
    }

    pub(crate) fn make_frame_bind_group(&self, glass: Option<&GlassViews>) -> BindGroup {
        create_frame_bind_group(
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
            &self.shadow_tints,
            glass,
        )
    }

    pub(crate) fn write_lighting_uniforms(&mut self, uniforms: &[u8]) {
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

    /// Whether light can bounce in a voxel volume on this GPU.
    pub fn voxels_supported(&self) -> bool {
        self.voxels.store_layout.is_some()
    }

    /// Whether surfaces that stay as they are are only drawn into the voxels once. It makes no
    /// difference to a frame, which tests make sure of.
    pub fn keep_voxels(&mut self, keeps: bool) {
        self.voxels.keeps_still = keeps;
    }

    /// How many voxel cubes the last frame filled without drawing all surfaces again.
    pub fn restored_cubes(&self) -> usize {
        self.voxels.restored
    }

    /// Bytes on the GPU of the voxel volume, 0 if the last frame had none.
    pub fn voxel_bytes(&self) -> u64 {
        self.voxels.bytes()
    }

    /// What went wrong in the last frames without stopping them, once.
    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.warnings)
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
        .map_err(|error| self.loss.explain(error))
    }

    /// Read back a texture of the last frame's motion data or history, as its
    /// width, height and bytes. `None` if the frame had none.
    /// `"noise"` and `"unshadowed"` (see `NoiseTargets`), `"visibility"` (see
    /// `screen_gi.rs`), `"bounced"` (see `voxels.rs`) and `"surroundings"` (see `reflections.rs`) need no history. The rows of those with one channel are padded to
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
            ("surroundings", _) => self.reflections.surroundings(),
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
        let mut timer = GpuTimer::new(&self.device, &self.queue, WhenBusy::Wait);
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("phanim offscreen"),
            });
        if let Some(timer) = &mut timer {
            timer.start(&self.device, &mut encoder, 0);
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
        let ms = match &mut timer {
            Some(timer) => {
                timer.submitted();
                timer.read_last(&self.device)?.first().map(|(_, ms)| *ms)
            }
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
            .map_err(|error| self.loss.explain(error))
    }

    pub fn readback_drain(&mut self, id: u64) -> Result<Vec<Vec<u8>>, String> {
        let ring = self
            .readback_rings
            .get_mut(&id)
            .ok_or_else(|| format!("readback ring {id} not found"))?;
        ring.drain(&self.device)
            .map_err(|error| self.loss.explain(error))
    }

    pub fn drop_readback_ring(&mut self, id: u64) {
        self.readback_rings.remove(&id);
    }

    /// The material of a drawing, and the versions of its records and uniforms, if the
    /// last frame had it. A frame may leave out the bytes of these versions.
    pub fn held_versions(&self, id: u64) -> Option<(&str, u64, u64)> {
        self.draws.get(&id).map(DrawState::held_versions)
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
