//! Light that bounces between surfaces, found with voxels.
//!
//! Every opaque surface is drawn along the three axes into a cube of voxels, with a shader made
//! from its own (`shader::voxel_variant`), so that each voxel knows what light its two sides
//! send out. `voxels.wgsl` averages and shrinks that, and `voxel_cones.wgsl` traces cones
//! through it for every place of the prepass, see `screen_gi.rs`. The scene pass reads the
//! result, see `pbr_read_screen` in `pbr.wgsl`.
//!
//! The volume does not depend on the camera, so it is kept until something in it changes.

use std::hash::{Hash, Hasher};
use std::path::Path;

use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, Color, CommandEncoder,
    ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor, Device, ErrorFilter,
    Extent3d, FilterMode, LoadOp, MipmapFilterMode, Operations, PipelineLayoutDescriptor, Queue,
    RenderPass, RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, Sampler,
    SamplerBindingType, SamplerDescriptor, ShaderStages, StoreOp, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::pipeline::{
    FRAME_UNIFORM_SIZE, SCENE_FORMAT, VOXEL_TARGET_FORMAT, VOXEL_TARGET_SAMPLES,
    build_postprocess_pipeline_entry,
};
use crate::screen_gi::ScreenGi;
use crate::shader::{int_constant, read_shader_file, validate_wgsl};

const FILTER_SHADER: &str = "voxels.wgsl";
const CONE_SHADER: &str = "voxel_cones.wgsl";
const STORE_SHADER: &str = "inserts/voxel_store.wgsl";
/// The `VoxelVolume` of `voxel_volume.wgsl`.
const VOLUME_SIZE: u64 = 32;
/// Pixels of the target for each voxel, or thin triangles would miss some of them.
const PIXELS_PER_VOXEL: u32 = 2;

/// The cube that light bounces in, and how surfaces in it are lit.
pub struct VoxelInput<'a> {
    /// Its lowest corner, and the length of its sides.
    pub low: [f32; 3],
    pub size: f32,
    /// How many voxels it has along each side, a power of two.
    pub count: u32,
    /// Whether the two sides of a wall keep their own colors.
    pub two_sided: bool,
    /// The frame uniforms as this pass sees them, which has no camera of its own.
    pub frame_uniforms: &'a [u8],
}

impl VoxelInput<'_> {
    fn volume_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(VOLUME_SIZE as usize);
        for value in self.low.iter().chain([&(self.size / self.count as f32)]) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in [self.count, u32::from(self.two_sided), 0, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    pub fn check(&self) -> Result<(), String> {
        if self.frame_uniforms.len() != FRAME_UNIFORM_SIZE {
            return Err("the frame uniforms of the voxels do not fit the renderer".to_string());
        }
        if !self.count.is_power_of_two() || !(8..=256).contains(&self.count) {
            return Err(format!(
                "a voxel volume cannot have {} voxels along a side",
                self.count
            ));
        }
        Ok(())
    }
}

struct Volume {
    count: u32,
    sums: Buffer,
    colors: TextureView,
    normals: TextureView,
    levels: Texture,
    /// Nothing is ever drawn there, but a pass needs a target.
    target: TextureView,
    store: BindGroup,
    average: BindGroup,
    shrink: Vec<BindGroup>,
}

struct Passes {
    filter_source: String,
    cone_source: String,
    average: ComputePipeline,
    shrink_voxels: ComputePipeline,
    shrink_level: ComputePipeline,
    trace: RenderPipeline,
    blur: RenderPipeline,
    cone_layout: BindGroupLayout,
    sampler: Sampler,
    /// Voxels along each side of a compute group.
    group: u32,
    /// Bytes of the sums of one voxel.
    voxel_bytes: u64,
}

pub(crate) struct Voxels {
    /// What a voxel shader of a material binds as its fourth group. `None` if the GPU cannot
    /// write to a buffer from a fragment shader.
    pub store_layout: Option<BindGroupLayout>,
    /// The source that ends such a shader, read when a frame first needs it.
    pub store_source: String,
    passes: Option<Passes>,
    volume_buffer: Buffer,
    pub frame_buffer: Buffer,
    /// Made by the renderer, which knows what every shader reads. Dropped with it.
    pub frame_bind_group: Option<BindGroup>,
    volume: Option<Volume>,
    /// For the pass that traces, which draws what the blur reads, and for the blur.
    cone_bind_groups: Option<[BindGroup; 2]>,
    /// One texel while there are no voxels, since the scene pass binds it anyway.
    bounced: TextureView,
    traced: TextureView,
    active: bool,
    signature: Option<u64>,
}

impl Voxels {
    pub fn new(device: &Device) -> Self {
        let buffer = |label, size| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            store_layout: store_layout(device),
            store_source: String::new(),
            passes: None,
            volume_buffer: buffer("phanim voxel volume", VOLUME_SIZE),
            frame_buffer: buffer("phanim voxel frame uniforms", FRAME_UNIFORM_SIZE as u64),
            frame_bind_group: None,
            volume: None,
            cone_bind_groups: None,
            bounced: bounced_target(device, (1, 1)),
            traced: bounced_target(device, (1, 1)),
            active: false,
            signature: None,
        }
    }

    /// The light that bounces to each place of the prepass, for the scene pass.
    pub fn bounced(&self) -> &TextureView {
        &self.bounced
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Notice edited shaders. What materials store may have changed with theirs.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        self.signature = None;
        self.store_source.clear();
        if let Some(passes) = &self.passes
            && (read_shader_file(FILTER_SHADER, shader_dir)? != passes.filter_source
                || read_shader_file(CONE_SHADER, shader_dir)? != passes.cone_source)
        {
            self.passes = None;
            self.volume = None;
            self.cone_bind_groups = None;
        }
        Ok(())
    }

    /// Get ready for a frame. Returns whether the scene pass has another texture to read now.
    /// `new_screen` tells that the textures of `screen` were replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        camera_buffer: &Buffer,
        input: Option<&VoxelInput>,
        screen: &ScreenGi,
        new_screen: bool,
    ) -> Result<bool, String> {
        let input = input.filter(|_| screen.is_active());
        let (Some(input), Some(store_layout)) = (input, &self.store_layout) else {
            // The memory of a volume is too much to keep for nothing
            self.active = false;
            self.volume = None;
            self.cone_bind_groups = None;
            self.signature = None;
            return Ok(self.resize(device, (1, 1)));
        };
        self.active = true;
        if self.store_source.is_empty() {
            self.store_source = read_shader_file(STORE_SHADER, shader_dir)?;
        }
        if self.passes.is_none() {
            self.passes = Some(Passes::new(device, shader_dir, caches)?);
        }
        let passes = self.passes.as_ref().unwrap();
        if self
            .volume
            .as_ref()
            .is_none_or(|volume| volume.count != input.count)
        {
            // The old one goes first, since both may not fit in the memory of a small GPU
            self.volume = None;
            self.volume = Some(Volume::new(
                device,
                passes,
                store_layout,
                &self.volume_buffer,
                input.count,
            )?);
            self.cone_bind_groups = None;
            self.signature = None;
        }
        queue.write_buffer(&self.volume_buffer, 0, &input.volume_bytes());
        let size = screen.normals().texture().size();
        let resized = self.resize(device, (size.width, size.height));
        if new_screen {
            self.cone_bind_groups = None;
        }
        if let (Some(volume), Some(passes), None) =
            (&self.volume, &self.passes, &self.cone_bind_groups)
        {
            let levels = volume.levels.create_view(&Default::default());
            // What the first pass binds as its input is not read there
            self.cone_bind_groups = Some([screen.depths(), &self.traced].map(|traced| {
                bind(
                    device,
                    &passes.cone_layout,
                    0,
                    &[
                        camera_buffer.as_entire_binding(),
                        self.volume_buffer.as_entire_binding(),
                        BindingResource::TextureView(screen.normals()),
                        BindingResource::TextureView(screen.depths()),
                        BindingResource::TextureView(&volume.colors),
                        BindingResource::TextureView(&volume.normals),
                        BindingResource::TextureView(&levels),
                        BindingResource::Sampler(&passes.sampler),
                        BindingResource::TextureView(traced),
                    ],
                )
            }));
        }
        Ok(resized)
    }

    fn resize(&mut self, device: &Device, size: (u32, u32)) -> bool {
        let old = self.bounced.texture().size();
        if (old.width, old.height) == size {
            return false;
        }
        self.bounced = bounced_target(device, size);
        self.traced = bounced_target(device, size);
        true
    }

    /// Whether the volume has to be filled again, for surfaces with this hash.
    pub fn needs_filling(&mut self, input: &VoxelInput, surfaces: u64, reads_time: bool) -> bool {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        surfaces.hash(&mut hasher);
        input.volume_bytes().hash(&mut hasher);
        let time = if reads_time { 0..0 } else { TIME };
        input.frame_uniforms[..time.start].hash(&mut hasher);
        input.frame_uniforms[time.end..].hash(&mut hasher);
        let signature = Some(hasher.finish());
        let changed = self.signature != signature;
        self.signature = signature;
        changed
    }

    /// Draw what `draw` records, three times for the three axes, and filter it.
    pub fn encode_volume(
        &self,
        encoder: &mut CommandEncoder,
        draw: impl FnOnce(&mut RenderPass<'_>),
    ) {
        let (Some(passes), Some(volume)) = (&self.passes, &self.volume) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim voxels"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &volume.target,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(3, &volume.store, &[]);
        draw(&mut pass);
        drop(pass);

        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("phanim voxel filter"),
            timestamp_writes: None,
        });
        let mut run = |pipeline, bind_group, size: u32| {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            let groups = size.div_ceil(passes.group);
            pass.dispatch_workgroups(groups, groups, groups);
        };
        run(&passes.average, &volume.average, volume.count);
        for (level, bind_group) in volume.shrink.iter().enumerate() {
            let pipeline = if level == 0 {
                &passes.shrink_voxels
            } else {
                &passes.shrink_level
            };
            run(pipeline, bind_group, volume.count >> (level + 1));
        }
    }

    /// Find the light that bounces to what the prepass has drawn.
    pub fn encode_cones(&self, encoder: &mut CommandEncoder) {
        let (Some(passes), Some(bind_groups)) = (&self.passes, &self.cone_bind_groups) else {
            return;
        };
        for (target, pipeline, bind_group) in [
            (&self.traced, &passes.trace, &bind_groups[0]),
            (&self.bounced, &passes.blur, &bind_groups[1]),
        ] {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim voxel cones"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: target,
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
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

/// The bytes of `FrameUniforms.time`.
const TIME: std::ops::Range<usize> = 112..116;

fn bounced_target(device: &Device, size: (u32, u32)) -> TextureView {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("phanim bounced light"),
        size: Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: SCENE_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    texture.create_view(&Default::default())
}

/// A bind group whose bindings follow each other.
fn bind(
    device: &Device,
    layout: &BindGroupLayout,
    first: u32,
    resources: &[BindingResource],
) -> BindGroup {
    let entries: Vec<BindGroupEntry> = (first..)
        .zip(resources)
        .map(|(binding, resource)| BindGroupEntry {
            binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("phanim voxel bind group"),
        layout,
        entries: &entries,
    })
}

fn uniforms() -> BindingType {
    BindingType::Buffer {
        ty: BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn store_layout(device: &Device) -> Option<BindGroupLayout> {
    let entry = |binding, visibility, ty| BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    };
    // A device does not tell whether its adapter has FRAGMENT_WRITABLE_STORAGE, but refuses
    // the layout without it
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("phanim voxel store layout"),
        entries: &[
            entry(0, ShaderStages::VERTEX_FRAGMENT, uniforms()),
            entry(
                1,
                ShaderStages::FRAGMENT,
                BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        ],
    });
    pollster::block_on(scope.pop()).is_none().then_some(layout)
}

impl Volume {
    fn new(
        device: &Device,
        passes: &Passes,
        store_layout: &BindGroupLayout,
        volume_buffer: &Buffer,
        count: u32,
    ) -> Result<Self, String> {
        let bytes = passes.voxel_bytes * u64::from(count).pow(3);
        let limits = device.limits();
        if bytes
            > limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        {
            return Err(format!(
                "this GPU cannot hold {count} voxels along each side"
            ));
        }
        let sums = device.create_buffer(&BufferDescriptor {
            label: Some("phanim voxel sums"),
            size: bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let texture = |label, (width, height), levels, format| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: height,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: TextureDimension::D3,
                format,
                usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let colors = texture("phanim voxel colors", (2 * count, count), 1, SCENE_FORMAT)
            .create_view(&Default::default());
        let normals = texture(
            "phanim voxel normals",
            (count, count),
            1,
            TextureFormat::Rgba8Snorm,
        )
        .create_view(&Default::default());
        let level_count = count.ilog2();
        let levels = texture(
            "phanim voxel levels",
            (6 * (count / 2), count / 2),
            level_count,
            SCENE_FORMAT,
        );
        let level_views: Vec<TextureView> = (0..level_count)
            .map(|level| {
                levels.create_view(&TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();

        let view = BindingResource::TextureView;
        let mut shrink = vec![
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim voxel bind group"),
                layout: &passes.shrink_voxels.get_bind_group_layout(0),
                entries: &[
                    (0, volume_buffer.as_entire_binding()),
                    (4, view(&colors)),
                    (5, view(&normals)),
                    (6, view(&level_views[0])),
                ]
                .map(|(binding, resource)| BindGroupEntry { binding, resource }),
            }),
        ];
        let layout = passes.shrink_level.get_bind_group_layout(0);
        for pair in level_views.windows(2) {
            shrink.push(bind(device, &layout, 6, &[view(&pair[1]), view(&pair[0])]));
        }
        let size = PIXELS_PER_VOXEL * count;
        let target = device.create_texture(&TextureDescriptor {
            label: Some("phanim voxel target"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: VOXEL_TARGET_SAMPLES,
            dimension: TextureDimension::D2,
            format: VOXEL_TARGET_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        Ok(Self {
            count,
            store: bind(
                device,
                store_layout,
                0,
                &[volume_buffer.as_entire_binding(), sums.as_entire_binding()],
            ),
            average: bind(
                device,
                &passes.average.get_bind_group_layout(0),
                0,
                &[
                    volume_buffer.as_entire_binding(),
                    sums.as_entire_binding(),
                    view(&colors),
                    view(&normals),
                ],
            ),
            shrink,
            sums,
            colors,
            normals,
            levels,
            target: target.create_view(&Default::default()),
        })
    }

    /// Bytes on the GPU of the sums and of all textures.
    fn bytes(&self) -> u64 {
        let texels = |texture: &Texture| -> u64 {
            (0..texture.mip_level_count())
                .map(|level| {
                    let size = texture.size().mip_level_size(level, TextureDimension::D3);
                    u64::from(size.width)
                        * u64::from(size.height)
                        * u64::from(size.depth_or_array_layers)
                })
                .sum()
        };
        let target = self.target.texture().size();
        self.sums.size()
            + 8 * (texels(self.colors.texture()) + texels(&self.levels))
            + 4 * texels(self.normals.texture())
            + u64::from(target.width * target.height * VOXEL_TARGET_SAMPLES)
    }
}

impl Voxels {
    /// Bytes on the GPU of what holds the voxels, 0 if there are none.
    pub fn bytes(&self) -> u64 {
        self.volume.as_ref().map_or(0, Volume::bytes)
    }
}

impl Passes {
    fn new(device: &Device, shader_dir: &Path, caches: &mut ShaderCaches) -> Result<Self, String> {
        let filter_source = read_shader_file(FILTER_SHADER, shader_dir)?;
        let cone_source = read_shader_file(CONE_SHADER, shader_dir)?;
        validate_wgsl(&filter_source)?;
        validate_wgsl(&cone_source)?;
        let constant = |name| {
            int_constant(&filter_source, name)
                .ok_or_else(|| format!("{FILTER_SHADER} no longer declares {name}"))
        };
        let group = constant("GROUP")?;
        let words = constant("VOXEL_SIDES")? + constant("VOXEL_SUMS")?;

        let module = caches.module(device, &filter_source)?;
        let compute = |entry_point| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("phanim voxel filter"),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |filterable, view_dimension| BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        };
        let cone_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim voxel cone layout"),
            entries: &[
                entry(0, uniforms()),
                entry(1, uniforms()),
                entry(2, texture(false, TextureViewDimension::D2)),
                entry(3, texture(false, TextureViewDimension::D2)),
                entry(4, texture(true, TextureViewDimension::D3)),
                entry(5, texture(true, TextureViewDimension::D3)),
                entry(6, texture(true, TextureViewDimension::D3)),
                entry(7, BindingType::Sampler(SamplerBindingType::Filtering)),
                entry(8, texture(false, TextureViewDimension::D2)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim voxel cone pipeline layout"),
            bind_group_layouts: &[Some(&cone_layout)],
            immediate_size: 0,
        });
        let cone_module = caches.module(device, &cone_source)?;
        let cones = |entry_point| {
            build_postprocess_pipeline_entry(
                device,
                &pipeline_layout,
                &cone_module,
                entry_point,
                SCENE_FORMAT,
                1,
                None,
            )
        };
        Ok(Self {
            average: compute("average_sums"),
            shrink_voxels: compute("shrink_voxels"),
            shrink_level: compute("shrink_level"),
            trace: cones("fs_trace"),
            blur: cones("fs_blur"),
            cone_layout,
            sampler: device.create_sampler(&SamplerDescriptor {
                label: Some("phanim voxel sampler"),
                address_mode_u: AddressMode::ClampToEdge,
                address_mode_v: AddressMode::ClampToEdge,
                address_mode_w: AddressMode::ClampToEdge,
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                mipmap_filter: MipmapFilterMode::Linear,
                ..Default::default()
            }),
            group,
            voxel_bytes: 4 * u64::from(words),
            filter_source,
            cone_source,
        })
    }
}
