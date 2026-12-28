//! Light that bounces between surfaces, found with voxels.
//!
//! Every opaque surface is drawn along the three axes into cubes of voxels, with a shader made
//! from its own (`shader::voxel_variant`), so that each voxel knows what light its two sides
//! send out. `voxels.wgsl` averages and shrinks that, and `voxel_cones.wgsl` traces cones
//! through it for every place of the prepass, see `screen_gi.rs`. The scene pass reads the
//! result, see `pbr_read_screen` in `pbr.wgsl`.
//!
//! The cubes lie within each other, see `place_voxels` in `pbr_quality.py`. What they hold does
//! not depend on the camera, so each is kept until it moves or something in it changes.
//!
//! For a second bounce, they are filled again with surfaces that are also lit by what the first
//! time has left in `Volume::first_levels`. Those depend on all cubes at once.

use std::hash::{DefaultHasher, Hash, Hasher};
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
/// The structs of the same names in `voxel_volume.wgsl`.
const VOXEL_VOLUME_SIZE: u64 = 32;
const VOXEL_GRID_SIZE: u64 = 128;
/// `VOXEL_MOST_CUBES` there.
pub const MOST_CUBES: usize = 3;
/// Pixels of the target for each voxel, or thin triangles would miss some of them.
pub(crate) const PIXELS_PER_VOXEL: u32 = 2;

/// One of the cubes that light bounces in.
pub struct VoxelCube<'a> {
    /// Its lowest corner, and the length of its sides.
    pub low: [f32; 3],
    pub size: f32,
    /// How far from the center of the grid cones use it, and which share of them.
    pub reach: f32,
    pub share: f32,
    /// The frame uniforms as this pass sees them, which has no camera of its own.
    pub frame_uniforms: &'a [u8],
}

/// All cubes, from the finest to the widest, and how light travels in them.
pub struct VoxelInput<'a> {
    pub cubes: Vec<VoxelCube<'a>>,
    pub center: [f32; 3],
    /// The outer share of the reach in which cones leave a cube one by one.
    pub edge: f32,
    /// How many voxels each cube has along each side, a power of two.
    pub count: u32,
    /// How many cones each texel of the prepass traces.
    pub cones: u32,
    /// Whether light bounces twice.
    pub two_bounces: bool,
    pub intensity: f32,
    /// What the light of the sky is multiplied by, 0 without one.
    pub sky_light: f32,
}

fn bytes_of(numbers: &[f32]) -> impl Iterator<Item = u8> + '_ {
    numbers.iter().flat_map(|number| number.to_le_bytes())
}

impl VoxelInput<'_> {
    fn volume_bytes(&self, index: usize, adds_bounce: bool) -> Vec<u8> {
        let cube = &self.cubes[index];
        let mut bytes: Vec<u8> = bytes_of(&cube.low).collect();
        bytes.extend(bytes_of(&[cube.size / self.count as f32]));
        for value in [self.count, index as u32, u32::from(adds_bounce), 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn grid_bytes(&self) -> Vec<u8> {
        let mut corners = [[0.0; 4]; MOST_CUBES];
        let (mut reach, mut shares) = ([0.0; 4], [0.0; 4]);
        for (index, cube) in self.cubes.iter().enumerate() {
            corners[index][..3].copy_from_slice(&cube.low);
            corners[index][3] = cube.size / self.count as f32;
            reach[index] = cube.reach;
            shares[index] = cube.share;
        }
        let mut bytes: Vec<u8> = bytes_of(corners.as_flattened()).collect();
        bytes.extend(bytes_of(&self.center));
        bytes.extend(bytes_of(&[self.edge]));
        bytes.extend(bytes_of(&reach));
        bytes.extend(bytes_of(&shares));
        for value in [self.cubes.len() as u32, self.count, self.cones] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes.extend(bytes_of(&[self.intensity, self.sky_light, 0.0, 0.0, 0.0]));
        bytes
    }

    pub fn check(&self) -> Result<(), String> {
        if self
            .cubes
            .iter()
            .any(|cube| cube.frame_uniforms.len() != FRAME_UNIFORM_SIZE)
        {
            return Err("the frame uniforms of the voxels do not fit the renderer".to_string());
        }
        if self.cubes.is_empty() || self.cubes.len() > MOST_CUBES {
            return Err(format!(
                "light cannot bounce in {} voxel cubes",
                self.cubes.len()
            ));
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

/// The blurred levels of all cubes, and what they are made with.
struct Levels {
    texture: Texture,
    view: TextureView,
    /// For each cube, a bind group for each level.
    shrink: Vec<Vec<BindGroup>>,
}

/// What a cube is filled with, the first and the second time.
struct Fill {
    volume_buffers: [Buffer; 2],
    store: [BindGroup; 2],
    average: BindGroup,
}

struct Volume {
    count: u32,
    /// One cube after the other uses them.
    sums: Buffer,
    colors: TextureView,
    normals: TextureView,
    levels: Levels,
    /// After the first bounce, if there is a second one.
    first_levels: Option<Levels>,
    /// Nothing is ever drawn there, but a pass needs a target.
    target: TextureView,
    fills: Vec<Fill>,
}

struct Passes {
    filter_source: String,
    cone_source: String,
    average: ComputePipeline,
    shrink_voxels: ComputePipeline,
    shrink_level: ComputePipeline,
    trace: RenderPipeline,
    /// In the order they are drawn.
    blurs: [RenderPipeline; 3],
    cone_layout: BindGroupLayout,
    /// Voxels along each side of a compute group.
    group: u32,
    /// Bytes of the sums of one voxel, and of what glows in a block of 2 by 2 by 2.
    voxel_bytes: u64,
    block_bytes: u64,
    /// How many tiles the blurred levels have next to each other.
    tiles: u32,
}

pub(crate) struct Voxels {
    /// What a voxel shader of a material binds as its fourth group. `None` if the GPU cannot
    /// write to a buffer from a fragment shader.
    pub store_layout: Option<BindGroupLayout>,
    /// The source that ends such a shader, read when a frame first needs it.
    pub store_source: String,
    passes: Option<Passes>,
    grid_buffer: Buffer,
    /// One for each cube.
    pub frame_buffers: [Buffer; MOST_CUBES],
    /// Made by the renderer, which knows what every shader reads. Dropped with it.
    pub frame_bind_groups: Vec<BindGroup>,
    volume: Option<Volume>,
    /// For the pass that traces, then for blurs that read `traced` and that read `bounced`.
    cone_bind_groups: Option<[BindGroup; 3]>,
    /// One texel while there are no voxels, since the scene pass binds it anyway.
    bounced: TextureView,
    traced: TextureView,
    no_levels: TextureView,
    sampler: Sampler,
    active: bool,
    signatures: [Option<u64>; MOST_CUBES],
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
            grid_buffer: buffer("phanim voxel grid", VOXEL_GRID_SIZE),
            frame_buffers: std::array::from_fn(|_| {
                buffer("phanim voxel frame uniforms", FRAME_UNIFORM_SIZE as u64)
            }),
            frame_bind_groups: Vec::new(),
            volume: None,
            cone_bind_groups: None,
            bounced: bounced_target(device, (1, 1)),
            traced: bounced_target(device, (1, 1)),
            no_levels: volume_texture(device, "phanim no voxels", (1, 1, 1), 1, SCENE_FORMAT)
                .create_view(&Default::default()),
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
            active: false,
            signatures: [None; MOST_CUBES],
        }
    }

    /// The light that bounces to each place of the prepass, for the scene pass.
    pub fn bounced(&self) -> &TextureView {
        &self.bounced
    }

    /// The blurred voxels, for surfaces that trace cones of their own.
    pub fn levels(&self) -> &TextureView {
        self.volume
            .as_ref()
            .map_or(&self.no_levels, |volume| &volume.levels.view)
    }

    /// The same for surfaces while they are drawn into the cubes.
    pub fn levels_to_fill_with(&self) -> &TextureView {
        self.volume
            .as_ref()
            .and_then(|volume| volume.first_levels.as_ref())
            .map_or(self.levels(), |levels| &levels.view)
    }

    pub fn grid(&self) -> &Buffer {
        &self.grid_buffer
    }

    pub fn sampler(&self) -> &Sampler {
        &self.sampler
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Bind everything again, after a texture that is not from here was replaced.
    pub fn forget_bind_groups(&mut self) {
        self.frame_bind_groups.clear();
        self.cone_bind_groups = None;
    }

    /// Notice edited shaders. What materials store may have changed with theirs.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        self.signatures = [None; MOST_CUBES];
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
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        input: Option<&VoxelInput>,
        screen: &ScreenGi,
    ) -> Result<bool, String> {
        let input = input.filter(|_| screen.is_active());
        let (Some(input), Some(store_layout)) = (input, &self.store_layout) else {
            // The memory of a volume is too much to keep for nothing
            self.active = false;
            self.cone_bind_groups = None;
            self.signatures = [None; MOST_CUBES];
            let had_volume = self.volume.take().is_some();
            return Ok(self.resize(device, (1, 1)) || had_volume);
        };
        self.active = true;
        if self.store_source.is_empty() {
            self.store_source = read_shader_file(STORE_SHADER, shader_dir)?;
        }
        if self.passes.is_none() {
            self.passes = Some(Passes::new(device, shader_dir, caches)?);
        }
        let passes = self.passes.as_ref().unwrap();
        let fits = self.volume.as_ref().is_some_and(|volume| {
            volume.count == input.count
                && volume.fills.len() == input.cubes.len()
                && volume.first_levels.is_some() == input.two_bounces
        });
        if !fits {
            // The old one goes first, since both may not fit in the memory of a small GPU
            self.volume = None;
            self.cone_bind_groups = None;
            self.signatures = [None; MOST_CUBES];
            self.volume = Some(Volume::new(device, passes, store_layout, input)?);
        }
        queue.write_buffer(&self.grid_buffer, 0, &input.grid_bytes());
        let size = screen.normals().texture().size();
        Ok(self.resize(device, (size.width, size.height)) || !fits)
    }

    /// Bind what the cones read, once all of it is there for this frame.
    pub fn bind_cones(
        &mut self,
        device: &Device,
        camera_buffer: &Buffer,
        screen: &ScreenGi,
        sky: &TextureView,
    ) {
        if let (Some(volume), Some(passes), None) =
            (&self.volume, &self.passes, &self.cone_bind_groups)
        {
            // What the first pass binds as its input is not read there
            let inputs = [screen.depths(), &self.traced, &self.bounced];
            self.cone_bind_groups = Some(inputs.map(|traced| {
                bind(
                    device,
                    &passes.cone_layout,
                    &[
                        camera_buffer.as_entire_binding(),
                        self.grid_buffer.as_entire_binding(),
                        BindingResource::TextureView(screen.normals()),
                        BindingResource::TextureView(screen.depths()),
                        BindingResource::TextureView(&volume.colors),
                        BindingResource::TextureView(&volume.normals),
                        BindingResource::TextureView(&volume.levels.view),
                        BindingResource::Sampler(&self.sampler),
                        BindingResource::TextureView(traced),
                        BindingResource::TextureView(sky),
                    ],
                )
            }));
        }
    }

    fn resize(&mut self, device: &Device, size: (u32, u32)) -> bool {
        let old = self.bounced.texture().size();
        if (old.width, old.height) == size {
            return false;
        }
        self.bounced = bounced_target(device, size);
        self.traced = bounced_target(device, size);
        self.cone_bind_groups = None;
        true
    }

    /// Which cubes have to be filled again, for surfaces and a sky with these hashes. Writes
    /// what they are filled with.
    pub fn cubes_to_fill(
        &mut self,
        queue: &Queue,
        input: &VoxelInput,
        surfaces: u64,
        sky: u64,
        reads_time: bool,
    ) -> Vec<usize> {
        let Some(volume) = &self.volume else {
            return Vec::new();
        };
        let signatures: Vec<Option<u64>> = (input.cubes.iter().enumerate())
            .map(|(index, cube)| {
                let mut hasher = DefaultHasher::new();
                surfaces.hash(&mut hasher);
                input.volume_bytes(index, false).hash(&mut hasher);
                if input.two_bounces {
                    // The cones of the second bounce cross all cubes
                    input.grid_bytes().hash(&mut hasher);
                    if input.sky_light > 0.0 {
                        sky.hash(&mut hasher);
                    }
                }
                let time = if reads_time { 0..0 } else { TIME };
                cube.frame_uniforms[..time.start].hash(&mut hasher);
                cube.frame_uniforms[time.end..].hash(&mut hasher);
                Some(hasher.finish())
            })
            .collect();
        let mut changed: Vec<usize> = (0..signatures.len())
            .filter(|&index| self.signatures[index] != signatures[index])
            .collect();
        if input.two_bounces && !changed.is_empty() {
            changed = (0..signatures.len()).collect();
        }
        self.signatures[..signatures.len()].copy_from_slice(&signatures);
        for &index in &changed {
            let uniforms = input.cubes[index].frame_uniforms;
            queue.write_buffer(&self.frame_buffers[index], 0, uniforms);
            for (buffer, adds_bounce) in
                volume.fills[index].volume_buffers.iter().zip([false, true])
            {
                queue.write_buffer(buffer, 0, &input.volume_bytes(index, adds_bounce));
            }
        }
        changed
    }

    /// Draw what `draw` records for a cube into these cubes, three times for the three axes,
    /// and filter it.
    pub fn encode_volume(
        &self,
        encoder: &mut CommandEncoder,
        cubes: &[usize],
        draw: impl Fn(&mut RenderPass<'_>, usize),
    ) {
        let (Some(passes), Some(volume)) = (&self.passes, &self.volume) else {
            return;
        };
        let bounces = [volume.first_levels.as_ref(), Some(&volume.levels)];
        for (bounce, levels) in bounces.into_iter().flatten().enumerate() {
            for &cube in cubes {
                self.encode_cube(encoder, passes, volume, levels, (bounce, cube), &draw);
            }
        }
    }

    fn encode_cube(
        &self,
        encoder: &mut CommandEncoder,
        passes: &Passes,
        volume: &Volume,
        levels: &Levels,
        (bounce, cube): (usize, usize),
        draw: &impl Fn(&mut RenderPass<'_>, usize),
    ) {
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
        pass.set_bind_group(3, &volume.fills[cube].store[bounce], &[]);
        draw(&mut pass, cube);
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
        run(&passes.average, &volume.fills[cube].average, volume.count);
        for (level, bind_group) in levels.shrink[cube].iter().enumerate() {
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
            (&self.bounced, &passes.blurs[0], &bind_groups[1]),
            (&self.traced, &passes.blurs[1], &bind_groups[2]),
            (&self.bounced, &passes.blurs[2], &bind_groups[1]),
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

fn volume_texture(
    device: &Device,
    label: &str,
    (width, height, depth): (u32, u32, u32),
    levels: u32,
    format: TextureFormat,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: depth,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D3,
        format,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// A bind group whose bindings follow each other from 0 on.
fn bind(device: &Device, layout: &BindGroupLayout, resources: &[BindingResource]) -> BindGroup {
    let numbered: Vec<(u32, BindingResource)> = (0..).zip(resources.iter().cloned()).collect();
    bind_all(device, layout, &numbered)
}

fn bind_all(
    device: &Device,
    layout: &BindGroupLayout,
    resources: &[(u32, BindingResource)],
) -> BindGroup {
    let entries: Vec<BindGroupEntry> = resources
        .iter()
        .map(|(binding, resource)| BindGroupEntry {
            binding: *binding,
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

impl Levels {
    fn new(
        device: &Device,
        passes: &Passes,
        volume_buffers: &[Buffer],
        sums: &Buffer,
        colors: &TextureView,
        normals: &TextureView,
        count: u32,
    ) -> Self {
        let cubes = volume_buffers.len() as u32;
        let (half, level_count) = (count / 2, count.ilog2());
        let texture = volume_texture(
            device,
            "phanim voxel levels",
            (passes.tiles * half, half, cubes * half),
            level_count,
            SCENE_FORMAT,
        );
        let level_views: Vec<TextureView> = (0..level_count)
            .map(|level| {
                texture.create_view(&TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let view = BindingResource::TextureView;
        let from_voxels = passes.shrink_voxels.get_bind_group_layout(0);
        let from_level = passes.shrink_level.get_bind_group_layout(0);
        let shrink = volume_buffers
            .iter()
            .map(|volume| {
                let volume = volume.as_entire_binding();
                let first = bind_all(
                    device,
                    &from_voxels,
                    &[
                        (0, volume.clone()),
                        (1, sums.as_entire_binding()),
                        (4, view(colors)),
                        (5, view(normals)),
                        (6, view(&level_views[0])),
                    ],
                );
                let others = level_views.windows(2).map(|pair| {
                    let views = [
                        (0, volume.clone()),
                        (6, view(&pair[1])),
                        (7, view(&pair[0])),
                    ];
                    bind_all(device, &from_level, &views)
                });
                std::iter::once(first).chain(others).collect()
            })
            .collect();
        Self {
            view: texture.create_view(&Default::default()),
            texture,
            shrink,
        }
    }
}

impl Volume {
    fn new(
        device: &Device,
        passes: &Passes,
        store_layout: &BindGroupLayout,
        input: &VoxelInput,
    ) -> Result<Self, String> {
        let (count, cubes) = (input.count, input.cubes.len() as u32);
        let bytes = passes.voxel_bytes * u64::from(count).pow(3)
            + passes.block_bytes * u64::from(count / 2).pow(3);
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
        let texture = |label, width, format| {
            volume_texture(device, label, (width, count, cubes * count), 1, format)
                .create_view(&Default::default())
        };
        let colors = texture("phanim voxel colors", 2 * count, SCENE_FORMAT);
        let normals = texture("phanim voxel normals", count, TextureFormat::Rgba8Snorm);
        let volume_buffer = |_| {
            device.create_buffer(&BufferDescriptor {
                label: Some("phanim voxel volume"),
                size: VOXEL_VOLUME_SIZE,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let fills: Vec<Fill> = (0..cubes)
            .map(|_| {
                let volume_buffers = [0, 1].map(volume_buffer);
                Fill {
                    store: std::array::from_fn(|bounce| {
                        let volume = volume_buffers[bounce].as_entire_binding();
                        bind(device, store_layout, &[volume, sums.as_entire_binding()])
                    }),
                    average: bind(
                        device,
                        &passes.average.get_bind_group_layout(0),
                        &[
                            volume_buffers[0].as_entire_binding(),
                            sums.as_entire_binding(),
                            BindingResource::TextureView(&colors),
                            BindingResource::TextureView(&normals),
                        ],
                    ),
                    volume_buffers,
                }
            })
            .collect();
        let volumes: Vec<Buffer> = fills
            .iter()
            .map(|fill| fill.volume_buffers[0].clone())
            .collect();
        let levels = || Levels::new(device, passes, &volumes, &sums, &colors, &normals, count);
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
            levels: levels(),
            first_levels: input.two_bounces.then(levels),
            fills,
            sums,
            colors,
            normals,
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
        let levels = [Some(&self.levels), self.first_levels.as_ref()];
        let level_texels: u64 = (levels.iter().flatten())
            .map(|levels| texels(&levels.texture))
            .sum();
        self.sums.size()
            + 8 * (texels(self.colors.texture()) + level_texels)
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
        let block_words = constant("VOXEL_GLOW_SUMS")?;
        let tiles = constant("VOXEL_TILES")?;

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
                entry(9, texture(true, TextureViewDimension::Cube)),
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
            blurs: ["fs_blur_2", "fs_blur_4", "fs_blur_8"].map(cones),
            cone_layout,
            group,
            voxel_bytes: 4 * u64::from(words),
            block_bytes: 4 * u64::from(block_words),
            tiles,
            filter_source,
            cone_source,
        })
    }
}
