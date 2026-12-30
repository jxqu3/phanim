//! Light that bounces between surfaces, found with voxels.
//!
//! Every opaque surface is drawn along the three axes into cubes of voxels, with a shader made
//! from its own (`shader::voxel_variant`), so that each voxel knows what its two sides are made
//! of. `voxels.wgsl` averages that, `voxel_light.wgsl` lights it, and `voxels.wgsl` shrinks the
//! result. `voxel_cones.wgsl` traces cones through it for every place of the prepass, see
//! `screen_gi.rs`. The scene pass reads what they find, see `pbr_read_screen` in `pbr.wgsl`.
//!
//! The cubes lie within each other, see `place_voxels` in `pbr_quality.py`. What they hold does
//! not depend on the camera, so each is kept until it moves or something in it changes. Even
//! then, surfaces that stay as they are need not be drawn again, see `voxel_keep.rs`.
//!
//! For each further bounce, the voxels are lit again by what the one before has left in
//! `Volume::first_levels`. That depends on all cubes at once.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    AddressMode, BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout,
    BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, ColorTargetState, ColorWrites, CommandEncoder,
    ComputePass, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor, Device,
    ErrorFilter, Extent3d, FilterMode, FragmentState, LoadOp, MipmapFilterMode, MultisampleState,
    Operations, PipelineLayout, PipelineLayoutDescriptor, PrimitiveState, Queue, RenderPass,
    RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor,
    Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, StoreOp, Texture,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDescriptor, TextureViewDimension, VertexState,
};

use crate::lamps::{LampList, LampRange};
use crate::material::ShaderCaches;
use crate::pipeline::{
    FRAME_UNIFORM_SIZE, SCENE_FORMAT, VOXEL_TARGET_FORMAT, VOXEL_TARGET_SAMPLES,
    buffer_size_nonzero, build_blended_postprocess_pipeline, build_postprocess_pipeline_entry,
};
use crate::screen_gi::{ScreenGi, VISIBILITY_FORMAT};
use crate::shader::{int_constant, read_shader_file, validate_wgsl};
use crate::voxel_keep::{EMPTY_LIST, Keep, KeptCube, StillDraws, list_size_buffer};
use crate::voxel_light::{LightSources, LitCube, VoxelLight};

const FILTER_SHADER: &str = "voxels.wgsl";
const CONE_SHADER: &str = "voxel_cones.wgsl";
const STORE_SHADER: &str = "inserts/voxel_store.wgsl";
/// The structs of the same names in `voxel_volume.wgsl`.
const VOXEL_VOLUME_SIZE: u64 = 32;
const VOXEL_GRID_SIZE: u64 = 144;
/// `VOXEL_MOST_CUBES` there.
pub const MOST_CUBES: usize = 3;
const REACH_FORMAT: TextureFormat = TextureFormat::R16Float;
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
    /// How many cones each texel traces, and whether all of the prepass do (1) or every second
    /// one along both axes (2).
    pub cones: u32,
    pub cone_step: u32,
    /// How many lamps light surfaces directly at most, and how many of them each texel looks for
    /// shadows of, see `lamps.rs`.
    pub lamps: u32,
    pub lamp_cones: u32,
    /// The height of the camera's frame.
    pub height: f32,
    /// How often light bounces, at least once.
    pub bounces: u32,
    pub intensity: f32,
    /// The even light from everywhere, where nothing blocks it.
    pub ambient: [f32; 3],
    /// What the light of the sky is multiplied by, 0 without one.
    pub sky_light: f32,
}

fn bytes_of(numbers: &[f32]) -> impl Iterator<Item = u8> + '_ {
    numbers.iter().flat_map(|number| number.to_le_bytes())
}

impl VoxelInput<'_> {
    fn volume_bytes(&self, index: usize, kept_room: u32) -> Vec<u8> {
        let cube = &self.cubes[index];
        let mut bytes: Vec<u8> = bytes_of(&cube.low).collect();
        bytes.extend(bytes_of(&[cube.size / self.count as f32]));
        for value in [self.count, index as u32, kept_room, 0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Where lamps are looked for: as far as the widest cube reaches, and while it fades in,
    /// less than that.
    pub fn lamp_range(&self) -> LampRange {
        let reach = match &self.cubes[..] {
            [.., finer, widest] => {
                finer.reach + widest.share.clamp(0.0, 1.0) * (widest.reach - finer.reach)
            }
            cubes => cubes.last().map_or(0.0, |cube| cube.reach),
        };
        LampRange {
            most: self.lamps as usize,
            cones: self.lamp_cones,
            center: self.center,
            height: self.height,
            reach,
            edge: self.edge,
            intensity: self.intensity,
        }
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
        bytes.extend(bytes_of(&[self.intensity]));
        bytes.extend(bytes_of(&self.ambient));
        bytes.extend(bytes_of(&[self.sky_light]));
        bytes.extend_from_slice(&self.cone_step.to_le_bytes());
        bytes.resize(VOXEL_GRID_SIZE as usize, 0);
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
        if !(1..=2).contains(&self.cone_step) || (self.cone_step > 1 && self.lamps > 0) {
            return Err("cones cannot be this far apart".to_string());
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
    /// What makes the first level, for each cube, and empties it.
    first: Vec<BindGroup>,
    clear: Vec<BindGroup>,
    /// The same for what glows.
    glow: Vec<BindGroup>,
    /// What makes the others of all cubes, each from the one before.
    others: Vec<BindGroup>,
}

/// What a cube is filled with.
struct Fill {
    volume_buffer: Buffer,
    store: BindGroup,
    /// Empties the textures of what they held before, by the list of it.
    clear: BindGroup,
    /// How many voxels were put back from the list of `kept` in this frame.
    restored_size: Buffer,
    /// The voxels that hold a surface, and how many do.
    filled: Buffer,
    filled_size: Buffer,
    /// The same for blocks of 2 by 2 by 2 of them.
    filled_blocks: Buffer,
    blocks_size: Buffer,
    list_blocks: BindGroup,
    lit: LitCube,
    kept: KeptCube,
    keeping: Keeping,
}

/// What puts sums in the list of `Fill::kept`, and back.
struct Keeping {
    average: BindGroup,
    list: BindGroup,
    list_glow: BindGroup,
    restore: BindGroup,
    restore_glow: BindGroup,
}

struct Volume {
    count: u32,
    /// One cube after the other uses them.
    sums: Buffer,
    /// What reaches the blocks of a cube, for further bounces.
    blocks: Option<Buffer>,
    /// The size of an empty list, to copy from.
    empty_list: Buffer,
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
    clear: ComputePipeline,
    average: ComputePipeline,
    shrink_voxels: ComputePipeline,
    shrink_level: ComputePipeline,
    average_glow: ComputePipeline,
    average_all_glow: ComputePipeline,
    list_blocks: ComputePipeline,
    level_sampler: Sampler,
    list_kept: ComputePipeline,
    list_glow: ComputePipeline,
    restore_kept: ComputePipeline,
    restore_glow: ComputePipeline,
    clear_level: ComputePipeline,
    light: VoxelLight,
    trace: RenderPipeline,
    /// In the order they are drawn.
    blurs: [RenderPipeline; 3],
    widen: RenderPipeline,
    /// The light of the listed lamps, and the blurs that take it along. Built when a frame first
    /// has some.
    lamps: Option<(RenderPipeline, [RenderPipeline; 3])>,
    cone_layout: BindGroupLayout,
    cone_pipeline_layout: PipelineLayout,
    /// Voxels along each side of a compute group.
    group: u32,
    /// Bytes of the sums of one voxel, and of what glows in a block of 2 by 2 by 2.
    voxel_bytes: u64,
    block_bytes: u64,
    /// Bytes of an entry in the list of filled voxels, and in that of kept sums.
    filled_bytes: u64,
    kept_bytes: u64,
    /// The same for the list of filled blocks.
    listed_block_bytes: u64,
    /// How many tiles the blurred levels have next to each other.
    tiles: u32,
    /// The widest sample of a cone is this share of a cube.
    widest_parts: u32,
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
    /// What voxels are lit with, for each cube.
    light_bind_groups: Vec<BindGroup>,
    volume: Option<Volume>,
    /// For the pass that traces, then for those that read `traced` and that read `blurred`, or
    /// `bounced` without it.
    cone_bind_groups: Option<[BindGroup; 3]>,
    /// One texel while there are no voxels, since the scene pass binds it anyway.
    bounced: TextureView,
    traced: TextureView,
    /// Takes the place of `bounced` until the last pass, while cones are traced for fewer places.
    blurred: Option<TextureView>,
    pub lamps: LampList,
    /// How much of the lamps' light arrives, for the passes between `fs_lamps` and the last blur,
    /// or one texel on frames without lamps.
    lamps_reach: [TextureView; 2],
    no_levels: TextureView,
    sampler: Sampler,
    active: bool,
    signatures: [Option<u64>; MOST_CUBES],
    still: StillDraws,
    /// Whether surfaces that stay as they are are not drawn again. Only tests turn it off.
    pub keeps_still: bool,
    /// How many cubes the last frame filled with the help of a list.
    pub restored: usize,
    /// Of the last frame.
    bounces: u32,
    /// How long the lists of some cubes are, once the frame that makes them is submitted.
    lengths: Vec<(usize, Buffer)>,
}

impl Voxels {
    pub fn new(device: &Device, queue: &Queue) -> Self {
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
            light_bind_groups: Vec::new(),
            volume: None,
            cone_bind_groups: None,
            bounced: bounced_target(device, (1, 1)),
            traced: bounced_target(device, (1, 1)),
            blurred: None,
            lamps: LampList::new(device, queue),
            lamps_reach: reach_targets(device, (1, 1)),
            no_levels: volume_texture(device, "phanim no voxels", (1, 1, 1), 1, SCENE_FORMAT)
                .create_view(&Default::default()),
            sampler: smooth_sampler(device),
            active: false,
            signatures: [None; MOST_CUBES],
            still: StillDraws::default(),
            keeps_still: true,
            restored: 0,
            bounces: 1,
            lengths: Vec::new(),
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
        self.light_bind_groups.clear();
        self.cone_bind_groups = None;
    }

    /// Notice edited shaders. What materials store may have changed with theirs.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        self.signatures = [None; MOST_CUBES];
        self.still = StillDraws::default();
        for fill in self.volume.iter_mut().flat_map(|volume| &mut volume.fills) {
            fill.kept.forget();
        }
        self.store_source.clear();
        if let Some(passes) = &self.passes
            && (read_shader_file(FILTER_SHADER, shader_dir)? != passes.filter_source
                || read_shader_file(CONE_SHADER, shader_dir)? != passes.cone_source
                || !passes.light.is_current(shader_dir)?)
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
        lighting_members: &str,
        screen: &ScreenGi,
    ) -> Result<bool, String> {
        let input = input.filter(|_| screen.is_active());
        let (Some(input), Some(store_layout)) = (input, &self.store_layout) else {
            // The memory of a volume is too much to keep for nothing
            self.active = false;
            self.cone_bind_groups = None;
            self.signatures = [None; MOST_CUBES];
            self.still = StillDraws::default();
            let had_volume = self.volume.take().is_some();
            return Ok(self.resize(device, (1, 1), 1) || had_volume);
        };
        self.active = true;
        self.bounces = input.bounces;
        if self.store_source.is_empty() {
            self.store_source = read_shader_file(STORE_SHADER, shader_dir)?;
        }
        if self.passes.is_none() {
            self.passes = Some(Passes::new(device, shader_dir, caches, lighting_members)?);
        }
        let passes = self.passes.as_mut().unwrap();
        if input.bounces > 1 {
            passes.light.ensure_bounce(device, caches)?;
        }
        let fits = self.volume.as_ref().is_some_and(|volume| {
            volume.count == input.count
                && volume.fills.len() == input.cubes.len()
                && volume.first_levels.is_some() == (input.bounces > 1)
        });
        if !fits {
            // The old one goes first, since both may not fit in the memory of a small GPU
            self.volume = None;
            self.cone_bind_groups = None;
            self.signatures = [None; MOST_CUBES];
            self.volume = Some(Volume::new(
                device,
                passes,
                store_layout,
                &self.lamps,
                input,
            )?);
        }
        queue.write_buffer(&self.grid_buffer, 0, &input.grid_bytes());
        let size = screen.normals().texture().size();
        Ok(self.resize(device, (size.width, size.height), input.cone_step) || !fits)
    }

    /// Bind what the cones read, once all of it is there for this frame, and the lamps are listed.
    pub fn bind_cones(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        camera_buffer: &Buffer,
        screen: &ScreenGi,
        sky: &TextureView,
    ) -> Result<(), String> {
        if self.lamps.count() > 0 {
            if let Some(passes) = &mut self.passes {
                passes.ensure_lamps(device, shader_dir, caches)?;
            }
            let size = self.bounced.texture().size();
            if self.lamps_reach[0].texture().size() != size {
                self.lamps_reach = reach_targets(device, (size.width, size.height));
                self.cone_bind_groups = None;
            }
        }
        if let (Some(volume), Some(passes), None) =
            (&self.volume, &self.passes, &self.cone_bind_groups)
        {
            // What the first pass binds as its input is not read there
            let inputs = [
                (screen.normals(), screen.depths()),
                (&self.traced, &self.lamps_reach[0]),
                (
                    self.blurred.as_ref().unwrap_or(&self.bounced),
                    &self.lamps_reach[1],
                ),
            ];
            self.cone_bind_groups = Some(inputs.map(|(traced, reach)| {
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
                        self.lamps.buffer().as_entire_binding(),
                        BindingResource::TextureView(reach),
                    ],
                )
            }));
        }
        Ok(())
    }

    fn resize(&mut self, device: &Device, size: (u32, u32), cone_step: u32) -> bool {
        let old = self.bounced.texture().size();
        let is_same = (old.width, old.height) == size;
        if is_same && self.blurred.is_some() == (cone_step > 1) {
            return false;
        }
        self.bounced = bounced_target(device, size);
        let traced_size = (size.0.div_ceil(cone_step), size.1.div_ceil(cone_step));
        self.traced = bounced_target(device, traced_size);
        self.blurred = (cone_step > 1).then(|| bounced_target(device, traced_size));
        // Those for lamps are made when there are some
        self.lamps_reach = reach_targets(device, (1, 1));
        self.cone_bind_groups = None;
        true
    }

    /// Which cubes have to be filled again, for surfaces and a sky with these hashes, and what
    /// to do about those of `draws` that stay as they are, see `StillDraws::see`. Writes what
    /// the cubes are filled with.
    #[allow(clippy::too_many_arguments)]
    pub fn cubes_to_fill(
        &mut self,
        device: &Device,
        queue: &Queue,
        input: &VoxelInput,
        surfaces: u64,
        sky: u64,
        reads_time: bool,
        draws: &[(u64, Option<u64>)],
    ) -> Vec<(usize, Keep)> {
        let (Some(volume), Some(passes)) = (&mut self.volume, &self.passes) else {
            return Vec::new();
        };
        let signatures: Vec<Option<u64>> = (input.cubes.iter().enumerate())
            .map(|(index, cube)| {
                let mut hasher = DefaultHasher::new();
                surfaces.hash(&mut hasher);
                input.volume_bytes(index, 0).hash(&mut hasher);
                input.bounces.hash(&mut hasher);
                if input.bounces > 1 {
                    // The cones of further bounces cross all cubes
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
        if input.bounces > 1 && !changed.is_empty() {
            changed = (0..signatures.len()).collect();
        }
        self.signatures[..signatures.len()].copy_from_slice(&signatures);

        self.lengths.clear();
        self.still.see(draws);
        for (index, fill) in volume.fills.iter_mut().enumerate() {
            let place = input.volume_bytes(index, 0);
            let new_buffer =
                fill.kept
                    .update(device, &self.still, &place, volume.count, passes.kept_bytes);
            if new_buffer {
                fill.keeping = passes.bind_kept(
                    device,
                    &volume.sums,
                    &fill.volume_buffer,
                    (&fill.filled, &fill.filled_size),
                    (&fill.kept, &fill.restored_size),
                    &volume.normals,
                );
            }
        }
        let mut cubes = Vec::new();
        for index in changed {
            let fill = &mut volume.fills[index];
            let keep = if self.keeps_still {
                fill.kept.choose(&self.still)
            } else {
                Keep::Nothing
            };
            if keep == Keep::List {
                fill.kept.forget();
            }
            let uniforms = input.cubes[index].frame_uniforms;
            queue.write_buffer(&self.frame_buffers[index], 0, uniforms);
            let bytes = input.volume_bytes(index, fill.kept.room);
            queue.write_buffer(&fill.volume_buffer, 0, &bytes);
            cubes.push((index, keep));
        }
        self.restored = (cubes.iter())
            .filter(|(_, keep)| *keep == Keep::Restore)
            .count();
        cubes
    }

    /// Whether a surface is among those that are listed or restored for a cube, and not drawn
    /// with the others.
    pub fn is_kept(&self, cube: usize, keep: Keep, draw: u64) -> bool {
        match (keep, &self.volume) {
            (Keep::List, _) => self.still.is_still(draw),
            (Keep::Restore, Some(volume)) => volume.fills[cube].kept.has(draw),
            _ => false,
        }
    }

    /// Bind what voxels are lit with, unless that is done.
    pub fn bind_light(
        &mut self,
        device: &Device,
        shadow_samplers: &[Sampler; 2],
        shadow_view: &TextureView,
        shadow_nearest: &TextureView,
        lighting: &Buffer,
        sky: &TextureView,
    ) {
        let (Some(volume), Some(passes)) = (&self.volume, &self.passes) else {
            return;
        };
        if self.light_bind_groups.is_empty() {
            let first_levels = volume.first_levels.as_ref();
            let sources = LightSources {
                shadow_samplers,
                shadow_view,
                shadow_nearest,
                lighting,
                sky,
                first_levels: first_levels.map_or(&self.no_levels, |levels| &levels.view),
                grid: &self.grid_buffer,
                sampler: &self.sampler,
            };
            self.light_bind_groups = (self.frame_buffers.iter())
                .map(|frame| passes.light.bind_frame(device, frame, &sources))
                .collect();
        }
    }

    /// Fill these cubes, light them and filter that. `draw` records surfaces for the cube at a
    /// place in the list: those that are kept, or the others.
    pub fn encode_volume(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        cubes: &[(usize, Keep)],
        draw: impl Fn(&mut RenderPass<'_>, &BindGroup, usize, bool),
    ) {
        let (Some(passes), Some(volume)) = (&self.passes, &self.volume) else {
            return;
        };
        let compute = |encoder: &mut CommandEncoder, record: &dyn Fn(&mut ComputePass<'_>)| {
            record(&mut encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("phanim voxel filter"),
                timestamp_writes: None,
            }));
        };
        let first = volume.first_levels.as_ref().unwrap_or(&volume.levels);
        for (place, &(cube, keep)) in cubes.iter().enumerate() {
            let fill = &volume.fills[cube];
            let (filled, blocks) = (&fill.filled_size, &fill.blocks_size);
            compute(encoder, &|pass| {
                for levels in std::iter::once(&volume.levels).chain(&volume.first_levels) {
                    let clear = &levels.clear[cube];
                    passes.run_list(pass, &passes.clear_level, clear, blocks);
                }
                passes.run_list(pass, &passes.clear, &fill.clear, filled);
            });
            let copy = |encoder: &mut CommandEncoder, from, to| {
                encoder.copy_buffer_to_buffer(from, 0, to, 0, EMPTY_LIST.len() as u64);
            };
            copy(encoder, &volume.empty_list, blocks);
            let (keeping, kept) = (&fill.keeping, &fill.kept);
            let restored = match keep {
                Keep::Restore => &kept.size,
                _ => &volume.empty_list,
            };
            copy(encoder, restored, &fill.restored_size);
            match keep {
                Keep::Nothing => copy(encoder, &volume.empty_list, filled),
                Keep::Restore => {
                    copy(encoder, &kept.size, filled);
                    compute(encoder, &|pass| {
                        let (voxels, glows) = (&passes.restore_kept, &passes.restore_glow);
                        passes.run_list(pass, voxels, &keeping.restore, &kept.size);
                        passes.run_list(pass, glows, &keeping.restore_glow, &kept.glows);
                    });
                }
                Keep::List => {
                    copy(encoder, &volume.empty_list, filled);
                    volume.encode_draws(encoder, |pass| draw(pass, &fill.store, place, true));
                    copy(encoder, filled, &kept.size);
                    copy(encoder, &volume.empty_list, &kept.glows);
                    compute(encoder, &|pass| {
                        passes.run_list(pass, &passes.list_kept, &keeping.list, filled);
                        passes.run(
                            pass,
                            &passes.list_glow,
                            &keeping.list_glow,
                            volume.count / 2,
                        );
                    });
                    self.lengths
                        .push((cube, kept.encode_length(device, encoder)));
                }
            }
            volume.encode_draws(encoder, |pass| draw(pass, &fill.store, place, false));
            compute(encoder, &|pass| {
                passes.run_list(pass, &passes.average, &keeping.average, filled);
                (passes.light).encode_light(pass, &self.light_bind_groups[cube], &fill.lit);
                passes.run_list(pass, &passes.list_blocks, &fill.list_blocks, filled);
                if let Some(first) = &volume.first_levels {
                    let all = &passes.average_all_glow;
                    passes.run_list(pass, all, &first.glow[cube], blocks);
                }
                let glow = &volume.levels.glow[cube];
                passes.run_list(pass, &passes.average_glow, glow, blocks);
                passes.run_list(pass, &passes.shrink_voxels, &first.first[cube], blocks);
            });
        }
        compute(encoder, &|pass| passes.shrink(pass, volume, first));
        for bounce in 2..=self.bounces {
            // The next one reads the first levels, and the screen the others
            let levels = if bounce < self.bounces {
                first
            } else {
                &volume.levels
            };
            compute(encoder, &|pass| {
                for &(cube, _) in cubes {
                    let lit = &volume.fills[cube].lit;
                    (passes.light).encode_bounce(pass, &self.light_bind_groups[cube], lit);
                }
                for &(cube, _) in cubes {
                    let blocks = &volume.fills[cube].blocks_size;
                    passes.run_list(pass, &passes.shrink_voxels, &levels.first[cube], blocks);
                }
                passes.shrink(pass, volume, levels);
            });
        }
    }

    /// To be called once what `encode_volume` recorded was submitted.
    pub fn submitted(&mut self) {
        if let Some(volume) = &mut self.volume {
            for (cube, length) in self.lengths.drain(..) {
                volume.fills[cube].kept.submitted(&self.still, length);
            }
        }
    }

    /// Light what the prepass has drawn with the listed lamps. Returns whether there are any.
    pub fn encode_lamps(&self, encoder: &mut CommandEncoder) -> bool {
        let Some((lamps, _)) = self
            .passes
            .as_ref()
            .and_then(|passes| passes.lamps.as_ref())
        else {
            return false;
        };
        let Some(bind_groups) = self.cone_bind_groups.as_ref().filter(|_| self.has_lamps()) else {
            return false;
        };
        let clear = LoadOp::Clear(Color::TRANSPARENT);
        let targets = [(&self.traced, clear), (&self.lamps_reach[0], clear)];
        draw_screen(encoder, lamps, &bind_groups[0], &targets);
        true
    }

    fn has_lamps(&self) -> bool {
        self.lamps.count() > 0
    }

    /// Find the light that bounces to what the prepass has drawn, and add that of the lamps.
    /// `visibility` takes up how much of the latter arrives.
    pub fn encode_cones(&self, encoder: &mut CommandEncoder, visibility: &TextureView) {
        let (Some(passes), Some(bind_groups)) = (&self.passes, &self.cone_bind_groups) else {
            return;
        };
        let clear = LoadOp::Clear(Color::TRANSPARENT);
        let lamps = passes.lamps.as_ref().filter(|_| self.has_lamps());
        let load = if lamps.is_some() { LoadOp::Load } else { clear };
        draw_screen(
            encoder,
            &passes.trace,
            &bind_groups[0],
            &[(&self.traced, load)],
        );
        let blurs = lamps.map_or(&passes.blurs, |(_, blurs)| blurs);
        let blurred = self.blurred.as_ref().unwrap_or(&self.bounced);
        for (target, reach, pipeline, bind_group) in [
            (
                blurred,
                (&self.lamps_reach[1], clear),
                &blurs[0],
                &bind_groups[1],
            ),
            (
                &self.traced,
                (&self.lamps_reach[0], clear),
                &blurs[1],
                &bind_groups[2],
            ),
            (
                blurred,
                (visibility, LoadOp::Load),
                &blurs[2],
                &bind_groups[1],
            ),
        ] {
            let targets = [(target, clear), reach];
            let count = if lamps.is_some() { 2 } else { 1 };
            draw_screen(encoder, pipeline, bind_group, &targets[..count]);
        }
        if self.blurred.is_some() {
            draw_screen(
                encoder,
                &passes.widen,
                &bind_groups[2],
                &[(&self.bounced, clear)],
            );
        }
    }
}

/// Draw all of these targets, which start as given.
fn draw_screen(
    encoder: &mut CommandEncoder,
    pipeline: &RenderPipeline,
    bind_group: &BindGroup,
    targets: &[(&TextureView, LoadOp<Color>)],
) {
    let attachments: Vec<_> = (targets.iter())
        .map(|&(view, load)| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load,
                    store: StoreOp::Store,
                },
            })
        })
        .collect();
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("phanim voxel cones"),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.draw(0..3, 0..1);
}

/// The bytes of `FrameUniforms.time`.
pub(crate) const TIME: std::ops::Range<usize> = 112..116;

fn smooth_sampler(device: &Device) -> Sampler {
    device.create_sampler(&SamplerDescriptor {
        label: Some("phanim voxel sampler"),
        address_mode_u: AddressMode::ClampToEdge,
        address_mode_v: AddressMode::ClampToEdge,
        address_mode_w: AddressMode::ClampToEdge,
        mag_filter: FilterMode::Linear,
        min_filter: FilterMode::Linear,
        mipmap_filter: MipmapFilterMode::Linear,
        ..Default::default()
    })
}

fn bounced_target(device: &Device, size: (u32, u32)) -> TextureView {
    screen_target(device, "phanim bounced light", size, SCENE_FORMAT)
}

fn reach_targets(device: &Device, size: (u32, u32)) -> [TextureView; 2] {
    [(); 2].map(|()| screen_target(device, "phanim reach of lamps", size, REACH_FORMAT))
}

fn screen_target(
    device: &Device,
    label: &str,
    size: (u32, u32),
    format: TextureFormat,
) -> TextureView {
    let texture = device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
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
        usage: TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// A bind group whose bindings follow each other from 0 on.
pub(crate) fn bind(
    device: &Device,
    layout: &BindGroupLayout,
    resources: &[BindingResource],
) -> BindGroup {
    let numbered: Vec<(u32, BindingResource)> = (0..).zip(resources.iter().cloned()).collect();
    bind_all(device, layout, &numbered)
}

pub(crate) fn bind_all(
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

pub(crate) fn uniforms() -> BindingType {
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
    let sums = BindingType::Buffer {
        ty: BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    // A device does not tell whether its adapter has FRAGMENT_WRITABLE_STORAGE, but refuses
    // the layout without it
    let scope = device.push_error_scope(ErrorFilter::Validation);
    let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("phanim voxel store layout"),
        entries: &[
            entry(0, ShaderStages::VERTEX_FRAGMENT, uniforms()),
            entry(1, ShaderStages::FRAGMENT, sums),
            entry(2, ShaderStages::FRAGMENT, sums),
            entry(3, ShaderStages::FRAGMENT, sums),
            // One slice of `LampList::slices` for each surface
            entry(
                4,
                ShaderStages::FRAGMENT,
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: true,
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
        fills: &[Fill],
        (average_glow, sums): (&ComputePipeline, &Buffer),
        colors: &TextureView,
        normals: &TextureView,
        count: u32,
    ) -> Self {
        let cubes = fills.len() as u32;
        // Up to the widest sample of a cone
        let half = count / 2;
        let level_count = (count / passes.widest_parts).max(1).ilog2() + 1;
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
        let bind_fill =
            |pipeline: &ComputePipeline, fill: &Fill, sources: &[(u32, BindingResource)]| {
                let shared = [
                    (0, fill.volume_buffer.as_entire_binding()),
                    (6, view(&level_views[0])),
                    (15, fill.filled_blocks.as_entire_binding()),
                    (17, fill.blocks_size.as_entire_binding()),
                ];
                let layout = pipeline.get_bind_group_layout(0);
                bind_all(device, &layout, &[&shared[..], sources].concat())
            };
        // One for each cube
        let bind_first = |pipeline: &ComputePipeline, sources: &[(u32, BindingResource)]| {
            (fills.iter())
                .map(|fill| bind_fill(pipeline, fill, sources))
                .collect::<Vec<_>>()
        };
        let first = (fills.iter())
            .map(|fill| {
                let filled = fill.filled.as_entire_binding();
                let sources = [(4, view(colors)), (5, view(normals)), (8, filled)];
                bind_fill(&passes.shrink_voxels, fill, &sources)
            })
            .collect();
        let clear = bind_first(&passes.clear_level, &[]);
        let glow = bind_first(average_glow, &[(1, sums.as_entire_binding())]);
        let layout = passes.shrink_level.get_bind_group_layout(0);
        let sampler = BindingResource::Sampler(&passes.level_sampler);
        let others = (level_views.windows(2))
            .map(|pair| {
                bind_all(
                    device,
                    &layout,
                    &[
                        (6, view(&pair[1])),
                        (7, view(&pair[0])),
                        (18, sampler.clone()),
                    ],
                )
            })
            .collect();
        Self {
            view: texture.create_view(&Default::default()),
            texture,
            first,
            clear,
            glow,
            others,
        }
    }
}

impl Volume {
    fn new(
        device: &Device,
        passes: &Passes,
        store_layout: &BindGroupLayout,
        lamps: &LampList,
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
        let volume_buffer = || {
            device.create_buffer(&BufferDescriptor {
                label: Some("phanim voxel volume"),
                size: VOXEL_VOLUME_SIZE,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let blocks = (input.bounces > 1).then(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some("phanim bounced blocks"),
                size: passes.light.block_bytes * u64::from(count / 2).pow(3),
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let empty_list = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("phanim empty list"),
            contents: &EMPTY_LIST,
            usage: BufferUsages::COPY_SRC,
        });
        let fills: Vec<Fill> = (0..cubes)
            .map(|_| {
                let volume_buffer = volume_buffer();
                let filled = device.create_buffer(&BufferDescriptor {
                    label: Some("phanim filled voxels"),
                    size: passes.filled_bytes * u64::from(count).pow(3),
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let filled_size = list_size_buffer(device, "phanim filled size");
                let filled_blocks = device.create_buffer(&BufferDescriptor {
                    label: Some("phanim filled blocks"),
                    size: passes.listed_block_bytes * u64::from(count / 2).pow(3),
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                let blocks_size = list_size_buffer(device, "phanim filled blocks size");
                let kept = KeptCube::new(device, count, passes.kept_bytes);
                let restored_size = list_size_buffer(device, "phanim restored size");
                let list = (&filled, &filled_size);
                let filter = |pipeline: &ComputePipeline, others: &[(u32, BindingResource)]| {
                    let shared = [
                        (0, volume_buffer.as_entire_binding()),
                        (8, filled.as_entire_binding()),
                        (10, filled_size.as_entire_binding()),
                    ];
                    let layout = pipeline.get_bind_group_layout(0);
                    bind_all(device, &layout, &[&shared[..], others].concat())
                };
                let view = BindingResource::TextureView;
                Fill {
                    store: bind(
                        device,
                        store_layout,
                        &[
                            volume_buffer.as_entire_binding(),
                            sums.as_entire_binding(),
                            filled.as_entire_binding(),
                            filled_size.as_entire_binding(),
                            BindingResource::Buffer(BufferBinding {
                                buffer: lamps.slices(),
                                offset: 0,
                                size: buffer_size_nonzero(lamps.slice_size()),
                            }),
                        ],
                    ),
                    clear: filter(&passes.clear, &[(2, view(&colors)), (3, view(&normals))]),
                    list_blocks: filter(
                        &passes.list_blocks,
                        &[
                            (4, view(&colors)),
                            (15, filled_blocks.as_entire_binding()),
                            (16, blocks_size.as_entire_binding()),
                        ],
                    ),
                    lit: passes.light.bind_cube(
                        device,
                        &volume_buffer,
                        list,
                        [&normals, &colors],
                        (&filled_blocks, &blocks_size),
                        blocks.as_ref(),
                    ),
                    keeping: passes.bind_kept(
                        device,
                        &sums,
                        &volume_buffer,
                        list,
                        (&kept, &restored_size),
                        &normals,
                    ),
                    restored_size,
                    volume_buffer,
                    filled,
                    filled_size,
                    filled_blocks,
                    blocks_size,
                    kept,
                }
            })
            .collect();
        let levels = |glow| {
            Levels::new(
                device,
                passes,
                &fills,
                (glow, &sums),
                &colors,
                &normals,
                count,
            )
        };
        let first_levels = (input.bounces > 1).then(|| levels(&passes.average_all_glow));
        let levels = levels(&passes.average_glow);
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
            levels,
            first_levels,
            fills,
            blocks,
            empty_list,
            sums,
            colors,
            normals,
            target: target.create_view(&Default::default()),
        })
    }

    /// Draw into the sums of a cube, along all three axes.
    fn encode_draws(&self, encoder: &mut CommandEncoder, draw: impl Fn(&mut RenderPass<'_>)) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim voxels"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.target,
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
        draw(&mut pass);
    }

    /// Bytes on the GPU of the sums, the lists and all textures.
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
        let lists: u64 = (self.fills.iter())
            .map(|fill| fill.filled.size() + fill.filled_blocks.size() + fill.kept.bytes())
            .sum();
        self.sums.size()
            + lists
            + self.blocks.as_ref().map_or(0, Buffer::size)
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

const ADDED: BlendComponent = BlendComponent {
    src_factor: BlendFactor::One,
    dst_factor: BlendFactor::One,
    operation: BlendOperation::Add,
};

impl Passes {
    /// Build what frames with lamps need, unless that is done.
    fn ensure_lamps(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
    ) -> Result<(), String> {
        if self.lamps.is_some() {
            return Ok(());
        }
        let source = read_shader_file(CONE_SHADER, shader_dir)?;
        let module = caches.module(device, &source)?;
        let build = |entry_point, reach_format, reach_mask| {
            let target = |format, write_mask| {
                Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask,
                })
            };
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("phanim lamp pipeline"),
                layout: Some(&self.cone_pipeline_layout),
                vertex: VertexState {
                    module: &module,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: Some(FragmentState {
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    targets: &[
                        target(SCENE_FORMAT, ColorWrites::ALL),
                        target(reach_format, reach_mask),
                    ],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let between = |entry_point| build(entry_point, REACH_FORMAT, ColorWrites::ALL);
        self.lamps = Some((
            between("fs_lamps"),
            [
                between("fs_blur_lamps_2"),
                between("fs_blur_lamps_4"),
                // Next to the ambient occlusion, which has the first channel
                build("fs_blur_lamps_8", VISIBILITY_FORMAT, ColorWrites::GREEN),
            ],
        ));
        Ok(())
    }

    /// Work on a cube with this many voxels along each side.
    fn run(
        &self,
        pass: &mut ComputePass<'_>,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        size: u32,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        let groups = size.div_ceil(self.group);
        pass.dispatch_workgroups(groups, groups, groups);
    }

    /// Work on the entries of a list.
    fn run_list(
        &self,
        pass: &mut ComputePass<'_>,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        size: &Buffer,
    ) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups_indirect(size, 0);
    }

    /// Make all levels but the first.
    fn shrink(&self, pass: &mut ComputePass<'_>, volume: &Volume, levels: &Levels) {
        pass.set_pipeline(&self.shrink_level);
        for (level, bind_group) in (2..).zip(&levels.others) {
            let size = volume.count >> level;
            let groups = size.div_ceil(self.group);
            let along_cubes = (size * volume.fills.len() as u32).div_ceil(self.group);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups, groups, along_cubes);
        }
    }

    /// Bind the list of kept sums of a cube, to fill it and to put them back.
    fn bind_kept(
        &self,
        device: &Device,
        sums: &Buffer,
        volume: &Buffer,
        (filled, filled_size): (&Buffer, &Buffer),
        (kept, restored_size): (&KeptCube, &Buffer),
        normals: &TextureView,
    ) -> Keeping {
        let bind = |pipeline: &ComputePipeline,
                    others: &[(u32, &Buffer)],
                    texture: Option<(u32, &TextureView)>| {
            let mut resources: Vec<_> = ([(1, sums)].iter().chain(others))
                .map(|(binding, buffer)| (*binding, buffer.as_entire_binding()))
                .collect();
            resources.extend(texture.map(|(at, view)| (at, BindingResource::TextureView(view))));
            bind_all(device, &pipeline.get_bind_group_layout(0), &resources)
        };
        let (entries, size, glows) = (&kept.entries, &kept.size, &kept.glows);
        let list = [(0, volume), (8, filled), (10, filled_size), (11, entries)];
        let restored = [(8, filled), (13, entries), (14, size)];
        let averaged = [
            (0, volume),
            (8, filled),
            (10, filled_size),
            (13, entries),
            (14, restored_size),
        ];
        Keeping {
            average: bind(&self.average, &averaged, Some((3, normals))),
            list: bind(&self.list_kept, &list, None),
            list_glow: bind(
                &self.list_glow,
                &[(0, volume), (11, entries), (12, glows)],
                None,
            ),
            restore: bind(&self.restore_kept, &restored, None),
            restore_glow: bind(
                &self.restore_glow,
                &[(0, volume), (13, entries), (14, glows)],
                None,
            ),
        }
    }

    fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        lighting_members: &str,
    ) -> Result<Self, String> {
        let filter_source = read_shader_file(FILTER_SHADER, shader_dir)?;
        let cone_source = read_shader_file(CONE_SHADER, shader_dir)?;
        validate_wgsl(&filter_source)?;
        validate_wgsl(&cone_source)?;
        let constant = |name| {
            int_constant(&filter_source, name)
                .ok_or_else(|| format!("{FILTER_SHADER} no longer declares {name}"))
        };
        let group = constant("GROUP")?;
        let words = constant("VOXEL_COUNTS")? + constant("VOXEL_SUMS")?;
        let block_words = constant("VOXEL_GLOW_SUMS")?;
        let tiles = constant("VOXEL_TILES")?;
        let widest_parts = int_constant(&cone_source, "VOXEL_WIDEST_PARTS")
            .ok_or_else(|| format!("{CONE_SHADER} no longer inserts VOXEL_WIDEST_PARTS"))?;
        let (filled_words, kept_words) = (constant("VOXEL_LIST_WORDS")?, constant("KEPT_WORDS")?);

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
                entry(8, texture(true, TextureViewDimension::D2)),
                entry(9, texture(true, TextureViewDimension::Cube)),
                entry(10, uniforms()),
                entry(11, texture(false, TextureViewDimension::D2)),
            ],
        });
        let cone_pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim voxel cone pipeline layout"),
            bind_group_layouts: &[Some(&cone_layout)],
            immediate_size: 0,
        });
        let cone_module = caches.module(device, &cone_source)?;
        let cones = |entry_point| {
            build_postprocess_pipeline_entry(
                device,
                &cone_pipeline_layout,
                &cone_module,
                entry_point,
                SCENE_FORMAT,
                1,
                None,
            )
        };
        Ok(Self {
            clear: compute("clear_voxels"),
            average: compute("average_sums"),
            shrink_voxels: compute("shrink_voxels"),
            shrink_level: compute("shrink_level"),
            average_glow: compute("average_glow"),
            average_all_glow: compute("average_all_glow"),
            list_blocks: compute("list_blocks"),
            level_sampler: smooth_sampler(device),
            list_kept: compute("list_kept"),
            list_glow: compute("list_glow"),
            restore_kept: compute("restore_kept"),
            restore_glow: compute("restore_glow"),
            clear_level: compute("clear_level"),
            light: VoxelLight::new(device, shader_dir, caches, lighting_members)?,
            // It adds to the light of the lamps
            trace: build_blended_postprocess_pipeline(
                device,
                &cone_pipeline_layout,
                &cone_module,
                "fs_trace",
                SCENE_FORMAT,
                1,
                None,
                Some(BlendState {
                    color: ADDED,
                    alpha: ADDED,
                }),
            ),
            blurs: ["fs_blur_2", "fs_blur_4", "fs_blur_8"].map(cones),
            widen: cones("fs_widen"),
            lamps: None,
            cone_layout,
            cone_pipeline_layout,
            group,
            voxel_bytes: 4 * u64::from(words),
            block_bytes: 4 * u64::from(block_words),
            filled_bytes: 4 * u64::from(filled_words),
            kept_bytes: 4 * u64::from(kept_words),
            listed_block_bytes: 4 * u64::from(constant("VOXEL_BLOCK_WORDS")?),
            tiles,
            widest_parts,
            filter_source,
            cone_source,
        })
    }
}
