//! Lights the voxels that hold a surface, see `voxel_light.wgsl`, once for each bounce.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource,
    BindingType, Buffer, BufferBindingType, ComputePass, ComputePipeline,
    ComputePipelineDescriptor, Device, PipelineLayoutDescriptor, Sampler, SamplerBindingType,
    ShaderStages, StorageTextureAccess, TextureSampleType, TextureView, TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::pipeline::SCENE_FORMAT;
use crate::shader::{int_constant, read_shader_file, validate_wgsl};
use crate::voxels::{bind_all, uniforms};

const SHADER: &str = "voxel_light.wgsl";
const SOFT_SHADOWS: &str = "const PBR_SOFT_SHADOWS: bool = ";

/// The line of `lighting_uniforms.wgsl` that Python has the members for.
pub(crate) const LIGHTING_MEMBERS: &str = "// LIGHTING_UNIFORMS";

fn read_source(shader_dir: &Path, lighting_members: &str) -> Result<String, String> {
    let source = read_shader_file(SHADER, shader_dir)?;
    let hard = source.replace(
        &format!("{SOFT_SHADOWS}true;"),
        &format!("{SOFT_SHADOWS}false;"),
    );
    if hard == source {
        return Err(format!("{SHADER} no longer inserts {SOFT_SHADOWS}true"));
    }
    Ok(hard.replace(LIGHTING_MEMBERS, lighting_members))
}

/// What the lights and the shadows of a frame are read from.
pub struct LightSources<'a> {
    pub shadow_samplers: &'a [Sampler; 2],
    pub shadow_view: &'a TextureView,
    pub shadow_nearest: &'a TextureView,
    pub lighting: &'a Buffer,
    pub sky: &'a TextureView,
    pub first_levels: &'a TextureView,
    pub grid: &'a Buffer,
    pub sampler: &'a Sampler,
}

/// What belongs to one cube.
pub struct LitCube {
    /// Writes the colors.
    writes: BindGroup,
    /// For the passes that trace and that light, with more than one bounce.
    bounce: Option<[BindGroup; 2]>,
    size: Buffer,
    blocks_size: Buffer,
}

pub struct VoxelLight {
    source: String,
    lighting_members: String,
    frame_layout: BindGroupLayout,
    write_layout: BindGroupLayout,
    bounce_layouts: [BindGroupLayout; 2],
    light: ComputePipeline,
    /// Bytes that further bounces need for each block of 2 by 2 by 2 voxels.
    pub block_bytes: u64,
    /// The passes that trace the light of the bounce before and that light voxels with it, built
    /// when they are first needed.
    bounce: Option<[ComputePipeline; 2]>,
}

impl VoxelLight {
    pub fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        lighting_members: &str,
    ) -> Result<Self, String> {
        let source = read_source(shader_dir, lighting_members)?;
        validate_wgsl(&source)?;
        let block_words = int_constant(&source, "BLOCK_WORDS")
            .ok_or_else(|| format!("{SHADER} no longer declares BLOCK_WORDS"))?;
        let layout = |label, types: &[(u32, BindingType)]| {
            let entries: Vec<BindGroupLayoutEntry> = (types.iter())
                .map(|&(binding, ty)| BindGroupLayoutEntry {
                    binding,
                    visibility: ShaderStages::COMPUTE,
                    ty,
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        let texture = |sample_type, view_dimension| BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let smooth = TextureSampleType::Float { filterable: true };
        let exact = TextureSampleType::Float { filterable: false };
        let sampler = BindingType::Sampler;
        use TextureViewDimension::{Cube, D2Array, D3};
        // The numbers of pbr.wgsl
        let frame_layout = layout(
            "phanim voxel light layout",
            &[
                (0, uniforms()),
                (1, sampler(SamplerBindingType::Comparison)),
                (2, texture(TextureSampleType::Depth, D2Array)),
                (5, uniforms()),
                (7, texture(smooth, Cube)),
                (8, sampler(SamplerBindingType::Comparison)),
                (9, texture(exact, D2Array)),
                (13, texture(smooth, D3)),
                (14, uniforms()),
                (15, sampler(SamplerBindingType::Filtering)),
            ],
        );
        let storage = |read_only| BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let shared = [
            (0, uniforms()),
            (1, storage(true)),
            (2, storage(true)),
            (3, texture(exact, D3)),
        ];
        let written = BindingType::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format: SCENE_FORMAT,
            view_dimension: D3,
        };
        let write_layout = layout(
            "phanim voxel light output layout",
            &[&shared[..], &[(5, written)]].concat(),
        );
        let trace_layout = layout(
            "phanim voxel bounce layout",
            &[
                &shared[..],
                &[
                    (4, texture(exact, D3)),
                    (6, storage(false)),
                    (7, storage(true)),
                    (8, storage(true)),
                ],
            ]
            .concat(),
        );
        let bounced_layout = layout(
            "phanim voxel bounced light layout",
            &[&shared[..], &[(5, written), (6, storage(false))]].concat(),
        );
        let light = pipeline(
            device,
            caches,
            &source,
            [&frame_layout, &write_layout],
            "light_voxels",
        )?;
        Ok(Self {
            source,
            lighting_members: lighting_members.to_string(),
            frame_layout,
            write_layout,
            bounce_layouts: [trace_layout, bounced_layout],
            light,
            block_bytes: 4 * u64::from(block_words),
            bounce: None,
        })
    }

    pub fn is_current(&self, shader_dir: &Path) -> Result<bool, String> {
        Ok(read_source(shader_dir, &self.lighting_members)? == self.source)
    }

    pub fn ensure_bounce(
        &mut self,
        device: &Device,
        caches: &mut ShaderCaches,
    ) -> Result<(), String> {
        if self.bounce.is_none() {
            let mut build = |cube_layout, name| {
                let layouts = [&self.frame_layout, cube_layout];
                pipeline(device, caches, &self.source, layouts, name)
            };
            self.bounce = Some([
                build(&self.bounce_layouts[0], "trace_bounce")?,
                build(&self.bounce_layouts[1], "light_bounced")?,
            ]);
        }
        Ok(())
    }

    /// Bind what all cubes read, with the frame uniforms of one.
    pub fn bind_frame(&self, device: &Device, frame: &Buffer, from: &LightSources) -> BindGroup {
        let resources = [
            (0, frame.as_entire_binding()),
            (1, BindingResource::Sampler(&from.shadow_samplers[0])),
            (2, BindingResource::TextureView(from.shadow_view)),
            (5, from.lighting.as_entire_binding()),
            (7, BindingResource::TextureView(from.sky)),
            (8, BindingResource::Sampler(&from.shadow_samplers[1])),
            (9, BindingResource::TextureView(from.shadow_nearest)),
            (13, BindingResource::TextureView(from.first_levels)),
            (14, from.grid.as_entire_binding()),
            (15, BindingResource::Sampler(from.sampler)),
        ];
        bind_all(device, &self.frame_layout, &resources)
    }

    /// `blocks` is for further bounces, see `block_bytes`.
    pub fn bind_cube(
        &self,
        device: &Device,
        volume: &Buffer,
        (filled, size): (&Buffer, &Buffer),
        [normals, colors]: [&TextureView; 2],
        (filled_blocks, blocks_size): (&Buffer, &Buffer),
        blocks: Option<&Buffer>,
    ) -> LitCube {
        let shared = [
            (0, volume.as_entire_binding()),
            (1, filled.as_entire_binding()),
            (2, size.as_entire_binding()),
            (3, BindingResource::TextureView(normals)),
        ];
        let bind = |layout, others: &[(u32, BindingResource)]| {
            bind_all(device, layout, &[&shared[..], others].concat())
        };
        let colors = BindingResource::TextureView(colors);
        LitCube {
            writes: bind(&self.write_layout, &[(5, colors.clone())]),
            bounce: blocks.map(|blocks| {
                let traces = [
                    (4, colors.clone()),
                    (6, blocks.as_entire_binding()),
                    (7, filled_blocks.as_entire_binding()),
                    (8, blocks_size.as_entire_binding()),
                ];
                let lights = [(5, colors), (6, blocks.as_entire_binding())];
                let [trace_layout, bounced_layout] = &self.bounce_layouts;
                [bind(trace_layout, &traces), bind(bounced_layout, &lights)]
            }),
            size: size.clone(),
            blocks_size: blocks_size.clone(),
        }
    }

    pub fn encode_light(&self, pass: &mut ComputePass<'_>, frame: &BindGroup, cube: &LitCube) {
        run(pass, &self.light, frame, &cube.writes, &cube.size);
    }

    pub fn encode_bounce(&self, pass: &mut ComputePass<'_>, frame: &BindGroup, cube: &LitCube) {
        if let (Some([trace, light]), Some([traces, lights])) = (&self.bounce, &cube.bounce) {
            run(pass, trace, frame, traces, &cube.blocks_size);
            run(pass, light, frame, lights, &cube.size);
        }
    }
}

fn run(
    pass: &mut ComputePass<'_>,
    pipeline: &ComputePipeline,
    frame: &BindGroup,
    bound: &BindGroup,
    size: &Buffer,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, frame, &[]);
    pass.set_bind_group(1, bound, &[]);
    pass.dispatch_workgroups_indirect(size, 0);
}

fn pipeline(
    device: &Device,
    caches: &mut ShaderCaches,
    source: &str,
    layouts: [&BindGroupLayout; 2],
    entry_point: &str,
) -> Result<ComputePipeline, String> {
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some("phanim voxel light pipeline layout"),
        bind_group_layouts: &layouts.map(Some),
        immediate_size: 0,
    });
    let module = caches.module(device, source)?;
    Ok(device.create_compute_pipeline(&ComputePipelineDescriptor {
        label: Some("phanim voxel light"),
        layout: Some(&layout),
        module: &module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    }))
}
