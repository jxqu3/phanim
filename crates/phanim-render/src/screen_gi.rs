//! Light from all around, worked out on the screen before the scene is drawn.
//!
//! The prepass draws the normals and depths of opaque surfaces, and `ambient_occlusion.wgsl`
//! finds from them how much of that light is blocked nearby. The scene pass reads the result,
//! so that every material can apply it to its own indirect light, see
//! `pbr_read_screen` in `pbr.wgsl`.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, CommandEncoder, Device, Extent3d, LoadOp, Operations,
    PipelineLayoutDescriptor, Queue, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline, ShaderStages, StoreOp,
    TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType, TextureUsages,
    TextureView, TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::pipeline::{
    GI_DEPTH_FORMAT, PREPASS_DEPTH_FORMAT, SCENE_FORMAT, TEMPORAL_FORMAT,
    build_postprocess_pipeline_entry,
};
use crate::shader::{read_shader_file, validate_wgsl};

const SHADER: &str = "ambient_occlusion.wgsl";
/// Eight bits would show steps in dark places. The second channel is for `voxel_cones.wgsl`.
pub(crate) const VISIBILITY_FORMAT: TextureFormat = TextureFormat::Rg16Float;
/// Eight bits would show steps in shadows too.
pub(crate) const SHADOW_FORMAT: TextureFormat = SCENE_FORMAT;
/// The four floats of `OcclusionSettings`.
const SETTINGS_SIZE: u64 = 16;

/// What a frame wants to know about the light around its surfaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenGiInput {
    /// How far away things still block light, in the units of the view matrix.
    pub radius: f32,
    /// How many lines through each texel are searched, and in how many steps to each side.
    pub slices: u32,
    pub steps: u32,
    /// See `PipelineState::only_screen`.
    pub only_screen: bool,
}

struct Targets {
    size: (u32, u32),
    normals: TextureView,
    depths: TextureView,
    /// Only for drawing the prepass.
    depth_buffer: TextureView,
    raw_visibility: TextureView,
    visibility: TextureView,
    shadows: TextureView,
}

impl Targets {
    fn new(device: &Device, size: (u32, u32)) -> Self {
        let view = |label, format| {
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
        };
        Self {
            size,
            normals: view("phanim prepass normals", TEMPORAL_FORMAT),
            depths: view("phanim prepass depths", PREPASS_DEPTH_FORMAT),
            depth_buffer: view("phanim prepass depth buffer", GI_DEPTH_FORMAT),
            raw_visibility: view("phanim raw visibility", VISIBILITY_FORMAT),
            visibility: view("phanim visibility", VISIBILITY_FORMAT),
            shadows: view("phanim screen shadows", SHADOW_FORMAT),
        }
    }
}

struct Passes {
    layout: BindGroupLayout,
    visibility: RenderPipeline,
    blur: RenderPipeline,
}

pub(crate) struct ScreenGi {
    /// The source `passes` was built from.
    source: String,
    /// Built when a frame first needs them.
    passes: Option<Passes>,
    settings: Buffer,
    /// One texel each while nothing is drawn, since the scene pass binds them anyway.
    targets: Targets,
    /// For the visibility pass, which draws what the blur reads, and for the blur.
    bind_groups: Option<[BindGroup; 2]>,
}

impl ScreenGi {
    pub fn new(device: &Device) -> Self {
        Self {
            source: String::new(),
            passes: None,
            settings: device.create_buffer(&BufferDescriptor {
                label: Some("phanim occlusion settings"),
                size: SETTINGS_SIZE,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            targets: Targets::new(device, (1, 1)),
            bind_groups: None,
        }
    }

    /// How much light reaches each place, for the scene pass.
    pub fn visibility(&self) -> &TextureView {
        &self.targets.visibility
    }

    /// Which way the surfaces face, and how far away they are.
    pub fn normals(&self) -> &TextureView {
        &self.targets.normals
    }

    /// Only how far away they are, exactly.
    pub fn depths(&self) -> &TextureView {
        &self.targets.depths
    }

    /// How much of the three lights gets past their shadow maps, see `screen_shadows.rs`.
    pub fn shadows(&self) -> &TextureView {
        &self.targets.shadows
    }

    /// Whether the last frame drew any of this.
    pub fn is_active(&self) -> bool {
        self.bind_groups.is_some()
    }

    /// Notice an edited shader.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        if self.passes.is_some() && read_shader_file(SHADER, shader_dir)? != self.source {
            self.passes = None;
            self.bind_groups = None;
        }
        Ok(())
    }

    /// Get ready for a frame of this size. Returns whether the scene pass has other textures
    /// to read now.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_buffer: &Buffer,
        input: Option<&ScreenGiInput>,
        (width, height): (u32, u32),
    ) -> Result<bool, String> {
        let Some(input) = input else {
            self.bind_groups = None;
            return Ok(self.resize(device, (1, 1)));
        };
        if self.passes.is_none() {
            self.source = read_shader_file(SHADER, shader_dir)?;
            self.passes = Some(Passes::new(device, caches, &self.source)?);
        }
        let mut settings = Vec::with_capacity(SETTINGS_SIZE as usize);
        for value in [input.radius, input.slices as f32, input.steps as f32, 0.0] {
            settings.extend_from_slice(&value.to_le_bytes());
        }
        queue.write_buffer(&self.settings, 0, &settings);
        // Twice as fine looks the same, and takes four times as long
        let resized = self.resize(device, (width.div_ceil(2), height.div_ceil(2)));
        if let (Some(passes), None) = (&self.passes, &self.bind_groups) {
            let targets = &self.targets;
            // What the first pass binds as its input is not read there
            self.bind_groups = Some(
                [&targets.depths, &targets.raw_visibility].map(|visibility| {
                    let views = [&targets.normals, &targets.depths, visibility];
                    let mut entries = vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: frame_buffer.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: self.settings.as_entire_binding(),
                        },
                    ];
                    entries.extend((2..).zip(views).map(|(binding, view)| BindGroupEntry {
                        binding,
                        resource: BindingResource::TextureView(view),
                    }));
                    device.create_bind_group(&BindGroupDescriptor {
                        label: Some("phanim occlusion bind group"),
                        layout: &passes.layout,
                        entries: &entries,
                    })
                }),
            );
        }
        Ok(resized)
    }

    fn resize(&mut self, device: &Device, size: (u32, u32)) -> bool {
        if self.targets.size == size {
            return false;
        }
        self.targets = Targets::new(device, size);
        self.bind_groups = None;
        true
    }

    /// Draw the normals and depths of what `draw` records.
    pub fn encode_prepass(
        &self,
        encoder: &mut CommandEncoder,
        draw: impl FnOnce(&mut RenderPass<'_>),
    ) {
        let targets = &self.targets;
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim prepass"),
            color_attachments: &[&targets.normals, &targets.depths].map(cleared),
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &targets.depth_buffer,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draw(&mut pass);
    }

    /// Find out how much light reaches what the prepass has drawn.
    pub fn encode_visibility(&self, encoder: &mut CommandEncoder) {
        let (Some(passes), Some(bind_groups)) = (&self.passes, &self.bind_groups) else {
            return;
        };
        let targets = &self.targets;
        for (target, pipeline, bind_group) in [
            (&targets.raw_visibility, &passes.visibility, &bind_groups[0]),
            (&targets.visibility, &passes.blur, &bind_groups[1]),
        ] {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim ambient occlusion"),
                color_attachments: &[cleared(target)],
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

pub(crate) fn cleared(view: &TextureView) -> Option<RenderPassColorAttachment<'_>> {
    Some(RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: Operations {
            load: LoadOp::Clear(Color::TRANSPARENT),
            store: StoreOp::Store,
        },
    })
}

impl Passes {
    fn new(device: &Device, caches: &mut ShaderCaches, source: &str) -> Result<Self, String> {
        validate_wgsl(source)?;
        let module = caches.module(device, source)?;
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let uniforms = BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let texture = BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: false },
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim occlusion layout"),
            entries: &[
                entry(0, uniforms),
                entry(1, uniforms),
                entry(2, texture),
                entry(3, texture),
                entry(4, texture),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim occlusion pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            build_postprocess_pipeline_entry(
                device,
                &pipeline_layout,
                &module,
                entry,
                VISIBILITY_FORMAT,
                1,
                None,
            )
        };
        Ok(Self {
            visibility: pipeline("fs_visibility"),
            blur: pipeline("fs_blur"),
            layout,
        })
    }
}
