//! What glass reads of the scene behind it, see `inserts/glass.wgsl`: the picture with blurred
//! levels, the nearest depths of all that is solid, and the far side of the glass itself.
//!
//! `frame/see_through.rs` decides when each surface is drawn.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource,
    BindingType, BlendComponent, BlendFactor, BlendOperation, BlendState, Color, ColorTargetState,
    ColorWrites, CommandEncoder, Device, FragmentState, LoadOp, MultisampleState, Operations,
    PipelineLayoutDescriptor, PrimitiveState, RenderPass, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline,
    RenderPipelineDescriptor, Sampler, SamplerBindingType, ShaderStages, StoreOp, Texture,
    TextureFormat, TextureSampleType, TextureView, TextureViewDimension, VertexState,
};

use crate::material::ShaderCaches;
use crate::pipeline::{GI_DEPTH_FORMAT, SCENE_FORMAT};
use crate::reflections::{LEVELS_SHADER, Pyramid, make_texture};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::targets::RenderTargets;
use crate::voxels::bind;

const SHADER: &str = "glass_data.wgsl";
/// A clip w in two numbers, see `screen_packed_depth`.
const NEAREST_FORMAT: TextureFormat = TextureFormat::Rg16Float;
/// The normal and depth of the far side, both packed.
pub const FAR_FORMAT: TextureFormat = TextureFormat::Rgba16Float;
const LEVELS: u32 = 7;

/// What a scene without antialiasing changes in `glass_data.wgsl`.
const SINGLE_SAMPLE: [(&str, &str); 2] = [
    ("texture_depth_multisampled_2d", "texture_depth_2d"),
    ("return textureNumSamples(depths);", "return 1u;"),
];

/// The sources of both shaders, for a scene with or without antialiasing.
fn read_sources(shader_dir: &Path, multisampled: bool) -> Result<[String; 2], String> {
    let mut data = read_shader_file(SHADER, shader_dir)?;
    if !multisampled {
        for (many, one) in SINGLE_SAMPLE {
            if !data.contains(many) {
                return Err(format!("{SHADER} no longer has '{many}'"));
            }
            data = data.replace(many, one);
        }
    }
    Ok([data, read_shader_file(LEVELS_SHADER, shader_dir)?])
}

struct Passes {
    samples: u32,
    sources: [String; 2],
    depths_layout: BindGroupLayout,
    nearest_layout: BindGroupLayout,
    blur_layout: BindGroupLayout,
    reflections_layout: BindGroupLayout,
    depths: RenderPipeline,
    nearest: RenderPipeline,
    blur: RenderPipeline,
    /// Only for a scene with antialiasing.
    reflections: Option<RenderPipeline>,
}

/// The textures for the targets of one generation.
struct Behind {
    generation: u64,
    picture: Pyramid,
    nearest: Pyramid,
    far_side: TextureView,
    far_depth: TextureView,
    depths_group: BindGroup,
    /// The scene before reflections were added, if its samples have to get them too.
    unreflected: Option<(Texture, BindGroup)>,
}

/// Empty while no frame has glass.
#[derive(Default)]
pub struct Glass {
    passes: Option<Passes>,
    behind: Option<Behind>,
}

/// What the pass of glass reads in place of what was found on the screen for solid surfaces.
pub struct GlassViews<'a> {
    pub picture: &'a TextureView,
    pub nearest: &'a TextureView,
    pub far_side: &'a TextureView,
}

impl Glass {
    /// Notice an edited shader.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        if let Some(passes) = &self.passes
            && read_sources(shader_dir, passes.samples > 1)? != passes.sources
        {
            self.passes = None;
            self.behind = None;
        }
        Ok(())
    }

    /// Drop the textures, which are too much to keep for nothing.
    pub fn forget(&mut self) {
        self.behind = None;
    }

    /// Get ready for a frame with glass. Returns whether the views are new.
    pub fn prepare(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        targets: &RenderTargets,
        sampler: &Sampler,
    ) -> Result<bool, String> {
        if (self.passes.as_ref()).is_none_or(|passes| passes.samples != targets.samples) {
            self.passes = Some(Passes::new(device, shader_dir, caches, targets.samples)?);
            self.behind = None;
        }
        let known = self.behind.as_ref().map(|behind| behind.generation);
        if known == Some(targets.generation) {
            return Ok(false);
        }
        let Some(passes) = &self.passes else {
            return Ok(false);
        };
        self.behind = Some(Behind::new(device, passes, targets, sampler));
        Ok(true)
    }

    pub fn views(&self) -> Option<GlassViews<'_>> {
        self.behind.as_ref().map(|behind| GlassViews {
            picture: &behind.picture.all,
            nearest: &behind.nearest.all,
            far_side: &behind.far_side,
        })
    }

    /// Remember the scene without its reflections. Before these are added.
    pub fn encode_unreflected(&self, encoder: &mut CommandEncoder, targets: &RenderTargets) {
        let unreflected = self.behind.as_ref().and_then(|b| b.unreflected.as_ref());
        if let Some((texture, _)) = unreflected {
            encoder.copy_texture_to_texture(
                targets.color_texture.as_image_copy(),
                texture.as_image_copy(),
                texture.size(),
            );
        }
    }

    /// Add the reflections to the samples of the scene, on which glass is drawn.
    pub fn encode_reflections(&self, encoder: &mut CommandEncoder, targets: &RenderTargets) {
        if let (Some(passes), Some(behind)) = (&self.passes, &self.behind)
            && let (Some(pipeline), Some((_, group))) = (&passes.reflections, &behind.unreflected)
        {
            fill(encoder, pipeline, group, targets.drawn_view(), LoadOp::Load);
        }
    }

    /// Find the nearest depths of what was drawn up to now.
    pub fn encode_depths(&self, encoder: &mut CommandEncoder) {
        if let (Some(passes), Some(behind)) = (&self.passes, &self.behind) {
            let clear = LoadOp::Clear(Color::TRANSPARENT);
            let nearest = &behind.nearest;
            let first = &nearest.levels[0];
            fill(encoder, &passes.depths, &behind.depths_group, first, clear);
            for (view, group) in nearest.levels[1..].iter().zip(&nearest.passes) {
                fill(encoder, &passes.nearest, group, view, clear);
            }
        }
    }

    /// Take the picture of what was drawn up to now, and blur it.
    pub fn encode_picture(&self, encoder: &mut CommandEncoder, targets: &RenderTargets) {
        if let (Some(passes), Some(behind)) = (&self.passes, &self.behind) {
            encoder.copy_texture_to_texture(
                targets.color_texture.as_image_copy(),
                behind.picture.texture.as_image_copy(),
                targets.color_texture.size(),
            );
            behind.picture.encode(encoder, &passes.blur);
        }
    }

    /// Draw the far side of some glass, in place of that of the glass before.
    pub fn encode_far_side(
        &self,
        encoder: &mut CommandEncoder,
        draw: impl FnOnce(&mut RenderPass<'_>),
    ) {
        let Some(behind) = &self.behind else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim far side of glass"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &behind.far_side,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &behind.far_depth,
                depth_ops: Some(Operations {
                    // The farthest one is kept
                    load: LoadOp::Clear(0.0),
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
}

impl Behind {
    fn new(device: &Device, passes: &Passes, targets: &RenderTargets, sampler: &Sampler) -> Self {
        let size = (targets.width, targets.height);
        let picture = Pyramid::new(
            device,
            "phanim behind glass",
            size,
            SCENE_FORMAT,
            LEVELS,
            &passes.blur_layout,
            Some(sampler),
        );
        let nearest = Pyramid::new(
            device,
            "phanim nearest to glass",
            size,
            NEAREST_FORMAT,
            LEVELS,
            &passes.nearest_layout,
            None,
        );
        let view = |label, format| {
            make_texture(device, label, size, format, 1).create_view(&Default::default())
        };
        let is_reflecting = targets.reflections.is_some() && passes.reflections.is_some();
        let unreflected = is_reflecting.then(|| {
            let texture = make_texture(device, "phanim unreflected", size, SCENE_FORMAT, 1);
            let views = [
                targets.color_texture.create_view(&Default::default()),
                texture.create_view(&Default::default()),
            ];
            let resources = [&views[0], &views[1]].map(BindingResource::TextureView);
            let group = bind_from(device, &passes.reflections_layout, 2, &resources);
            (texture, group)
        });
        Self {
            generation: targets.generation,
            picture,
            nearest,
            far_side: view("phanim far side of glass", FAR_FORMAT),
            far_depth: view("phanim far depth of glass", GI_DEPTH_FORMAT),
            depths_group: bind(
                device,
                &passes.depths_layout,
                &[BindingResource::TextureView(&targets.depth_sample_view)],
            ),
            unreflected,
        }
    }
}

fn bind_from(
    device: &Device,
    layout: &BindGroupLayout,
    first: u32,
    resources: &[BindingResource],
) -> BindGroup {
    let numbered: Vec<_> = (first..).zip(resources.iter().cloned()).collect();
    crate::voxels::bind_all(device, layout, &numbered)
}

/// Draw one triangle over all of a target.
fn fill(
    encoder: &mut CommandEncoder,
    pipeline: &RenderPipeline,
    group: &BindGroup,
    view: &TextureView,
    load: LoadOp<Color>,
) {
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("phanim glass data"),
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
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

impl Passes {
    fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        samples: u32,
    ) -> Result<Self, String> {
        let sources = read_sources(shader_dir, samples > 1)?;
        for source in &sources {
            validate_wgsl(source)?;
        }
        let modules = [
            caches.module(device, &sources[0])?,
            caches.module(device, &sources[1])?,
        ];
        let layout = |label, first: u32, types: &[BindingType]| {
            let entries: Vec<_> = (first..)
                .zip(types)
                .map(|(binding, &ty)| BindGroupLayoutEntry {
                    binding,
                    visibility: ShaderStages::FRAGMENT,
                    ty,
                    count: None,
                })
                .collect();
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &entries,
            })
        };
        let texture = |sample_type, multisampled| BindingType::Texture {
            sample_type,
            view_dimension: TextureViewDimension::D2,
            multisampled,
        };
        let exact = texture(TextureSampleType::Float { filterable: false }, false);
        let smooth = texture(TextureSampleType::Float { filterable: true }, false);
        let depths_layout = layout(
            "phanim glass depths layout",
            0,
            &[texture(TextureSampleType::Depth, samples > 1)],
        );
        let nearest_layout = layout("phanim nearest to glass layout", 0, &[exact]);
        let blur_layout = layout(
            "phanim behind glass layout",
            0,
            &[smooth, BindingType::Sampler(SamplerBindingType::Filtering)],
        );
        let reflections_layout = layout("phanim glass reflections layout", 2, &[exact, exact]);
        let pipeline = |module: usize, entry, layout, format, samples, blend| {
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim glass data pipeline layout"),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("phanim glass data pipeline"),
                layout: Some(&layout),
                vertex: VertexState {
                    module: &modules[module],
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState {
                    count: samples,
                    ..Default::default()
                },
                fragment: Some(FragmentState {
                    module: &modules[module],
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(ColorTargetState {
                        format,
                        blend,
                        write_mask: ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let sum = BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        };
        let added = Some(BlendState {
            color: sum,
            alpha: sum,
        });
        Ok(Self {
            samples,
            depths: pipeline(0, "fs_depths", &depths_layout, NEAREST_FORMAT, 1, None),
            nearest: pipeline(0, "fs_nearest", &nearest_layout, NEAREST_FORMAT, 1, None),
            blur: pipeline(1, "fs_light", &blur_layout, SCENE_FORMAT, 1, None),
            reflections: (samples > 1).then(|| {
                let entry = "fs_reflections";
                pipeline(0, entry, &reflections_layout, SCENE_FORMAT, samples, added)
            }),
            sources,
            depths_layout,
            nearest_layout,
            blur_layout,
            reflections_layout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_depths_of_a_scene_without_antialiasing_are_read_too() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
        for multisampled in [false, true] {
            for source in read_sources(&dir, multisampled).unwrap() {
                validate_wgsl(&source).unwrap();
            }
        }
    }
}
