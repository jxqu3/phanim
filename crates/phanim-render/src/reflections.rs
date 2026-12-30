//! What surfaces reflect of their surroundings, added after the scene pass, see
//! `reflections.wgsl`.
//!
//! The scene pass leaves reflections out, and draws how much each pixel reflects and the
//! surface that does, see `ReflectionTargets`.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource,
    BindingType, BlendComponent, BlendFactor, BlendOperation, BlendState, Color, ColorTargetState,
    ColorWrites, CommandEncoder, Device, Extent3d, FragmentState, LoadOp, MultisampleState,
    Operations, PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    ShaderStages, StoreOp, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
    VertexState,
};

use crate::material::ShaderCaches;
use crate::pipeline::{REFLECTING_FORMAT, SCENE_FORMAT};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::targets::RenderTargets;
use crate::voxel_light::LIGHTING_MEMBERS;
use crate::voxels::bind;

const SHADER: &str = "reflections.wgsl";
const DATA_SHADER: &str = "reflection_data.wgsl";
pub(crate) const LEVELS_SHADER: &str = "reflection_levels.wgsl";
const DEPTH_FORMAT: TextureFormat = TextureFormat::R32Float;
/// Of the places where reflected rays end, which 16 bits would round too much.
const RAY_FORMAT: TextureFormat = TextureFormat::Rgba32Float;
/// How many times each texture is halved, at most. Rays step over texels of the smallest depths,
/// and the roughest surfaces that have rays read the smallest light.
const DEPTH_LEVELS: u32 = 7;
const LIGHT_LEVELS: u32 = 7;

/// What a scene without antialiasing changes in `reflection_data.wgsl`.
const SINGLE_SAMPLE: [(&str, &str); 3] = [
    ("texture_depth_multisampled_2d", "texture_depth_2d"),
    ("texture_multisampled_2d<f32>", "texture_2d<f32>"),
    ("return textureNumSamples(depths);", "return 1u;"),
];

/// The sources of the three shaders, for a scene with or without antialiasing.
fn read_sources(
    shader_dir: &Path,
    lighting_members: &str,
    multisampled: bool,
) -> Result<[String; 3], String> {
    let mut data = read_shader_file(DATA_SHADER, shader_dir)?;
    if !multisampled {
        for (many, one) in SINGLE_SAMPLE {
            if !data.contains(many) {
                return Err(format!("{DATA_SHADER} no longer has '{many}'"));
            }
            data = data.replace(many, one);
        }
    }
    Ok([
        read_shader_file(SHADER, shader_dir)?.replace(LIGHTING_MEMBERS, lighting_members),
        data,
        read_shader_file(LEVELS_SHADER, shader_dir)?,
    ])
}

/// A texture with smaller levels, and what each of them is drawn into and from.
pub(crate) struct Pyramid {
    pub texture: Texture,
    pub all: TextureView,
    pub levels: Vec<TextureView>,
    /// For drawing all but the first.
    pub passes: Vec<BindGroup>,
}

impl Pyramid {
    pub fn new(
        device: &Device,
        label: &str,
        size: (u32, u32),
        format: TextureFormat,
        most_levels: u32,
        layout: &BindGroupLayout,
        sampler: Option<&Sampler>,
    ) -> Self {
        let count = (size.0.max(size.1).max(1).ilog2() + 1).min(most_levels);
        let texture = make_texture(device, label, size, format, count);
        let levels: Vec<_> = (0..count)
            .map(|level| {
                texture.create_view(&TextureViewDescriptor {
                    base_mip_level: level,
                    mip_level_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let passes = levels[..levels.len() - 1]
            .iter()
            .map(|larger| {
                let resources: Vec<_> = [BindingResource::TextureView(larger)]
                    .into_iter()
                    .chain(sampler.map(BindingResource::Sampler))
                    .collect();
                bind(device, layout, &resources)
            })
            .collect();
        Self {
            all: texture.create_view(&Default::default()),
            texture,
            levels,
            passes,
        }
    }

    pub fn encode(&self, encoder: &mut CommandEncoder, pipeline: &RenderPipeline) {
        for (view, group) in self.levels[1..].iter().zip(&self.passes) {
            draw(
                encoder,
                pipeline,
                &[group],
                &[(view, LoadOp::Clear(Color::TRANSPARENT))],
            );
        }
    }
}

/// The textures between the passes, for the targets of one generation and one prepass.
struct Between {
    generation: u64,
    prepass_size: (u32, u32),
    surfaces: TextureView,
    places: TextureView,
    depths: Pyramid,
    cones: TextureView,
    surroundings: TextureView,
    light: Pyramid,
    /// What the rays across the screen have found, and where.
    ray_light: TextureView,
    ray_ends: TextureView,
    blended_rays: TextureView,
    data_group: BindGroup,
    /// For the cones, the surroundings, the screen and the two blends of its rays.
    groups: [BindGroup; 5],
}

struct Passes {
    multisampled: bool,
    data_layout: BindGroupLayout,
    nearest_layout: BindGroupLayout,
    blur_layout: BindGroupLayout,
    layout: BindGroupLayout,
    data: RenderPipeline,
    nearest: RenderPipeline,
    blur: RenderPipeline,
    cones: RenderPipeline,
    surroundings: RenderPipeline,
    screen: RenderPipeline,
    resolve: RenderPipeline,
    smooth: RenderPipeline,
}

/// What of the frame the passes read besides the targets of the scene.
pub struct ReflectionSources<'a> {
    pub frame_group: &'a BindGroup,
    pub sampler: &'a Sampler,
    /// The size of the prepass, if there are voxels to trace cones through.
    pub cones: Option<(u32, u32)>,
}

/// Empty while no frame has reflections.
#[derive(Default)]
pub struct Reflections {
    sources: Option<[String; 3]>,
    lighting_members: String,
    passes: Option<Passes>,
    between: Option<Between>,
}

impl Reflections {
    /// Notice an edited shader.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        if let (Some(passes), Some(sources)) = (&self.passes, &self.sources)
            && read_sources(shader_dir, &self.lighting_members, passes.multisampled)? != *sources
        {
            self.passes = None;
            self.between = None;
        }
        Ok(())
    }

    /// Get ready for a frame, whose scene pass draws `ReflectionTargets` if it has reflections.
    pub fn prepare(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        lighting_members: &str,
        targets: &RenderTargets,
    ) -> Result<(), String> {
        if targets.reflections.is_none() {
            // The memory is too much to keep for nothing
            self.between = None;
            return Ok(());
        }
        let multisampled = targets.samples > 1;
        let fits = (self.passes.as_ref()).is_some_and(|passes| passes.multisampled == multisampled);
        if !fits {
            let sources = read_sources(shader_dir, lighting_members, multisampled)?;
            self.passes = Some(Passes::new(
                device,
                caches,
                frame_layout,
                &sources,
                multisampled,
            )?);
            self.sources = Some(sources);
            self.lighting_members = lighting_members.to_string();
            self.between = None;
        }
        Ok(())
    }

    /// The light of the surroundings of each pixel in the last frame with reflections.
    pub fn surroundings(&self) -> Option<&Texture> {
        (self.between.as_ref()).map(|between| between.surroundings.texture())
    }

    /// Add reflections to the scene. `mark` ends each part of it, for timing.
    pub fn encode(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        targets: &RenderTargets,
        from: &ReflectionSources,
        mut mark: impl FnMut(&mut CommandEncoder, &'static str),
    ) {
        let Some(passes) = &self.passes else {
            return;
        };
        let prepass_size = from.cones.unwrap_or((1, 1));
        let fits = self.between.as_ref().is_some_and(|between| {
            between.generation == targets.generation && between.prepass_size == prepass_size
        });
        if !fits {
            self.between = Between::new(device, passes, targets, prepass_size, from.sampler);
        }
        let Some(between) = &self.between else {
            return;
        };
        let clear = LoadOp::Clear(Color::TRANSPARENT);
        let scene = targets.color_texture.create_view(&Default::default());
        draw(
            encoder,
            &passes.data,
            &[&between.data_group],
            &[
                (&between.surfaces, clear),
                (&between.places, clear),
                (&between.depths.levels[0], clear),
            ],
        );
        between.depths.encode(encoder, &passes.nearest);
        mark(encoder, "reflections/surfaces");
        if from.cones.is_some() {
            draw(
                encoder,
                &passes.cones,
                &[from.frame_group, &between.groups[0]],
                &[(&between.cones, clear)],
            );
            mark(encoder, "reflections/cones");
        }
        draw(
            encoder,
            &passes.surroundings,
            &[from.frame_group, &between.groups[1]],
            &[(&scene, LoadOp::Load), (&between.surroundings, clear)],
        );
        mark(encoder, "reflections/sky and lamps");
        encoder.copy_texture_to_texture(
            targets.color_texture.as_image_copy(),
            between.light.texture.as_image_copy(),
            targets.color_texture.size(),
        );
        between.light.encode(encoder, &passes.blur);
        mark(encoder, "reflections/blur");
        draw(
            encoder,
            &passes.screen,
            &[from.frame_group, &between.groups[2]],
            &[(&between.ray_light, clear), (&between.ray_ends, clear)],
        );
        mark(encoder, "reflections/screen");
        draw(
            encoder,
            &passes.resolve,
            &[from.frame_group, &between.groups[3]],
            &[(&between.blended_rays, clear)],
        );
        draw(
            encoder,
            &passes.smooth,
            &[from.frame_group, &between.groups[4]],
            &[(&scene, LoadOp::Load)],
        );
        mark(encoder, "reflections/resolve");
    }
}

impl Between {
    fn new(
        device: &Device,
        passes: &Passes,
        targets: &RenderTargets,
        prepass_size: (u32, u32),
        sampler: &Sampler,
    ) -> Option<Self> {
        let drawn = targets.reflections.as_ref()?;
        let size = (targets.width, targets.height);
        let view = |label, size, format| {
            make_texture(device, label, size, format, 1).create_view(&Default::default())
        };
        let surfaces = view("phanim reflecting surfaces", size, REFLECTING_FORMAT);
        let places = view("phanim reflecting places", size, DEPTH_FORMAT);
        let cones = view("phanim reflection cones", prepass_size, SCENE_FORMAT);
        let surroundings = view("phanim reflected surroundings", size, SCENE_FORMAT);
        let ray_light = view("phanim reflected ray light", size, SCENE_FORMAT);
        let ray_ends = view("phanim reflected ray ends", size, RAY_FORMAT);
        let blended_rays = view("phanim reflected blended rays", size, SCENE_FORMAT);
        let depths = Pyramid::new(
            device,
            "phanim nearest depths",
            size,
            DEPTH_FORMAT,
            DEPTH_LEVELS,
            &passes.nearest_layout,
            None,
        );
        let light = Pyramid::new(
            device,
            "phanim blurred scene",
            size,
            SCENE_FORMAT,
            LIGHT_LEVELS,
            &passes.blur_layout,
            Some(sampler),
        );
        // What the first pass has as its input is not read there
        let groups = [
            (&drawn.shares.view, &depths.all, &light.all),
            (&cones, &depths.all, &light.all),
            (&surroundings, &depths.all, &light.all),
            (&surroundings, &ray_ends, &ray_light),
            (&surroundings, &ray_ends, &blended_rays),
        ]
        .map(|(before, ends, light)| {
            let views = [&drawn.shares.view, &surfaces, &places, before, ends, light];
            bind(
                device,
                &passes.layout,
                &views.map(BindingResource::TextureView),
            )
        });
        let data_group = bind(
            device,
            &passes.data_layout,
            &[&targets.depth_sample_view, &drawn.surfaces].map(BindingResource::TextureView),
        );
        Some(Self {
            generation: targets.generation,
            prepass_size,
            data_group,
            groups,
            surfaces,
            places,
            depths,
            cones,
            surroundings,
            light,
            ray_light,
            ray_ends,
            blended_rays,
        })
    }
}

pub(crate) fn make_texture(
    device: &Device,
    label: &str,
    size: (u32, u32),
    format: TextureFormat,
    levels: u32,
) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Fill all of these targets, which start as given.
fn draw(
    encoder: &mut CommandEncoder,
    pipeline: &RenderPipeline,
    groups: &[&BindGroup],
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
        label: Some("phanim reflections"),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    for (index, group) in groups.iter().enumerate() {
        pass.set_bind_group(index as u32, *group, &[]);
    }
    pass.draw(0..3, 0..1);
}

impl Passes {
    fn new(
        device: &Device,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        sources: &[String; 3],
        multisampled: bool,
    ) -> Result<Self, String> {
        let layout = |label, types: &[BindingType]| {
            let entries: Vec<_> = (0..)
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
        let exact = TextureSampleType::Float { filterable: false };
        let smooth = TextureSampleType::Float { filterable: true };
        let data_layout = layout(
            "phanim reflection data layout",
            &[
                texture(TextureSampleType::Depth, multisampled),
                texture(exact, multisampled),
            ],
        );
        let nearest_layout = layout("phanim nearest depths layout", &[texture(exact, false)]);
        let blur_layout = layout(
            "phanim blurred scene layout",
            &[
                texture(smooth, false),
                BindingType::Sampler(SamplerBindingType::Filtering),
            ],
        );
        let own_layout = layout(
            "phanim reflections layout",
            &[
                texture(exact, false),
                texture(exact, false),
                texture(exact, false),
                texture(smooth, false),
                texture(exact, false),
                texture(smooth, false),
            ],
        );
        for source in sources {
            validate_wgsl(source)?;
        }
        let modules = [
            caches.module(device, &sources[0])?,
            caches.module(device, &sources[1])?,
            caches.module(device, &sources[2])?,
        ];
        let pipeline = |module: usize,
                        entry,
                        layouts: &[Option<&BindGroupLayout>],
                        targets: &[(TextureFormat, Option<BlendState>)]| {
            let targets: Vec<_> = (targets.iter())
                .map(|&(format, blend)| {
                    Some(ColorTargetState {
                        format,
                        blend,
                        write_mask: ColorWrites::ALL,
                    })
                })
                .collect();
            let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim reflections pipeline layout"),
                bind_group_layouts: layouts,
                immediate_size: 0,
            });
            device.create_render_pipeline(&RenderPipelineDescriptor {
                label: Some("phanim reflections pipeline"),
                layout: Some(&layout),
                vertex: VertexState {
                    module: &modules[module],
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: PrimitiveState::default(),
                depth_stencil: None,
                multisample: MultisampleState::default(),
                fragment: Some(FragmentState {
                    module: &modules[module],
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &targets,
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
        let own = [Some(frame_layout), Some(&own_layout)];
        Ok(Self {
            multisampled,
            data: pipeline(
                1,
                "fs_main",
                &[Some(&data_layout)],
                &[
                    (REFLECTING_FORMAT, None),
                    (DEPTH_FORMAT, None),
                    (DEPTH_FORMAT, None),
                ],
            ),
            nearest: pipeline(
                2,
                "fs_nearest",
                &[Some(&nearest_layout)],
                &[(DEPTH_FORMAT, None)],
            ),
            blur: pipeline(
                2,
                "fs_light",
                &[Some(&blur_layout)],
                &[(SCENE_FORMAT, None)],
            ),
            cones: pipeline(0, "fs_cones", &own, &[(SCENE_FORMAT, None)]),
            surroundings: pipeline(
                0,
                "fs_surroundings",
                &own,
                &[(SCENE_FORMAT, added), (SCENE_FORMAT, None)],
            ),
            screen: pipeline(
                0,
                "fs_screen",
                &own,
                &[(SCENE_FORMAT, None), (RAY_FORMAT, None)],
            ),
            resolve: pipeline(0, "fs_resolve", &own, &[(SCENE_FORMAT, None)]),
            smooth: pipeline(0, "fs_smooth", &own, &[(SCENE_FORMAT, added)]),
            data_layout,
            nearest_layout,
            blur_layout,
            layout: own_layout,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_data_of_a_scene_without_antialiasing_is_read_too() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
        let [_, data, _] = read_sources(&dir, "", false).unwrap();
        validate_wgsl(&data).unwrap();
    }
}
