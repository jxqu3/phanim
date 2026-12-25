//! The sky as light: its own shader draws it into a cube map, and `environment.wgsl` filters
//! that for reflections of every roughness and for diffuse light.
//!
//! A cube map is needed since a shader cannot read a picture or a formula at an arbitrary
//! roughness. All of it is made again only when the sky changed, within one frame.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, ColorTargetState, ColorWrites, CommandEncoder,
    ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor, Device, Extent3d,
    FilterMode, FragmentState, LoadOp, MipmapFilterMode, MultisampleState, Operations,
    PipelineLayoutDescriptor, PrimitiveState, Queue, RenderPassColorAttachment,
    RenderPassDescriptor, RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerBindingType,
    SamplerDescriptor, ShaderStages, StorageTextureAccess, StoreOp, Texture, TextureDescriptor,
    TextureDimension, TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor,
    TextureViewDimension, VertexState,
};

use crate::material::{Material, ShaderCaches};
use crate::pipeline::SCENE_FORMAT;
use crate::renderer::TextureInput;
use crate::resources::ResourceStore;
use crate::shader::{int_constant, read_shader_file, validate_wgsl};

const SHADER: &str = "environment.wgsl";
/// The group size of the passes that write a level.
const GROUP_SIZE: u32 = 8;
/// Nine `vec4f`.
const DIFFUSE_SIZE: u64 = 9 * 16;
/// How the shaders of procedural skies ask for their color.
const SKY_CALL: &str = "procedural_skybox_color(direction, frame.time, mob.style_params)";
/// Frame uniforms which only decide where the drawn sky is seen from.
const VIEW_UNIFORMS: [&str; 5] = [
    "view",
    "fovy",
    "frame_rescale_factors",
    "frame_scale",
    "pixel_size",
];
const SKY_FUNCTION: &str = "fn procedural_skybox_color(";
/// Pipelines of skies to keep, for scenes that switch between a few.
const MOST_PIPELINES: usize = 8;

/// The sky which lights the PBR surfaces of a frame. It need not be drawn itself.
pub struct EnvironmentInput<'a> {
    pub material_key: &'a str,
    pub uniforms: &'a [u8],
    pub texture_filter: &'a str,
    pub texture_wrap: &'a str,
    pub textures: Vec<TextureInput<'a>>,
}

/// Face sizes, which the shader owns.
#[derive(Clone, Copy, PartialEq)]
struct Sizes {
    still: u32,
    moving: u32,
    blurriest: u32,
}

impl Sizes {
    fn read(source: &str) -> Result<Self, String> {
        let constant = |name: &str| {
            int_constant(source, name)
                .filter(|size| size.is_power_of_two())
                .ok_or_else(|| format!("{SHADER} has to declare {name} as a power of two"))
        };
        Ok(Self {
            still: constant("SKY_SIZE")?,
            moving: constant("SKY_MOVING_SIZE")?,
            blurriest: constant("SKY_BLURRIEST_SIZE")?,
        })
    }

    /// How many roughnesses are kept, down to the blurriest level.
    fn levels(self, size: u32) -> u32 {
        (size / self.blurriest).max(1).ilog2() + 1
    }
}

/// What does not depend on the sky.
struct Filter {
    layout: BindGroupLayout,
    diffuse_layout: BindGroupLayout,
    shrink: ComputePipeline,
    blur: ComputePipeline,
    sum_diffuse: ComputePipeline,
}

/// The cube maps of one size, with a bind group for each pass over them.
struct Maps {
    size: u32,
    source: Texture,
    filtered: Texture,
    faces: Vec<TextureView>,
    shrink: Vec<(BindGroup, u32)>,
    blur: Vec<(BindGroup, u32)>,
    diffuse: BindGroup,
}

struct Capture {
    pipeline: RenderPipeline,
    uniforms: BindGroup,
    resources: BindGroup,
}

pub(crate) struct Environment {
    source: String,
    sizes: Sizes,
    sampler: Sampler,
    filter: Option<Filter>,
    maps: Option<Maps>,
    /// What surfaces read: the filtered cube, or a single black pixel before there is one.
    pub view: TextureView,
    pub diffuse: Buffer,
    uniforms: Buffer,
    /// Stands in for the corners of the quad, which the cube map is drawn without.
    records: Buffer,
    pipelines: HashMap<String, RenderPipeline>,
    signature: Option<u64>,
    capture: Option<Capture>,
}

fn cube_texture(device: &Device, label: &str, size: u32, levels: u32) -> Texture {
    device.create_texture(&TextureDescriptor {
        label: Some(label),
        size: Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: SCENE_FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::STORAGE_BINDING
            | TextureUsages::COPY_SRC
            | TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: Some(TextureViewDimension::Cube),
    })
}

fn cube_view(texture: &Texture) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some("phanim sky cube"),
        dimension: Some(TextureViewDimension::Cube),
        ..Default::default()
    })
}

fn level_view(texture: &Texture, level: u32, dimension: TextureViewDimension) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some("phanim sky level"),
        dimension: Some(dimension),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

fn uniform_buffer(device: &Device, label: &str, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: usage | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl Filter {
    fn new(device: &Device, caches: &mut ShaderCaches, source: &str) -> Result<Self, String> {
        validate_wgsl(source)?;
        let module = caches.module(device, source)?;
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::COMPUTE,
            ty,
            count: None,
        };
        let read = [
            entry(
                0,
                BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: TextureViewDimension::Cube,
                    multisampled: false,
                },
            ),
            entry(1, BindingType::Sampler(SamplerBindingType::Filtering)),
        ];
        let written = entry(
            2,
            BindingType::StorageTexture {
                access: StorageTextureAccess::WriteOnly,
                format: SCENE_FORMAT,
                view_dimension: TextureViewDimension::D2Array,
            },
        );
        let summed = entry(
            3,
            BindingType::Buffer {
                ty: BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        );
        let layout = |last| {
            device.create_bind_group_layout(&BindGroupLayoutDescriptor {
                label: Some("phanim sky filter"),
                entries: &[read[0], read[1], last],
            })
        };
        let (layout, diffuse_layout) = (layout(written), layout(summed));
        let pipeline = |entry_point, layout| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("phanim sky filter"),
                layout: Some(&device.create_pipeline_layout(&PipelineLayoutDescriptor {
                    label: Some("phanim sky filter"),
                    bind_group_layouts: &[Some(layout)],
                    immediate_size: 0,
                })),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Ok(Self {
            shrink: pipeline("shrink", &layout),
            blur: pipeline("blur", &layout),
            sum_diffuse: pipeline("sum_diffuse", &diffuse_layout),
            layout,
            diffuse_layout,
        })
    }
}

impl Maps {
    fn new(
        device: &Device,
        filter: &Filter,
        sampler: &Sampler,
        diffuse: &Buffer,
        size: u32,
        levels: u32,
    ) -> Self {
        // The source goes down to one pixel, for the widest samples
        let source_levels = size.ilog2() + 1;
        let source = cube_texture(device, "phanim sky", size, source_levels);
        let filtered = cube_texture(device, "phanim filtered sky", size, levels);
        let whole = cube_view(&source);
        let bind = |layout: &BindGroupLayout, read: &TextureView, written: BindGroupEntry| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim sky filter"),
                layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(read),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(sampler),
                    },
                    written,
                ],
            })
        };
        let into_level = |texture: &Texture, level, read: &TextureView| {
            let target = level_view(texture, level, TextureViewDimension::D2Array);
            let target = BindGroupEntry {
                binding: 2,
                resource: BindingResource::TextureView(&target),
            };
            (bind(&filter.layout, read, target), size >> level)
        };
        let shrink = (1..source_levels)
            .map(|level| {
                let larger = level_view(&source, level - 1, TextureViewDimension::Cube);
                into_level(&source, level, &larger)
            })
            .collect();
        let blur = (1..levels)
            .map(|level| into_level(&filtered, level, &whole))
            .collect();
        let faces = (0..6)
            .map(|face| {
                source.create_view(&TextureViewDescriptor {
                    label: Some("phanim sky face"),
                    dimension: Some(TextureViewDimension::D2),
                    mip_level_count: Some(1),
                    base_array_layer: face,
                    array_layer_count: Some(1),
                    ..Default::default()
                })
            })
            .collect();
        let diffuse = bind(
            &filter.diffuse_layout,
            &whole,
            BindGroupEntry {
                binding: 3,
                resource: diffuse.as_entire_binding(),
            },
        );
        Self {
            size,
            source,
            filtered,
            faces,
            shrink,
            blur,
            diffuse,
        }
    }
}

impl Environment {
    pub fn new(device: &Device, shader_dir: &Path) -> Result<Self, String> {
        let source = read_shader_file(SHADER, shader_dir)?;
        Ok(Self {
            sizes: Sizes::read(&source)?,
            source,
            sampler: device.create_sampler(&SamplerDescriptor {
                label: Some("phanim sky sampler"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                mipmap_filter: MipmapFilterMode::Linear,
                ..Default::default()
            }),
            filter: None,
            maps: None,
            view: cube_view(&cube_texture(device, "phanim no sky", 1, 1)),
            diffuse: uniform_buffer(
                device,
                "phanim sky diffuse",
                DIFFUSE_SIZE,
                BufferUsages::UNIFORM | BufferUsages::STORAGE,
            ),
            uniforms: uniform_buffer(device, "phanim sky uniforms", 16, BufferUsages::UNIFORM),
            records: uniform_buffer(device, "phanim sky records", 256, BufferUsages::STORAGE),
            pipelines: HashMap::new(),
            signature: None,
            capture: None,
        })
    }

    /// Take over an edited shader, and draw the sky again in any case, since its own shader
    /// may be the edited one.
    pub fn reload(&mut self, shader_dir: &Path) -> Result<(), String> {
        self.signature = None;
        let source = read_shader_file(SHADER, shader_dir)?;
        if source != self.source {
            self.sizes = Sizes::read(&source)?;
            self.source = source;
            self.filter = None;
            self.maps = None;
        }
        Ok(())
    }

    /// Find out whether the sky has to be drawn again in this frame, whose textures are
    /// uploaded already, and get ready for it. Returns whether `view` is another one now.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        caches: &mut ShaderCaches,
        input: &EnvironmentInput,
        material: &Material,
        resources: &ResourceStore,
        frame_uniforms: &[u8],
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
    ) -> Result<bool, String> {
        if input.uniforms.len() != material.desc.uniform_size as usize {
            return Err("the uniforms of the sky do not fit its material".to_string());
        }
        let shader = material.module_source("main")?;
        let moving = reads_frame(shader);

        let mut uniforms = input.uniforms.to_vec();
        if let Some(field) = material.uniform_layout.field("light_strength") {
            // Applied while shading, so that fading a sky does not draw it again
            uniforms[field.offset..field.offset + 4].fill(0);
        }
        let mut hasher = DefaultHasher::new();
        input.material_key.hash(&mut hasher);
        uniforms.hash(&mut hasher);
        (input.texture_filter, input.texture_wrap).hash(&mut hasher);
        for texture in &input.textures {
            (texture.key, texture.version).hash(&mut hasher);
        }
        if moving {
            frame_uniforms.hash(&mut hasher);
        }
        let signature = Some(hasher.finish());
        if signature == self.signature {
            return Ok(false);
        }

        if self.filter.is_none() {
            self.filter = Some(Filter::new(device, caches, &self.source)?);
        }
        let size = if moving {
            self.sizes.moving
        } else {
            self.sizes.still
        };
        let new_maps = self.maps.as_ref().is_none_or(|maps| maps.size != size);
        if let Some(filter) = self.filter.as_ref().filter(|_| new_maps) {
            let maps = Maps::new(
                device,
                filter,
                &self.sampler,
                &self.diffuse,
                size,
                self.sizes.levels(size),
            );
            self.view = cube_view(&maps.filtered);
            self.maps = Some(maps);
        }

        let pipeline = match self.pipelines.get(shader) {
            Some(pipeline) => pipeline.clone(),
            None => {
                let pipeline =
                    capture_pipeline(device, caches, material, frame_layout, mobject_layout)?;
                if self.pipelines.len() >= MOST_PIPELINES {
                    self.pipelines.clear();
                }
                self.pipelines.insert(shader.to_string(), pipeline.clone());
                pipeline
            }
        };
        if self.uniforms.size() != uniforms.len() as u64 {
            self.uniforms = uniform_buffer(
                device,
                "phanim sky uniforms",
                uniforms.len() as u64,
                BufferUsages::UNIFORM,
            );
        }
        queue.write_buffer(&self.uniforms, 0, &uniforms);
        self.capture = Some(Capture {
            pipeline,
            uniforms: device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim sky uniforms"),
                layout: mobject_layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: self.uniforms.as_entire_binding(),
                }],
            }),
            resources: self.bind_resources(device, input, material, resources)?,
        });
        self.signature = signature;
        Ok(new_maps)
    }

    fn bind_resources(
        &self,
        device: &Device,
        input: &EnvironmentInput,
        material: &Material,
        resources: &ResourceStore,
    ) -> Result<BindGroup, String> {
        let mut entries = vec![BindGroupEntry {
            binding: 0,
            resource: self.records.as_entire_binding(),
        }];
        if !input.textures.is_empty() {
            let key = ResourceStore::sampler_key(input.texture_filter, input.texture_wrap);
            let sampler = resources.samplers.get(&key);
            entries.push(BindGroupEntry {
                binding: 1,
                resource: BindingResource::Sampler(sampler.ok_or("the sky has no sampler")?),
            });
        }
        for (index, input) in input.textures.iter().enumerate() {
            let texture = resources.textures.get(input.key);
            let texture = texture.ok_or_else(|| format!("texture '{}' missing", input.key))?;
            entries.push(BindGroupEntry {
                binding: 2 + index as u32,
                resource: BindingResource::TextureView(&texture.view),
            });
        }
        Ok(device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim sky resources"),
            layout: &material.resource_layout,
            entries: &entries,
        }))
    }

    /// Draw and filter the sky if `prepare` found that it changed. Returns whether it did.
    pub fn encode(&mut self, encoder: &mut CommandEncoder, frame: &BindGroup) -> bool {
        let Some(capture) = self.capture.take() else {
            return false;
        };
        let (Some(maps), Some(filter)) = (&self.maps, &self.filter) else {
            return false;
        };
        for (index, face) in (0u32..).zip(&maps.faces) {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim sky"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: face,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&capture.pipeline);
            pass.set_bind_group(0, frame, &[]);
            pass.set_bind_group(1, &capture.uniforms, &[0]);
            pass.set_bind_group(2, &capture.resources, &[0]);
            pass.draw(0..3, index..index + 1);
        }
        // A mirror reads the sky as it is
        encoder.copy_texture_to_texture(
            maps.source.as_image_copy(),
            maps.filtered.as_image_copy(),
            Extent3d {
                width: maps.size,
                height: maps.size,
                depth_or_array_layers: 6,
            },
        );
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("phanim sky filter"),
            timestamp_writes: None,
        });
        for (pipeline, levels) in [(&filter.shrink, &maps.shrink), (&filter.blur, &maps.blur)] {
            pass.set_pipeline(pipeline);
            for (bind_group, size) in levels {
                let groups = size.div_ceil(GROUP_SIZE);
                pass.set_bind_group(0, bind_group, &[]);
                pass.dispatch_workgroups(groups, groups, 6);
            }
        }
        pass.set_pipeline(&filter.sum_diffuse);
        pass.set_bind_group(0, &maps.diffuse, &[]);
        pass.dispatch_workgroups(1, 1, 1);
        true
    }
}

/// The pipeline which draws a face of the cube with the shader of a sky.
fn capture_pipeline(
    device: &Device,
    caches: &mut ShaderCaches,
    material: &Material,
    frame_layout: &BindGroupLayout,
    mobject_layout: &BindGroupLayout,
) -> Result<RenderPipeline, String> {
    let module = caches.module(device, material.module_source("main")?)?;
    let layout = crate::pipeline::pipeline_layout(
        device,
        frame_layout,
        mobject_layout,
        &material.resource_layout,
        None,
    );
    Ok(device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("phanim sky pipeline"),
        layout: Some(&layout),
        vertex: VertexState {
            module: &module,
            entry_point: Some("vs_environment"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
        fragment: Some(FragmentState {
            module: &module,
            entry_point: Some("fs_environment"),
            compilation_options: Default::default(),
            targets: &[Some(ColorTargetState {
                format: SCENE_FORMAT,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    }))
}

/// Whether a sky changes with the frame: its code reads the time that `procedural_skybox_color`
/// is given, under whichever name, or a frame uniform, such as the position of a light. When in
/// doubt it does, which costs time and sharpness but never shows an old sky.
fn reads_frame(source: &str) -> bool {
    let code = without_comments(source);
    let reads_uniform = code
        .replace(SKY_CALL, "")
        .split("frame.")
        .skip(1)
        .any(|field| !VIEW_UNIFORMS.iter().any(|name| field.starts_with(name)));
    if reads_uniform {
        return true;
    }
    let Some((_, function)) = code.split_once(SKY_FUNCTION) else {
        return false;
    };
    let Some((parameters, rest)) = function.split_once(')') else {
        return true;
    };
    let name = parameters
        .split(',')
        .nth(1)
        .and_then(|time| time.split_once(':'))
        .map(|(name, _)| name.trim());
    let Some(name) = name else {
        return true;
    };
    // The body ends with the brace that closes its first one
    let mut depth = 0;
    let end = rest.find(|c| {
        depth += i32::from(c == '{') - i32::from(c == '}');
        c == '}' && depth == 0
    });
    let body = &rest[..end.unwrap_or(rest.len())];
    body.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|word| word == name)
}

fn without_comments(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("//").into_iter().chain(rest.find("/*")).min() {
        code.push_str(&rest[..start]);
        let comment = &rest[start..];
        let end = if comment.starts_with("//") {
            comment.find('\n')
        } else {
            comment.find("*/").map(|end| end + 2)
        };
        rest = end.map_or("", |end| &comment[end..]);
    }
    code.push_str(rest);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader(name: &str) -> String {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
        read_shader_file(name, &dir).unwrap()
    }

    #[test]
    fn filter_shader_validates_and_declares_its_sizes() {
        let source = shader(SHADER);
        validate_wgsl(&source).unwrap();
        let sizes = Sizes::read(&source).unwrap();
        assert!(sizes.levels(sizes.moving) > 1);
        assert!(source.contains(&format!("@workgroup_size({GROUP_SIZE}, {GROUP_SIZE})")));
    }

    #[test]
    fn only_a_sky_that_uses_the_frame_moves() {
        let framework = shader("procedural_skybox.wgsl");
        assert!(framework.contains(SKY_CALL));
        let sky = |code: &str| {
            let marker = "///// INSERT PROCEDURAL SKYBOX FUNCTIONS HERE /////";
            assert!(framework.contains(marker));
            reads_frame(&framework.replace(marker, code))
        };
        let still = "fn procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) \
                     -> vec4f {\n // no time\n /* time */ if (true) { return params; } \
                     return vec4f(1.0); }\n fn other(time: f32) -> f32 { return time; }";
        assert!(!sky(still));
        assert!(sky(&still.replace("vec4f(1.0)", "vec4f(time)")));
        assert!(sky(
            "fn procedural_skybox_color(d: vec3f, t: f32, p: vec4f) -> vec4f { return p * t; }"
        ));
        assert!(sky(&still.replace("return time;", "return frame.time;")));
        assert!(sky(&still.replace("params;", "frame.key_color;")));
        assert!(sky(&shader("inserts/space_skybox.wgsl")));
        assert!(!reads_frame(&shader("skybox.wgsl")));
    }
}
