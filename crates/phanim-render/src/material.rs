//! Material descriptors, shader modules and pipeline caches.

use phanim_core::transform::{IDENTITY, Model};
use std::collections::{HashMap, HashSet};
use std::path::Path;

use wgpu::{
    BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingType,
    BufferBindingType, Device, PipelineLayout, RenderPipeline, ShaderModule,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, TextureSampleType, TextureViewDimension,
};

use crate::acceleration::{RtInstanceMaterial, SurfaceRtOffsets, surface_rt_material};
use crate::frame::SeeThrough;
use crate::pipeline::{
    DEPTH_STENCIL_FORMAT, ExtraTargets, PipelineState, SceneExtra, build_depth_pipeline,
    build_pipeline,
};
use crate::resources::TextureKind;
use crate::shader::{
    ShaderLayout, build_shader_source, build_shader_source_with_directives, frame_uniforms_read,
    glass_variant, noise_variant, read_shader_file, reflection_variant, validate_wgsl,
    voxel_variant,
};
use crate::voxel_keep::FrameReads;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawingKind {
    Generic,
    Vector,
    Surface,
}

impl DrawingKind {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "generic" => Ok(Self::Generic),
            "vector" => Ok(Self::Vector),
            "surface" => Ok(Self::Surface),
            other => Err(format!("unknown drawing kind '{other}'")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ModuleSpec {
    pub name: String,
    pub filename: String,
    pub replacements: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct MaterialDesc {
    pub key: String,
    pub verts_per_record: u32,
    /// Overrides `verts_per_record * records` when one drawing's vertex count is not
    /// derived that way, such as a quad expanded from four corner records.
    pub vertices: Option<u32>,
    pub record_size: u32,
    pub uniform_size: u32,
    pub data_layout_json: String,
    pub uniform_layout_json: String,
    pub texture_names: Vec<String>,
    pub texture_kinds: Vec<String>,
    pub kind: DrawingKind,
    pub merges: bool,
    pub records_between: u32,
    pub modules: Vec<ModuleSpec>,
    /// Whether this material's main pass writes the GI stencil mask bit.
    pub gi_mask: bool,
    /// Whether this material uses the ray-query shader variant and binds the
    /// TLAS at bind group 3.
    pub ray_tracing: bool,
}

impl MaterialDesc {
    pub fn vertex_count(&self, records: u32) -> u32 {
        self.vertices
            .unwrap_or_else(|| self.verts_per_record * records)
    }
}

pub struct Material {
    pub desc: MaterialDesc,
    pub data_layout: ShaderLayout,
    pub uniform_layout: ShaderLayout,
    pub texture_names: Vec<String>,
    pub texture_kinds: Vec<TextureKind>,
    pub resource_layout: BindGroupLayout,
    pub pipeline_layout: PipelineLayout,
    /// Module name -> full WGSL source.
    pub module_sources: HashMap<String, String>,
    /// Module name -> the cache's id for that source with these texture kinds.
    program_ids: HashMap<String, u32>,
    /// Vertices one stroke curve is drawn with, read from the stroke shader.
    pub stroke_verts_per_curve: Option<u32>,
    /// Byte offsets of the fill alpha values in the uniform block.
    pub fill_alpha_offsets: Vec<usize>,
    pub point_offset: Option<usize>,
    /// Alpha used by the draw: the opacity field when present (image-like and
    /// glTF surfaces), otherwise the alpha channel of the per-record rgba color.
    pub data_alpha_offset: Option<usize>,
    pub resolution_offset: Option<usize>,
    pub model_offset: Option<usize>,
    pub closed_axes_offset: Option<usize>,
    /// Depth-only pipeline for the shadow maps, for surfaces that have a shadow
    /// shader module. Built by `ensure_shadow_pipelines`.
    pub shadow_pipeline: Option<RenderPipeline>,
    /// The same with an alpha cutoff, for the drawings which have one.
    cutout_shadow_pipeline: Option<RenderPipeline>,
    /// Whether the shadow changes with the frame uniforms, such as the time.
    pub shadow_reads_frame: bool,
    /// Whether a style moves this surface's vertices away from its points.
    pub styled_vertices: bool,
    /// Built by `ensure_temporal_pipeline` when a frame first needs it.
    pub temporal_pipeline: Option<RenderPipeline>,
    /// Built by `ensure_prepass_pipeline` when a frame first needs it.
    pub prepass_pipeline: Option<RenderPipeline>,
    /// The far side of glass, built by `ensure_glass`.
    pub far_side_pipeline: Option<RenderPipeline>,
    /// The shadow of what light passes through, built by `ensure_tint_pipeline`.
    pub tint_pipeline: Option<RenderPipeline>,
    /// Whether this is a sky, which everything else is in front of.
    pub is_sky: bool,
    /// Built by `ensure_depth_pipeline` for this many samples.
    pub depth_pipeline: Option<(u32, RenderPipeline)>,
    /// Built by `ensure_voxel_pipeline` when a frame first needs it, if it can be.
    pub voxel_pipeline: Option<RenderPipeline>,
    tried_voxels: bool,
    /// What that reads of the frame.
    pub voxel_reads: FrameReads,
}

/// The textures of the frame bind group, the shadow map with its nearest depths and tints, the BRDF
/// table, the sky, and the visibility of the screen with its normals and its bounced light, which
/// count against the same limit as a material's own. Ray tracing adds its atlas.
const FRAME_TEXTURES: u32 = 10;

/// The main module of a PBR surface, writing to the noise target too. Only made
/// for frames that have one, see `ensure_noise_module`.
const NOISE_MODULE: &str = "main_noise";

/// What the modules of the scene pass are called in frames with reflections, after their own name.
/// Only made for those, see `ensure_reflection_modules`.
const REFLECTION_SUFFIX: &str = "_reflections";

/// The main module of a surface with transmission, see `ensure_glass`.
pub const GLASS_MODULE: &str = "main_glass";

/// The module of the motion-data pass.
const TEMPORAL_MODULE: &str = "temporal";
/// The modules of the shadow pass, see `Material::ensure_shadow_pipelines`.
const SHADOW_MODULE: &str = "shadow";
const SHADOW_CUTOUT_MODULE: &str = "shadow_cutout";
const SHADOW_TINT_MODULE: &str = "shadow_tint";
/// The module of the prepass, see `screen_gi.rs`.
const PREPASS_MODULE: &str = "prepass";
/// What bounces light in place of a shader that cannot, see `Material::ensure_voxel_pipeline`.
const VOXEL_FALLBACK: &str = "voxel_surface.wgsl";
/// See `Material::is_plain`.
const PLAIN_SHADER: &str = "surface.wgsl";
/// See `shader::glass_variant`.
const GLASS_SHADER: &str = "inserts/glass.wgsl";
/// Makes `build_depth_pipeline` agree with the scene pass. It is slow to compile with a vertex
/// style, so it is only left where both are drawn.
const INVARIANT: &str = "@invariant ";
/// Most frames never draw these, so they are not compiled with the others.
const LATE_MODULES: [&str; 5] = [
    TEMPORAL_MODULE,
    SHADOW_MODULE,
    SHADOW_CUTOUT_MODULE,
    SHADOW_TINT_MODULE,
    PREPASS_MODULE,
];

impl Material {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        device: &Device,
        desc: MaterialDesc,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
        ray_tracing_layout: Option<&BindGroupLayout>,
    ) -> Result<Self, String> {
        if desc.ray_tracing && ray_tracing_layout.is_none() {
            return Err(format!(
                "material '{}' requests ray tracing, but the device has no ray-query support",
                desc.key
            ));
        }
        let data_layout =
            ShaderLayout::from_json(&desc.data_layout_json, desc.record_size as usize)?;
        let uniform_layout =
            ShaderLayout::from_json(&desc.uniform_layout_json, desc.uniform_size as usize)?;

        let mut texture_kinds = Vec::with_capacity(desc.texture_kinds.len());
        for kind in &desc.texture_kinds {
            texture_kinds.push(TextureKind::parse(kind)?);
        }
        let frame_textures = FRAME_TEXTURES + u32::from(desc.ray_tracing);
        let limit = device.limits().max_sampled_textures_per_shader_stage;
        if texture_kinds.len() as u32 + frame_textures > limit {
            return Err(format!(
                "a shader has {} textures ({}), but this GPU allows {}",
                texture_kinds.len(),
                desc.texture_names.join(", "),
                limit.saturating_sub(frame_textures),
            ));
        }
        let material_rt_layout = if desc.ray_tracing {
            ray_tracing_layout
        } else {
            None
        };
        let (resource_layout, pipeline_layout) = make_layouts(
            device,
            frame_layout,
            mobject_layout,
            &texture_kinds,
            material_rt_layout,
        );

        // The RT variant inserts pbr_rt.wgsl at the marker in pbr.wgsl. Its
        // `enable` directive has to sit before every declaration, so pull it
        // out and let the source builder prepend it.
        let rt_insert = if desc.ray_tracing {
            let source = crate::shader::read_shader_file("inserts/pbr_rt.wgsl", shader_dir)?;
            let (directives, body) = crate::shader::split_enable_directives(&source);
            Some((directives, body))
        } else {
            None
        };

        let styled_vertices = desc.modules.iter().any(|spec| {
            spec.replacements
                .iter()
                .any(|(_, code)| code.contains("HAS_SURFACE_VERTEX_STYLE: bool = true"))
        });
        let mut module_sources = HashMap::new();
        let early = |spec: &&ModuleSpec| !LATE_MODULES.contains(&spec.name.as_str());
        for spec in desc.modules.iter().filter(early) {
            let mut replacements = spec.replacements.clone();
            let mut directives = String::new();
            if let Some((rt_directives, rt_body)) = &rt_insert {
                replacements.push((
                    "///// INSERT PBR RAY TRACING /////".to_string(),
                    rt_body.clone(),
                ));
                // Switch the lighting entry points to the ray-traced sum. The
                // marker is a comment in the raster variant, so its shadow-map
                // path compiles unchanged.
                replacements.push((
                    "///// INSERT PBR RAY TRACING LIGHTING /////".to_string(),
                    "return pbr_rt_lighting_ex(albedo, metallic, roughness_in, \
                     specular, point, normal_in, ambient_scale);"
                        .to_string(),
                ));
                directives = rt_directives.clone();
            }
            let mut source = build_shader_source_with_directives(
                &spec.filename,
                shader_dir,
                &data_layout,
                &uniform_layout,
                &desc.texture_names,
                &desc.texture_kinds,
                &replacements,
                &directives,
            )?;
            if styled_vertices {
                source = source.replace(INVARIANT, "");
            }
            module_sources.insert(spec.name.clone(), source);
        }
        // The stroke shader decides how many vertices a curve takes, so the draw
        // count is read from it rather than kept as a second constant here.
        let stroke_verts_per_curve = match module_sources.get("stroke") {
            Some(source) => {
                let steps = crate::shader::int_constant(source, "MAX_STEPS").ok_or_else(|| {
                    "stroke.wgsl no longer declares MAX_STEPS, which the renderer needs to \
                     count stroke vertices"
                        .to_string()
                })?;
                Some(6 * steps.saturating_sub(1))
            }
            None => None,
        };

        // Compile eagerly like the Python Material did.
        let mut program_ids = HashMap::new();
        for (name, source) in &module_sources {
            let _ = caches.module(device, source)?;
            program_ids.insert(name.clone(), caches.program_id(&texture_kinds, source));
        }

        let mut fill_alpha_offsets = Vec::new();
        for name in ["fill_rgba", "fill_rgba_end"] {
            if let Some(field) = uniform_layout.field(name) {
                // vec4f alpha channel sits 12 bytes into the field.
                fill_alpha_offsets.push(field.offset + 12);
            }
        }
        // glTF triangle meshes carry both fields, but their shader draws
        // `opacity`; the rgba alpha is only the base-color factor there.
        let data_alpha_offset = if let Some(field) = data_layout.field("opacity") {
            Some(field.offset)
        } else {
            data_layout.field("rgba").map(|field| field.offset + 12)
        };
        // A surface holds its mesh in its own coordinates
        let point_offset = data_layout
            .field("mesh_point")
            .or_else(|| data_layout.field("point"))
            .map(|field| field.offset);
        let model_offset = uniform_layout.field("model").map(|field| field.offset);
        let resolution_offset = uniform_layout.field("resolution").map(|field| field.offset);
        let closed_axes_offset = uniform_layout
            .field("closed_axes")
            .map(|field| field.offset);
        let texture_names = desc.texture_names.clone();
        let is_sky = (module_sources.get("main"))
            .is_some_and(|source| source.contains("fn fs_environment("));

        Ok(Self {
            desc,
            data_layout,
            uniform_layout,
            texture_names,
            texture_kinds,
            resource_layout,
            pipeline_layout,
            module_sources,
            program_ids,
            stroke_verts_per_curve,
            fill_alpha_offsets,
            point_offset,
            data_alpha_offset,
            resolution_offset,
            model_offset,
            closed_axes_offset,
            shadow_pipeline: None,
            cutout_shadow_pipeline: None,
            shadow_reads_frame: false,
            styled_vertices,
            temporal_pipeline: None,
            prepass_pipeline: None,
            far_side_pipeline: None,
            tint_pipeline: None,
            is_sky,
            depth_pipeline: None,
            voxel_pipeline: None,
            tried_voxels: false,
            voxel_reads: FrameReads::default(),
        })
    }

    /// Make the module that writes to the noise target. Only PBR surfaces have one:
    /// everything else clears the PBR mask, and is not denoised.
    pub fn ensure_noise_module(&mut self, caches: &mut ShaderCaches) {
        if !self.desc.gi_mask || self.module_sources.contains_key(NOISE_MODULE) {
            return;
        }
        let main = self.module_sources.get("main");
        if let Some(source) = main.and_then(|source| noise_variant(source)) {
            let program = caches.program_id(&self.texture_kinds, &source);
            self.program_ids.insert(NOISE_MODULE.to_string(), program);
            self.module_sources.insert(NOISE_MODULE.to_string(), source);
        }
    }

    /// Make the modules that write to the targets of reflections too, of all that have a variant.
    pub fn ensure_reflection_modules(&mut self, caches: &mut ShaderCaches) {
        let is_made = |name: &String| name.ends_with(REFLECTION_SUFFIX);
        if self.module_sources.keys().any(is_made) {
            return;
        }
        let variants: Vec<_> = (self.module_sources.iter())
            .filter(|(name, _)| *name != NOISE_MODULE)
            .filter_map(|(name, source)| {
                let variant = reflection_variant(source)?;
                Some((format!("{name}{REFLECTION_SUFFIX}"), variant))
            })
            .collect();
        for (name, source) in variants {
            let program = caches.program_id(&self.texture_kinds, &source);
            self.program_ids.insert(name.clone(), program);
            self.module_sources.insert(name, source);
        }
    }

    /// Compile one of the modules that `build` left out, if this material has it.
    fn late_module(
        &self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        name: &str,
        more_replacements: &[(String, String)],
    ) -> Result<Option<ShaderModule>, String> {
        let Some(spec) = self.desc.modules.iter().find(|m| m.name == name) else {
            return Ok(None);
        };
        let source = build_shader_source(
            &spec.filename,
            shader_dir,
            &self.data_layout,
            &self.uniform_layout,
            &self.desc.texture_names,
            &self.desc.texture_kinds,
            &[&spec.replacements, more_replacements].concat(),
        )?;
        caches.module(device, &source).map(Some)
    }

    /// The frame uniforms that the code inserted into one of the modules reads.
    fn inserted_code_reads(&self, name: &str) -> Vec<String> {
        let spec = self.desc.modules.iter().find(|m| m.name == name);
        spec.iter()
            .flat_map(|spec| &spec.replacements)
            .flat_map(|(_, code)| frame_uniforms_read(code))
            .collect()
    }

    /// Whether a drawing with these uniforms cuts away what its texture's alpha says.
    pub fn has_alpha_cutoff(&self, uniforms: &[u8]) -> bool {
        self.uniform_layout
            .field("gltf_options")
            .and_then(|field| uniforms.get(field.offset + 4..field.offset + 8))
            .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.0)
    }

    /// Build what a drawing with these uniforms casts its shadow with.
    pub fn ensure_shadow_pipelines(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
        uniforms: &[u8],
    ) -> Result<(), String> {
        let needs_cutout = self.cutout_shadow_pipeline.is_none() && self.has_alpha_cutoff(uniforms);
        if self.shadow_pipeline.is_some() && !needs_cutout {
            return Ok(());
        }
        // The pass reads only the frame uniform buffer, not the shadow map it is
        // writing, so it uses a frame layout without the textures.
        let layout = crate::pipeline::pipeline_layout(
            device,
            frame_layout,
            mobject_layout,
            &self.resource_layout,
            None,
        );
        let mut build = |name| -> Result<Option<RenderPipeline>, String> {
            let module = self.late_module(device, shader_dir, caches, name, &[])?;
            Ok(module
                .map(|module| crate::pipeline::build_shadow_pipeline(device, &layout, &module)))
        };
        let plain = match &self.shadow_pipeline {
            Some(pipeline) => Some(pipeline.clone()),
            None => build(SHADOW_MODULE)?,
        };
        let cutout = if needs_cutout {
            build(SHADOW_CUTOUT_MODULE)?
        } else {
            self.cutout_shadow_pipeline.clone()
        };
        self.shadow_pipeline = plain;
        self.cutout_shadow_pipeline = cutout;
        self.shadow_reads_frame = !self.inserted_code_reads(SHADOW_MODULE).is_empty();
        Ok(())
    }

    /// What a drawing with these uniforms casts its shadow with, if it was built.
    pub fn shadow_pipeline_for(&self, uniforms: &[u8]) -> Option<&RenderPipeline> {
        self.cutout_shadow_pipeline
            .as_ref()
            .filter(|_| self.has_alpha_cutoff(uniforms))
            .or(self.shadow_pipeline.as_ref())
    }

    /// Build the motion-data pipeline if this material has one to build.
    pub fn ensure_temporal_pipeline(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
        temporal_layout: &BindGroupLayout,
    ) -> Result<(), String> {
        if self.temporal_pipeline.is_some() {
            return Ok(());
        }
        let mut replacements = Vec::new();
        let reads = self.inserted_code_reads(TEMPORAL_MODULE);
        if reads.iter().any(|name| name == "time") {
            replacements.push((
                "const STYLE_READS_TIME: bool = false;".to_string(),
                "const STYLE_READS_TIME: bool = true;".to_string(),
            ));
        }
        let Some(module) =
            self.late_module(device, shader_dir, caches, TEMPORAL_MODULE, &replacements)?
        else {
            return Ok(());
        };
        let layout = crate::pipeline::pipeline_layout(
            device,
            frame_layout,
            mobject_layout,
            &self.resource_layout,
            Some(temporal_layout),
        );
        self.temporal_pipeline = Some(crate::pipeline::build_temporal_pipeline(
            device, &layout, &module,
        ));
        Ok(())
    }

    /// Build the pipeline of the prepass if this material has one to build.
    pub fn ensure_prepass_pipeline(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
    ) -> Result<(), String> {
        if self.prepass_pipeline.is_some() {
            return Ok(());
        }
        let Some(module) = self.late_module(device, shader_dir, caches, PREPASS_MODULE, &[])?
        else {
            return Ok(());
        };
        let layout = crate::pipeline::pipeline_layout(
            device,
            frame_layout,
            mobject_layout,
            &self.resource_layout,
            None,
        );
        self.prepass_pipeline = Some(crate::pipeline::build_prepass_pipeline(
            device, &layout, &module,
        ));
        Ok(())
    }

    /// Get ready to draw this material as glass, and its far side.
    pub fn ensure_glass(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
    ) -> Result<(), String> {
        if self.module_sources.contains_key(GLASS_MODULE) {
            return Ok(());
        }
        let glass = read_shader_file(GLASS_SHADER, shader_dir)?;
        let source = glass_variant(self.module_source("main")?, &glass).ok_or_else(|| {
            format!(
                "{GLASS_SHADER} no longer fits the shader of '{}'",
                self.desc.key
            )
        })?;
        if let Some(module) = self.late_module(device, shader_dir, caches, PREPASS_MODULE, &[])? {
            let layout = crate::pipeline::pipeline_layout(
                device,
                frame_layout,
                mobject_layout,
                &self.resource_layout,
                None,
            );
            let pipeline = crate::pipeline::build_far_side_pipeline(device, &layout, &module);
            self.far_side_pipeline = Some(pipeline);
        }
        let program = caches.program_id(&self.texture_kinds, &source);
        self.program_ids.insert(GLASS_MODULE.to_string(), program);
        self.module_sources.insert(GLASS_MODULE.to_string(), source);
        Ok(())
    }

    /// Build what the shadow of a surface is drawn with that light passes through.
    pub fn ensure_tint_pipeline(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
    ) -> Result<(), String> {
        if self.tint_pipeline.is_some() {
            return Ok(());
        }
        let module = self.late_module(device, shader_dir, caches, SHADOW_TINT_MODULE, &[])?;
        self.tint_pipeline = module.map(|module| {
            let layout = crate::pipeline::pipeline_layout(
                device,
                frame_layout,
                mobject_layout,
                &self.resource_layout,
                None,
            );
            crate::pipeline::build_tint_pipeline(device, &layout, &module)
        });
        Ok(())
    }

    /// Whether the prepass can draw it.
    pub fn has_prepass(&self) -> bool {
        self.desc.modules.iter().any(|m| m.name == PREPASS_MODULE)
    }

    /// Build the pipeline that draws the depths of the scene pass ahead of it.
    pub fn ensure_depth_pipeline(
        &mut self,
        device: &Device,
        caches: &mut ShaderCaches,
        samples: u32,
    ) -> Result<(), String> {
        if (self.depth_pipeline.as_ref()).is_none_or(|(built_for, _)| *built_for != samples) {
            self.depth_pipeline = Some((samples, caches.depth_pipeline(device, self, samples)?));
        }
        Ok(())
    }

    /// Build the pipeline that fills voxels with what this material looks like. Returns what
    /// to tell the user if its own shader cannot do that.
    #[allow(clippy::too_many_arguments)]
    pub fn ensure_voxel_pipeline(
        &mut self,
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        frame_layout: &BindGroupLayout,
        mobject_layout: &BindGroupLayout,
        store_layout: &BindGroupLayout,
        store: &str,
    ) -> Result<Option<String>, String> {
        let main = self.desc.modules.iter().find(|m| m.name == "main");
        let (false, Some(main)) = (self.tried_voxels, main) else {
            return Ok(None);
        };
        // Without what ray tracing inserts, which binds the same group
        let build = |filename: &str| {
            build_shader_source(
                filename,
                shader_dir,
                &self.data_layout,
                &self.uniform_layout,
                &self.desc.texture_names,
                &self.desc.texture_kinds,
                &main.replacements,
            )
        };
        let usable = |source: &String| validate_wgsl(source).is_ok();
        let own_source = build(&main.filename)?.replace(INVARIANT, "");
        let mut source = voxel_variant(&own_source, store).filter(usable);
        let mut warning = None;
        if source.is_none() {
            if self.data_layout.field("rgba").is_some() {
                let plain = build(VOXEL_FALLBACK)?;
                source = voxel_variant(&plain, store).filter(usable);
            }
            let instead = if source.is_some() {
                "it bounces light in the colors of its vertices"
            } else {
                "it bounces no light"
            };
            warning = Some(format!(
                "{} has no fragment shader that returns one color for a point, so {instead}",
                main.filename
            ));
        }
        let mut pipeline = None;
        if let Some(source) = &source {
            let layout = crate::pipeline::pipeline_layout(
                device,
                frame_layout,
                mobject_layout,
                &self.resource_layout,
                Some(store_layout),
            );
            let module = caches.module(device, source)?;
            pipeline = Some(crate::pipeline::build_voxel_pipeline(
                device, &layout, &module,
            ));
        }
        self.voxel_reads = (source.as_deref()).map_or(Ok(FrameReads::default()), FrameReads::of)?;
        self.voxel_pipeline = pipeline;
        self.tried_voxels = true;
        Ok(warning)
    }

    /// Whether a mobject with these uniforms is lit as a PBR surface.
    pub fn is_pbr(&self, uniforms: &[u8]) -> bool {
        (self.uniform_layout.field("pbr_params"))
            .and_then(|field| uniforms.get(field.offset + 12..field.offset + 16))
            .is_some_and(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5)
    }

    /// One of the numbers of a uniform with these uniforms, if this material has it.
    fn uniform_number(&self, uniforms: &[u8], name: &str, index: usize) -> Option<f32> {
        let at = self.uniform_layout.field(name)?.offset + 4 * index;
        let bytes = uniforms.get(at..at + 4)?;
        Some(f32::from_le_bytes(bytes.try_into().unwrap()))
    }

    /// Whether things show through a mobject with these uniforms, besides by its opacity. Rays
    /// have ways of their own for that, and what is fixed in frame has none.
    pub(crate) fn see_through(&self, uniforms: &[u8]) -> SeeThrough {
        if !self.desc.gi_mask || self.desc.ray_tracing || !self.is_pbr(uniforms) {
            return SeeThrough::No;
        }
        let is_above = |name, index, least| {
            (self.uniform_number(uniforms, name, index)).is_some_and(|value| value > least)
        };
        // As pbr_rt.wgsl has it
        if is_above("pbr_transmission", 0, 0.001) {
            SeeThrough::Glass
        } else if (self.uniform_number(uniforms, "gltf_options", 1)).is_some_and(|cut| cut < 0.0) {
            SeeThrough::Blends
        } else {
            SeeThrough::No
        }
    }

    /// Whether a mobject with these uniforms gives off light.
    pub fn glows(&self, uniforms: &[u8]) -> bool {
        let part = |index| {
            self.uniform_number(uniforms, "pbr_emission", index)
                .unwrap_or(0.0)
        };
        part(3) > 0.0 && (0..3).any(|index| part(index) > 0.0)
    }

    /// Whether a mobject with these uniforms is a PBR surface with nothing of its own in the
    /// shader. Then it covers all of its triangles, and sends out just what its emission says.
    pub fn is_plain(&self, uniforms: &[u8]) -> bool {
        // Python always fills in the lighting uniforms
        let is_plain = self.desc.modules.iter().any(|module| {
            module.name == "main"
                && module.filename == PLAIN_SHADER
                && module.replacements.len() <= 1
        });
        let is_cut = (0..4).any(|index| {
            (self.uniform_layout.field(&format!("clip_plane{index}")))
                .and_then(|field| uniforms.get(field.offset..field.offset + 16))
                .is_some_and(|bytes| bytes.iter().any(|&byte| byte != 0))
        });
        is_plain && !is_cut && self.is_pbr(uniforms)
    }

    /// Build the hit-shading material record for one RT instance.
    pub fn rt_material(&self, uniforms: &[u8]) -> RtInstanceMaterial {
        let field_offset = |name: &str| self.uniform_layout.field(name).map(|field| field.offset);
        let offsets = SurfaceRtOffsets {
            pbr_params: field_offset("pbr_params"),
            pbr_emission: field_offset("pbr_emission"),
            pbr_transmission: field_offset("pbr_transmission"),
            pbr_rt_samples: field_offset("pbr_rt_samples"),
            pbr_optics: field_offset("pbr_optics"),
            pbr_optics_extra: field_offset("pbr_optics_extra"),
            pbr_options: field_offset("pbr_options"),
            pbr_light_options: field_offset("pbr_light_options"),
            gltf_options: field_offset("gltf_options"),
        };
        surface_rt_material(uniforms, &offsets)
    }

    pub fn module_source(&self, name: &str) -> Result<&str, String> {
        self.module_sources
            .get(name)
            .map(String::as_str)
            .ok_or_else(|| format!("material '{}' has no module '{name}'", self.desc.key))
    }

    pub fn has_fill(&self, uniforms: &[u8]) -> bool {
        self.fill_alpha_offsets.iter().any(|offset| {
            let bytes = uniforms.get(*offset..*offset + 4);
            bytes
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) != 0.0)
                .unwrap_or(false)
        })
    }

    pub fn is_opaque(&self, data: &[u8], record_size: usize) -> bool {
        let Some(alpha_offset) = self.data_alpha_offset else {
            return true;
        };
        if record_size == 0 {
            return true;
        }
        let mut min_alpha = f32::INFINITY;
        let mut at = 0usize;
        while at + alpha_offset + 4 <= data.len() {
            let b = &data[at + alpha_offset..at + alpha_offset + 4];
            let alpha = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if alpha < min_alpha {
                min_alpha = alpha;
            }
            at += record_size;
        }
        min_alpha >= 1.0
    }

    /// The matrix which places the mesh in the world, see `phanim_core::transform`.
    pub fn model(&self, uniforms: &[u8]) -> Model {
        self.model_offset
            .and_then(|offset| uniforms.get(offset..offset + 48))
            .map_or(IDENTITY, |bytes| {
                std::array::from_fn(|i| {
                    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
                })
            })
    }

    pub fn resolution(&self, uniforms: &[u8]) -> (usize, usize) {
        let Some(offset) = self.resolution_offset else {
            return (0, 0);
        };
        if offset + 8 > uniforms.len() {
            return (0, 0);
        }
        let u = f32::from_le_bytes(uniforms[offset..offset + 4].try_into().unwrap());
        let v = f32::from_le_bytes(uniforms[offset + 4..offset + 8].try_into().unwrap());
        (u as usize, v as usize)
    }

    pub fn closed_axes(&self, uniforms: &[u8]) -> (bool, bool) {
        let Some(offset) = self.closed_axes_offset else {
            return (false, false);
        };
        if offset + 8 > uniforms.len() {
            return (false, false);
        }
        let u = f32::from_le_bytes(uniforms[offset..offset + 4].try_into().unwrap());
        let v = f32::from_le_bytes(uniforms[offset + 4..offset + 8].try_into().unwrap());
        (u > 0.5, v > 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(verts_per_record: u32, vertices: Option<u32>) -> MaterialDesc {
        MaterialDesc {
            key: "test".to_string(),
            verts_per_record,
            vertices,
            record_size: 0,
            uniform_size: 0,
            data_layout_json: "{}".to_string(),
            uniform_layout_json: "{}".to_string(),
            texture_names: Vec::new(),
            texture_kinds: Vec::new(),
            kind: DrawingKind::Generic,
            merges: false,
            records_between: 0,
            modules: Vec::new(),
            gi_mask: false,
            ray_tracing: false,
        }
    }

    #[test]
    fn program_ids_follow_source_and_texture_kinds() {
        let mut caches = ShaderCaches::new();
        let first = caches.program_id(&[], "a");
        assert_eq!(caches.program_id(&[], "a"), first);
        assert_ne!(caches.program_id(&[], "b"), first);
        assert_ne!(caches.program_id(&[TextureKind::default()], "a"), first);
    }

    #[test]
    fn the_textures_of_a_frame_are_counted_and_leave_room() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
        let source = crate::read_shader_file("inserts/pbr.wgsl", &dir).unwrap();
        let declared = source
            .lines()
            .filter(|line| line.starts_with("@group(0)") && line.contains(": texture_"))
            .count();
        assert_eq!(declared as u32, FRAME_TEXTURES);
        // A glTF model has the most textures of its own, and ray tracing adds one. 16 is what
        // every WebGPU device has.
        let gltf = std::fs::read_to_string(dir.join("gltf_surface.wgsl")).unwrap();
        let mut names: Vec<_> = gltf
            .split(|character: char| !character.is_alphanumeric())
            .filter(|word| word.len() > 7 && word.ends_with("Texture"))
            .collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 5, "{names:?}");
        assert!(names.len() as u32 + FRAME_TEXTURES < 16);
    }

    #[test]
    fn vertex_count_uses_override_when_given() {
        let records = 4;
        assert_eq!(desc(6, None).vertex_count(records), 24);
        assert_eq!(desc(6, Some(6)).vertex_count(records), 6);
    }
}

pub fn texture_kinds_key(kinds: &[TextureKind]) -> String {
    kinds
        .iter()
        .map(|kind| kind.name())
        .collect::<Vec<_>>()
        .join(",")
}

/// Layout for bind group 3: the TLAS plus the shader-readable hit scene.
pub fn make_ray_tracing_layout(device: &Device) -> BindGroupLayout {
    let mut entries = vec![BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::AccelerationStructure {
            vertex_return: false,
        },
        count: None,
    }];
    let storage = |binding| BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    for binding in 1..=4 {
        entries.push(storage(binding));
    }
    entries.push(BindGroupLayoutEntry {
        binding: 5,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    entries.push(BindGroupLayoutEntry {
        binding: 6,
        visibility: ShaderStages::FRAGMENT,
        ty: BindingType::Texture {
            sample_type: TextureSampleType::Float { filterable: true },
            view_dimension: TextureViewDimension::D2Array,
            multisampled: false,
        },
        count: None,
    });
    for binding in 7..=8 {
        entries.push(storage(binding));
    }
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("phanim ray tracing layout"),
        entries: &entries,
    })
}

pub fn make_layouts(
    device: &Device,
    frame_layout: &BindGroupLayout,
    mobject_layout: &BindGroupLayout,
    texture_kinds: &[TextureKind],
    ray_tracing_layout: Option<&BindGroupLayout>,
) -> (BindGroupLayout, PipelineLayout) {
    let mut entries = vec![BindGroupLayoutEntry {
        binding: 0,
        visibility: ShaderStages::VERTEX_FRAGMENT,
        ty: BindingType::Buffer {
            ty: BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }];
    if !texture_kinds.is_empty() {
        entries.push(BindGroupLayoutEntry {
            binding: 1,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        for (index, kind) in texture_kinds.iter().enumerate() {
            entries.push(BindGroupLayoutEntry {
                binding: 2 + index as u32,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: true },
                    view_dimension: kind.view_dimension(),
                    multisampled: false,
                },
                count: None,
            });
        }
    }
    let resource_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some("phanim resource layout"),
        entries: &entries,
    });
    let pipeline_layout = crate::pipeline::pipeline_layout(
        device,
        frame_layout,
        mobject_layout,
        &resource_layout,
        ray_tracing_layout,
    );
    (resource_layout, pipeline_layout)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    /// Stands for the shader source and texture kinds, which are too long to
    /// hash on every draw. See [`ShaderCaches::program_id`].
    pub program: u32,
    pub state: PipelineState,
    pub samples: u32,
    pub format: wgpu::TextureFormat,
    pub extra: ExtraTargets,
}

pub struct ShaderCaches {
    pub modules: HashMap<String, ShaderModule>,
    pub previous_modules: HashMap<String, ShaderModule>,
    pub pipelines: HashMap<PipelineKey, RenderPipeline>,
    pub previous_pipelines: HashMap<PipelineKey, RenderPipeline>,
    programs: HashMap<(String, String), u32>,
    next_program: u32,
}

impl Default for ShaderCaches {
    fn default() -> Self {
        Self::new()
    }
}

impl ShaderCaches {
    pub fn new() -> Self {
        Self {
            modules: HashMap::new(),
            previous_modules: HashMap::new(),
            pipelines: HashMap::new(),
            previous_pipelines: HashMap::new(),
            programs: HashMap::new(),
            next_program: 0,
        }
    }

    /// An id which equal shader sources and texture kinds share, also across
    /// reloads, so that a kept pipeline is found again.
    pub fn program_id(&mut self, texture_kinds: &[TextureKind], source: &str) -> u32 {
        let next = &mut self.next_program;
        *self
            .programs
            .entry((texture_kinds_key(texture_kinds), source.to_string()))
            .or_insert_with(|| {
                *next += 1;
                *next
            })
    }

    pub fn new_generation(&mut self) {
        // A second reload can arrive before any material was rebuilt (the
        // timeline replay draws nothing). Keep the previous generation when
        // the current one is empty, so it is still there to be reused.
        if !self.modules.is_empty() {
            self.previous_modules = std::mem::take(&mut self.modules);
        }
        if !self.pipelines.is_empty() {
            self.previous_pipelines = std::mem::take(&mut self.pipelines);
            // Forget the sources no kept pipeline was built from.
            let kept: HashSet<u32> = self
                .previous_pipelines
                .keys()
                .map(|key| key.program)
                .collect();
            self.programs.retain(|_, id| kept.contains(id));
        }
    }

    pub fn module(&mut self, device: &Device, source: &str) -> Result<ShaderModule, String> {
        if let Some(module) = self.modules.get(source) {
            return Ok(module.clone());
        }
        let module = if let Some(module) = self.previous_modules.remove(source) {
            module
        } else {
            device.create_shader_module(ShaderModuleDescriptor {
                label: Some("phanim shader"),
                source: ShaderSource::Wgsl(source.into()),
            })
        };
        self.modules.insert(source.to_string(), module.clone());
        Ok(module)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pipeline(
        &mut self,
        device: &Device,
        material: &Material,
        module_name: &str,
        state: PipelineState,
        samples: u32,
        format: wgpu::TextureFormat,
        extra: SceneExtra,
    ) -> Result<RenderPipeline, String> {
        let variant = match extra {
            SceneExtra::Nothing => None,
            SceneExtra::Noise => (module_name == "main").then(|| NOISE_MODULE.to_string()),
            SceneExtra::Reflections => Some(format!("{module_name}{REFLECTION_SUFFIX}")),
        };
        let variant = variant.filter(|name| material.module_sources.contains_key(name));
        let extra = ExtraTargets {
            kind: extra,
            written: variant.is_some(),
        };
        let module_name = variant.as_deref().unwrap_or(module_name);
        let source = material.module_source(module_name)?;
        // A shader of the user's need not have what only PBR surfaces do
        let traces = state.traces_voxels && source.contains("override PBR_TRACES_VOXELS");
        let shows = state.shows_lamps && source.contains("override PBR_HAS_LAMPS");
        let reads = state.only_screen && source.contains("override PBR_ONLY_SCREEN");
        let tints = state.shows_tints && source.contains("override PBR_HAS_TINTS");
        let blends = state.blends && source.contains("override PBR_BLENDS");
        let reflects = state.reflects_later && extra.written;
        let reflects = reflects && source.contains("override PBR_REFLECTS_LATER");
        let state = (state.tracing_voxels(traces))
            .showing_lamps(shows)
            .reading_only_screen(reads)
            .reflecting_later(reflects)
            .showing_tints(tints)
            .blending(blends);
        let key = PipelineKey {
            program: material.program_ids[module_name],
            state,
            samples,
            format,
            extra,
        };
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let module = self.module(device, source)?;
        let pipeline = if let Some(pipeline) = self.previous_pipelines.remove(&key) {
            pipeline
        } else {
            build_pipeline(
                device,
                &material.pipeline_layout,
                &module,
                state,
                samples,
                format,
                extra,
            )
        };
        self.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// See `build_depth_pipeline`.
    fn depth_pipeline(
        &mut self,
        device: &Device,
        material: &Material,
        samples: u32,
    ) -> Result<RenderPipeline, String> {
        let key = PipelineKey {
            program: material.program_ids["main"],
            state: PipelineState::DEFAULT.resolved(true),
            samples,
            // No other pipeline of the scene has this one
            format: DEPTH_STENCIL_FORMAT,
            extra: ExtraTargets {
                kind: SceneExtra::Nothing,
                written: false,
            },
        };
        if let Some(pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let module = self.module(device, material.module_source("main")?)?;
        let pipeline = self.previous_pipelines.remove(&key).unwrap_or_else(|| {
            build_depth_pipeline(device, &material.pipeline_layout, &module, samples)
        });
        self.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }
}
