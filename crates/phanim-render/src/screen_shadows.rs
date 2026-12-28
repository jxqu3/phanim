//! The soft shadows of the three lights at the size of the prepass, see `screen_shadows.wgsl`.

use std::path::Path;

use wgpu::{
    BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntry, BindingResource, BindingType,
    Buffer, CommandEncoder, Device, PipelineLayoutDescriptor, RenderPassDescriptor, RenderPipeline,
    Sampler, SamplerBindingType, ShaderStages, TextureSampleType, TextureView,
    TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::pipeline::build_postprocess_pipeline_with;
use crate::screen_gi::{SHADOW_FORMAT, ScreenGi, cleared};
use crate::shader::{read_shader_file, validate_wgsl};
use crate::voxel_light::LIGHTING_MEMBERS;
use crate::voxels::{bind_all, uniforms};

const SHADER: &str = "screen_shadows.wgsl";

fn read_source(shader_dir: &Path, lighting_members: &str) -> Result<String, String> {
    Ok(read_shader_file(SHADER, shader_dir)?.replace(LIGHTING_MEMBERS, lighting_members))
}

/// What a frame's shadows are read from.
pub struct ShadowSources<'a> {
    pub frame: &'a Buffer,
    pub samplers: &'a [Sampler; 2],
    pub maps: &'a TextureView,
    pub nearest: &'a TextureView,
    pub lighting: &'a Buffer,
}

pub struct ScreenShadows {
    source: String,
    lighting_members: String,
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
}

impl ScreenShadows {
    pub fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        lighting_members: &str,
    ) -> Result<Self, String> {
        let source = read_source(shader_dir, lighting_members)?;
        validate_wgsl(&source)?;
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type, view_dimension| BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let comparison = BindingType::Sampler(SamplerBindingType::Comparison);
        let exact = TextureSampleType::Float { filterable: false };
        use TextureViewDimension::{D2, D2Array};
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim screen shadows layout"),
            entries: &[
                entry(0, uniforms()),
                entry(1, comparison),
                entry(2, texture(TextureSampleType::Depth, D2Array)),
                entry(5, uniforms()),
                entry(8, comparison),
                entry(9, texture(exact, D2Array)),
                entry(10, texture(exact, D2)),
                entry(11, texture(exact, D2)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim screen shadows pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let module = caches.module(device, &source)?;
        let pipeline = build_postprocess_pipeline_with(
            device,
            &pipeline_layout,
            &module,
            SHADOW_FORMAT,
            1,
            None,
        );
        Ok(Self {
            source,
            lighting_members: lighting_members.to_string(),
            layout,
            pipeline,
        })
    }

    pub fn is_current(&self, shader_dir: &Path) -> Result<bool, String> {
        Ok(read_source(shader_dir, &self.lighting_members)? == self.source)
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        screen: &ScreenGi,
        from: &ShadowSources,
    ) {
        let resources = [
            (0, from.frame.as_entire_binding()),
            (1, BindingResource::Sampler(&from.samplers[0])),
            (2, BindingResource::TextureView(from.maps)),
            (5, from.lighting.as_entire_binding()),
            (8, BindingResource::Sampler(&from.samplers[1])),
            (9, BindingResource::TextureView(from.nearest)),
            (10, BindingResource::TextureView(screen.normals())),
            (11, BindingResource::TextureView(screen.depths())),
        ];
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim screen shadows"),
            color_attachments: &[cleared(screen.shadows())],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_all(device, &self.layout, &resources), &[]);
        pass.draw(0..3, 0..1);
    }
}
