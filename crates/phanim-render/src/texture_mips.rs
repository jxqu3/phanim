//! Smaller levels of the textures of surfaces.
//!
//! Without them, a surface that is far away skips most texels of its textures, which shimmers,
//! and is slow since hardly any read is in the GPU's cache.

use std::path::Path;

use wgpu::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Color, CommandEncoder, Device, FilterMode,
    LoadOp, Operations, PipelineLayoutDescriptor, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, Sampler, SamplerBindingType, SamplerDescriptor, ShaderStages, StoreOp, Texture,
    TextureFormat, TextureSampleType, TextureView, TextureViewDescriptor, TextureViewDimension,
};

use crate::material::ShaderCaches;
use crate::pipeline::build_postprocess_pipeline_entry;
use crate::shader::read_shader_file;

const SHADER: &str = "postprocess/copy.wgsl";

pub struct TextureMips {
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
    sampler: Sampler,
}

/// How many levels a texture of this size has, down to a single texel.
pub fn level_count(width: u32, height: u32) -> u32 {
    width.max(height).max(1).ilog2() + 1
}

fn level_view(texture: &Texture, level: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some("phanim texture level"),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

impl TextureMips {
    pub fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
        format: TextureFormat,
    ) -> Result<Self, String> {
        let module = caches.module(device, &read_shader_file(SHADER, shader_dir)?)?;
        let entry = |binding, ty| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim texture level layout"),
            entries: &[
                entry(
                    0,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                entry(1, BindingType::Sampler(SamplerBindingType::Filtering)),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim texture level pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        Ok(Self {
            pipeline: build_postprocess_pipeline_entry(
                device,
                &pipeline_layout,
                &module,
                "fs_main",
                format,
                1,
                None,
            ),
            layout,
            // Halfway between four texels, this is their average
            sampler: device.create_sampler(&SamplerDescriptor {
                label: Some("phanim texture level sampler"),
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..Default::default()
            }),
        })
    }

    /// Draw every level but the first from the one before it.
    pub fn encode(&self, device: &Device, encoder: &mut CommandEncoder, texture: &Texture) {
        let mut larger = level_view(texture, 0);
        for level in 1..texture.mip_level_count() {
            let view = level_view(texture, level);
            let bind_group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("phanim texture level bind group"),
                layout: &self.layout,
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&larger),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim texture level"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            larger = view;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::level_count;

    #[test]
    fn levels_end_with_one_texel() {
        for (size, levels) in [((1, 1), 1), ((2048, 2048), 12), ((300, 7), 9), ((0, 0), 1)] {
            assert_eq!(level_count(size.0, size.1), levels);
        }
    }
}
