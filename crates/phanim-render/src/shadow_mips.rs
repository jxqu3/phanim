//! The nearest depths of areas of a shadow map, see `shadow_mips.wgsl`.
//!
//! They are not levels of the shadow map itself: an AMD driver gave wrong depths for the small
//! levels of a depth texture that is drawn level by level.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, ColorTargetState, ColorWrites,
    CommandEncoder, Device, Extent3d, FragmentState, LoadOp, MultisampleState, Operations,
    PipelineLayoutDescriptor, PrimitiveState, RenderPassColorAttachment, RenderPassDescriptor,
    RenderPipeline, RenderPipelineDescriptor, ShaderStages, StoreOp, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureSampleType, TextureUsages, TextureView,
    TextureViewDescriptor, TextureViewDimension, VertexState,
};

use crate::material::ShaderCaches;
use crate::renderer::SHADOW_LAYERS;
use crate::shader::{read_shader_file, validate_wgsl};

const SHADER: &str = "shadow_mips.wgsl";
const FORMAT: TextureFormat = TextureFormat::R32Float;

/// The texture for a shadow map of this size, half as large and with all smaller levels.
pub fn create_nearest_depths(device: &Device, shadow_size: u32) -> Texture {
    let size = (shadow_size / 2).max(1);
    device.create_texture(&TextureDescriptor {
        label: Some("phanim nearest shadow depths"),
        size: Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: SHADOW_LAYERS as u32,
        },
        mip_level_count: size.ilog2() + 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: FORMAT,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// One level of one layer of a texture.
pub fn level_view(texture: &Texture, layer: usize, level: u32) -> TextureView {
    texture.create_view(&TextureViewDescriptor {
        label: Some("phanim shadow map level"),
        dimension: Some(TextureViewDimension::D2),
        base_array_layer: layer as u32,
        array_layer_count: Some(1),
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

pub struct ShadowMips {
    layout: BindGroupLayout,
    pipeline: RenderPipeline,
}

impl ShadowMips {
    pub fn new(
        device: &Device,
        shader_dir: &Path,
        caches: &mut ShaderCaches,
    ) -> Result<Self, String> {
        let source = read_shader_file(SHADER, shader_dir)?;
        validate_wgsl(&source)?;
        let module = caches.module(device, &source)?;
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim shadow level layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                ty: BindingType::Texture {
                    // Which a depth texture may be bound as too
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim shadow level layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("phanim shadow level pipeline"),
            layout: Some(&pipeline_layout),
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
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: FORMAT,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        Ok(Self { layout, pipeline })
    }

    /// What each level for a layer of the shadow map is drawn into and from.
    pub fn passes(
        &self,
        device: &Device,
        shadow_map: &TextureView,
        nearest: &Texture,
        layer: usize,
    ) -> Vec<(TextureView, BindGroup)> {
        let mut larger = shadow_map.clone();
        (0..nearest.mip_level_count())
            .map(|level| {
                let group = device.create_bind_group(&BindGroupDescriptor {
                    label: Some("phanim shadow level bind group"),
                    layout: &self.layout,
                    entries: &[BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&larger),
                    }],
                });
                larger = level_view(nearest, layer, level);
                (larger.clone(), group)
            })
            .collect()
    }

    pub fn encode(&self, encoder: &mut CommandEncoder, passes: &[(TextureView, BindGroup)]) {
        for (view, group) in passes {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim shadow level"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::WHITE),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
