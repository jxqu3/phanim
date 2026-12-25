//! The lookup table of what a GGX surface reflects, drawn by `brdf_table.wgsl`.

use std::path::Path;

use wgpu::{
    AddressMode, Color, CommandEncoderDescriptor, Device, Extent3d, FilterMode, LoadOp,
    MipmapFilterMode, Operations, PipelineLayoutDescriptor, Queue, RenderPassColorAttachment,
    RenderPassDescriptor, Sampler, SamplerDescriptor, ShaderModuleDescriptor, ShaderSource,
    StoreOp, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
    TextureViewDescriptor,
};

use crate::pipeline::build_postprocess_pipeline_with;
use crate::shader::{int_constant, read_shader_file, validate_wgsl};

/// Filterable and drawable with the default limits, but not a storage format, which is why the
/// table is drawn and not computed.
const FORMAT: TextureFormat = TextureFormat::Rg16Float;

pub struct BrdfTable {
    pub view: TextureView,
    pub sampler: Sampler,
    size: u32,
    source: String,
}

impl BrdfTable {
    pub fn new(device: &Device, queue: &Queue, shader_dir: &Path) -> Result<Self, String> {
        let source = read_shader_file("brdf_table.wgsl", shader_dir)?;
        let size = table_size(&source)?;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim brdf table"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim brdf table sampler"),
            address_mode_u: AddressMode::ClampToEdge,
            address_mode_v: AddressMode::ClampToEdge,
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            // For the levels of the sky, which `pbr.wgsl` reads with it too
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let table = Self {
            view: texture.create_view(&TextureViewDescriptor::default()),
            sampler,
            size,
            source,
        };
        table.draw(device, queue)?;
        Ok(table)
    }

    /// Draw the table again if its shader was edited. It stays the same texture, so bind groups
    /// keep working.
    pub fn reload(
        &mut self,
        device: &Device,
        queue: &Queue,
        shader_dir: &Path,
    ) -> Result<(), String> {
        let source = read_shader_file("brdf_table.wgsl", shader_dir)?;
        if source == self.source {
            return Ok(());
        }
        if table_size(&source)? != self.size {
            return Err("a new BRDF_TABLE_SIZE needs a restart".to_string());
        }
        self.source = source;
        self.draw(device, queue)
    }

    fn draw(&self, device: &Device, queue: &Queue) -> Result<(), String> {
        validate_wgsl(&self.source)?;
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("phanim brdf table"),
            source: ShaderSource::Wgsl(self.source.as_str().into()),
        });
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim brdf table"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let pipeline = build_postprocess_pipeline_with(device, &layout, &module, FORMAT, 1, None);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("phanim brdf table"),
        });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim brdf table"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &self.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
}

fn table_size(source: &str) -> Result<u32, String> {
    int_constant(source, "BRDF_TABLE_SIZE")
        .ok_or_else(|| "brdf_table.wgsl no longer declares BRDF_TABLE_SIZE".to_string())
}
