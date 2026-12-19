//! Minimal egui mesh renderer for the interactive overlay.
//!
//! egui is only used for layout and tessellation here. This module owns the
//! small wgpu pipeline that draws the resulting meshes into the present pass,
//! so the window keeps a single wgpu version shared with `phanim-render`
//! instead of pulling `egui-wgpu` (which tracks another wgpu release).

use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use egui::{
    ClippedPrimitive, ImageData, TextureId, TexturesDelta,
    epaint::Vertex,
    epaint::{ImageDelta, Primitive},
};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, BlendComponent, BlendFactor,
    BlendOperation, BlendState, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    ColorTargetState, ColorWrites, Device, Extent3d, FilterMode, FragmentState, MultisampleState,
    Origin3d, PipelineLayoutDescriptor, PrimitiveState, PrimitiveTopology, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerBindingType, SamplerDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, TexelCopyBufferLayout,
    TexelCopyTextureInfo, TextureDescriptor, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureViewDimension, VertexAttribute, VertexBufferLayout, VertexFormat,
    VertexState, VertexStepMode,
};

const EGUI_SHADER: &str = include_str!("egui.wgsl");
/// `egui::epaint::Vertex`: position, texture coordinate, packed color.
const VERTEX_SIZE: usize = 5 * 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OverlayVertex {
    position: [f32; 2],
    tex_coord: [f32; 2],
    color: [u8; 4],
}

impl From<&Vertex> for OverlayVertex {
    fn from(vertex: &Vertex) -> Self {
        Self {
            position: [vertex.pos.x, vertex.pos.y],
            tex_coord: [vertex.uv.x, vertex.uv.y],
            color: vertex.color.to_array(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniforms {
    screen_size: [f32; 2],
    _padding: [f32; 2],
}

struct DrawCommand {
    index_range: Range<u32>,
    /// Scissor rectangle in physical pixels: x, y, width, height.
    scissor: (u32, u32, u32, u32),
    texture: TextureId,
}

/// Draws tessellated egui meshes on top of the presented frame.
pub struct OverlayRenderer {
    pipeline: RenderPipeline,
    uniform_buffer: Buffer,
    uniform_bind_group: BindGroup,
    texture_layout: BindGroupLayout,
    sampler: Sampler,
    textures: HashMap<TextureId, (wgpu::Texture, BindGroup)>,
    /// Textures egui released last frame; removed once they are no longer painted.
    pending_free: Vec<TextureId>,
    vertex_buffer: Option<Buffer>,
    vertex_capacity: u64,
    index_buffer: Option<Buffer>,
    index_capacity: u64,
    draw_commands: Vec<DrawCommand>,
}

impl OverlayRenderer {
    pub fn new(device: &Device, target_format: TextureFormat) -> Self {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("phanim overlay shader"),
            source: ShaderSource::Wgsl(EGUI_SHADER.into()),
        });

        let uniform_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim overlay uniform layout"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let texture_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim overlay texture layout"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    ty: BindingType::Sampler(SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("phanim overlay pipeline layout"),
            bind_group_layouts: &[Some(&uniform_layout), Some(&texture_layout)],
            immediate_size: 0,
        });

        let attributes = [
            VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 0,
                shader_location: 0,
            },
            VertexAttribute {
                format: VertexFormat::Float32x2,
                offset: 8,
                shader_location: 1,
            },
            VertexAttribute {
                format: VertexFormat::Uint32,
                offset: 16,
                shader_location: 2,
            },
        ];
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("phanim overlay pipeline"),
            layout: Some(&pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(VertexBufferLayout {
                    array_stride: VERTEX_SIZE as u64,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            primitive: PrimitiveState {
                topology: PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(
                    if matches!(
                        target_format,
                        TextureFormat::Bgra8UnormSrgb | TextureFormat::Rgba8UnormSrgb
                    ) {
                        "fs_main_linear_framebuffer"
                    } else {
                        "fs_main_gamma_framebuffer"
                    },
                ),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: target_format,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::OneMinusSrcAlpha,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::OneMinusDstAlpha,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                    }),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("phanim overlay uniform buffer"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim overlay uniform bind group"),
            layout: &uniform_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            label: Some("phanim overlay sampler"),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });

        Self {
            pipeline,
            uniform_buffer,
            uniform_bind_group,
            texture_layout,
            sampler,
            textures: HashMap::new(),
            pending_free: Vec::new(),
            vertex_buffer: None,
            vertex_capacity: 0,
            index_buffer: None,
            index_capacity: 0,
            draw_commands: Vec::new(),
        }
    }

    /// Upload this frame's meshes and record what to draw.
    pub fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        primitives: &[ClippedPrimitive],
        textures_delta: &TexturesDelta,
        pixels_per_point: f32,
        target_size: (u32, u32),
    ) {
        // A texture freed last frame is dropped now that no pass can still use it.
        for id in std::mem::take(&mut self.pending_free) {
            if !textures_delta.set.contains_key(&id) {
                self.textures.remove(&id);
            }
        }
        for (id, deltas) in &textures_delta.set {
            for delta in deltas {
                self.update_texture(device, queue, *id, delta);
            }
        }
        self.pending_free
            .extend(textures_delta.free.iter().copied());

        self.draw_commands.clear();
        let mut vertices: Vec<OverlayVertex> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();

        for primitive in primitives {
            let Primitive::Mesh(mesh) = &primitive.primitive else {
                continue;
            };
            if mesh.indices.is_empty() {
                continue;
            }
            let first_index = indices.len() as u32;
            let base_vertex = vertices.len() as u32;
            vertices.extend(mesh.vertices.iter().map(OverlayVertex::from));
            indices.extend(mesh.indices.iter().map(|index| index + base_vertex));

            let rect = primitive.clip_rect;
            let min_x = (rect.min.x * pixels_per_point).floor().max(0.0) as u32;
            let min_y = (rect.min.y * pixels_per_point).floor().max(0.0) as u32;
            let max_x = (rect.max.x * pixels_per_point)
                .ceil()
                .clamp(0.0, target_size.0 as f32) as u32;
            let max_y = (rect.max.y * pixels_per_point)
                .ceil()
                .clamp(0.0, target_size.1 as f32) as u32;
            if max_x <= min_x || max_y <= min_y {
                continue;
            }
            self.draw_commands.push(DrawCommand {
                index_range: first_index..indices.len() as u32,
                scissor: (min_x, min_y, max_x - min_x, max_y - min_y),
                texture: mesh.texture_id,
            });
        }

        if self.draw_commands.is_empty() {
            return;
        }

        let screen_size = [
            target_size.0 as f32 / pixels_per_point,
            target_size.1 as f32 / pixels_per_point,
        ];
        queue.write_buffer(
            &self.uniform_buffer,
            0,
            bytemuck::bytes_of(&Uniforms {
                screen_size,
                _padding: [0.0; 2],
            }),
        );

        let vertex_bytes = bytemuck::cast_slice(&vertices);
        if self.vertex_capacity < vertex_bytes.len() as u64 {
            let capacity = (vertex_bytes.len() as u64).next_power_of_two();
            self.vertex_buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some("phanim overlay vertex buffer"),
                size: capacity,
                usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.vertex_capacity = capacity;
        }
        if let Some(buffer) = &self.vertex_buffer {
            queue.write_buffer(buffer, 0, vertex_bytes);
        }

        let index_bytes = bytemuck::cast_slice(&indices);
        if self.index_capacity < index_bytes.len() as u64 {
            let capacity = (index_bytes.len() as u64).next_power_of_two();
            self.index_buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some("phanim overlay index buffer"),
                size: capacity,
                usage: BufferUsages::INDEX | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.index_capacity = capacity;
        }
        if let Some(buffer) = &self.index_buffer {
            queue.write_buffer(buffer, 0, index_bytes);
        }
    }

    fn update_texture(
        &mut self,
        device: &Device,
        queue: &Queue,
        id: TextureId,
        delta: &ImageDelta,
    ) {
        let ImageData::Color(image) = &delta.image;
        let size = image.resolution();
        if size[0] == 0 || size[1] == 0 {
            return;
        }
        let data: Vec<u8> = image
            .pixels()
            .iter()
            .flat_map(|color| color.to_array())
            .collect();
        let extent = Extent3d {
            width: size[0] as u32,
            height: size[1] as u32,
            depth_or_array_layers: 1,
        };
        let layout = TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * size[0] as u32),
            rows_per_image: Some(size[1] as u32),
        };

        if let Some(position) = delta.pos {
            if let Some((texture, _)) = self.textures.get(&id) {
                queue.write_texture(
                    TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: position[0] as u32,
                            y: position[1] as u32,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data,
                    layout,
                    extent,
                );
            }
            return;
        }

        let texture = device.create_texture(&TextureDescriptor {
            label: Some("phanim overlay texture"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            layout,
            extent,
        );
        let view = texture.create_view(&Default::default());
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim overlay texture bind group"),
            layout: &self.texture_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.textures.insert(id, (texture, bind_group));
    }

    /// Record the prepared meshes into an open render pass.
    pub fn render<'pass>(&'pass self, pass: &mut RenderPass<'pass>) {
        let (Some(vertex_buffer), Some(index_buffer)) = (&self.vertex_buffer, &self.index_buffer)
        else {
            return;
        };
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, vertex_buffer.slice(..));
        pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        for command in &self.draw_commands {
            let Some((_, bind_group)) = self.textures.get(&command.texture) else {
                continue;
            };
            pass.set_bind_group(1, bind_group, &[]);
            pass.set_scissor_rect(
                command.scissor.0,
                command.scissor.1,
                command.scissor.2,
                command.scissor.3,
            );
            pass.draw_indexed(command.index_range.clone(), 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_shader_is_valid_wgsl() {
        let module = naga::front::wgsl::parse_str(EGUI_SHADER).expect("overlay WGSL parses");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator.validate(&module).expect("overlay WGSL validates");
    }

    #[test]
    fn overlay_pipeline_draws_a_mesh_offscreen() {
        use std::sync::{Arc, mpsc};

        use egui::{Color32, ColorImage, Mesh, Pos2, Rect, TextureOptions, pos2, vec2};
        use wgpu::{
            BufferDescriptor, BufferUsages, Extent3d, LoadOp, MapMode, Operations, Origin3d,
            PollType, RenderPassColorAttachment, RenderPassDescriptor, StoreOp,
            TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureDescriptor,
            TextureDimension, TextureUsages,
        };

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return; // No GPU adapter: the pipeline is still covered by the WGSL test.
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let size = 64u32;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("overlay test target"),
            size: Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());

        let mut renderer = OverlayRenderer::new(&device, TextureFormat::Rgba8Unorm);
        renderer.update_texture(
            &device,
            &queue,
            TextureId::Managed(0),
            &ImageDelta {
                image: ImageData::Color(Arc::new(ColorImage::new([2, 2], vec![Color32::WHITE; 4]))),
                pos: None,
                options: TextureOptions::LINEAR,
            },
        );
        let red = Color32::from_rgb(255, 0, 0);
        let vertices = [
            Vertex {
                pos: pos2(0.0, 0.0),
                uv: pos2(0.0, 0.0),
                color: red,
            },
            Vertex {
                pos: pos2(size as f32, 0.0),
                uv: pos2(1.0, 0.0),
                color: red,
            },
            Vertex {
                pos: pos2(0.0, size as f32),
                uv: pos2(0.0, 1.0),
                color: red,
            },
        ];
        let primitives = [ClippedPrimitive {
            clip_rect: Rect::from_min_size(Pos2::ZERO, vec2(size as f32, size as f32)),
            primitive: Primitive::Mesh(Mesh {
                indices: vec![0, 1, 2],
                vertices: vertices.to_vec(),
                texture_id: TextureId::Managed(0),
            }),
        }];
        renderer.prepare(
            &device,
            &queue,
            &primitives,
            &TexturesDelta::default(),
            1.0,
            (size, size),
        );

        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("overlay test pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(wgpu::Color::BLACK),
                        store: StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            renderer.render(&mut pass);
        }
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("overlay test readback"),
            size: (size * size * 4) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size * 4),
                    rows_per_image: Some(size),
                },
            },
            Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = mpsc::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(PollType::wait_indefinitely())
            .expect("device poll");
        receiver.recv().expect("map result").expect("map ok");
        let data = slice.get_mapped_range().expect("mapped range");
        let offset = (16 * size as usize + 16) * 4;
        assert!(
            data[offset] > 0,
            "expected the red triangle at (16, 16), got {:?}",
            &data[offset..offset + 4]
        );
        drop(data);
        buffer.unmap();
    }
}
