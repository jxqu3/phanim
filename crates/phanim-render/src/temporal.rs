//! Per-pixel motion data and frame history for temporal techniques.
//!
//! A frame that asks for history gets one more pass over its surfaces, after the
//! scene pass, which writes normals, depth and velocity at one sample per pixel.
//! The denoiser then averages the frame's color with the one before (`accumulate`).
//! The surfaces and the average are kept for one frame.
//! Other frames skip all of this and forget what was kept.

use std::path::Path;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, BindingType, Buffer, BufferBinding, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, CommandEncoder, Device, DynamicOffset, Extent3d, LoadOp,
    Operations, PipelineLayoutDescriptor, Queue, RenderPassColorAttachment,
    RenderPassDepthStencilAttachment, RenderPassDescriptor, RenderPipeline, ShaderModuleDescriptor,
    ShaderSource, ShaderStages, StoreOp, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureSampleType, TextureUsages, TextureView, TextureViewDimension,
};

use crate::pipeline::{
    COLOR_FORMAT, FRAME_UNIFORM_SIZE, GI_DEPTH_FORMAT, TEMPORAL_FORMAT, buffer_size_nonzero,
    build_postprocess_pipeline_entry,
};
use crate::shader::{int_constant, read_shader_file};

/// Half floats round every new frame the same way, and the average drifts with it
/// by up to a display step.
const AVERAGE_FORMAT: TextureFormat = TextureFormat::Rgba32Float;

/// What is known of a drawing's previous frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrawHistory {
    None,
    Still,
    Moved,
}

/// One surface of the temporal pass.
pub(crate) struct TemporalDraw<'a> {
    pub pipeline: RenderPipeline,
    pub uniform_bg: BindGroup,
    pub uniform_offset: DynamicOffset,
    pub resource_bg: BindGroup,
    pub data_offset: DynamicOffset,
    pub vertices: u32,
    pub history: DrawHistory,
    /// The previous records, read if `history` is `Moved`.
    pub previous_data: &'a [u8],
    pub record_size: usize,
    pub point_offset: usize,
}

struct Targets {
    width: u32,
    height: u32,
    scene_format: TextureFormat,
    normal_depth: [Texture; 2],
    /// Averaged color, with the number of frames in it.
    average: [Texture; 2],
    velocity: Texture,
    depth: Texture,
}

impl Targets {
    fn new(device: &Device, width: u32, height: u32, scene_format: TextureFormat) -> Self {
        let texture = |label, format, usage| {
            device.create_texture(&TextureDescriptor {
                label: Some(label),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
        };
        let drawn = TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC;
        let normal_depth = || texture("phanim normal and depth", TEMPORAL_FORMAT, drawn);
        let average = || texture("phanim color average", AVERAGE_FORMAT, drawn);
        Self {
            width,
            height,
            scene_format,
            normal_depth: [normal_depth(), normal_depth()],
            average: [average(), average()],
            velocity: texture("phanim velocity", TEMPORAL_FORMAT, drawn),
            depth: texture(
                "phanim temporal depth",
                GI_DEPTH_FORMAT,
                TextureUsages::RENDER_ATTACHMENT,
            ),
        }
    }
}

pub(crate) struct TemporalHistory {
    pub layout: BindGroupLayout,
    frame_buffer: Buffer,
    /// The last frame's uniforms, which hold its camera.
    previous_frame: Vec<u8>,
    points: Vec<u8>,
    points_buffer: Buffer,
    /// The shader's values for `DrawHistory`: none, still and moved.
    history_values: [f32; 3],
    targets: Targets,
    /// Which texture of each pair belongs to the last drawn frame.
    current: usize,
    epoch: u64,
    /// Whether the last frame finished, so the next one can use it.
    finished: bool,
    /// Whether the last frame had a frame before it to use.
    pub has_previous: bool,
    /// Whether the last frame, and the one before it, averaged its color.
    averaged: [bool; 2],
    accumulate_layout: BindGroupLayout,
    accumulate_pipeline: RenderPipeline,
    /// The shader's values for having an average, and for display colors.
    accumulate_flags: [u32; 2],
}

fn points_buffer(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("phanim previous points"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl TemporalHistory {
    pub fn new(
        device: &Device,
        shader_dir: &Path,
        width: u32,
        height: u32,
        scene_format: TextureFormat,
    ) -> Result<Self, String> {
        let source = read_shader_file("temporal_surface.wgsl", shader_dir)?;
        let value = |name: &str| {
            int_constant(&source, name)
                .map(|value| value as f32)
                .ok_or_else(|| format!("temporal_surface.wgsl no longer declares {name}"))
        };
        let history_values = [
            value("HISTORY_NONE")?,
            value("HISTORY_STILL")?,
            value("HISTORY_MOVED")?,
        ];
        let entry = |binding, visibility, ty| BindGroupLayoutEntry {
            binding,
            visibility,
            ty: BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim temporal layout"),
            entries: &[
                entry(0, ShaderStages::VERTEX, BufferBindingType::Uniform),
                entry(
                    1,
                    ShaderStages::VERTEX,
                    BufferBindingType::Storage { read_only: true },
                ),
            ],
        });
        let texture_entry = |binding| BindGroupLayoutEntry {
            binding,
            visibility: ShaderStages::FRAGMENT,
            ty: BindingType::Texture {
                sample_type: TextureSampleType::Float { filterable: false },
                view_dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let accumulate_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("phanim rt accumulate layout"),
            entries: &[0, 1, 2, 3, 4, 5].map(texture_entry),
        });
        let accumulate_source = read_shader_file("postprocess/rt_accumulate.wgsl", shader_dir)?;
        let flag = |name: &str| {
            int_constant(&accumulate_source, name)
                .ok_or_else(|| format!("rt_accumulate.wgsl no longer declares {name}"))
        };
        let accumulate_flags = [flag("HAS_AVERAGE")?, flag("DISPLAY_COLORS")?];
        let accumulate_pipeline = build_postprocess_pipeline_entry(
            device,
            &device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some("phanim rt accumulate pipeline layout"),
                bind_group_layouts: &[Some(&accumulate_layout)],
                immediate_size: 0,
            }),
            &device.create_shader_module(ShaderModuleDescriptor {
                label: Some("phanim rt accumulate shader"),
                source: ShaderSource::Wgsl(accumulate_source.into()),
            }),
            "fs_accumulate",
            AVERAGE_FORMAT,
            1,
            None,
        );
        Ok(Self {
            layout,
            frame_buffer: device.create_buffer(&BufferDescriptor {
                label: Some("phanim previous frame uniforms"),
                size: FRAME_UNIFORM_SIZE as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            previous_frame: Vec::new(),
            points: Vec::new(),
            points_buffer: points_buffer(device, 4096),
            history_values,
            targets: Targets::new(device, width, height, scene_format),
            current: 0,
            epoch: 0,
            finished: false,
            has_previous: false,
            averaged: [false; 2],
            accumulate_layout,
            accumulate_pipeline,
            accumulate_flags,
        })
    }

    /// Start a frame, and settle whether the last one can be used by it: not
    /// after a new epoch, a new size or format, or a frame that failed.
    pub fn begin(
        &mut self,
        device: &Device,
        width: u32,
        height: u32,
        scene_format: TextureFormat,
        epoch: u64,
    ) {
        let targets = &self.targets;
        let fits =
            (targets.width, targets.height, targets.scene_format) == (width, height, scene_format);
        if !fits {
            self.targets = Targets::new(device, width, height, scene_format);
        }
        self.has_previous = self.finished && fits && self.epoch == epoch;
        self.epoch = epoch;
        self.finished = false;
        self.averaged = [false, self.averaged[0]];
        self.current ^= 1;
    }

    /// Draw the surfaces' motion data.
    pub fn encode(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        frame_bind_group: &BindGroup,
        frame_uniforms: &[u8],
        draws: &[TemporalDraw],
    ) {
        let previous_frame = if self.has_previous {
            &self.previous_frame
        } else {
            frame_uniforms
        };
        queue.write_buffer(&self.frame_buffer, 0, previous_frame);
        let bind_groups = self.bind_histories(device, queue, draws);
        let view = |texture: &Texture| -> TextureView { texture.create_view(&Default::default()) };
        let normal_depth = view(&self.targets.normal_depth[self.current]);
        let velocity = view(&self.targets.velocity);
        let depth = view(&self.targets.depth);
        let clear = |view| {
            Some(RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })
        };
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim temporal"),
                color_attachments: &[clear(&normal_depth), clear(&velocity)],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &depth,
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
            pass.set_bind_group(0, frame_bind_group, &[]);
            for (draw, history) in draws.iter().zip(&bind_groups) {
                pass.set_pipeline(&draw.pipeline);
                pass.set_bind_group(1, &draw.uniform_bg, &[draw.uniform_offset]);
                pass.set_bind_group(2, &draw.resource_bg, &[draw.data_offset]);
                pass.set_bind_group(3, history, &[]);
                pass.draw(0..draw.vertices, 0..1);
            }
        }
    }

    /// Blend a frame's color into the average of the ones before it, and return
    /// the new average. `guide` holds the PBR coverage in its last channel.
    pub fn accumulate(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        color: &TextureView,
        guide: &TextureView,
    ) -> TextureView {
        let view = |texture: &Texture| -> TextureView { texture.create_view(&Default::default()) };
        let previous = self.current ^ 1;
        let targets = &self.targets;
        let velocity = view(&targets.velocity);
        let surface = view(&targets.normal_depth[self.current]);
        let previous_surface = view(&targets.normal_depth[previous]);
        let previous_average = view(&targets.average[previous]);
        let output = view(&targets.average[self.current]);
        let inputs = [
            color,
            guide,
            &velocity,
            &surface,
            &previous_surface,
            &previous_average,
        ];
        let entries: Vec<BindGroupEntry> = (0..)
            .zip(inputs)
            .map(|(binding, input)| BindGroupEntry {
                binding,
                resource: BindingResource::TextureView(input),
            })
            .collect();
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim rt accumulate bind group"),
            layout: &self.accumulate_layout,
            entries: &entries,
        });
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim rt accumulate"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &output,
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
            pass.set_pipeline(&self.accumulate_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            // The shader takes its flags from the instance index.
            let [has_average, display_colors] = self.accumulate_flags;
            let mut flags = 0;
            if self.has_previous && self.averaged[1] {
                flags |= has_average;
            }
            if targets.scene_format == COLOR_FORMAT {
                flags |= display_colors;
            }
            pass.draw(0..3, flags..flags + 1);
        }
        self.averaged[0] = true;
        output
    }

    /// Upload every drawing's history and bind each to its own stretch of it.
    fn bind_histories(
        &mut self,
        device: &Device,
        queue: &Queue,
        draws: &[TemporalDraw],
    ) -> Vec<BindGroup> {
        let alignment = (device.limits().min_storage_buffer_offset_alignment as usize).max(4);
        self.points.clear();
        let mut stretches = Vec::with_capacity(draws.len());
        for draw in draws {
            let history = if self.has_previous {
                draw.history
            } else {
                DrawHistory::None
            };
            let start = self.points.len();
            let value = self.history_values[history as usize];
            self.points.extend_from_slice(&value.to_le_bytes());
            if history == DrawHistory::Moved {
                push_points(
                    &mut self.points,
                    draw.previous_data,
                    draw.record_size,
                    draw.point_offset,
                );
            }
            stretches.push((start as u64, (self.points.len() - start) as u64));
            self.points
                .resize(self.points.len().next_multiple_of(alignment), 0);
        }
        let needed = self.points.len() as u64;
        if needed > self.points_buffer.size() {
            self.points_buffer = points_buffer(device, needed.next_power_of_two());
        }
        if !self.points.is_empty() {
            queue.write_buffer(&self.points_buffer, 0, &self.points);
        }
        stretches
            .into_iter()
            .map(|(offset, size)| {
                device.create_bind_group(&BindGroupDescriptor {
                    label: Some("phanim temporal bind group"),
                    layout: &self.layout,
                    entries: &[
                        BindGroupEntry {
                            binding: 0,
                            resource: self.frame_buffer.as_entire_binding(),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer(BufferBinding {
                                buffer: &self.points_buffer,
                                offset,
                                size: buffer_size_nonzero(size),
                            }),
                        },
                    ],
                })
            })
            .collect()
    }

    /// Make the frame just submitted the one the next frame looks back at.
    pub fn finish(&mut self, frame_uniforms: &[u8]) {
        self.previous_frame.clear();
        self.previous_frame.extend_from_slice(frame_uniforms);
        self.finished = true;
    }

    /// A texture of the last frame by name, or `None` for one it had no
    /// history to fill.
    pub fn texture(&self, name: &str) -> Result<Option<&Texture>, String> {
        let previous = self.current ^ 1;
        let [averaged, previous_averaged] = self.averaged;
        Ok(match name {
            "normal_depth" => Some(&self.targets.normal_depth[self.current]),
            "velocity" => Some(&self.targets.velocity),
            "average" => averaged.then_some(&self.targets.average[self.current]),
            "previous_normal_depth" => self
                .has_previous
                .then_some(&self.targets.normal_depth[previous]),
            "previous_average" => {
                (self.has_previous && previous_averaged).then_some(&self.targets.average[previous])
            }
            other => return Err(format!("unknown temporal buffer '{other}'")),
        })
    }
}

/// Append the 12 bytes of each record's point.
fn push_points(out: &mut Vec<u8>, data: &[u8], record_size: usize, point_offset: usize) {
    for record in data.chunks_exact(record_size) {
        out.extend_from_slice(&record[point_offset..point_offset + 12]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_are_packed_from_the_records() {
        let data: Vec<u8> = (0..40).collect();
        let mut out = Vec::new();
        push_points(&mut out, &data, 20, 4);
        let expected: Vec<u8> = (4..16).chain(24..36).collect();
        assert_eq!(out, expected);
    }
}
