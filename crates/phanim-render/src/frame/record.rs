//! Encodes every pass of a frame and submits them.

use wgpu::{
    BindGroup, Color, CommandEncoder, CommandEncoderDescriptor, DynamicOffset, LoadOp, Operations,
    RenderPass, RenderPassColorAttachment, RenderPassDepthStencilAttachment, RenderPassDescriptor,
    StoreOp, TextureView,
};

use crate::frame::ahead::Ahead;
use crate::frame::bundle::record_batches;
use crate::frame::{DrawBatch, DrawCount, DrawStats, SurfaceDraw};
use crate::material::DrawingKind;
use crate::pipeline::GI_MASK_BIT;
use crate::postprocess::EffectDesc;
use crate::reflections::ReflectionSources;
use crate::renderer::{BufferKey, FrameInput, Renderer, array_view};
use crate::screen_shadows::ShadowSources;
use crate::targets::ExtraTarget;
use crate::temporal::{TemporalDraw, TemporalHistory};

impl Renderer {
    /// `batches` are the draws of the scene, if no bundle has them.
    pub(super) fn record_frame(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
        effects: &[EffectDesc],
        ahead: &Ahead,
        batches: Option<&[DrawBatch]>,
        ray_tracing: bool,
    ) -> Result<(), String> {
        self.draw_stats = DrawStats {
            passes: Vec::new(),
            reused_bundle: batches.is_none(),
        };
        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("phanim frame"),
            });
        if let Some(timer) = &mut self.timer {
            timer.start(&self.device, &mut encoder, self.frame_number);
        }
        self.encode_acceleration(&mut encoder, ray_tracing)?;
        self.encode_shadows(&mut encoder, ahead);
        self.encode_sky(&mut encoder);
        self.encode_voxels(&mut encoder, ahead);
        self.encode_screen_gi(&mut encoder, ahead);
        self.encode_depths(&mut encoder, &ahead.depths);
        self.encode_scene(
            &mut encoder,
            frame.background,
            batches,
            !ahead.depths.is_empty(),
        );
        if !self.groups.is_empty() {
            self.glass.encode_unreflected(&mut encoder, &self.targets);
        }
        self.encode_reflections(&mut encoder);
        self.encode_see_through(&mut encoder, ahead);
        self.encode_temporal(&mut encoder, frame, order)?;
        self.post.record(
            &self.device,
            &self.queue,
            &mut encoder,
            &self.targets,
            effects,
            frame.frame_uniforms,
            self.temporal.as_mut(),
            self.timer.as_mut(),
        )?;
        if let Some(timer) = &mut self.timer {
            timer.finish(&mut encoder);
        }
        let commands = encoder.finish();
        self.lap("encoding");
        self.queue.submit([commands]);
        if let Some(timer) = &mut self.timer {
            timer.submitted();
        }
        self.lap("submitting");
        self.voxels.submitted();
        if let Some(temporal) = &mut self.temporal {
            temporal.finish(&self.frame_uniforms);
        }
        Ok(())
    }

    /// Time what was encoded since the last mark, while timing is on.
    fn mark(&mut self, encoder: &mut CommandEncoder, section: &'static str) {
        if let Some(timer) = &mut self.timer {
            timer.mark(encoder, section);
        }
    }

    /// Take note of what a pass draws, if it draws anything.
    fn note_count(&mut self, pass: &'static str, count: DrawCount) {
        if count.draws > 0 {
            self.draw_stats.passes.push((pass, count));
        }
    }

    fn encode_acceleration(
        &mut self,
        encoder: &mut CommandEncoder,
        ray_tracing: bool,
    ) -> Result<(), String> {
        self.rt_atlas.encode_copies(encoder, &self.resources);
        if let Some(acceleration) = self.acceleration.as_mut() {
            acceleration.encode(&self.device, encoder);
        }
        self.mark(encoder, "accel");
        self.ray_tracing_bind_group = if ray_tracing {
            Some(self.make_ray_tracing_bind_group()?)
        } else {
            None
        };
        Ok(())
    }

    fn encode_shadows(&mut self, encoder: &mut CommandEncoder, ahead: &Ahead) {
        // The pass runs even when nothing casts, since its clear is what
        // removes the shadows of casters that have left the scene.
        let mut count = DrawCount::default();
        for &(index, soft) in &ahead.shadows {
            count.add_surfaces(&self.shadow_batches, 1);
            let layer = &self.shadow_layers[index];
            let shadow_depth = RenderPassDepthStencilAttachment {
                view: &layer.view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            };
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim shadows"),
                color_attachments: &[],
                depth_stencil_attachment: Some(shadow_depth),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_bind_group(0, &layer.bind_group, &[]);
            record_surface_draws(&mut pass, &self.shadow_batches, 1);
            drop(pass);
            if self.has_tints {
                count.add_surfaces(&self.tint_batches, 1);
                let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                    label: Some("phanim shadow tints"),
                    color_attachments: &[Some(self.shadow_tints.cleared(index))],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                pass.set_bind_group(0, &layer.bind_group, &[]);
                record_surface_draws(&mut pass, &self.tint_batches, 1);
            }
            if let (true, Some(mips), Some(passes)) = (soft, &self.shadow_mips, &layer.level_passes)
            {
                mips.encode(encoder, passes);
            }
        }
        self.note_count("shadow", count);
        self.mark(encoder, "shadow");
    }

    fn encode_sky(&mut self, encoder: &mut CommandEncoder) {
        if self
            .environment
            .encode(encoder, &self.shadow_frame_bind_group)
        {
            self.mark(encoder, "sky");
        }
    }

    fn encode_voxels(&mut self, encoder: &mut CommandEncoder, ahead: &Ahead) {
        if ahead.voxels.is_empty() {
            return;
        }
        // One instance for each axis
        let instances = 3;
        let mut count = DrawCount::default();
        for draws in &ahead.voxels {
            count.add_surfaces(&draws.listed, instances);
            count.add_surfaces(&draws.others, instances);
        }
        self.note_count("voxels", count);
        let frames = self.voxels.frame_bind_groups.clone();
        let cubes: Vec<_> = (ahead.voxels.iter())
            .map(|draws| (draws.cube, draws.keep))
            .collect();
        let draw = |pass: &mut RenderPass<'_>, store: &BindGroup, place: usize, listed: bool| {
            let draws = &ahead.voxels[place];
            pass.set_bind_group(0, &frames[draws.cube], &[]);
            let part = if listed { &draws.listed } else { &draws.others };
            // Those with the same lamps, which most have none of
            for draws in part.chunk_by(|a, b| a.lamps == b.lamps) {
                pass.set_bind_group(3, store, &[draws[0].lamps]);
                record_surface_draws(pass, draws, instances);
            }
        };
        self.voxels
            .encode_volume(&self.device, encoder, &cubes, draw);
        self.mark(encoder, "voxels");
    }

    fn encode_screen_gi(&mut self, encoder: &mut CommandEncoder, ahead: &Ahead) {
        if !self.screen_gi.is_active() {
            return;
        }
        self.screen_gi.encode_prepass(encoder, |pass| {
            pass.set_bind_group(0, &self.shadow_frame_bind_group, &[]);
            record_surface_draws(pass, &ahead.prepass, 1);
        });
        let mut count = DrawCount::default();
        count.add_surfaces(&ahead.prepass, 1);
        self.note_count("prepass", count);
        self.mark(encoder, "prepass");
        if let (true, Some(shadows)) = (ahead.screen_shadows, &self.screen_shadows) {
            let sources = ShadowSources {
                frame: &self.frame_buffer,
                samplers: &self.shadow_samplers,
                maps: &self.shadow_view,
                nearest: &array_view(&self.shadow_nearest),
                lighting: &self.lighting_buffer,
            };
            shadows.encode(&self.device, encoder, &self.screen_gi, &sources);
            self.mark(encoder, "soft");
        }
        self.screen_gi.encode_visibility(encoder);
        self.mark(encoder, "ao");
        if self.voxels.is_active() {
            if self.voxels.encode_lamps(encoder) {
                self.mark(encoder, "lamps");
            }
            self.voxels
                .encode_cones(encoder, self.screen_gi.visibility());
            self.mark(encoder, "cones");
        }
    }

    /// Draw the depths of surfaces into those of the scene pass.
    fn encode_depths(&mut self, encoder: &mut CommandEncoder, draws: &[SurfaceDraw]) {
        if draws.is_empty() {
            return;
        }
        self.draw_depths(encoder, draws, LoadOp::Clear(1.0), LoadOp::Clear(0));
        let mut count = DrawCount::default();
        count.add_surfaces(draws, 1);
        self.note_count("depth", count);
        self.mark(encoder, "depth");
    }

    fn draw_depths(
        &self,
        encoder: &mut CommandEncoder,
        draws: &[SurfaceDraw],
        depths: LoadOp<f32>,
        stencils: LoadOp<u32>,
    ) {
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim depths"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &self.targets.depth_view,
                depth_ops: Some(Operations {
                    load: depths,
                    store: StoreOp::Store,
                }),
                stencil_ops: Some(Operations {
                    load: stencils,
                    store: StoreOp::Store,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        record_surface_draws(&mut pass, draws, 1);
    }

    fn encode_scene(
        &mut self,
        encoder: &mut CommandEncoder,
        background: [f32; 4],
        batches: Option<&[DrawBatch]>,
        has_depths: bool,
    ) {
        let mut attachments = vec![Some(RenderPassColorAttachment {
            view: self.targets.drawn_view(),
            depth_slice: None,
            resolve_target: self.targets.resolve_view.as_ref(),
            ops: Operations {
                load: LoadOp::Clear(Color {
                    r: background[0] as f64,
                    g: background[1] as f64,
                    b: background[2] as f64,
                    a: background[3] as f64,
                }),
                store: StoreOp::Store,
            },
        })];
        if let Some(targets) = &self.targets.noise {
            attachments.push(resolved_attachment(&targets.noise));
            attachments.push(resolved_attachment(&targets.unshadowed));
        }
        if let Some(targets) = &self.targets.reflections {
            attachments.push(resolved_attachment(&targets.shares));
            attachments.push(extra_attachment(&targets.surfaces, None));
        }
        let depth = RenderPassDepthStencilAttachment {
            view: &self.targets.depth_view,
            depth_ops: Some(Operations {
                load: if has_depths {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(1.0)
                },
                store: StoreOp::Store,
            }),
            stencil_ops: Some(Operations {
                load: LoadOp::Clear(0),
                store: StoreOp::Store,
            }),
        };
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("phanim scene"),
            color_attachments: &attachments,
            depth_stencil_attachment: Some(depth),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_stencil_reference(GI_MASK_BIT);
        if let Some(bundle) = &self.bundling.bundle {
            pass.execute_bundles([bundle]);
        } else if let Some(batches) = batches {
            record_batches(&mut pass, batches, self.ray_tracing_bind_group.as_ref());
        }
        drop(pass);
        self.note_count("scene", self.bundling.count);
        self.mark(encoder, "scene");
    }

    fn encode_reflections(&mut self, encoder: &mut CommandEncoder) {
        if self.targets.reflections.is_none() {
            return;
        }
        let size = self.screen_gi.normals().texture().size();
        let sources = ReflectionSources {
            frame_group: &self.frame_bind_group,
            sampler: &self.brdf_table.sampler,
            cones: (self.voxels.is_active()).then_some((size.width, size.height)),
        };
        let timer = &mut self.timer;
        self.reflections.encode(
            &self.device,
            encoder,
            &self.targets,
            &sources,
            |encoder, section| {
                if let Some(timer) = timer {
                    timer.mark(encoder, section);
                }
            },
        );
    }

    /// Draw glass and what comes after it onto the scene, see `see_through.rs`.
    fn encode_see_through(&mut self, encoder: &mut CommandEncoder, ahead: &Ahead) {
        if self.groups.is_empty() {
            return;
        }
        if self.targets.reflections.is_some() {
            self.glass.encode_reflections(encoder, &self.targets);
        }
        if self.glass_bind_group.is_none() {
            let group = (self.glass.views()).map(|views| self.make_frame_bind_group(Some(&views)));
            self.glass_bind_group = group;
        }
        if self.groups.iter().any(|group| !group.glass.is_empty()) {
            self.glass.encode_depths(encoder);
        }
        self.mark(encoder, "glass/depths");
        let mut count = DrawCount::of_batches(&self.bundling.later);
        for (group, ahead) in self.groups.iter().zip(&ahead.glass) {
            if group.copies {
                self.glass.encode_picture(encoder, &self.targets);
            }
            if !ahead.far_sides.is_empty() {
                count.add_surfaces(&ahead.far_sides, 1);
                self.glass.encode_far_side(encoder, |pass| {
                    pass.set_bind_group(0, &self.shadow_frame_bind_group, &[]);
                    record_surface_draws(pass, &ahead.far_sides, 1);
                });
            }
            if !ahead.depths.is_empty() {
                count.add_surfaces(&ahead.depths, 1);
                self.draw_depths(encoder, &ahead.depths, LoadOp::Load, LoadOp::Load);
            }
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("phanim glass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: self.targets.drawn_view(),
                    depth_slice: None,
                    resolve_target: self.targets.resolve_view.as_ref(),
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_stencil_reference(GI_MASK_BIT);
            let later = &self.bundling.later;
            let first = later.partition_point(|batch| batch.stage < group.stages.start);
            let end = later.partition_point(|batch| batch.stage < group.stages.end);
            for part in later[first..end].chunk_by(|a, b| a.is_glass == b.is_glass) {
                let frame = match &self.glass_bind_group {
                    Some(own) if part[0].is_glass => own,
                    _ => &self.frame_bind_group,
                };
                pass.set_bind_group(0, frame, &[]);
                record_batches(&mut pass, part, self.ray_tracing_bind_group.as_ref());
            }
        }
        self.note_count("glass", count);
        self.mark(encoder, "glass/surfaces");
    }

    fn encode_temporal(
        &mut self,
        encoder: &mut CommandEncoder,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<(), String> {
        let Some(mut temporal) = self.temporal.take() else {
            return Ok(());
        };
        self.ensure_temporal_pipelines(frame, &temporal)?;
        let draws = self.build_temporal_draws(frame, order);
        let mut count = DrawCount::default();
        for draw in &draws {
            count.add(draw.vertices, 1);
        }
        temporal.encode(
            &self.device,
            &self.queue,
            encoder,
            &self.shadow_frame_bind_group,
            &self.frame_uniforms,
            &draws,
        );
        self.temporal = Some(temporal);
        self.note_count("temporal", count);
        self.mark(encoder, "temporal");
        Ok(())
    }

    fn ensure_temporal_pipelines(
        &mut self,
        frame: &FrameInput,
        temporal: &TemporalHistory,
    ) -> Result<(), String> {
        for input in &frame.draws {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                material.ensure_temporal_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.shadow_frame_layout,
                    &self.mobject_layout,
                    &temporal.layout,
                )?;
            }
        }
        Ok(())
    }

    /// List the temporal pass's draws: every depth-tested surface that is not
    /// fixed in frame, transparent ones included, since those write depth too.
    fn build_temporal_draws(&self, frame: &FrameInput, order: &[usize]) -> Vec<TemporalDraw<'_>> {
        let mut draws = Vec::new();
        for &index in order {
            let input = &frame.draws[index];
            if !input.depth_test {
                continue;
            }
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            let (Some(pipeline), Some(point_offset)) =
                (material.temporal_pipeline.clone(), material.point_offset)
            else {
                continue;
            };
            let record_size = material.desc.record_size as usize;
            if state.fixed_in_frame || record_size == 0 || state.data.len() < record_size {
                continue;
            }
            let bind_group = |key| {
                self.shared_buffers
                    .get(&key)
                    .and_then(|buffer| buffer.bind_group.clone())
            };
            let resource_bg = state
                .own_bind_group
                .clone()
                .or_else(|| bind_group(BufferKey::Data(material.desc.record_size)));
            let (Some(uniform_bg), Some(resource_bg)) = (
                bind_group(BufferKey::Uniform(material.desc.uniform_size)),
                resource_bg,
            ) else {
                continue;
            };
            let records = (state.data.len() / record_size) as u32;
            draws.push(TemporalDraw {
                pipeline,
                uniform_bg,
                uniform_offset: state.uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: state.data_offset as DynamicOffset,
                vertices: material.desc.vertex_count(records),
                history: state.history,
                previous_model: state.previous_model,
                previous_data: &state.previous_data,
                record_size,
                point_offset,
            });
        }
        draws
    }
}

/// A cleared target of the scene pass. One which is resolved into another is not kept.
fn extra_attachment<'a>(
    view: &'a TextureView,
    resolve_target: Option<&'a TextureView>,
) -> Option<RenderPassColorAttachment<'a>> {
    Some(RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target,
        ops: Operations {
            load: LoadOp::Clear(Color::TRANSPARENT),
            store: if resolve_target.is_some() {
                StoreOp::Discard
            } else {
                StoreOp::Store
            },
        },
    })
}

fn resolved_attachment(target: &ExtraTarget) -> Option<RenderPassColorAttachment<'_>> {
    match &target.multisample_view {
        Some(view) => extra_attachment(view, Some(&target.view)),
        None => extra_attachment(&target.view, None),
    }
}

fn record_surface_draws(pass: &mut RenderPass<'_>, draws: &[SurfaceDraw], instances: u32) {
    for draw in draws {
        pass.set_pipeline(&draw.pipeline);
        pass.set_bind_group(1, &draw.uniform_bg, &[draw.uniform_offset]);
        pass.set_bind_group(2, &draw.resource_bg, &[draw.data_offset]);
        pass.draw(0..draw.vertices, 0..instances);
    }
}
