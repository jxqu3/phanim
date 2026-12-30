//! Decides whether the recorded commands still fit, and records them again if not.

use wgpu::{
    BindGroup, Buffer, DynamicOffset, IndexFormat, RenderBundle, RenderBundleDepthStencil,
    RenderBundleDescriptor, RenderBundleEncoder, RenderBundleEncoderDescriptor, RenderPass,
    RenderPipeline,
};

use crate::frame::{Changes, DrawBatch, DrawCount, PassDraw, SeeThrough};
use crate::material::{DrawingKind, GLASS_MODULE, Material, ShaderCaches};
use crate::pipeline::{DEPTH_STENCIL_FORMAT, PipelineState, SCENE_FORMAT, SceneExtra};
use crate::renderer::{BufferKey, Renderer};

const FRAMES_BEFORE_BUNDLING: u32 = 2;

pub(crate) trait Recorder {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline);
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]);
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat);
    fn set_stencil_reference(&mut self, reference: u32);
    fn draw(&mut self, vertices: u32);
    fn draw_indexed(&mut self, indices: u32);
}

impl Recorder for RenderPass<'_> {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        RenderPass::set_pipeline(self, pipeline);
    }
    fn set_stencil_reference(&mut self, reference: u32) {
        RenderPass::set_stencil_reference(self, reference);
    }
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]) {
        RenderPass::set_bind_group(self, index, bind_group, offsets);
    }
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat) {
        RenderPass::set_index_buffer(self, buffer.slice(..), format);
    }
    fn draw(&mut self, vertices: u32) {
        RenderPass::draw(self, 0..vertices, 0..1);
    }
    fn draw_indexed(&mut self, indices: u32) {
        RenderPass::draw_indexed(self, 0..indices, 0, 0..1);
    }
}

impl Recorder for RenderBundleEncoder<'_> {
    fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        RenderBundleEncoder::set_pipeline(self, pipeline);
    }
    fn set_bind_group(&mut self, index: u32, bind_group: &BindGroup, offsets: &[DynamicOffset]) {
        RenderBundleEncoder::set_bind_group(self, index, bind_group, offsets);
    }
    fn set_index_buffer(&mut self, buffer: &Buffer, format: IndexFormat) {
        RenderBundleEncoder::set_index_buffer(self, buffer.slice(..), format);
    }
    fn set_stencil_reference(&mut self, _reference: u32) {
        // Bundle pipelines take the stencil reference from the pass that executes them.
    }
    fn draw(&mut self, vertices: u32) {
        RenderBundleEncoder::draw(self, 0..vertices, 0..1);
    }
    fn draw_indexed(&mut self, indices: u32) {
        RenderBundleEncoder::draw_indexed(self, 0..indices, 0, 0..1);
    }
}

impl Renderer {
    /// Drop the bundle if anything recorded in it changed, and record one once the draws have
    /// settled. Returns the draws of the scene pass, unless the bundle has them all.
    pub(super) fn choose_bundle(
        &mut self,
        changes: Changes,
        gi_active: bool,
    ) -> Result<Option<Vec<DrawBatch>>, String> {
        // Every stencil state uses the same reference value (the GI mask bit),
        // so a pre-recorded render bundle is still valid on masked frames. The
        // bundle only has to be re-recorded when the mask turns on or off,
        // because the extra depth-tested fill mask pass is part of the batch
        // list.
        let mask_changed = self.bundling.gi_active != gi_active;
        self.bundling.gi_active = gi_active;
        if self.bundling.stale || changes.commands || mask_changed {
            self.bundling.stale = false;
            self.bundling.settled = 0;
            self.bundling.bundle = None;
        } else {
            self.bundling.settled += 1;
        }
        if self.bundling.bundle.is_some() {
            return Ok(None);
        }
        let mut batches = self.build_draw_batches(gi_active)?;
        let first_later = batches.partition_point(|batch| batch.stage == 0);
        self.bundling.later = batches.split_off(first_later);
        self.bundling.count = DrawCount::of_batches(&batches);
        if self.bundling.allowed && self.bundling.settled >= FRAMES_BEFORE_BUNDLING {
            self.bundling.bundle = Some(self.record_bundle(&batches));
        }
        Ok(Some(batches))
    }

    fn build_draw_batches(&mut self, gi_active: bool) -> Result<Vec<DrawBatch>, String> {
        let runs = self.runs.clone();
        let ordered = self.ordered_ids.clone();
        let samples = self.samples;
        let has_lamps = self.voxels.lamps.count() > 0;
        let mut batches = Vec::with_capacity(runs.len());
        for run in runs {
            let leader_id = ordered[run[0]];
            let needs = {
                let state = self
                    .draws
                    .get(&leader_id)
                    .ok_or_else(|| "leader state missing".to_string())?;
                let material = self
                    .materials
                    .get(&state.material_key)
                    .ok_or_else(|| "leader material missing".to_string())?;
                let uniform_bg = self
                    .shared_buffers
                    .get(&BufferKey::Uniform(material.desc.uniform_size))
                    .and_then(|b| b.bind_group.clone())
                    .ok_or_else(|| "uniform bind group missing".to_string())?;
                let resource_bg = if let Some(own) = &state.own_bind_group {
                    own.clone()
                } else {
                    self.shared_buffers
                        .get(&BufferKey::Data(material.desc.record_size))
                        .and_then(|b| b.bind_group.clone())
                        .ok_or_else(|| "resource bind group missing".to_string())?
                };
                // What is fixed in frame is drawn at the frame plane. Its
                // depth must not pollute the buffer GI rays read.
                (
                    state.uniform_offset,
                    state.data_offset,
                    state.records,
                    state.depth_test,
                    state.stroke_behind,
                    state.has_fill,
                    state.ordered,
                    state.order_count,
                    state.surface_order.buffer.clone(),
                    state.material_key.clone(),
                    uniform_bg,
                    resource_bg,
                    state.fixed_in_frame,
                    state.traces_voxels,
                    state.only_screen,
                    state.reflects_later,
                    state.blocks_reflections,
                    (state.see_through, state.stage),
                )
            };
            let (
                uniform_offset,
                data_offset,
                records,
                depth_test,
                stroke_behind,
                has_fill,
                ordered_surface,
                order_count,
                order_buffer,
                material_key,
                uniform_bg,
                resource_bg,
                fixed_in_frame,
                traces_voxels,
                only_screen,
                reflects_later,
                blocks_reflections,
                (see_through, stage),
            ) = needs;
            let mut passes: Vec<PassDraw> = Vec::new();
            let material = self
                .materials
                .get(&material_key)
                .ok_or_else(|| "leader material missing".to_string())?;
            // Anything 2D that is fixed in frame is drawn at the frame plane, which is
            // not where its pixels appear. Keep it out of the depth buffer so it
            // does not block GI rays (or later world draws). Surfaces keep their
            // depth so a fixed 3D object can still occlude itself.
            let writes_depth = !fixed_in_frame || material.desc.kind == DrawingKind::Surface;
            let overlay_state = |state: PipelineState| {
                if writes_depth {
                    state
                } else {
                    state.without_depth_write()
                }
            };
            // What comes after the scene pass has no other targets than the color
            let extra = if stage == 0 {
                self.targets.layout.extra
            } else {
                SceneExtra::Nothing
            };
            let is_glass = see_through == SeeThrough::Glass;
            match material.desc.kind {
                DrawingKind::Generic => {
                    let vertices = material.desc.vertex_count(records as u32);
                    let main_state = overlay_state(if material.desc.gi_mask {
                        PipelineState::PBR_MASK.resolved(depth_test)
                    } else {
                        PipelineState::CLEAR_GI_MASK.resolved(depth_test)
                    });
                    add_pass(
                        &mut self.caches,
                        &self.device,
                        material,
                        &mut passes,
                        "main",
                        main_state,
                        vertices,
                        samples,
                        SCENE_FORMAT,
                        extra,
                    )?;
                }
                DrawingKind::Surface => {
                    let main_state = if material.desc.gi_mask {
                        // The denoiser must leave alone what is drawn over the noise
                        let mask = if see_through == SeeThrough::No {
                            PipelineState::PBR_MASK
                        } else {
                            PipelineState::CLEAR_GI_MASK
                        };
                        mask.resolved(depth_test)
                            .tracing_voxels(traces_voxels)
                            .showing_lamps(has_lamps)
                            .reading_only_screen(only_screen)
                            .reflecting_later(reflects_later)
                            .showing_tints(self.has_tints && !is_glass)
                            .blending(see_through == SeeThrough::Blends)
                    } else {
                        PipelineState::CLEAR_GI_MASK.resolved(depth_test)
                    }
                    .blocking_reflections(blocks_reflections);
                    let module = if is_glass { GLASS_MODULE } else { "main" };
                    if ordered_surface {
                        if let Some(buffer) = order_buffer {
                            add_pass(
                                &mut self.caches,
                                &self.device,
                                material,
                                &mut passes,
                                module,
                                main_state,
                                order_count,
                                samples,
                                SCENE_FORMAT,
                                extra,
                            )?;
                            if let Some(last) = passes.last_mut() {
                                last.indexed = Some((buffer, order_count));
                            }
                        }
                    } else {
                        let vertices = material.desc.vertex_count(records as u32);
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            module,
                            main_state,
                            vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                    }
                }
                DrawingKind::Vector => {
                    let curves = records as u32 / 2;
                    let fill_vertices = 6 * curves;
                    let stroke_verts_per_curve =
                        material.stroke_verts_per_curve.ok_or_else(|| {
                            "a vector material is missing its stroke shader".to_string()
                        })?;
                    let stroke_vertices = stroke_verts_per_curve * curves;
                    let border_vertices = stroke_verts_per_curve * (curves + 1);
                    if stroke_behind {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "stroke",
                            overlay_state(PipelineState::STROKE.resolved(depth_test)),
                            stroke_vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                    }
                    if has_fill {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "fill",
                            PipelineState::WINDING_COUNT,
                            fill_vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "border",
                            overlay_state(PipelineState::FILL_BORDER.resolved(depth_test)),
                            border_vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "fill",
                            overlay_state(PipelineState::WINDING_COVER.resolved(depth_test)),
                            fill_vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                        if gi_active {
                            // The cover pass only resets the winding bits, so
                            // clear the GI mask over the visible fill interior
                            // here, with a depth test, instead.
                            add_pass(
                                &mut self.caches,
                                &self.device,
                                material,
                                &mut passes,
                                "fill",
                                PipelineState::GI_MASK_CLEAR.resolved(depth_test),
                                fill_vertices,
                                samples,
                                SCENE_FORMAT,
                                extra,
                            )?;
                        }
                    }
                    if !stroke_behind {
                        add_pass(
                            &mut self.caches,
                            &self.device,
                            material,
                            &mut passes,
                            "stroke",
                            overlay_state(PipelineState::STROKE.resolved(depth_test)),
                            stroke_vertices,
                            samples,
                            SCENE_FORMAT,
                            extra,
                        )?;
                    }
                }
            }
            if passes.is_empty() {
                continue;
            }
            batches.push(DrawBatch {
                uniform_bg,
                uniform_offset: uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: data_offset as DynamicOffset,
                passes,
                ray_tracing: material.desc.ray_tracing,
                stage,
                is_glass,
            });
        }
        Ok(batches)
    }

    fn record_bundle(&self, batches: &[DrawBatch]) -> RenderBundle {
        let extra = self.targets.layout.extra.formats();
        let color_formats: Vec<_> = std::iter::once(&SCENE_FORMAT)
            .chain(extra)
            .map(|&format| Some(format))
            .collect();
        let mut encoder =
            self.device
                .create_render_bundle_encoder(&RenderBundleEncoderDescriptor {
                    label: Some("phanim bundle"),
                    color_formats: &color_formats,
                    depth_stencil: Some(RenderBundleDepthStencil {
                        format: DEPTH_STENCIL_FORMAT,
                        depth_read_only: false,
                        stencil_read_only: false,
                    }),
                    sample_count: self.samples,
                    multiview: None,
                });
        encoder.set_bind_group(0, &self.frame_bind_group, &[]);
        record_batches(&mut encoder, batches, None);
        encoder.finish(&RenderBundleDescriptor {
            label: Some("phanim bundle"),
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn add_pass(
    caches: &mut ShaderCaches,
    device: &wgpu::Device,
    material: &Material,
    passes: &mut Vec<PassDraw>,
    module: &str,
    state: PipelineState,
    vertices: u32,
    samples: u32,
    format: wgpu::TextureFormat,
    extra: SceneExtra,
) -> Result<(), String> {
    if vertices == 0 {
        return Ok(());
    }
    let pipeline = caches.pipeline(device, material, module, state, samples, format, extra)?;
    passes.push(PassDraw {
        pipeline,
        vertices,
        indexed: None,
        stencil_reference: state.stencil_reference,
    });
    Ok(())
}

pub(super) fn record_batches<R: Recorder>(
    recorder: &mut R,
    batches: &[DrawBatch],
    ray_tracing_bind_group: Option<&BindGroup>,
) {
    for batch in batches {
        recorder.set_bind_group(1, &batch.uniform_bg, &[batch.uniform_offset]);
        recorder.set_bind_group(2, &batch.resource_bg, &[batch.data_offset]);
        if batch.ray_tracing
            && let Some(group) = ray_tracing_bind_group
        {
            recorder.set_bind_group(3, group, &[]);
        }
        for pass in &batch.passes {
            recorder.set_pipeline(&pass.pipeline);
            recorder.set_stencil_reference(pass.stencil_reference);
            if let Some((buffer, indices)) = &pass.indexed {
                recorder.set_index_buffer(buffer, IndexFormat::Uint32);
                recorder.draw_indexed(*indices);
            } else {
                recorder.draw(pass.vertices);
            }
        }
    }
}
