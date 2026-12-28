//! What is drawn ahead of the scene: shadow maps, the prepass and voxels.

use std::collections::HashMap;

use wgpu::{DynamicOffset, RenderPipeline};

use crate::frame::SurfaceDraw;
use crate::material::{DrawingKind, Material};
use crate::renderer::{BufferKey, FrameInput, Renderer, create_frame_bind_group};
use crate::shadow_mips::ShadowMips;

/// What has to be drawn ahead of the scene in this frame.
pub(super) struct Ahead {
    /// The layers of the shadow map to draw again, and whether they need the smaller
    /// levels. What casts the shadows is in `Renderer::shadow_batches`.
    pub shadows: Vec<(usize, bool)>,
    pub prepass: Vec<SurfaceDraw>,
    /// The voxel cubes to fill again, and what with.
    pub voxel_cubes: Vec<usize>,
    pub voxels: Vec<SurfaceDraw>,
}

impl Renderer {
    pub(super) fn prepare_ahead(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Ahead, String> {
        let shadows = self.prepare_shadows(frame, order)?;
        let mut prepass = Vec::new();
        if self.screen_gi.is_active() {
            self.ensure_prepass_pipelines(frame)?;
            prepass = self.build_surface_draws(frame, order, |material, _| {
                material.prepass_pipeline.as_ref()
            });
        }
        let (voxel_cubes, voxels) = self.prepare_voxels(frame, order)?;
        Ok(Ahead {
            shadows,
            prepass,
            voxel_cubes,
            voxels,
        })
    }

    /// A shadow map only depends on its light and the shadow-casting
    /// draws, not on the camera, so skip the pass (and the per-vertex
    /// opacity scan) while that signature is unchanged. The map persists
    /// between frames and the signature covers the light matrix, the
    /// resolution and every draw's data/uniform versions.
    fn prepare_shadows(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Vec<(usize, bool)>, String> {
        let mut redrawn = Vec::new();
        if frame.shadow_lights.is_empty() {
            return Ok(redrawn);
        }
        self.ensure_shadow_pipelines(frame)?;
        let casters = shadow_signature(frame, order, &self.materials);
        for light in &frame.shadow_lights {
            let layer = &mut self.shadow_layers[light.layer];
            let signature = casters ^ light.key;
            if layer.signature != signature {
                layer.signature = signature;
                self.queue
                    .write_buffer(&layer.frame_buffer, 0, light.frame_uniforms);
                redrawn.push((light.layer, light.soft));
            }
        }
        self.ensure_shadow_levels(&redrawn)?;
        if !redrawn.is_empty() {
            self.shadow_batches = self.build_surface_draws(frame, order, shadow_pipeline);
        }
        Ok(redrawn)
    }

    /// The cubes are kept like a shadow map. Their light changes with the shadows too.
    fn prepare_voxels(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<(Vec<usize>, Vec<SurfaceDraw>), String> {
        let Some(input) = frame.voxels.as_ref().filter(|_| self.voxels.is_active()) else {
            return Ok(Default::default());
        };
        self.voxels.bind_cones(
            &self.device,
            &self.frame_buffer,
            &self.screen_gi,
            &self.environment.view,
        );
        self.ensure_voxel_pipelines(frame)?;
        let (surfaces, reads_time) = self.voxel_signature(frame, order);
        let sky = self.environment.signature();
        let cubes = self
            .voxels
            .cubes_to_fill(&self.queue, input, surfaces, sky, reads_time);
        if cubes.is_empty() {
            return Ok(Default::default());
        }
        if self.voxels.frame_bind_groups.is_empty() {
            self.voxels.frame_bind_groups = (self.voxels.frame_buffers.iter())
                .map(|frame_buffer| {
                    create_frame_bind_group(
                        &self.device,
                        &self.frame_layout,
                        frame_buffer,
                        &self.shadow_samplers,
                        &self.shadow_view,
                        &self.shadow_nearest,
                        &self.brdf_table,
                        &self.lighting_buffer,
                        &self.environment,
                        &self.screen_gi,
                        &self.voxels,
                        self.voxels.levels_to_fill_with(),
                    )
                })
                .collect();
        }
        let draws =
            self.build_surface_draws(frame, order, |material, _| material.voxel_pipeline.as_ref());
        Ok((cubes, draws))
    }

    /// Get ready to draw the smaller levels of these layers, if they are soft.
    fn ensure_shadow_levels(&mut self, layers: &[(usize, bool)]) -> Result<(), String> {
        for &(index, _) in layers.iter().filter(|(_, soft)| *soft) {
            if self.shadow_mips.is_none() {
                let mips = ShadowMips::new(&self.device, &self.shader_dir, &mut self.caches)?;
                self.shadow_mips = Some(mips);
                for layer in &mut self.shadow_layers {
                    layer.level_passes = None;
                }
            }
            let layer = &mut self.shadow_layers[index];
            if let (Some(mips), None) = (&self.shadow_mips, &layer.level_passes) {
                let nearest = &self.shadow_nearest;
                layer.level_passes = Some(mips.passes(&self.device, &layer.view, nearest, index));
            }
        }
        Ok(())
    }

    fn ensure_shadow_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            let (Some(material), Some(state)) = (
                material.filter(|m| m.desc.kind == DrawingKind::Surface),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            material.ensure_shadow_pipelines(
                &self.device,
                &self.shader_dir,
                &mut self.caches,
                &self.shadow_frame_layout,
                &self.mobject_layout,
                &state.uniforms,
            )?;
        }
        Ok(())
    }

    fn ensure_prepass_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                material.ensure_prepass_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.shadow_frame_layout,
                    &self.mobject_layout,
                )?;
            }
        }
        Ok(())
    }

    fn ensure_voxel_pipelines(&mut self, frame: &FrameInput) -> Result<(), String> {
        let Some(store_layout) = &self.voxels.store_layout else {
            return Ok(());
        };
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let material = self.materials.get_mut(input.material_key);
            if let Some(material) = material.filter(|m| m.desc.kind == DrawingKind::Surface) {
                self.warnings.extend(material.ensure_voxel_pipeline(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.frame_layout,
                    &self.mobject_layout,
                    store_layout,
                    &self.voxels.store_source,
                )?);
            }
        }
        Ok(())
    }

    /// Hash of all that decides which light the surfaces of a voxel volume send out, but for
    /// the uniforms of the pass itself, and whether any of them reads the time.
    fn voxel_signature(&self, frame: &FrameInput, order: &[usize]) -> (u64, bool) {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let mut reads_time = false;
        shadow_signature(frame, order, &self.materials).hash(&mut hasher);
        for light in &frame.shadow_lights {
            (light.layer, light.key).hash(&mut hasher);
        }
        for &index in order {
            let input = &frame.draws[index];
            let Some(material) = self.materials.get(input.material_key) else {
                continue;
            };
            if !input.depth_test || material.voxel_pipeline.is_none() {
                continue;
            }
            input.id.hash(&mut hasher);
            input.data_version.hash(&mut hasher);
            input.uniform_version.hash(&mut hasher);
            input.material_key.hash(&mut hasher);
            for texture in &input.textures {
                (texture.key, texture.version).hash(&mut hasher);
            }
            reads_time |= material.voxels_read_time;
        }
        (hasher.finish(), reads_time)
    }

    /// List what a pass ahead of the scene draws: every opaque, depth-tested,
    /// non-fixed-in-frame surface which `pipeline` has one for, with no sorting (depth
    /// order does not matter).
    fn build_surface_draws(
        &self,
        frame: &FrameInput,
        order: &[usize],
        pipeline: impl for<'a> Fn(&'a Material, &[u8]) -> Option<&'a RenderPipeline>,
    ) -> Vec<SurfaceDraw> {
        let mut draws = Vec::new();
        for &index in order {
            let input = &frame.draws[index];
            if !input.depth_test {
                continue;
            }
            let Some(material) = self.materials.get(input.material_key) else {
                continue;
            };
            if material.desc.kind != DrawingKind::Surface {
                continue;
            }
            let Some(state) = self.draws.get(&input.id) else {
                continue;
            };
            let Some(pipeline) = pipeline(material, &state.uniforms).cloned() else {
                continue;
            };
            let record_size = material.desc.record_size as usize;
            if record_size == 0 {
                continue;
            }
            let records = state.data.len() / record_size;
            if records == 0 || !state.surface_order.opaque() {
                continue;
            }
            if state.fixed_in_frame {
                continue;
            }
            let uniform_size = material.desc.uniform_size;
            let Some(uniform_bg) = self
                .shared_buffers
                .get(&BufferKey::Uniform(uniform_size))
                .and_then(|buffer| buffer.bind_group.clone())
            else {
                continue;
            };
            let resource_bg = if let Some(own) = &state.own_bind_group {
                own.clone()
            } else {
                match self
                    .shared_buffers
                    .get(&BufferKey::Data(material.desc.record_size))
                    .and_then(|buffer| buffer.bind_group.clone())
                {
                    Some(group) => group,
                    None => continue,
                }
            };
            draws.push(SurfaceDraw {
                pipeline,
                uniform_bg,
                uniform_offset: state.uniform_offset as DynamicOffset,
                resource_bg,
                data_offset: state.data_offset as DynamicOffset,
                vertices: material.desc.vertex_count(records as u32),
            });
        }
        draws
    }
}

/// What a surface casts its shadow with, unless it was told not to.
fn shadow_pipeline<'a>(material: &'a Material, uniforms: &[u8]) -> Option<&'a RenderPipeline> {
    let casts = material
        .uniform_layout
        .field("pbr_light_options")
        // The second component is cast_shadows
        .and_then(|field| uniforms.get(field.offset + 4..field.offset + 8))
        .is_none_or(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5);
    material.shadow_pipeline_for(uniforms).filter(|_| casts)
}

/// Hash of everything the shadow passes read besides the light's matrix: the set of
/// shadow-casting draws with their data, uniform and texture versions. The camera is
/// deliberately absent, so moving it does not trigger a shadow redraw, unless
/// a style moves vertices by a frame uniform.
fn shadow_signature(
    frame: &FrameInput,
    order: &[usize],
    materials: &HashMap<String, Material>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    frame.shadow_resolution.hash(&mut hasher);
    for &index in order {
        let input = &frame.draws[index];
        if !input.depth_test {
            continue;
        }
        let Some(material) = materials.get(input.material_key) else {
            continue;
        };
        if material.desc.kind != DrawingKind::Surface || material.shadow_pipeline.is_none() {
            continue;
        }
        input.id.hash(&mut hasher);
        input.data_version.hash(&mut hasher);
        input.uniform_version.hash(&mut hasher);
        input.material_key.hash(&mut hasher);
        for texture in &input.textures {
            (texture.key, texture.version).hash(&mut hasher);
        }
        if material.shadow_reads_frame {
            frame.frame_uniforms.hash(&mut hasher);
        }
    }
    hasher.finish()
}
