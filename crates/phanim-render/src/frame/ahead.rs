//! What is drawn ahead of the scene: shadow maps, the prepass and voxels.

use std::collections::HashMap;

use wgpu::{DynamicOffset, RenderPipeline};

use crate::acceleration::RtInstanceMaterial;
use crate::frame::{Changes, DrawState, SeeThrough, SurfaceDraw, replace};
use crate::lamps::LampSource;
use crate::material::{DrawingKind, Material};
use crate::renderer::{BufferKey, FrameInput, Renderer, array_view, create_frame_bind_group};
use crate::screen_shadows::ScreenShadows;
use crate::shadow_mips::ShadowMips;
use crate::shadow_tints::ShadowTints;
use crate::voxel_keep::Keep;
use crate::voxels::{TIME, VoxelInput};

/// What has to be drawn ahead of the scene in this frame.
pub(super) struct Ahead {
    /// The layers of the shadow map to draw again, and whether they need the smaller
    /// levels. What casts the shadows is in `Renderer::shadow_batches`.
    pub shadows: Vec<(usize, bool)>,
    pub prepass: Vec<SurfaceDraw>,
    /// Surfaces whose depth is drawn first, so that nothing behind them is shaded.
    pub depths: Vec<SurfaceDraw>,
    /// Whether shadows are looked up on the screen first.
    pub screen_shadows: bool,
    pub voxels: Vec<VoxelDraws>,
    /// For each group, see `see_through.rs`.
    pub glass: Vec<GlassDraws>,
}

/// What is drawn ahead of the glass of a group.
pub(super) struct GlassDraws {
    pub far_sides: Vec<SurfaceDraw>,
    /// So that only the nearest side is shaded, also while the glass fades in.
    pub depths: Vec<SurfaceDraw>,
}

/// A voxel cube to fill again, and what is drawn into it.
pub(super) struct VoxelDraws {
    pub cube: usize,
    pub keep: Keep,
    /// The surfaces that are listed for later frames, and all others that are not restored.
    pub listed: Vec<SurfaceDraw>,
    pub others: Vec<SurfaceDraw>,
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
            prepass = self.build_surface_draws(frame, order, |material, state| {
                material
                    .prepass_pipeline
                    .as_ref()
                    .filter(|_| state.is_solid())
            });
        }
        let screen_shadows = self.screen_gi.is_active() && !frame.shadow_lights.is_empty();
        if screen_shadows && self.screen_shadows.is_none() {
            self.screen_shadows = Some(ScreenShadows::new(
                &self.device,
                &self.shader_dir,
                &mut self.caches,
                frame.lighting_members,
            )?);
        }
        let voxels = self.prepare_voxels(frame, order)?;
        let glass = (self.groups.iter())
            .map(|group| GlassDraws {
                far_sides: self.build_surface_draws(frame, &group.glass, |material, _| {
                    material.far_side_pipeline.as_ref()
                }),
                depths: self.build_surface_draws(frame, &group.glass, |material, state| {
                    let pipeline = material.depth_pipeline.as_ref();
                    pipeline
                        .filter(|_| material.is_plain(&state.uniforms))
                        .map(|(_, pipeline)| pipeline)
                }),
            })
            .collect();
        Ok(Ahead {
            shadows,
            prepass,
            depths: self.prepare_depths(frame, order)?,
            screen_shadows,
            voxels,
            glass,
        })
    }

    /// Surfaces that cover all of their triangles, on frames that spend much on shading them.
    fn prepare_depths(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Vec<SurfaceDraw>, String> {
        if !self.screen_gi.is_active() {
            return Ok(Vec::new());
        }
        for input in frame.draws.iter().filter(|input| input.depth_test) {
            let (Some(material), Some(state)) = (
                self.materials.get_mut(input.material_key),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            if !material.desc.ray_tracing && material.is_plain(&state.uniforms) {
                material.ensure_depth_pipeline(&self.device, &mut self.caches, self.samples)?;
            }
        }
        Ok(self.build_surface_draws(frame, order, |material, state| {
            let pipeline = material.depth_pipeline.as_ref();
            pipeline
                .filter(|_| state.is_solid() && material.is_plain(&state.uniforms))
                .map(|(_, pipeline)| pipeline)
        }))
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
            self.shadow_batches = self.build_surface_draws(frame, order, |material, state| {
                shadow_pipeline(material, &state.uniforms).filter(|_| state.is_solid())
            });
            self.tint_batches = self.build_surface_draws(frame, order, |material, state| {
                let casts = casts_tint(material, state);
                material.tint_pipeline.as_ref().filter(|_| casts)
            });
        }
        Ok(redrawn)
    }

    /// Get ready for what is drawn after the scene pass, and for the shadows of it.
    pub(super) fn prepare_glass(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Changes, String> {
        for &index in self.groups.iter().flat_map(|group| &group.glass) {
            if let Some(material) = self.materials.get_mut(frame.draws[index].material_key) {
                material.ensure_glass(
                    &self.device,
                    &self.shader_dir,
                    &mut self.caches,
                    &self.shadow_frame_layout,
                    &self.mobject_layout,
                )?;
                material.ensure_depth_pipeline(
                    &self.device,
                    &mut self.caches,
                    self.targets.samples,
                )?;
            }
        }
        if self.groups.is_empty() {
            self.glass.forget();
            self.glass_bind_group = None;
        } else {
            let new_views = self.glass.prepare(
                &self.device,
                &self.shader_dir,
                &mut self.caches,
                &self.targets,
                &self.brdf_table.sampler,
            )?;
            if new_views {
                self.glass_bind_group = None;
            }
        }

        let mut has_tints = false;
        if !frame.shadow_lights.is_empty() {
            for &index in order {
                let input = &frame.draws[index];
                let (Some(material), Some(state)) = (
                    self.materials.get_mut(input.material_key),
                    self.draws.get(&input.id),
                ) else {
                    continue;
                };
                if casts_tint(material, state) {
                    material.ensure_tint_pipeline(
                        &self.device,
                        &self.shader_dir,
                        &mut self.caches,
                        &self.shadow_frame_layout,
                        &self.mobject_layout,
                    )?;
                    has_tints |= material.tint_pipeline.is_some();
                }
            }
        }
        // It does not need the detail of the shadow map, whose size this would double
        let size = if has_tints {
            (self.shadow_size / 2).max(1)
        } else {
            1
        };
        if self.shadow_tints.size != size {
            self.shadow_tints = ShadowTints::new(&self.device, size);
            self.forget_shadows();
            self.rebind_frame();
        }
        Ok(replace(&mut self.has_tints, has_tints))
    }

    /// List the lamps that light surfaces directly. Only opaque surfaces of the plain shader
    /// count, since what others do to their emission is not known here.
    pub(super) fn find_lamps(&mut self, frame: &FrameInput, order: &[usize]) -> Changes {
        let had_lamps = self.voxels.lamps.count() > 0;
        let voxels = frame.voxels.as_ref().filter(|_| self.voxels.is_active());
        let range = voxels.map(VoxelInput::lamp_range);
        let sources = order.iter().filter_map(|&index| {
            let input = &frame.draws[index];
            let material = self.materials.get(input.material_key)?;
            let state = self.draws.get(&input.id)?;
            let is_lit = input.depth_test
                && state.surface_order.opaque()
                && !state.fixed_in_frame
                && material.is_plain(&state.uniforms);
            is_lit.then(|| LampSource {
                draw_id: input.id,
                data: &state.data,
                data_version: state.data_version,
                record_size: material.desc.record_size as usize,
                point_offset: material.point_offset.unwrap_or(usize::MAX),
                resolution: material.resolution(&state.uniforms),
                material: RtInstanceMaterial {
                    model: material.model(&state.uniforms),
                    ..material.rt_material(&state.uniforms)
                },
            })
        });
        self.voxels.lamps.update(&self.queue, range, sources);
        Changes::commands(had_lamps != (self.voxels.lamps.count() > 0))
    }

    /// The cubes are kept like a shadow map. Their light changes with the shadows too.
    fn prepare_voxels(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Vec<VoxelDraws>, String> {
        let Some(input) = frame.voxels.as_ref().filter(|_| self.voxels.is_active()) else {
            return Ok(Default::default());
        };
        self.voxels.bind_cones(
            &self.device,
            &self.shader_dir,
            &mut self.caches,
            &self.frame_buffer,
            &self.screen_gi,
            &self.environment.view,
        )?;
        self.ensure_voxel_pipelines(frame)?;
        let (surfaces, reads_time) = self.voxel_signature(frame, order);
        let hashes = self.voxel_draws(frame, order, input.cubes[0].frame_uniforms);
        let sky = self.environment.signature();
        let cubes = self.voxels.cubes_to_fill(
            &self.device,
            &self.queue,
            input,
            surfaces,
            sky,
            reads_time,
            &hashes,
        );
        if cubes.is_empty() {
            return Ok(Default::default());
        }
        let nearest = array_view(&self.shadow_nearest);
        self.voxels.bind_light(
            &self.device,
            &self.shadow_samplers,
            &self.shadow_view,
            &nearest,
            &self.lighting_buffer,
            &self.environment.view,
        );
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
                        &self.shadow_tints,
                        None,
                    )
                })
                .collect();
        }
        let draws = (cubes.into_iter())
            .map(|(cube, keep)| {
                let (kept, others): (Vec<usize>, Vec<usize>) = (order.iter())
                    .partition(|&&index| self.voxels.is_kept(cube, keep, frame.draws[index].id));
                let build = |part: &[usize]| {
                    self.build_surface_draws(frame, part, |material, state| {
                        // Glass lets light pass, unless it is a lamp itself
                        let is_there = state.surface_order.opaque()
                            && (state.is_solid() || material.glows(&state.uniforms));
                        material.voxel_pipeline.as_ref().filter(|_| is_there)
                    })
                };
                let listed = if keep == Keep::List {
                    build(&kept)
                } else {
                    Vec::new()
                };
                VoxelDraws {
                    cube,
                    keep,
                    listed,
                    others: build(&others),
                }
            })
            .collect();
        Ok(draws)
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
        self.voxels.lamps.hash_all(&mut hasher);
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
            reads_time |= material.voxel_reads.include(&TIME);
        }
        (hasher.finish(), reads_time)
    }

    /// The surfaces that are drawn into voxels, each with a hash of all that decides what it
    /// leaves there. There is none for those that read more of a frame than its uniforms.
    fn voxel_draws(
        &self,
        frame: &FrameInput,
        order: &[usize],
        frame_uniforms: &[u8],
    ) -> Vec<(u64, Option<u64>)> {
        use std::hash::{Hash, Hasher};
        let mut draws = Vec::new();
        for &index in order {
            let input = &frame.draws[index];
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get(&input.id),
            ) else {
                continue;
            };
            if !input.depth_test || material.voxel_pipeline.is_none() {
                continue;
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            input.data_version.hash(&mut hasher);
            input.uniform_version.hash(&mut hasher);
            input.material_key.hash(&mut hasher);
            for texture in &input.textures {
                (texture.key, texture.version).hash(&mut hasher);
            }
            let is_pbr = material.is_pbr(&state.uniforms);
            let reads = &material.voxel_reads;
            let is_all = reads.hash(frame_uniforms, is_pbr, &mut hasher)
                & self.voxels.lamps.hash_of(input.id, &mut hasher);
            draws.push((input.id, is_all.then(|| hasher.finish())));
        }
        draws
    }

    /// List what a pass besides that of the scene draws: every depth-tested,
    /// non-fixed-in-frame surface which `pipeline` has one for, with no sorting (depth
    /// order does not matter).
    fn build_surface_draws(
        &self,
        frame: &FrameInput,
        order: &[usize],
        pipeline: impl for<'a> Fn(&'a Material, &DrawState) -> Option<&'a RenderPipeline>,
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
            let Some(pipeline) = pipeline(material, state).cloned() else {
                continue;
            };
            let record_size = material.desc.record_size as usize;
            if record_size == 0 {
                continue;
            }
            let records = state.data.len() / record_size;
            if records == 0 {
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
                lamps: self.voxels.lamps.slice_of(input.id),
            });
        }
        draws
    }
}

/// Whether a surface was not told to cast no shadow.
fn casts_shadow(material: &Material, uniforms: &[u8]) -> bool {
    material
        .uniform_layout
        .field("pbr_light_options")
        // The second component is cast_shadows
        .and_then(|field| uniforms.get(field.offset + 4..field.offset + 8))
        .is_none_or(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()) > 0.5)
}

/// What a solid surface casts its shadow with, if it does.
fn shadow_pipeline<'a>(material: &'a Material, uniforms: &[u8]) -> Option<&'a RenderPipeline> {
    let pipeline = material.shadow_pipeline_for(uniforms);
    pipeline.filter(|_| casts_shadow(material, uniforms))
}

/// Whether a surface colors the light that passes through it.
fn casts_tint(material: &Material, state: &DrawState) -> bool {
    state.see_through != SeeThrough::No && casts_shadow(material, &state.uniforms)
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
