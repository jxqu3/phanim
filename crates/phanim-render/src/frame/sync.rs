//! Copies what changed of the drawings, sorts them, and claims their uniforms.

use crate::frame::{Changes, DrawState, SeeThrough};
use crate::material::DrawingKind;
use crate::renderer::{BufferKey, DrawInput, FrameInput, Renderer};
use crate::surface::order_surface;
use crate::temporal::DrawHistory;

impl Renderer {
    /// Bring `DrawState` up to date. Returns the inputs of the frame in the order they are
    /// drawn, as indices.
    pub(super) fn sync_draws(
        &mut self,
        frame: &FrameInput,
    ) -> Result<(Vec<usize>, Changes), String> {
        let mut changes = self.copy_inputs(frame);
        let mut order = draw_order(&frame.draws);
        changes |= self.place_see_through(frame, &mut order);
        let ordered_ids: Vec<u64> = order.iter().map(|&i| frame.draws[i].id).collect();
        changes |= Changes::both(ordered_ids != self.ordered_ids);
        self.ordered_ids = ordered_ids;
        for buffer in self.shared_buffers.values_mut() {
            buffer.reset();
        }
        let only_screen = (frame.screen_gi.as_ref()).is_some_and(|input| input.only_screen);
        for &index in &order {
            changes |= self.settle_draw(&frame.draws[index], only_screen, frame.reflections)?;
        }
        Ok((order, changes))
    }

    /// Update cached arrays for active drawings.
    fn copy_inputs(&mut self, frame: &FrameInput) -> Changes {
        let mut changes = Changes::default();
        for input in &frame.draws {
            let drawn_before = self.draws.contains_key(&input.id);
            let state = self
                .draws
                .entry(input.id)
                .or_insert_with(|| DrawState::new(input));
            let material_changed = state.material_key != input.material_key;
            if material_changed {
                state.material_key.clear();
                state.material_key.push_str(input.material_key);
            }
            // A new material means new pipelines, which a cached render bundle
            // cannot pick up.
            changes |= Changes::both(material_changed);
            state.sort_to_camera = input.sort_to_camera;
            state.history = if drawn_before && !material_changed {
                DrawHistory::Still
            } else {
                DrawHistory::None
            };
            let material = self.materials.get(input.material_key);
            let styled = material.is_some_and(|material| material.styled_vertices);
            if let Some(material) = material {
                state.previous_model = material.model(&state.uniforms);
            }
            if let Some(bytes) = input.uniforms
                && (state.uniform_version != input.uniform_version
                    || state.uniforms.len() != bytes.len())
            {
                state.uniform_version = input.uniform_version;
                // A style's parameters are uniforms, and so is a grid's shape.
                if styled
                    || material.is_some_and(|material| {
                        material.resolution(bytes) != material.resolution(&state.uniforms)
                    })
                {
                    state.history = DrawHistory::None;
                }
                state.uniforms.clear();
                state.uniforms.extend_from_slice(bytes);
            }
            if let Some(bytes) = input.data
                && (state.data_version != input.data_version || state.data.len() != bytes.len())
            {
                state.data_version = input.data_version;
                if self.temporal.is_some() {
                    std::mem::swap(&mut state.data, &mut state.previous_data);
                    if styled || state.previous_data.len() != bytes.len() {
                        state.history = DrawHistory::None;
                    } else if state.history == DrawHistory::Still {
                        state.history = DrawHistory::Moved;
                    }
                }
                state.data.clear();
                state.data.extend_from_slice(bytes);
            }
            if state.history != DrawHistory::Moved {
                state.previous_data = Vec::new();
            }
        }
        changes
    }

    /// Claim the uniforms of a drawing, and note what else of it decides how it is drawn.
    fn settle_draw(
        &mut self,
        input: &DrawInput,
        only_screen: bool,
        reflections: bool,
    ) -> Result<Changes, String> {
        let material_key = input.material_key;
        let Some(material) = self.materials.get(material_key) else {
            return Err(format!("material '{material_key}' is not registered"));
        };
        let uniform_size = material.desc.uniform_size as usize;
        let held = self.draws.get(&input.id).map_or(0, |s| s.uniforms.len());
        if held != uniform_size {
            return Err(format!(
                "drawing {} uniforms are {held} bytes, material expects {uniform_size}",
                input.id,
            ));
        }
        let key = BufferKey::Uniform(uniform_size as u32);
        self.ensure_buffer(key)?;

        let material = &self.materials[material_key];
        let state = self.draws.get_mut(&input.id).unwrap();
        let buffer = self.shared_buffers.get_mut(&key).unwrap();
        let version_changed = state.uniform_version != state.uniform_version_seen;
        state.uniform_version_seen = state.uniform_version;
        let (offset, rebind) = buffer.claim(&self.device, uniform_size as u64);
        let moved = offset != state.uniform_offset;
        if version_changed || moved {
            buffer.put(offset, &state.uniforms, 0, 0);
        }
        state.uniform_offset = offset;
        let mut changes = Changes::grouping(version_changed);
        changes |= Changes::commands(rebind);
        changes |= Changes::both(moved);

        changes |= replace(&mut state.depth_test, input.depth_test);
        // It decides whether depth is written
        let fixed_in_frame = state.is_fixed_in_frame(material);
        changes |= replace(&mut state.fixed_in_frame, fixed_in_frame);
        match material.desc.kind {
            DrawingKind::Surface => {
                let (ordered, count) = order_surface(
                    &self.device,
                    &self.queue,
                    material,
                    &state.data,
                    state.data_version,
                    &state.uniforms,
                    state.sort_to_camera || state.see_through == SeeThrough::Blends,
                    camera_position(&self.frame_uniforms),
                    &mut state.surface_order,
                );
                changes |= replace(&mut state.ordered, ordered);
                changes |= replace(&mut state.order_count, count);
                let in_prepass = input.depth_test && state.is_solid();
                let traces = self.voxels.is_active() && material.desc.gi_mask && !in_prepass;
                changes |= replace(&mut state.traces_voxels, traces);
                let reads = only_screen && in_prepass && !fixed_in_frame && material.has_prepass();
                changes |= replace(&mut state.only_screen, reads);
                let blocks = reflections && in_prepass && !fixed_in_frame;
                changes |= replace(&mut state.blocks_reflections, blocks);
                let reflects = blocks && material.desc.gi_mask;
                changes |= replace(&mut state.reflects_later, reflects);
            }
            DrawingKind::Vector => {
                changes |= replace(&mut state.stroke_behind, input.stroke_behind);
                changes |= replace(&mut state.fill_group, input.fill_group);
                let has_fill = material.has_fill(&state.uniforms);
                changes |= replace(&mut state.has_fill, has_fill);
            }
            DrawingKind::Generic => {}
        }
        Ok(changes)
    }
}

/// Set what decides both how a draw merges and how it is drawn.
pub(super) fn replace<T: PartialEq>(known: &mut T, new: T) -> Changes {
    let changes = Changes::both(*known != new);
    *known = new;
    changes
}

/// Stable order by z_index (only sorting when the input is not ascending).
fn draw_order(draws: &[DrawInput]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..draws.len()).collect();
    let mut ascending = true;
    let mut prev_z = f64::NEG_INFINITY;
    for input in draws {
        if input.z_index < prev_z {
            ascending = false;
        }
        prev_z = input.z_index;
    }
    if !ascending {
        order.sort_by(|&a, &b| {
            draws[a]
                .z_index
                .partial_cmp(&draws[b].z_index)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    order
}

fn camera_position(frame_uniforms: &[u8]) -> [f32; 3] {
    if frame_uniforms.len() < 92 {
        return [0.0; 3];
    }
    let read =
        |offset: usize| f32::from_le_bytes(frame_uniforms[offset..offset + 4].try_into().unwrap());
    [read(80), read(84), read(88)]
}
