//! Merges neighbours that one draw can cover into runs.

use std::collections::HashMap;

use crate::frame::Changes;
use crate::material::DrawingKind;
use crate::renderer::{BufferKey, FrameInput, Renderer};
use crate::shared_buffer::SharedBuffer;

impl Renderer {
    /// Group runs when needed. A run merges neighbours only while their uniforms
    /// repeat, so the comparison is refreshed before every rebuild of the runs.
    pub(super) fn group_runs(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
        changes: Changes,
    ) -> Result<Changes, String> {
        if !(changes.grouping || self.bundling.stale) {
            return Ok(Changes::default());
        }
        self.update_repeats(frame, order)?;
        self.group_draws(frame, order)?;
        let lengths: Vec<usize> = self.runs.iter().map(Vec::len).collect();
        let regrouped = Changes::commands(lengths != self.run_lengths);
        self.run_lengths = lengths;
        Ok(regrouped)
    }

    /// Whether each draw's uniform block is shared with its neighbour in the buffer,
    /// which is what lets a run draw several records with one uniform offset.
    fn update_repeats(&mut self, frame: &FrameInput, order: &[usize]) -> Result<(), String> {
        let mut matching: HashMap<u32, Vec<bool>> = HashMap::new();
        let mut repeats_updates: Vec<(u64, bool)> = Vec::with_capacity(order.len());
        for &index in order {
            let input = &frame.draws[index];
            let uniform_size = self
                .materials
                .get(input.material_key)
                .map(|m| m.desc.uniform_size)
                .ok_or_else(|| format!("material '{}' is not registered", input.material_key))?;
            let claims = matching.entry(uniform_size).or_insert_with(|| {
                self.shared_buffers
                    .get(&BufferKey::Uniform(uniform_size))
                    .map(SharedBuffer::matching_claims)
                    .unwrap_or_default()
            });
            let state = self.draws.get(&input.id).unwrap();
            let buffer = self
                .shared_buffers
                .get(&BufferKey::Uniform(uniform_size))
                .unwrap();
            let window = buffer.window.max(1);
            let claim_index = (state.uniform_offset / window) as usize;
            let repeats = claims.get(claim_index).copied().unwrap_or(false);
            repeats_updates.push((input.id, repeats));
        }
        for (id, repeats) in repeats_updates {
            if let Some(state) = self.draws.get_mut(&id) {
                state.repeats_uniforms = repeats;
            }
        }
        Ok(())
    }

    fn group_draws(&mut self, frame: &FrameInput, order: &[usize]) -> Result<(), String> {
        let count = self.ordered_ids.len();
        if !frame.together {
            self.runs = (0..count).map(|index| vec![index]).collect();
            return Ok(());
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut current: Vec<usize> = Vec::new();
        for index in 0..count {
            if current.is_empty() {
                current.push(index);
                continue;
            }
            let prev_index = *current.last().unwrap();
            if self.can_follow(prev_index, index, frame, order)? {
                current.push(index);
            } else {
                runs.push(std::mem::take(&mut current));
                current.push(index);
            }
        }
        if !current.is_empty() {
            runs.push(current);
        }
        self.runs = runs;
        Ok(())
    }

    fn can_follow(
        &self,
        previous_index: usize,
        current_index: usize,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<bool, String> {
        let prev_id = self.ordered_ids[previous_index];
        let curr_id = self.ordered_ids[current_index];
        let prev = self
            .draws
            .get(&prev_id)
            .ok_or_else(|| "previous draw state missing".to_string())?;
        let curr = self
            .draws
            .get(&curr_id)
            .ok_or_else(|| "current draw state missing".to_string())?;
        let prev_input = &frame.draws[order[previous_index]];
        let curr_input = &frame.draws[order[current_index]];
        let curr_material = self
            .materials
            .get(curr_input.material_key)
            .ok_or_else(|| "current material missing".to_string())?;
        if !curr_material.desc.merges
            || prev_input.material_key != curr_input.material_key
            || !curr.repeats_uniforms
            || curr.depth_test != prev.depth_test
            || curr.stage != prev.stage
        {
            return Ok(false);
        }
        if curr_material.desc.kind == DrawingKind::Vector {
            if curr.stroke_behind != prev.stroke_behind {
                return Ok(false);
            }
            if curr.has_fill || prev.has_fill {
                return Ok(curr.fill_group.is_some() && curr.fill_group == prev.fill_group);
            }
        }
        Ok(true)
    }
}
