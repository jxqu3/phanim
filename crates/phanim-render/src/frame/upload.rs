//! Claims and writes the records of each run, and uploads the shared buffers.

use std::collections::HashMap;

use crate::frame::{Changes, DrawState};
use crate::renderer::{BufferKey, FrameInput, Renderer};

impl Renderer {
    pub(super) fn upload_records(
        &mut self,
        frame: &FrameInput,
        order: &[usize],
    ) -> Result<Changes, String> {
        let mut changes = Changes::default();
        let mut members = Vec::new();
        for index in 0..self.runs.len() {
            let run = &self.runs[index];
            members.clear();
            members.extend(run.iter().map(|&member| self.ordered_ids[member]));
            let leader_input = &frame.draws[order[run[0]]];
            let Some(material) = self.materials.get(leader_input.material_key) else {
                return Err("leader material missing".to_string());
            };
            let record_size = material.desc.record_size as usize;
            let between = material.desc.records_between as usize;
            if record_size == 0 {
                continue;
            }
            let key = BufferKey::Data(record_size as u32);
            self.ensure_buffer(key)?;
            let buffer = self
                .shared_buffers
                .get_mut(&key)
                .ok_or_else(|| "data buffer missing".to_string())?;
            let records = count_records(&self.draws, &members, record_size, between);
            let (offset, rebind) = buffer.claim(&self.device, (records * record_size) as u64);
            changes |= Changes::commands(rebind);
            changes |= place_run(
                &mut self.draws,
                &members,
                Placement { offset, records },
                record_size,
                between,
                |at, data, repeats| buffer.put(at, data, record_size, repeats),
            );
        }
        for buffer in self.shared_buffers.values_mut() {
            changes |= Changes::commands(buffer.upload(&self.queue, &self.device));
        }
        Ok(changes)
    }
}

/// Where the records of a run are in their buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Placement {
    offset: u64,
    records: usize,
}

/// The records of a run, with those that keep its members apart.
fn count_records(
    draws: &HashMap<u64, DrawState>,
    members: &[u64],
    record_size: usize,
    between: usize,
) -> usize {
    let own: usize = members
        .iter()
        .filter_map(|id| draws.get(id))
        .map(|state| state.data.len() / record_size)
        .sum();
    own + between * (members.len() - 1)
}

/// Write the members of a run which changed or are somewhere else now, with
/// `put(offset, records, how often to repeat the last one)`. The commands of a run
/// hold its place, which the first member keeps.
fn place_run(
    draws: &mut HashMap<u64, DrawState>,
    members: &[u64],
    place: Placement,
    record_size: usize,
    between: usize,
    mut put: impl FnMut(u64, &[u8], usize),
) -> Changes {
    // Read before the loop, which writes the offset of the first member too
    let leader = &draws[&members[0]];
    let before = Placement {
        offset: leader.data_offset,
        records: leader.records,
    };
    let resized = before.records != place.records;
    let mut at = place.offset;
    for (position, id) in members.iter().enumerate() {
        let last = position + 1 == members.len();
        let repeats = if last { 0 } else { between };
        let state = draws.get_mut(id).unwrap();
        if state.data_version != state.data_version_seen
            || at != state.data_offset
            || repeats != state.data_repeats
            || resized
        {
            put(at, &state.data, repeats);
        }
        state.data_version_seen = state.data_version;
        state.data_offset = at;
        state.data_repeats = repeats;
        at += ((state.data.len() / record_size + between) * record_size) as u64;
    }
    draws.get_mut(&members[0]).unwrap().records = place.records;
    Changes::commands(before != place)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::DrawInput;

    const SIZE: usize = 4;

    fn state(id: u64, records: usize) -> (u64, DrawState) {
        let mut state = DrawState::new(&DrawInput {
            id,
            material_key: "",
            data: None,
            data_version: 1,
            uniforms: None,
            uniform_version: 1,
            depth_test: false,
            stroke_behind: false,
            fill_group: None,
            sort_to_camera: false,
            z_index: 0.0,
            texture_filter: "linear",
            texture_wrap: "",
            textures: Vec::new(),
            ray_tracing: false,
        });
        state.data = vec![id as u8; records * SIZE];
        (id, state)
    }

    /// Place a run, and return whether its commands changed and what was written.
    fn place(
        draws: &mut HashMap<u64, DrawState>,
        members: &[u64],
        offset: u64,
    ) -> (bool, Vec<(u64, u8, usize)>) {
        let records = count_records(draws, members, SIZE, 2);
        let mut written = Vec::new();
        let place = Placement { offset, records };
        let changes = place_run(draws, members, place, SIZE, 2, |at, data, repeats| {
            written.push((at, data[0], repeats));
        });
        assert!(!changes.grouping);
        (changes.commands, written)
    }

    #[test]
    fn a_merged_run_which_only_moves_changes_the_commands() {
        let mut draws = HashMap::from([state(1, 3), state(2, 5)]);
        let run = [1, 2];
        // The second starts after three records and the two between them
        assert_eq!(
            place(&mut draws, &run, 0),
            (true, vec![(0, 1, 2), (20, 2, 0)])
        );
        assert_eq!(draws[&1].records, 10);
        assert_eq!(place(&mut draws, &run, 0), (false, vec![]));
        assert_eq!(
            place(&mut draws, &run, 256),
            (true, vec![(256, 1, 2), (276, 2, 0)])
        );
    }

    #[test]
    fn new_data_is_written_without_changing_the_commands() {
        let mut draws = HashMap::from([state(1, 3), state(2, 5)]);
        let _ = place(&mut draws, &[1, 2], 0);
        draws.get_mut(&2).unwrap().data_version = 2;
        assert_eq!(place(&mut draws, &[1, 2], 0), (false, vec![(20, 2, 0)]));
        draws.insert(2, state(2, 6).1);
        assert!(place(&mut draws, &[1, 2], 0).0);
    }
}
