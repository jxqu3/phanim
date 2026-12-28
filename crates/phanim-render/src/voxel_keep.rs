//! Which surfaces stay as they are, so that they need not be drawn into the voxels again.
//!
//! The sums of those are listed once for each cube, and put back in later frames, see
//! `list_kept` in `voxels.wgsl`. Sums are whole numbers, so it makes no difference which part
//! of them comes from a list. That is what allows deciding by what earlier frames had, and
//! waiting for the GPU to tell whether a list was long enough.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, MapMode};

use crate::pipeline::FRAME_UNIFORM_SIZE;

/// A surface that starts to stand still joins the list after so many frames, since all of it
/// is made again for that.
const JOINS_AFTER: u32 = 30;
/// The shares of all voxels that a list has room for at first and at most.
const FIRST_ROOM: u32 = 32;
const MOST_ROOM: u32 = 4;

/// The group and binding of what `frame_uniforms.wgsl` declares, and of a table in `pbr.wgsl`
/// that never changes.
const FRAME_BINDING: (u32, u32) = (0, 0);
const TABLE_BINDING: (u32, u32) = (0, 3);
/// These only light a surface without PBR.
const LEGACY_CALLERS: [&str; 2] = ["surface_vertex_color", "finalize_color"];
const LEGACY_LIGHT: &str = "add_light";

/// What the voxel shader of a material reads of the frame, besides what belongs to a mobject.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameReads {
    /// Bytes of the frame uniforms, for a PBR surface and for any other.
    pbr: Vec<Range<usize>>,
    legacy: Vec<Range<usize>>,
    /// Whether it reads textures or uniforms that nothing here keeps track of.
    more: bool,
}

impl FrameReads {
    /// Of a valid module. Code that no entry point calls does not count.
    pub fn of(source: &str) -> Result<Self, String> {
        let module = naga::front::wgsl::parse_str(source).map_err(|e| e.to_string())?;
        let (legacy, more) = Self::reached(&module, true);
        let (pbr, _) = Self::reached(&module, false);
        Ok(Self { pbr, legacy, more })
    }

    fn reached(module: &naga::Module, legacy: bool) -> (Vec<Range<usize>>, bool) {
        let mut waiting: Vec<&naga::Function> =
            module.entry_points.iter().map(|e| &e.function).collect();
        let (mut seen, mut members, mut more) = (HashSet::new(), HashSet::new(), false);
        while let Some(function) = waiting.pop() {
            for (_, expression) in function.expressions.iter() {
                more |= Self::note(module, function, expression, &mut members);
            }
            let is_caller =
                (function.name.as_deref()).is_some_and(|name| LEGACY_CALLERS.contains(&name));
            let mut called = Vec::new();
            find_calls(&function.body, &mut called);
            for handle in called {
                let callee = &module.functions[handle];
                let is_light = callee.name.as_deref() == Some(LEGACY_LIGHT);
                if (legacy || !(is_caller && is_light)) && seen.insert(handle) {
                    waiting.push(callee);
                }
            }
        }
        let mut members: Vec<(usize, usize)> = members.into_iter().collect();
        members.sort_unstable();
        (members.into_iter().map(|(a, b)| a..b).collect(), more)
    }

    /// Add what an expression reads. Returns whether it is something else of the frame.
    fn note(
        module: &naga::Module,
        function: &naga::Function,
        expression: &naga::Expression,
        members: &mut HashSet<(usize, usize)>,
    ) -> bool {
        use naga::{Expression, TypeInner};
        let global = |handle: naga::Handle<Expression>| match function.expressions[handle] {
            Expression::GlobalVariable(global) => {
                let global = &module.global_variables[global];
                let binding = global.binding.as_ref()?;
                Some(((binding.group, binding.binding), global.ty))
            }
            _ => None,
        };
        match *expression {
            Expression::AccessIndex { base, index } => {
                let Some((FRAME_BINDING, ty)) = global(base) else {
                    return false;
                };
                if let TypeInner::Struct {
                    members: fields,
                    span,
                } = &module.types[ty].inner
                {
                    let at = |i: usize| fields.get(i).map_or(*span, |field| field.offset) as usize;
                    members.insert((at(index as usize), at(index as usize + 1)));
                }
                false
            }
            // All of it at once
            Expression::Load { pointer } => {
                if let Some((FRAME_BINDING, _)) = global(pointer) {
                    members.insert((0, FRAME_UNIFORM_SIZE));
                }
                false
            }
            Expression::GlobalVariable(handle) => {
                let variable = &module.global_variables[handle];
                let is_sampler =
                    matches!(module.types[variable.ty].inner, TypeInner::Sampler { .. });
                variable.binding.as_ref().is_some_and(|binding| {
                    let binding = (binding.group, binding.binding);
                    binding.0 == 0
                        && ![FRAME_BINDING, TABLE_BINDING].contains(&binding)
                        && !is_sampler
                })
            }
            _ => false,
        }
    }

    /// Whether any surface may read these bytes.
    pub fn include(&self, bytes: &Range<usize>) -> bool {
        (self.legacy.iter()).any(|read| read.start < bytes.end && bytes.start < read.end)
    }

    /// Add what a surface reads of these uniforms to a hash. Returns whether that is all.
    pub fn hash(&self, uniforms: &[u8], is_pbr: bool, hasher: &mut impl Hasher) -> bool {
        for bytes in if is_pbr { &self.pbr } else { &self.legacy } {
            uniforms[bytes.clone()].hash(hasher);
        }
        !self.more
    }
}

fn find_calls(block: &naga::Block, found: &mut Vec<naga::Handle<naga::Function>>) {
    use naga::Statement;
    for statement in block {
        match statement {
            Statement::Call { function, .. } => found.push(*function),
            Statement::Block(block) => find_calls(block, found),
            Statement::If { accept, reject, .. } => {
                find_calls(accept, found);
                find_calls(reject, found);
            }
            Statement::Switch { cases, .. } => {
                cases.iter().for_each(|case| find_calls(&case.body, found));
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                find_calls(body, found);
                find_calls(continuing, found);
            }
            _ => {}
        }
    }
}

/// What to do about the list of a cube in this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Draw everything.
    Nothing,
    /// Draw what is still and list it, then draw the rest.
    List,
    /// Put the list back, and draw the rest.
    Restore,
}

/// How long the surfaces of the last frame have been the same.
#[derive(Default)]
pub struct StillDraws {
    /// By their id: a hash of all that decides what they leave in a voxel, and for how many
    /// frames it has been that.
    draws: HashMap<u64, (u64, u32)>,
    /// Whether the same ones were still in the frame before.
    steady: bool,
}

impl StillDraws {
    /// Take note of a frame. Draws without a hash count as moving.
    pub fn see(&mut self, draws: &[(u64, Option<u64>)]) {
        let before = std::mem::take(&mut self.draws);
        for &(id, hash) in draws {
            if let Some(hash) = hash {
                let frames = match before.get(&id) {
                    Some(&(old, frames)) if old == hash => frames.saturating_add(1),
                    _ => 0,
                };
                self.draws.insert(id, (hash, frames));
            }
        }
        let has_new = self.draws.values().any(|&(_, frames)| frames == 1);
        let has_lost = (before.iter()).any(|(id, &(_, frames))| frames > 0 && !self.is_still(*id));
        self.steady = !has_new && !has_lost;
    }

    pub fn is_still(&self, id: u64) -> bool {
        self.draws.get(&id).is_some_and(|&(_, frames)| frames > 0)
    }

    fn still(&self) -> HashMap<u64, u64> {
        (self.draws.iter())
            .filter(|(_, (_, frames))| *frames > 0)
            .map(|(&id, &(hash, _))| (id, hash))
            .collect()
    }

    /// Whether these have not changed since they were listed.
    fn hold(&self, members: &HashMap<u64, u64>) -> bool {
        (members.iter()).all(|(id, hash)| self.draws.get(id).is_some_and(|(now, _)| now == hash))
    }

    fn should_join(&self, members: &HashMap<u64, u64>) -> bool {
        (self.draws.iter())
            .any(|(id, &(_, frames))| frames >= JOINS_AFTER && !members.contains_key(id))
    }

    /// What to do with a list of these members, if there is one, and whether the GPU has told
    /// that it is complete. `stays` is whether the cube is where it was in the frame before.
    fn choose(&self, list: Option<(&HashMap<u64, u64>, bool)>, stays: bool) -> Keep {
        let can_list = self.steady && stays && self.draws.values().any(|&(_, frames)| frames > 0);
        match list {
            Some((_, false)) => Keep::Nothing,
            Some((members, true)) if !(can_list && self.should_join(members)) => Keep::Restore,
            _ if can_list => Keep::List,
            _ => Keep::Nothing,
        }
    }
}

enum Length {
    /// Not known yet. True once the buffer below can be read.
    Waiting(Buffer, Arc<AtomicBool>),
    Fits,
    /// No list of this cube is made while its surfaces and its place are the same.
    TooLong,
}

struct List {
    members: HashMap<u64, u64>,
    volume: Vec<u8>,
    length: Length,
}

/// The list of one cube.
pub struct KeptCube {
    /// The entries, and how many are for voxels and for the blocks that glow.
    pub entries: Buffer,
    pub size: Buffer,
    pub glows: Buffer,
    /// How many entries fit.
    pub room: u32,
    list: Option<List>,
    /// Where the cube was in the last frame.
    volume: Vec<u8>,
    stays: bool,
}

/// A list without entries, see `ListSize` in `voxels.wgsl`.
pub const EMPTY_LIST: [u8; 16] = [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];

/// The length of a list of voxels.
pub fn list_size_buffer(device: &Device, label: &str) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: EMPTY_LIST.len() as u64,
        usage: BufferUsages::STORAGE
            | BufferUsages::INDIRECT
            | BufferUsages::COPY_DST
            | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

fn entries_buffer(device: &Device, room: u32, entry_bytes: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("phanim kept voxels"),
        size: u64::from(room) * entry_bytes,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

impl KeptCube {
    pub fn new(device: &Device, count: u32, entry_bytes: u64) -> Self {
        let room = count.pow(3) / FIRST_ROOM;
        Self {
            entries: entries_buffer(device, room, entry_bytes),
            size: list_size_buffer(device, "phanim kept size"),
            glows: list_size_buffer(device, "phanim kept glow size"),
            room,
            list: None,
            volume: Vec::new(),
            stays: false,
        }
    }

    pub fn bytes(&self) -> u64 {
        self.entries.size()
    }

    pub fn forget(&mut self) {
        self.list = None;
    }

    /// Forget a list that no longer holds, and read how long a new one is. To be called in
    /// every frame, for a cube at this place. Returns whether there is another buffer.
    pub fn update(
        &mut self,
        device: &Device,
        still: &StillDraws,
        volume: &[u8],
        count: u32,
        entry_bytes: u64,
    ) -> bool {
        self.stays = self.volume == volume;
        self.volume = volume.to_vec();
        let holds = |list: &List| list.volume == volume && still.hold(&list.members);
        self.list = self.list.take().filter(holds);
        let Some(list) = &mut self.list else {
            return false;
        };
        let found = match &list.length {
            Length::Waiting(buffer, ready) if ready.load(Ordering::Acquire) => read_length(buffer),
            _ => return false,
        };
        if found.is_some_and(|found| found <= self.room) {
            list.length = Length::Fits;
            return false;
        }
        let most = count.pow(3) / MOST_ROOM;
        match found {
            Some(found) if found <= most => {
                self.list = None;
                self.room = (found + found / 4).min(most);
                self.entries = entries_buffer(device, self.room, entry_bytes);
                true
            }
            _ => {
                list.length = Length::TooLong;
                false
            }
        }
    }

    pub fn choose(&self, still: &StillDraws) -> Keep {
        let list =
            (self.list.as_ref()).map(|list| (&list.members, matches!(list.length, Length::Fits)));
        still.choose(list, self.stays)
    }

    /// Whether a surface is in the list, once `choose` said to restore it.
    pub fn has(&self, id: u64) -> bool {
        (self.list.as_ref()).is_some_and(|list| list.members.contains_key(&id))
    }

    /// Copy the length to where it can be read.
    pub fn encode_length(&self, device: &Device, encoder: &mut CommandEncoder) -> Buffer {
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("phanim kept length"),
            size: 2 * self.size.size(),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let size = self.size.size();
        encoder.copy_buffer_to_buffer(&self.size, 0, &buffer, 0, size);
        encoder.copy_buffer_to_buffer(&self.glows, 0, &buffer, size, size);
        buffer
    }

    /// Ask for the length, once what `encode_length` recorded was submitted.
    pub fn submitted(&mut self, still: &StillDraws, buffer: Buffer) {
        let ready = Arc::new(AtomicBool::new(false));
        let sender = ready.clone();
        buffer.slice(..).map_async(MapMode::Read, move |result| {
            // Without an answer, everything is drawn
            sender.store(result.is_ok(), Ordering::Release);
        });
        self.list = Some(List {
            members: still.still(),
            volume: self.volume.clone(),
            length: Length::Waiting(buffer, ready),
        });
    }
}

fn read_length(buffer: &Buffer) -> Option<u32> {
    let bytes = buffer.slice(..).get_mapped_range().ok()?;
    // Both kinds share the room
    let length = |at: usize| Some(u32::from_le_bytes(bytes[at..at + 4].try_into().ok()?));
    length(12)?.checked_add(length(EMPTY_LIST.len() + 12)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "
        struct Frame { view: mat4x4f, light: vec3f, time: f32, rest: array<vec4f, 4> }
        struct Lighting { sky: vec4f }
        @group(0) @binding(0) var<uniform> frame: Frame;
        @group(0) @binding(3) var brdf_table: texture_2d<f32>;
        @group(0) @binding(5) var<uniform> lighting: Lighting;
        fn add_light() -> vec3f { return frame.light; }
        fn finalize_color() -> vec3f { return add_light(); }
        fn unused() -> f32 { return frame.time + lighting.sky.x; }
        fn table() -> f32 { return textureLoad(brdf_table, vec2i(0), 0).r; }
    ";

    fn reads(body: &str) -> FrameReads {
        let source = format!(
            "{HEAD}\n@fragment fn fs_main() -> @location(0) vec4f {{ var x = 0.0; {body}
             return vec4f(x); }}"
        );
        crate::shader::validate_wgsl(&source).unwrap();
        FrameReads::of(&source).unwrap()
    }

    #[test]
    fn only_what_a_surface_can_reach_counts_as_read() {
        assert_eq!(reads("x = table();"), FrameReads::default());
        let light = Vec::from([(64, 76)]);
        let bytes = |ranges: &[Range<usize>]| -> Vec<(usize, usize)> {
            ranges
                .iter()
                .map(|range| (range.start, range.end))
                .collect()
        };
        let lit = reads("if (x < 1.0) { x = finalize_color().x; }");
        assert_eq!(
            (bytes(&lit.pbr), bytes(&lit.legacy)),
            (vec![], light.clone())
        );
        assert!(!lit.more);
        // A shader that asks for this light itself gets it with PBR too
        assert_eq!(bytes(&reads("x = add_light().x;").pbr), light);
        let timed = reads("loop { x = unused(); break; }");
        assert!(timed.more && timed.include(&(76..80)) && !timed.include(&(64..76)));
        let all = reads("let all = frame; x = all.time;").pbr;
        assert_eq!(bytes(&all), [(0, FRAME_UNIFORM_SIZE)]);
    }

    /// Feed frames, each with the hashes of draws 1, 2 and so on.
    fn after(frames: &[&[u64]]) -> StillDraws {
        let mut still = StillDraws::default();
        for hashes in frames {
            let draws: Vec<_> = (1..).zip(hashes.iter().map(|&hash| Some(hash))).collect();
            still.see(&draws);
        }
        still
    }

    #[test]
    fn a_list_is_made_once_the_same_surfaces_stay_still() {
        let choose = |frames: &[&[u64]]| after(frames).choose(None, true);
        assert_eq!(choose(&[&[5, 1]]), Keep::Nothing);
        assert_eq!(choose(&[&[5, 1], &[5, 2]]), Keep::Nothing);
        assert_eq!(choose(&[&[5, 1], &[5, 2], &[5, 3]]), Keep::List);
        // The second one stops, then the first one starts
        assert_eq!(choose(&[&[5, 1], &[5, 2], &[5, 2]]), Keep::Nothing);
        assert_eq!(choose(&[&[5, 1], &[5, 1], &[5, 1], &[6, 1]]), Keep::Nothing);
        assert_eq!(choose(&[&[1], &[2], &[3]]), Keep::Nothing);
        let still = after(&[&[5, 1], &[5, 2], &[5, 3]]);
        assert_eq!(still.choose(None, false), Keep::Nothing);
    }

    #[test]
    fn a_list_is_used_until_a_member_changes_or_another_joins() {
        let members = after(&[&[5, 1], &[5, 2]]).still();
        assert_eq!(members, HashMap::from([(1, 5)]));
        let mut still = after(&[&[5, 1], &[5, 2], &[5, 3]]);
        assert!(still.hold(&members));
        assert_eq!(still.choose(Some((&members, true)), true), Keep::Restore);
        assert_eq!(still.choose(Some((&members, false)), true), Keep::Nothing);
        for _ in 0..JOINS_AFTER {
            assert_eq!(still.choose(Some((&members, true)), true), Keep::Restore);
            still.see(&[(1, Some(5)), (2, Some(3))]);
        }
        assert_eq!(still.choose(Some((&members, true)), true), Keep::List);
        still.see(&[(1, None), (2, Some(3))]);
        assert!(!still.hold(&members));
        still.see(&[(2, Some(3))]);
        assert!(!still.hold(&members));
    }
}
