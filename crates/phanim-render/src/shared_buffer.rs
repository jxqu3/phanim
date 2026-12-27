//! Shared GPU buffers packed per frame with dynamic offsets.

use std::num::NonZeroU64;
use std::ops::Range;

use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindingResource, Buffer,
    BufferBinding, BufferUsages, Device, Queue,
};

/// Changes closer together than this are uploaded as one, since each write has a cost of its own.
const MERGE_GAP: usize = 64 * 1024;

/// Add a stretch to a sorted list, merged with those it touches or nearly touches.
fn mark_dirty(ranges: &mut Vec<Range<usize>>, mut added: Range<usize>) {
    if added.is_empty() {
        return;
    }
    let first = ranges.partition_point(|range| range.end + MERGE_GAP < added.start);
    let last = ranges.partition_point(|range| range.start <= added.end + MERGE_GAP);
    if first < last {
        added.start = added.start.min(ranges[first].start);
        added.end = added.end.max(ranges[last - 1].end);
    }
    ranges.splice(first..last, [added]);
}

pub struct SharedBuffer {
    pub layout: BindGroupLayout,
    pub usage: BufferUsages,
    pub alignment: u64,
    pub window: u64,
    pub widest: u64,
    pub first_capacity: u64,
    pub used: u64,
    pub capacity: u64,
    pub blocks: Vec<u8>,
    pub buffer: Option<Buffer>,
    pub bind_group: Option<BindGroup>,
    /// Stretches of `blocks` which the GPU does not have yet, sorted and apart.
    dirty: Vec<Range<usize>>,
    pub generation: u64,
    window_changed_since_last_bind: bool,
}

impl SharedBuffer {
    pub fn new(
        layout: BindGroupLayout,
        usage: BufferUsages,
        alignment: u64,
        first_capacity: u64,
    ) -> Self {
        Self {
            layout,
            usage: usage | BufferUsages::COPY_DST,
            alignment,
            window: alignment.max(1),
            widest: 0,
            first_capacity: first_capacity.max(1),
            used: 0,
            capacity: 0,
            blocks: Vec::new(),
            buffer: None,
            bind_group: None,
            dirty: Vec::new(),
            generation: 0,
            window_changed_since_last_bind: false,
        }
    }

    pub fn reset(&mut self) {
        self.used = 0;
        self.widest = 0;
    }

    fn make_bindings(&mut self, device: &Device) -> bool {
        let Some(buffer) = self.buffer.as_ref() else {
            return false;
        };
        let size = NonZeroU64::new(self.window.max(1));
        let bind_group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("phanim shared buffer"),
            layout: &self.layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer(BufferBinding {
                    buffer,
                    offset: 0,
                    size,
                }),
            }],
        });
        let changed = self.bind_group.is_none() || self.window_changed_since_last_bind;
        self.bind_group = Some(bind_group);
        self.window_changed_since_last_bind = false;
        changed
    }

    /// Claim a stretch of this frame. Returns the offset and whether bind groups changed.
    pub fn claim(&mut self, device: &Device, nbytes: u64) -> (u64, bool) {
        let alignment = self.alignment.max(1);
        let remainder = nbytes % alignment;
        let stretch = nbytes
            + if remainder == 0 {
                0
            } else {
                alignment - remainder
            };
        let offset = self.used;
        self.used += stretch;
        if stretch > self.widest {
            self.widest = stretch;
        }
        let mut wider = false;
        if stretch > self.window {
            self.window = stretch;
            wider = true;
            self.window_changed_since_last_bind = true;
        }
        let needed = self.used + self.window;
        let grew = self.grow_to(device, needed);
        if grew {
            self.window_changed_since_last_bind = true;
        }
        let rebind = grew || wider;
        (offset, rebind)
    }

    fn grow_to(&mut self, device: &Device, needed: u64) -> bool {
        let mut capacity = self.capacity.max(self.first_capacity);
        while capacity < needed {
            capacity = capacity.saturating_mul(2);
        }
        if capacity == self.capacity {
            return false;
        }
        let mut blocks = vec![0u8; capacity as usize];
        let copy_len = self.blocks.len().min(blocks.len());
        blocks[..copy_len].copy_from_slice(&self.blocks[..copy_len]);
        self.capacity = capacity;
        self.blocks = blocks;
        self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phanim shared buffer"),
            size: capacity,
            usage: self.usage,
            mapped_at_creation: false,
        }));
        // The new buffer is empty, so it needs everything
        let end = (self.used as usize).max(copy_len).min(capacity as usize);
        self.dirty.clear();
        mark_dirty(&mut self.dirty, 0..end);
        true
    }

    pub fn put(&mut self, offset: u64, source: &[u8], record_size: usize, repeats: usize) {
        let start = offset as usize;
        let end = start + source.len();
        if end > self.blocks.len() {
            return;
        }
        self.blocks[start..end].copy_from_slice(source);
        let mut written_end = end;
        if repeats > 0 && record_size > 0 && source.len() >= record_size {
            let last = &source[source.len() - record_size..];
            let mut at = end;
            for _ in 0..repeats {
                if at + record_size > self.blocks.len() {
                    break;
                }
                self.blocks[at..at + record_size].copy_from_slice(last);
                at += record_size;
            }
            written_end = at;
        }
        mark_dirty(&mut self.dirty, start..written_end);
    }

    pub fn upload(&mut self, queue: &Queue, device: &Device) -> bool {
        let mut rebind = false;
        if let Some(buffer) = self.buffer.as_ref() {
            for range in self.dirty.drain(..) {
                queue.write_buffer(buffer, range.start as u64, &self.blocks[range]);
            }
        }
        if self.widest != 0 {
            let window = self.widest.max(self.alignment.max(1));
            if window < self.window {
                self.window = window;
                self.window_changed_since_last_bind = true;
                rebind = true;
            }
        }
        if self.window_changed_since_last_bind || self.bind_group.is_none() {
            self.make_bindings(device);
            self.generation = self.generation.wrapping_add(1);
            rebind = true;
        }
        rebind
    }

    /// Change bytes after `upload`, for what is only known later in a frame.
    pub fn amend(&mut self, queue: &Queue, offset: u64, bytes: &[u8]) {
        let start = offset as usize;
        let (Some(buffer), Some(held)) = (
            self.buffer.as_ref(),
            self.blocks.get_mut(start..start + bytes.len()),
        ) else {
            return;
        };
        if held != bytes {
            held.copy_from_slice(bytes);
            queue.write_buffer(buffer, offset, bytes);
        }
    }

    pub fn matching_claims(&self) -> Vec<bool> {
        let window = self.window as usize;
        if window == 0 {
            return Vec::new();
        }
        let used = self.used as usize;
        let count = used / window;
        let mut same = vec![false; count];
        for (index, slot) in same.iter_mut().enumerate().skip(1) {
            let a = &self.blocks[(index - 1) * window..index * window];
            let b = &self.blocks[index * window..(index + 1) * window];
            *slot = a == b;
        }
        same
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_nearby_changes_are_uploaded_together() {
        const G: usize = MERGE_GAP;
        let mut ranges = Vec::new();
        // Out of order, and far apart
        for start in [10 * G, 0, 5 * G] {
            mark_dirty(&mut ranges, start..start + 16);
        }
        assert_eq!(ranges, [0..16, 5 * G..5 * G + 16, 10 * G..10 * G + 16]);
        // Nothing, one inside another, and a neighbor
        mark_dirty(&mut ranges, 3 * G..3 * G);
        mark_dirty(&mut ranges, 5 * G + 4..5 * G + 8);
        mark_dirty(&mut ranges, 16 + G..32 + G);
        assert_eq!(ranges, [0..32 + G, 5 * G..5 * G + 16, 10 * G..10 * G + 16]);
        // One which reaches over several
        mark_dirty(&mut ranges, 4 * G + 1..9 * G + 1);
        assert_eq!(ranges, [0..32 + G, 4 * G + 1..10 * G + 16]);
    }
}
