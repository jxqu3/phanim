//! Phase 6 engine-owned mobject storage and tree metadata.
//!
//! Each live `Mobject` maps to a handle in `MobjectStore`. The handle owns the
//! canonical `data` and `uniforms` byte buffers, their dtype descriptors and
//! versions, and the mobject's tree links (`submobjects`, `parents` and the
//! cached family order). Python exposes views over the same bytes rather than
//! keeping a second copy.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Hashes the ids given out by [`MobjectStore`]. They count up, so spreading
/// their bits is enough, and recording a frame looks up several per member.
#[derive(Clone, Copy, Default)]
pub struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.write_u64(u64::from(*byte));
        }
    }

    fn write_u64(&mut self, id: u64) {
        let spread = (self.0 ^ id).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = spread ^ (spread >> 32);
    }
}

pub type IdMap<T> = HashMap<u64, T, BuildHasherDefault<IdHasher>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Data = 0,
    Uniforms = 1,
}

impl Field {
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Data),
            1 => Some(Self::Uniforms),
            _ => None,
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    /// NumPy `resize` semantics: repeat/tile or truncate the old rows.
    Periodic,
    /// `resize_preserving_order`: pick `i * old_len // new_len`.
    PreserveOrder,
    /// Linear interpolation over f32 rows.
    Interpolate,
}

pub struct Buffer {
    bytes: Box<[u8]>,
    len: usize,
}

impl Buffer {
    fn new(len: usize) -> Self {
        let allocation = len.max(1);
        Self {
            bytes: vec![0u8; allocation].into_boxed_slice(),
            len,
        }
    }

    fn from_bytes(bytes: Vec<u8>) -> Self {
        let len = bytes.len();
        let mut boxed = bytes.into_boxed_slice();
        if boxed.is_empty() {
            boxed = vec![0u8; 1].into_boxed_slice();
        }
        Self { bytes: boxed, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[..self.len]
    }

    pub fn address(&self) -> usize {
        self.bytes.as_ptr() as usize
    }
}

#[derive(Clone, Debug, Default)]
pub struct FieldState {
    pub buffer_id: u64,
    pub itemsize: usize,
    pub dtype: String,
    pub version: u64,
}

#[derive(Debug, Default)]
pub struct Entry {
    fields: [FieldState; 2],
    children: Vec<u64>,
    parents: Vec<u64>,
    family: Option<Vec<u64>>,
    z_index: f64,
    is_static: bool,
}

pub struct MobjectStore {
    buffers: IdMap<Buffer>,
    entries: IdMap<Entry>,
    next_id: u64,
    tree_revision: u64,
}

impl Default for MobjectStore {
    fn default() -> Self {
        Self::new()
    }
}

impl MobjectStore {
    pub fn new() -> Self {
        Self {
            buffers: IdMap::default(),
            entries: IdMap::default(),
            next_id: 1,
            tree_revision: 0,
        }
    }

    pub fn tree_revision(&self) -> u64 {
        self.tree_revision
    }

    pub fn touch_tree(&mut self) {
        self.tree_revision = self.tree_revision.wrapping_add(1);
    }

    fn next(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn alloc_buffer(&mut self, len: usize, bytes: Option<&[u8]>) -> (u64, usize) {
        let buffer = match bytes {
            Some(data) => Buffer::from_bytes(data.to_vec()),
            None => Buffer::new(len),
        };
        let address = buffer.address();
        let id = self.next();
        self.buffers.insert(id, buffer);
        (id, address)
    }

    pub fn create_handle(&mut self) -> u64 {
        let id = self.next();
        self.entries.insert(id, Entry::default());
        id
    }

    pub fn handle_exists(&self, handle: u64) -> bool {
        self.entries.contains_key(&handle)
    }

    /// Drop a handle and detach it from its direct tree links.
    pub fn release_handle(&mut self, handle: u64) -> bool {
        let Some(removed) = self.entries.remove(&handle) else {
            return false;
        };
        let mut changed = Vec::new();
        for child in &removed.children {
            if let Some(entry) = self.entries.get_mut(child) {
                let before = entry.parents.len();
                entry.parents.retain(|parent| *parent != handle);
                if entry.parents.len() != before {
                    entry.family = None;
                    changed.push(*child);
                }
            }
        }
        for parent in &removed.parents {
            if let Some(entry) = self.entries.get_mut(parent) {
                let before = entry.children.len();
                entry.children.retain(|child| *child != handle);
                if entry.children.len() != before {
                    entry.family = None;
                    changed.push(*parent);
                }
            }
        }
        for id in changed {
            self.invalidate_ancestors(id);
        }
        self.touch_tree();
        true
    }

    /// Install a byte buffer for one of a handle's fields.
    pub fn attach_buffer(
        &mut self,
        handle: u64,
        field: Field,
        itemsize: usize,
        dtype: String,
        version: u64,
        bytes: Option<&[u8]>,
    ) -> Option<(u64, usize, usize)> {
        if !self.entries.contains_key(&handle) {
            return None;
        }
        let byte_len = bytes.map_or(0, <[u8]>::len);
        let len = byte_len / itemsize.max(1);
        let (buffer_id, address) = self.alloc_buffer(byte_len, bytes);
        let entry = self.entries.get_mut(&handle)?;
        entry.fields[field.index()] = FieldState {
            buffer_id,
            itemsize,
            dtype,
            version,
        };
        Some((buffer_id, address, len))
    }

    /// Replace a field's bytes with a freshly allocated buffer.
    pub fn replace_field_bytes(
        &mut self,
        handle: u64,
        field: Field,
        itemsize: usize,
        dtype: String,
        version: u64,
        bytes: &[u8],
    ) -> Option<(u64, usize)> {
        if !self.entries.contains_key(&handle) {
            return None;
        }
        let (buffer_id, address) = self.alloc_buffer(0, Some(bytes));
        let entry = self.entries.get_mut(&handle)?;
        let state = &mut entry.fields[field.index()];
        state.buffer_id = buffer_id;
        state.itemsize = itemsize;
        state.dtype = dtype;
        state.version = version;
        Some((buffer_id, address))
    }

    pub fn field_info(
        &self,
        handle: u64,
        field: Field,
    ) -> Option<(u64, usize, usize, String, u64)> {
        let entry = self.entries.get(&handle)?;
        let state = &entry.fields[field.index()];
        if state.buffer_id == 0 {
            return None;
        }
        let buffer = self.buffers.get(&state.buffer_id)?;
        let rows = buffer.len().checked_div(state.itemsize).unwrap_or(0);
        Some((
            state.buffer_id,
            rows,
            state.itemsize,
            state.dtype.clone(),
            state.version,
        ))
    }

    pub fn buffer_address(&self, buffer_id: u64) -> Option<usize> {
        self.buffers.get(&buffer_id).map(Buffer::address)
    }

    pub fn buffer_len(&self, buffer_id: u64) -> Option<usize> {
        self.buffers.get(&buffer_id).map(Buffer::len)
    }

    pub fn buffer_bytes(&self, buffer_id: u64) -> Option<&[u8]> {
        self.buffers.get(&buffer_id).map(Buffer::bytes)
    }

    pub fn field_bytes(&self, handle: u64, field: Field) -> Option<&[u8]> {
        let entry = self.entries.get(&handle)?;
        let state = &entry.fields[field.index()];
        if state.buffer_id == 0 {
            return None;
        }
        self.buffers.get(&state.buffer_id).map(Buffer::bytes)
    }

    /// The dtype and the bytes of a field.
    pub fn field_content(&self, handle: u64, field: Field) -> Option<(&str, &[u8])> {
        let state = &self.entries.get(&handle)?.fields[field.index()];
        let buffer = self.buffers.get(&state.buffer_id)?;
        Some((&state.dtype, buffer.bytes()))
    }

    pub fn field_bytes_mut(&mut self, handle: u64, field: Field) -> Option<&mut [u8]> {
        let state = self.entries.get(&handle)?.fields[field.index()].clone();
        if state.buffer_id == 0 {
            return None;
        }
        self.buffers
            .get_mut(&state.buffer_id)
            .map(Buffer::bytes_mut)
    }

    pub fn release_buffer(&mut self, buffer_id: u64) -> bool {
        self.buffers.remove(&buffer_id).is_some()
    }

    pub fn set_version(&mut self, handle: u64, field: Field, version: u64) -> bool {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return false;
        };
        entry.fields[field.index()].version = version;
        true
    }

    pub fn bump_version(&mut self, handle: u64, field: Field) -> Option<u64> {
        let entry = self.entries.get_mut(&handle)?;
        let state = &mut entry.fields[field.index()];
        state.version += 1;
        Some(state.version)
    }

    pub fn version(&self, handle: u64, field: Field) -> Option<u64> {
        self.entries
            .get(&handle)
            .map(|entry| entry.fields[field.index()].version)
    }

    /// Resize a field in Rust, retaining the old buffer until its Python view
    /// owner releases it. Returns the new buffer id, address, length and itemsize.
    pub fn resize_field(
        &mut self,
        handle: u64,
        field: Field,
        new_len: usize,
        mode: ResizeMode,
    ) -> Option<(u64, usize, usize, usize)> {
        let entry = self.entries.get(&handle)?;
        let state = &entry.fields[field.index()];
        let old = self.buffers.get(&state.buffer_id)?;
        let itemsize = state.itemsize;
        let old_bytes = old.bytes();
        let old_len = old_bytes.len().checked_div(itemsize).unwrap_or(0);
        let new_bytes = resize_bytes(old_bytes, old_len, itemsize, new_len, mode);
        let (buffer_id, address) = self.alloc_buffer(0, Some(&new_bytes));
        let entry = self.entries.get_mut(&handle)?;
        let state = &mut entry.fields[field.index()];
        state.buffer_id = buffer_id;
        Some((buffer_id, address, new_len, itemsize))
    }

    // Tree links -----------------------------------------------------------

    pub fn children(&self, handle: u64) -> Option<&[u64]> {
        self.entries
            .get(&handle)
            .map(|entry| entry.children.as_slice())
    }

    pub fn parents(&self, handle: u64) -> Option<&[u64]> {
        self.entries
            .get(&handle)
            .map(|entry| entry.parents.as_slice())
    }

    pub fn has_child(&self, parent: u64, child: u64) -> bool {
        self.entries
            .get(&parent)
            .is_some_and(|entry| entry.children.contains(&child))
    }

    pub fn has_parent(&self, child: u64, parent: u64) -> bool {
        self.entries
            .get(&child)
            .is_some_and(|entry| entry.parents.contains(&parent))
    }

    fn invalidate_family(&mut self, handle: u64) {
        if let Some(entry) = self.entries.get_mut(&handle) {
            entry.family = None;
        }
    }

    pub fn invalidate_ancestors(&mut self, handle: u64) {
        let mut stack = vec![handle];
        let mut seen = HashSet::new();
        while let Some(current) = stack.pop() {
            if !seen.insert(current) {
                continue;
            }
            self.invalidate_family(current);
            if let Some(parents) = self.entries.get(&current).map(|e| e.parents.clone()) {
                stack.extend(parents);
            }
        }
    }

    pub fn set_z_index(&mut self, handle: u64, z_index: f64) -> bool {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return false;
        };
        entry.z_index = z_index;
        true
    }

    pub fn set_static(&mut self, handle: u64, is_static: bool) -> bool {
        let Some(entry) = self.entries.get_mut(&handle) else {
            return false;
        };
        entry.is_static = is_static;
        true
    }

    /// Whether the user promised that the points will not change.
    pub fn is_static(&self, handle: u64) -> bool {
        self.entries
            .get(&handle)
            .is_some_and(|entry| entry.is_static)
    }

    pub fn z_index(&self, handle: u64) -> Option<f64> {
        self.entries.get(&handle).map(|entry| entry.z_index)
    }

    pub fn set_children(&mut self, parent: u64, children: Vec<u64>) -> bool {
        if !self.entries.contains_key(&parent) {
            return false;
        }
        // A handle is never its own child; a self-link would make the tree cyclic.
        let children: Vec<u64> = children
            .into_iter()
            .filter(|child| *child != parent)
            .collect();
        let old: Vec<u64> = self
            .entries
            .get(&parent)
            .map(|entry| entry.children.clone())
            .unwrap_or_default();
        let wanted: HashSet<u64> = children.iter().copied().collect();
        for child in &old {
            if !wanted.contains(child)
                && let Some(entry) = self.entries.get_mut(child)
            {
                entry.parents.retain(|candidate| *candidate != parent);
                entry.family = None;
            }
        }
        for child in &children {
            if let Some(entry) = self.entries.get_mut(child) {
                if !entry.parents.contains(&parent) {
                    entry.parents.push(parent);
                }
                entry.family = None;
            }
        }
        if let Some(entry) = self.entries.get_mut(&parent) {
            entry.children = children;
            entry.family = None;
        }
        self.invalidate_ancestors(parent);
        self.touch_tree();
        true
    }

    pub fn append_child(&mut self, parent: u64, child: u64) -> bool {
        if parent == child {
            return false;
        }
        if !self.entries.contains_key(&parent) || !self.entries.contains_key(&child) {
            return false;
        }
        if !self.has_parent(child, parent) {
            if let Some(entry) = self.entries.get_mut(&parent) {
                entry.children.push(child);
                entry.family = None;
            }
            if let Some(entry) = self.entries.get_mut(&child) {
                entry.parents.push(parent);
                entry.family = None;
            }
            self.invalidate_ancestors(parent);
            self.invalidate_ancestors(child);
        }
        self.touch_tree();
        true
    }

    pub fn insert_child(&mut self, parent: u64, index: usize, child: u64) -> bool {
        if parent == child {
            return false;
        }
        if !self.entries.contains_key(&parent) || !self.entries.contains_key(&child) {
            return false;
        }
        let Some(entry) = self.entries.get(&parent) else {
            return false;
        };
        let index = index.min(entry.children.len());
        if let Some(entry) = self.entries.get_mut(&parent) {
            entry.children.insert(index, child);
            entry.family = None;
        }
        if !self.has_parent(child, parent) {
            if let Some(entry) = self.entries.get_mut(&child) {
                entry.parents.push(parent);
                entry.family = None;
            }
            self.invalidate_ancestors(child);
        }
        self.invalidate_ancestors(parent);
        self.touch_tree();
        true
    }

    pub fn remove_child_at(&mut self, parent: u64, index: usize) -> Option<u64> {
        let (removed, still_linked) = {
            let entry = self.entries.get_mut(&parent)?;
            if index >= entry.children.len() {
                return None;
            }
            let removed = entry.children.remove(index);
            let still_linked = entry.children.contains(&removed);
            entry.family = None;
            (removed, still_linked)
        };
        if !still_linked {
            if let Some(child) = self.entries.get_mut(&removed) {
                let before = child.parents.len();
                child.parents.retain(|candidate| *candidate != parent);
                if child.parents.len() != before {
                    child.family = None;
                }
            }
            self.invalidate_ancestors(removed);
        }
        self.invalidate_ancestors(parent);
        self.touch_tree();
        Some(removed)
    }

    pub fn replace_child(&mut self, parent: u64, index: usize, child: u64) -> bool {
        if parent == child {
            return false;
        }
        let Some(entry) = self.entries.get(&parent) else {
            return false;
        };
        if index >= entry.children.len() {
            return false;
        }
        let old = entry.children[index];
        let new_already_has_parent = self.has_parent(child, parent);
        if let Some(entry) = self.entries.get_mut(&parent) {
            entry.children[index] = child;
            entry.family = None;
        }
        if old != child {
            let old_still_linked = self
                .entries
                .get(&parent)
                .is_some_and(|entry| entry.children.contains(&old));
            if !old_still_linked {
                if let Some(old_entry) = self.entries.get_mut(&old) {
                    let before = old_entry.parents.len();
                    old_entry.parents.retain(|candidate| *candidate != parent);
                    if old_entry.parents.len() != before {
                        old_entry.family = None;
                    }
                }
                self.invalidate_ancestors(old);
            }
        }
        if !new_already_has_parent {
            if let Some(new_entry) = self.entries.get_mut(&child) {
                new_entry.parents.push(parent);
                new_entry.family = None;
            }
            self.invalidate_ancestors(child);
        }
        self.invalidate_ancestors(parent);
        self.touch_tree();
        true
    }

    pub fn set_parents(&mut self, child: u64, parents: Vec<u64>) -> bool {
        if !self.entries.contains_key(&child) {
            return false;
        }
        // A handle is never its own parent; a self-link would make the tree cyclic.
        let parents: Vec<u64> = parents
            .into_iter()
            .filter(|parent| *parent != child)
            .collect();
        let old: Vec<u64> = self
            .entries
            .get(&child)
            .map(|entry| entry.parents.clone())
            .unwrap_or_default();
        for parent in &old {
            if !parents.contains(parent) {
                if let Some(entry) = self.entries.get_mut(parent) {
                    entry.children.retain(|candidate| *candidate != child);
                    entry.family = None;
                }
                self.invalidate_ancestors(*parent);
            }
        }
        for parent in &parents {
            if let Some(entry) = self.entries.get_mut(parent) {
                if !entry.children.contains(&child) {
                    entry.children.push(child);
                }
                entry.family = None;
            }
            self.invalidate_ancestors(*parent);
        }
        if let Some(entry) = self.entries.get_mut(&child) {
            entry.parents = parents;
            entry.family = None;
        }
        self.invalidate_ancestors(child);
        self.touch_tree();
        true
    }

    pub fn append_parent(&mut self, child: u64, parent: u64) -> bool {
        if child == parent {
            return false;
        }
        if !self.entries.contains_key(&child) || !self.entries.contains_key(&parent) {
            return false;
        }
        if !self.has_parent(child, parent) {
            if let Some(entry) = self.entries.get_mut(&child) {
                entry.parents.push(parent);
                entry.family = None;
            }
            self.invalidate_ancestors(child);
        }
        if !self.has_child(parent, child) {
            if let Some(entry) = self.entries.get_mut(&parent) {
                entry.children.push(child);
                entry.family = None;
            }
            self.invalidate_ancestors(parent);
        }
        self.touch_tree();
        true
    }

    pub fn remove_parent(&mut self, child: u64, parent: u64) -> bool {
        if !self.entries.contains_key(&child) || !self.entries.contains_key(&parent) {
            return false;
        }
        let mut changed = false;
        if let Some(entry) = self.entries.get_mut(&child) {
            let before = entry.parents.len();
            entry.parents.retain(|candidate| *candidate != parent);
            if entry.parents.len() != before {
                entry.family = None;
                changed = true;
            }
        }
        if let Some(entry) = self.entries.get_mut(&parent) {
            let before = entry.children.len();
            entry.children.retain(|candidate| *candidate != child);
            if entry.children.len() != before {
                entry.family = None;
                changed = true;
            }
        }
        if changed {
            self.invalidate_ancestors(child);
            self.invalidate_ancestors(parent);
            self.touch_tree();
        }
        true
    }

    pub fn family(&mut self, handle: u64, recurse: bool) -> Option<Vec<u64>> {
        if !self.entries.contains_key(&handle) {
            return None;
        }
        if !recurse {
            return Some(vec![handle]);
        }
        if let Some(cached) = &self.entries.get(&handle)?.family {
            return Some(cached.clone());
        }
        // Iterative preorder walk with a visited set: a cyclic tree (A -> B -> A)
        // must terminate rather than overflow the Rust stack, and a shared
        // child reached through two parents appears once.
        let mut result = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![handle];
        while let Some(current) = stack.pop() {
            if !visited.insert(current) {
                continue;
            }
            result.push(current);
            if let Some(entry) = self.entries.get(&current) {
                for child in entry.children.iter().rev() {
                    if !visited.contains(child) {
                        stack.push(*child);
                    }
                }
            }
        }
        if let Some(entry) = self.entries.get_mut(&handle) {
            entry.family = Some(result.clone());
        }
        Some(result)
    }
}

fn resize_bytes(
    old: &[u8],
    old_len: usize,
    itemsize: usize,
    new_len: usize,
    mode: ResizeMode,
) -> Vec<u8> {
    let mut out = vec![0u8; new_len * itemsize];
    if new_len == 0 || itemsize == 0 {
        return out;
    }
    if mode == ResizeMode::Interpolate && itemsize.is_multiple_of(4) && old_len > 0 {
        let dim = itemsize / 4;
        let mut floats = Vec::with_capacity(old_len * dim);
        for chunk in old.chunks_exact(4) {
            floats.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        let first = &floats[..dim];
        let constant = floats.chunks_exact(dim).all(|row| row == first);
        if old_len == 1 || constant {
            for row in 0..new_len {
                for (d, value) in first.iter().enumerate() {
                    let bytes = value.to_ne_bytes();
                    let start = row * itemsize + d * 4;
                    out[start..start + 4].copy_from_slice(&bytes);
                }
            }
            return out;
        }
        for row in 0..new_len {
            let t = if new_len == 1 {
                0.0
            } else {
                row as f64 * (old_len - 1) as f64 / (new_len - 1) as f64
            };
            let lower = t.floor() as usize;
            let upper = t.ceil() as usize;
            let alpha = (t - t.floor()) as f32;
            for d in 0..dim {
                let value =
                    (1.0 - alpha) * floats[lower * dim + d] + alpha * floats[upper * dim + d];
                let bytes = value.to_ne_bytes();
                let start = row * itemsize + d * 4;
                out[start..start + 4].copy_from_slice(&bytes);
            }
        }
        return out;
    }
    if old_len == 0 {
        return out;
    }
    for row in 0..new_len {
        let source = match mode {
            ResizeMode::Periodic => row % old_len,
            ResizeMode::PreserveOrder => row * old_len / new_len,
            ResizeMode::Interpolate => row * old_len / new_len,
        };
        out[row * itemsize..(row + 1) * itemsize]
            .copy_from_slice(&old[source * itemsize..(source + 1) * itemsize]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn attach(store: &mut MobjectStore, handle: u64, field: Field, rows: &[u32], itemsize: usize) {
        let mut bytes = Vec::new();
        for value in rows {
            bytes.extend_from_slice(&value.to_ne_bytes());
            bytes.resize(bytes.len() + itemsize - 4, 0);
        }
        store.attach_buffer(handle, field, itemsize, "dtype".into(), 1, Some(&bytes));
    }

    #[test]
    fn buffers_are_stable_and_resizable() {
        let mut store = MobjectStore::new();
        let handle = store.create_handle();
        attach(&mut store, handle, Field::Data, &[1, 2, 3], 8);
        let (buffer, len, itemsize, _, version) = store.field_info(handle, Field::Data).unwrap();
        assert_eq!((len, itemsize, version), (3, 8, 1));
        let address = store.buffer_address(buffer).unwrap();
        assert_ne!(address, 0);

        let (new_buffer, new_address, new_len, _) = store
            .resize_field(handle, Field::Data, 5, ResizeMode::Periodic)
            .unwrap();
        assert_ne!(new_buffer, buffer);
        assert_ne!(new_address, address);
        assert_eq!(new_len, 5);
        assert_eq!(store.version(handle, Field::Data), Some(1));
        let bytes = store.buffer_bytes(new_buffer).unwrap();
        let rows: Vec<u32> = bytes
            .chunks_exact(8)
            .map(|row| u32::from_ne_bytes([row[0], row[1], row[2], row[3]]))
            .collect();
        assert_eq!(rows, vec![1, 2, 3, 1, 2]);
        // The old buffer stays alive for Python views until released.
        assert!(store.buffer_bytes(buffer).is_some());
        assert!(store.release_buffer(buffer));
        assert!(store.buffer_bytes(buffer).is_none());
    }

    #[test]
    fn tree_links_share_parents_and_cache_family() {
        let mut store = MobjectStore::new();
        let root = store.create_handle();
        let a = store.create_handle();
        let b = store.create_handle();
        assert!(store.append_child(root, a));
        assert!(store.append_child(root, b));
        assert!(store.has_parent(a, root));
        assert_eq!(store.family(root, true), Some(vec![root, a, b]));

        assert!(store.append_child(a, b));
        assert_eq!(store.children(a), Some(&[b][..]));
        assert_eq!(store.parents(b), Some(&[root, a][..]));
        // b is reachable through root and through a, but a family lists each
        // member once.
        assert_eq!(store.family(root, true), Some(vec![root, a, b]));

        assert!(store.remove_parent(b, a));
        assert_eq!(store.parents(b), Some(&[root][..]));
        assert_eq!(store.family(root, true), Some(vec![root, a, b]));

        assert!(store.set_children(root, vec![b]));
        assert_eq!(store.parents(a), Some(&[][..]));
        assert_eq!(store.parents(b), Some(&[root][..]));
        assert_eq!(store.family(root, true), Some(vec![root, b]));
    }

    #[test]
    fn grandparent_family_cache_invalidates() {
        let mut store = MobjectStore::new();
        let root = store.create_handle();
        let parent = store.create_handle();
        let child = store.create_handle();
        let leaf = store.create_handle();
        store.append_child(root, parent);
        store.append_child(parent, child);
        assert_eq!(store.family(root, true), Some(vec![root, parent, child]));
        store.append_child(child, leaf);
        assert_eq!(
            store.family(root, true),
            Some(vec![root, parent, child, leaf])
        );
        store.set_z_index(leaf, 2.5);
        assert_eq!(store.z_index(leaf), Some(2.5));
    }

    #[test]
    fn release_handle_detaches_links() {
        let mut store = MobjectStore::new();
        let root = store.create_handle();
        let child = store.create_handle();
        store.append_child(root, child);
        assert!(store.release_handle(child));
        assert_eq!(store.children(root), Some(&[][..]));
        assert_eq!(store.parents(root), Some(&[][..]));
        assert!(!store.release_handle(child));

        let grand = store.create_handle();
        let middle = store.create_handle();
        let leaf = store.create_handle();
        store.append_child(grand, middle);
        store.append_child(middle, leaf);
        assert_eq!(store.family(grand, true), Some(vec![grand, middle, leaf]));
        assert!(store.release_handle(middle));
        assert_eq!(store.children(grand), Some(&[][..]));
        assert_eq!(store.parents(leaf), Some(&[][..]));
        assert_eq!(store.family(grand, true), Some(vec![grand]));
        assert_eq!(store.family(leaf, true), Some(vec![leaf]));
    }

    #[test]
    fn incremental_child_mutations_keep_links() {
        let mut store = MobjectStore::new();
        let parent = store.create_handle();
        let a = store.create_handle();
        let b = store.create_handle();
        let c = store.create_handle();
        let d = store.create_handle();
        assert!(store.append_child(parent, a));
        assert!(store.append_child(parent, b));
        assert!(store.insert_child(parent, 1, c));
        assert_eq!(store.children(parent), Some(&[a, c, b][..]));
        assert_eq!(store.parents(c), Some(&[parent][..]));
        assert!(store.replace_child(parent, 2, d));
        assert_eq!(store.children(parent), Some(&[a, c, d][..]));
        assert_eq!(store.parents(b), Some(&[][..]));
        assert_eq!(store.parents(d), Some(&[parent][..]));
        assert_eq!(store.remove_child_at(parent, 1), Some(c));
        assert_eq!(store.children(parent), Some(&[a, d][..]));
        assert_eq!(store.parents(c), Some(&[][..]));
        assert_eq!(store.family(parent, true), Some(vec![parent, a, d]));
    }

    #[test]
    fn self_links_are_rejected() {
        let mut store = MobjectStore::new();
        let a = store.create_handle();
        let b = store.create_handle();

        assert!(!store.append_child(a, a));
        assert!(!store.insert_child(a, 0, a));
        assert!(!store.append_parent(a, a));
        assert!(store.children(a).unwrap().is_empty());
        assert!(store.parents(a).unwrap().is_empty());

        assert!(store.set_children(a, vec![a, b]));
        assert_eq!(store.children(a), Some(&[b][..]));
        assert_eq!(store.parents(b), Some(&[a][..]));

        assert!(store.set_parents(a, vec![a]));
        assert!(store.parents(a).unwrap().is_empty());

        assert!(store.replace_child(a, 0, b));
        assert!(!store.replace_child(a, 0, a));
        assert_eq!(store.children(a), Some(&[b][..]));
    }

    #[test]
    fn family_terminates_on_cycles() {
        let mut store = MobjectStore::new();
        let a = store.create_handle();
        let b = store.create_handle();
        let c = store.create_handle();
        store.append_child(a, b);
        store.append_child(b, a);
        assert_eq!(store.family(a, true), Some(vec![a, b]));
        assert_eq!(store.family(b, true), Some(vec![b, a]));

        // A longer cycle through a cached family still terminates.
        store.append_child(b, c);
        store.append_child(c, a);
        assert_eq!(store.family(a, true), Some(vec![a, b, c]));
        assert_eq!(store.family(c, true), Some(vec![c, a, b]));

        // Breaking the cycle gives the ordinary tree order back.
        store.remove_parent(a, c);
        assert_eq!(store.family(a, true), Some(vec![a, b, c]));
        assert_eq!(store.family(c, true), Some(vec![c]));
    }
}
