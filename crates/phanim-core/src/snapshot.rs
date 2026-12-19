//! Phase 4 timeline snapshot store.
//!
//! Snapshots store opaque byte buffers (mobject `data` and `uniforms`) and
//! share a canonical copy between snapshots when the bytes are unchanged. The
//! Python side keeps tree metadata and blob ids; this store owns the compact
//! buffers, dedupes them by exact content and tracks reference counts so old
//! timeline branches release their storage.

use std::collections::HashMap;
use std::sync::Arc;

fn hash_bytes(bytes: &[u8]) -> u64 {
    // FNV-1a, stable and fast for the small buffers of a mobject.
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotStats {
    pub live_blobs: usize,
    pub live_bytes: usize,
    pub snapshots: usize,
    pub dedup_hits: usize,
    pub dedup_bytes_saved: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct SnapshotCreation {
    pub snapshot_id: u64,
    /// Canonical blob id for every input buffer, in input order.
    pub blob_ids: Vec<usize>,
    /// Whether each input matched an already stored blob.
    pub reused: Vec<bool>,
}

#[derive(Default)]
pub struct SnapshotStore {
    blobs: Vec<Option<Arc<Vec<u8>>>>,
    hashes: Vec<u64>,
    refs: Vec<usize>,
    free_ids: Vec<usize>,
    by_hash: HashMap<u64, Vec<usize>>,
    snapshots: HashMap<u64, Vec<usize>>,
    next_snapshot: u64,
    dedup_hits: usize,
    dedup_bytes_saved: usize,
}

impl SnapshotStore {
    pub fn new() -> Self {
        Self {
            next_snapshot: 1,
            ..Self::default()
        }
    }

    fn intern(&mut self, bytes: &[u8]) -> (usize, bool) {
        let hash = hash_bytes(bytes);
        if let Some(candidates) = self.by_hash.get(&hash) {
            for &id in candidates {
                if self.refs[id] > 0
                    && let Some(existing) = &self.blobs[id]
                    && existing.as_slice() == bytes
                {
                    self.dedup_hits += 1;
                    self.dedup_bytes_saved += bytes.len();
                    return (id, true);
                }
            }
        }
        let id = if let Some(free) = self.free_ids.pop() {
            free
        } else {
            self.blobs.push(None);
            self.hashes.push(0);
            self.refs.push(0);
            self.blobs.len() - 1
        };
        self.blobs[id] = Some(Arc::new(bytes.to_vec()));
        self.hashes[id] = hash;
        self.refs[id] = 0;
        self.by_hash.entry(hash).or_default().push(id);
        (id, false)
    }

    /// Store a snapshot made of the given byte buffers.
    ///
    /// Identical buffers reuse one canonical allocation. Every occurrence in a
    /// snapshot holds a reference until that snapshot is released.
    pub fn create_snapshot(&mut self, buffers: &[&[u8]]) -> SnapshotCreation {
        let mut blob_ids = Vec::with_capacity(buffers.len());
        let mut reused = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            let (id, was_reused) = self.intern(buffer);
            self.refs[id] += 1;
            blob_ids.push(id);
            reused.push(was_reused);
        }
        let snapshot_id = self.next_snapshot;
        self.next_snapshot += 1;
        self.snapshots.insert(snapshot_id, blob_ids.clone());
        SnapshotCreation {
            snapshot_id,
            blob_ids,
            reused,
        }
    }

    pub fn release_snapshot(&mut self, snapshot_id: u64) -> bool {
        let Some(ids) = self.snapshots.remove(&snapshot_id) else {
            return false;
        };
        for id in ids {
            if self.refs[id] > 0 {
                self.refs[id] -= 1;
            }
            if self.refs[id] == 0 && self.blobs[id].is_some() {
                self.blobs[id] = None;
                let hash = self.hashes[id];
                let remove_bucket = if let Some(candidates) = self.by_hash.get_mut(&hash) {
                    candidates.retain(|&candidate| candidate != id);
                    candidates.is_empty()
                } else {
                    false
                };
                if remove_bucket {
                    self.by_hash.remove(&hash);
                }
                self.free_ids.push(id);
            }
        }
        true
    }

    pub fn blob(&self, blob_id: usize) -> Option<&[u8]> {
        self.blobs.get(blob_id)?.as_deref().map(Vec::as_slice)
    }

    pub fn blob_equals(&self, blob_id: usize, bytes: &[u8]) -> bool {
        self.blob(blob_id).is_some_and(|blob| blob == bytes)
    }

    pub fn write_blob_into(&self, blob_id: usize, destination: &mut [u8]) -> bool {
        let Some(blob) = self.blob(blob_id) else {
            return false;
        };
        if blob.len() != destination.len() {
            return false;
        }
        destination.copy_from_slice(blob);
        true
    }

    pub fn stats(&self) -> SnapshotStats {
        let mut live_blobs = 0;
        let mut live_bytes = 0;
        for (id, slot) in self.blobs.iter().enumerate() {
            if self.refs[id] > 0
                && let Some(blob) = slot
            {
                live_blobs += 1;
                live_bytes += blob.len();
            }
        }
        SnapshotStats {
            live_blobs,
            live_bytes,
            snapshots: self.snapshots.len(),
            dedup_hits: self.dedup_hits,
            dedup_bytes_saved: self.dedup_bytes_saved,
        }
    }

    pub fn clear(&mut self) {
        let ids: Vec<u64> = self.snapshots.keys().copied().collect();
        for id in ids {
            self.release_snapshot(id);
        }
        self.dedup_hits = 0;
        self.dedup_bytes_saved = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedupes_equal_buffers_and_shares_them_between_snapshots() {
        let mut store = SnapshotStore::new();
        let first = store.create_snapshot(&[b"aaa", b"bbb"]);
        let second = store.create_snapshot(&[b"aaa", b"ccc"]);
        assert_ne!(first.snapshot_id, second.snapshot_id);
        assert_eq!(first.blob_ids[0], second.blob_ids[0]);
        assert!(second.reused[0]);
        assert!(!second.reused[1]);
        let stats = store.stats();
        assert_eq!(stats.live_blobs, 3);
        assert_eq!(stats.live_bytes, 9);
        assert_eq!(stats.dedup_hits, 1);
        assert_eq!(stats.dedup_bytes_saved, 3);
    }

    #[test]
    fn release_frees_blobs_only_when_no_snapshot_refers_to_them() {
        let mut store = SnapshotStore::new();
        let first = store.create_snapshot(&[b"aaa", b"bbb"]);
        let second = store.create_snapshot(&[b"aaa"]);
        assert!(store.release_snapshot(first.snapshot_id));
        assert!(store.blob(first.blob_ids[0]).is_some());
        assert!(store.blob(first.blob_ids[1]).is_none());
        assert!(store.release_snapshot(second.snapshot_id));
        assert!(store.blob(second.blob_ids[0]).is_none());
        assert!(!store.release_snapshot(second.snapshot_id));
        assert_eq!(store.stats().live_bytes, 0);
    }

    #[test]
    fn reuses_free_ids_and_clears_stale_hash_entries() {
        let mut store = SnapshotStore::new();
        let first = store.create_snapshot(&[b"aaa"]);
        let id = first.blob_ids[0];
        assert!(store.release_snapshot(first.snapshot_id));
        assert_eq!(store.free_ids, vec![id]);
        assert!(store.by_hash.is_empty());

        let second = store.create_snapshot(&[b"bbb"]);
        assert_eq!(second.blob_ids, vec![id]);
        assert!(!second.reused[0]);
        assert!(store.free_ids.is_empty());
        assert_eq!(store.blobs.len(), 1);
        assert_eq!(store.by_hash.get(&hash_bytes(b"bbb")), Some(&vec![id]));
        assert!(!store.by_hash.contains_key(&hash_bytes(b"aaa")));
    }

    #[test]
    fn keeps_shared_blob_hashed_until_last_reference_is_released() {
        let mut store = SnapshotStore::new();
        let first = store.create_snapshot(&[b"shared"]);
        let second = store.create_snapshot(&[b"shared"]);
        let id = first.blob_ids[0];
        assert_eq!(second.blob_ids[0], id);
        assert!(store.release_snapshot(first.snapshot_id));
        assert!(store.blob(id).is_some());
        assert!(store.free_ids.is_empty());
        assert_eq!(store.by_hash.get(&hash_bytes(b"shared")), Some(&vec![id]));

        assert!(store.release_snapshot(second.snapshot_id));
        assert!(store.blob(id).is_none());
        assert_eq!(store.free_ids, vec![id]);
        assert!(store.by_hash.is_empty());
    }

    #[test]
    fn compares_and_writes_blobs() {
        let mut store = SnapshotStore::new();
        let creation = store.create_snapshot(&[b"abcdef"]);
        let id = creation.blob_ids[0];
        assert!(store.blob_equals(id, b"abcdef"));
        assert!(!store.blob_equals(id, b"abcdeg"));
        let mut destination = [0_u8; 6];
        assert!(store.write_blob_into(id, &mut destination));
        assert_eq!(&destination, b"abcdef");
        assert!(!store.write_blob_into(id, &mut destination[..3]));
    }
}
