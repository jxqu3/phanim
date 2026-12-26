//! Byte buffers recorded by the timeline.
//!
//! A recorded frame holds one [`Blob`] for the `data` and one for the
//! `uniforms` of every member. A member whose bytes did not change keeps the
//! blob of its last record. The bytes themselves are compared, since a write
//! through a NumPy view is not counted by any version.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

/// How many entries the lookup table holds before it is first swept.
const FIRST_SWEEP: usize = 1024;

#[derive(Debug, Default)]
struct Usage {
    blobs: AtomicUsize,
    bytes: AtomicUsize,
}

/// Immutable bytes and the dtype to read them with.
#[derive(Debug)]
pub struct Blob {
    /// Counts up and is never given out twice, so it serves as a version number.
    id: u64,
    dtype: Arc<str>,
    bytes: Box<[u8]>,
    usage: Arc<Usage>,
}

impl Blob {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn matches(&self, dtype: &str, bytes: &[u8]) -> bool {
        *self.bytes == *bytes && *self.dtype == *dtype
    }

    /// Whether another blob has the same content.
    pub fn equals(&self, other: &Self) -> bool {
        self.id == other.id || self.matches(&other.dtype, &other.bytes)
    }

    /// Whether the bytes can be copied over a buffer as they are.
    pub fn fits(&self, dtype: &str, len: usize) -> bool {
        self.bytes.len() == len && *self.dtype == *dtype
    }
}

impl Drop for Blob {
    fn drop(&mut self) {
        self.usage.blobs.fetch_sub(1, Ordering::Relaxed);
        self.usage
            .bytes
            .fetch_sub(self.bytes.len(), Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobStats {
    pub live_blobs: usize,
    pub live_bytes: usize,
    pub dedup_hits: usize,
    pub dedup_bytes_saved: usize,
}

/// Creates blobs, and hands out an existing one where the content is the same.
///
/// The store keeps no blob alive: that is up to the frames which use it.
#[derive(Debug)]
pub struct BlobStore {
    next_id: u64,
    // One slot per hash. Two contents with the same hash take turns, which
    // costs a shared copy and nothing else.
    by_hash: HashMap<u64, Weak<Blob>>,
    sweep_at: usize,
    dtypes: HashSet<Arc<str>>,
    usage: Arc<Usage>,
    dedup_hits: usize,
    dedup_bytes_saved: usize,
}

impl Default for BlobStore {
    fn default() -> Self {
        Self::new()
    }
}

impl BlobStore {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            by_hash: HashMap::new(),
            sweep_at: FIRST_SWEEP,
            dtypes: HashSet::new(),
            usage: Arc::default(),
            dedup_hits: 0,
            dedup_bytes_saved: 0,
        }
    }

    pub fn store(&mut self, dtype: &str, bytes: &[u8]) -> Arc<Blob> {
        let hash = hash_bytes(bytes);
        if let Some(blob) = self.by_hash.get(&hash).and_then(Weak::upgrade)
            && blob.matches(dtype, bytes)
        {
            self.dedup_hits += 1;
            self.dedup_bytes_saved += bytes.len();
            return blob;
        }
        let dtype = if let Some(known) = self.dtypes.get(dtype) {
            Arc::clone(known)
        } else {
            let new: Arc<str> = Arc::from(dtype);
            self.dtypes.insert(Arc::clone(&new));
            new
        };
        self.usage.blobs.fetch_add(1, Ordering::Relaxed);
        self.usage.bytes.fetch_add(bytes.len(), Ordering::Relaxed);
        let blob = Arc::new(Blob {
            id: self.next_id,
            dtype,
            bytes: bytes.into(),
            usage: Arc::clone(&self.usage),
        });
        self.next_id += 1;
        self.by_hash.insert(hash, Arc::downgrade(&blob));
        if self.by_hash.len() > self.sweep_at {
            self.by_hash.retain(|_, blob| blob.strong_count() > 0);
            self.sweep_at = (self.by_hash.len() * 2).max(FIRST_SWEEP);
        }
        blob
    }

    pub fn stats(&self) -> BlobStats {
        BlobStats {
            live_blobs: self.usage.blobs.load(Ordering::Relaxed),
            live_bytes: self.usage.bytes.load(Ordering::Relaxed),
            dedup_hits: self.dedup_hits,
            dedup_bytes_saved: self.dedup_bytes_saved,
        }
    }
}

/// Hash 32 bytes at a time. It only has to be fast: equal hashes are followed
/// by a comparison of the bytes.
fn hash_bytes(bytes: &[u8]) -> u64 {
    const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
    fn mix(state: u64, word: u64) -> u64 {
        (state ^ word).wrapping_mul(FACTOR).rotate_left(29)
    }
    let (words, rest) = bytes.as_chunks::<8>();
    let (blocks, tail) = words.as_chunks::<4>();
    let mut lanes = [1_u64, 2, 3, 4];
    for block in blocks {
        for (lane, word) in lanes.iter_mut().zip(block) {
            *lane = mix(*lane, u64::from_le_bytes(*word));
        }
    }
    let mut hash = bytes.len() as u64;
    for word in tail {
        hash = mix(hash, u64::from_le_bytes(*word));
    }
    for byte in rest {
        hash = mix(hash, u64::from(*byte));
    }
    for lane in lanes {
        hash = mix(hash, lane);
    }
    hash ^ (hash >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_content_is_stored_once_and_freed_with_its_last_user() {
        let mut store = BlobStore::new();
        let first = store.store("f4", b"abcd");
        let second = store.store("f4", b"abcd");
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(
            store.stats(),
            BlobStats {
                live_blobs: 1,
                live_bytes: 4,
                dedup_hits: 1,
                dedup_bytes_saved: 4,
            }
        );
        drop((first, second));
        assert_eq!(store.stats().live_blobs, 0);
        assert_eq!(store.stats().live_bytes, 0);
    }

    #[test]
    fn dtype_is_part_of_the_content() {
        let mut store = BlobStore::new();
        let float = store.store("f4", b"abcd");
        let int = store.store("i4", b"abcd");
        assert_ne!(float.id(), int.id());
        assert!(!float.matches("i4", b"abcd"));
        assert!(float.fits("f4", 4) && !float.fits("f4", 8) && !float.fits("i4", 4));
    }

    #[test]
    fn ids_are_not_used_again() {
        let mut store = BlobStore::new();
        let first = store.store("f4", b"abcd").id();
        assert!(store.store("f4", b"abcd").id() > first);
    }

    #[test]
    fn the_lookup_table_forgets_freed_blobs() {
        let mut store = BlobStore::new();
        for index in 0..10 * FIRST_SWEEP {
            store.store("u8", &index.to_le_bytes());
        }
        assert!(store.by_hash.len() <= FIRST_SWEEP + 1);
    }

    #[test]
    fn every_byte_counts_in_the_hash() {
        for len in [1, 7, 8, 9, 31, 32, 33, 71] {
            let mut bytes = vec![0_u8; len];
            let mut seen = HashSet::from([hash_bytes(&bytes)]);
            for index in 0..len {
                bytes[index] = 1;
                assert!(seen.insert(hash_bytes(&bytes)), "byte {index} of {len}");
                bytes[index] = 0;
            }
        }
    }
}
