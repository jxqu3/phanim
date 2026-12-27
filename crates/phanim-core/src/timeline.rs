//! Byte buffers recorded by the timeline.
//!
//! A recorded frame holds one [`Blob`] for the `data` and one for the
//! `uniforms` of every member. A member whose bytes did not change keeps the
//! blob of its last record. The bytes themselves are compared, since a write
//! through a NumPy view is not counted by any version.
//!
//! Past a memory budget, blobs are compressed and then written to a temporary
//! file, see [`keep_within`]. No bytes are ever dropped: [`Blob::read`] gets
//! them back from wherever they are.

use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::spill::{Extent, SpillFile};

/// How many entries the lookup table holds before it is first swept.
const FIRST_SWEEP: usize = 1024;
/// Blobs below this size stay as they are: they hold little, and packing each of
/// them would cost as much as it saves.
const MIN_PACK: usize = 256;
/// How many blobs in a row may be packed as differences from one of them. Up to
/// this many, the ratio still grows.
const KEYFRAME_EVERY: u8 = 16;

/// What the blobs of one store have in common.
#[derive(Debug, Default)]
pub struct Shared {
    blobs: AtomicUsize,
    /// What all blobs hold, however they are kept.
    bytes: AtomicUsize,
    /// What they take up in memory.
    held: AtomicUsize,
    /// What they take up in the temporary file.
    disk: AtomicUsize,
    spill: Mutex<SpillFile>,
}

impl Shared {
    pub fn held_bytes(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every change under these locks is a single assignment
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Where the bytes of a blob are. At least one of the three is there.
#[derive(Debug)]
struct Kept {
    raw: Option<Arc<[u8]>>,
    /// Compressed with LZ4, as the difference from the base if there is one.
    packed: Option<Arc<[u8]>>,
    /// In the temporary file, and whether packed as above.
    disk: Option<(Extent, bool)>,
    /// Compression saves too little, so it is not tried again.
    incompressible: bool,
}

/// Immutable bytes and the dtype to read them with.
#[derive(Debug)]
pub struct Blob {
    /// Counts up and is never given out twice, so it serves as a version number.
    id: u64,
    dtype: Arc<str>,
    len: usize,
    /// An earlier record of the same buffer, which has no base itself. Buffers of
    /// a moving member differ little from it, so the difference packs well.
    base: Option<Arc<Blob>>,
    /// How many blobs since the base, itself included.
    since_base: u8,
    kept: Mutex<Kept>,
    shared: Arc<Shared>,
}

fn xor(bytes: &mut [u8], other: &[u8]) {
    for (byte, other) in bytes.iter_mut().zip(other) {
        *byte ^= other;
    }
}

impl Blob {
    pub fn id(&self) -> u64 {
        self.id
    }

    /// How many bytes it holds.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The bytes, which are then kept at hand until `keep_within` packs them.
    pub fn read(&self) -> io::Result<Arc<[u8]>> {
        self.bytes(true)
    }

    /// The bytes, leaving the blob as it is.
    fn peek(&self) -> io::Result<Arc<[u8]>> {
        self.bytes(false)
    }

    fn bytes(&self, keep: bool) -> io::Result<Arc<[u8]>> {
        let (stored, packed) = {
            let kept = lock(&self.kept);
            if let Some(raw) = &kept.raw {
                return Ok(Arc::clone(raw));
            }
            if let Some(packed) = &kept.packed {
                (Arc::clone(packed), true)
            } else {
                let Some((extent, packed)) = kept.disk else {
                    return Err(io::Error::other("a recorded buffer is gone"));
                };
                (lock(&self.shared.spill).read(extent)?.into(), packed)
            }
        };
        let raw: Arc<[u8]> = if packed {
            let mut bytes =
                lz4_flex::block::decompress(&stored, self.len).map_err(io::Error::other)?;
            if bytes.len() != self.len {
                return Err(io::Error::other("a recorded buffer is damaged"));
            }
            if let Some(base) = &self.base {
                xor(&mut bytes, &base.bytes(keep)?);
            }
            bytes.into()
        } else {
            stored
        };
        if keep {
            let mut kept = lock(&self.kept);
            if kept.raw.is_none() {
                self.shared.held.fetch_add(raw.len(), Ordering::Relaxed);
                kept.raw = Some(Arc::clone(&raw));
            }
        }
        Ok(raw)
    }

    fn drop_raw(&self, kept: &mut Kept) {
        if let Some(raw) = kept.raw.take() {
            self.shared.held.fetch_sub(raw.len(), Ordering::Relaxed);
        }
    }

    /// Take less memory, by compressing where that helps.
    pub fn pack(&self) -> io::Result<()> {
        if self.len < MIN_PACK {
            return Ok(());
        }
        let raw = {
            let mut kept = lock(&self.kept);
            if kept.packed.is_some() || kept.disk.is_some() {
                self.drop_raw(&mut kept);
                return Ok(());
            }
            match &kept.raw {
                Some(raw) if !kept.incompressible => Arc::clone(raw),
                _ => return Ok(()),
            }
        };
        let packed = if let Some(base) = &self.base {
            let mut difference = raw.to_vec();
            xor(&mut difference, &base.peek()?);
            lz4_flex::block::compress(&difference)
        } else {
            lz4_flex::block::compress(&raw)
        };
        let mut kept = lock(&self.kept);
        if packed.len() >= self.len - self.len / 10 {
            kept.incompressible = true;
        } else {
            self.shared.held.fetch_add(packed.len(), Ordering::Relaxed);
            kept.packed = Some(packed.into());
            self.drop_raw(&mut kept);
        }
        Ok(())
    }

    /// Move the bytes to the temporary file.
    pub fn spill(&self) -> io::Result<()> {
        if self.len < MIN_PACK {
            return Ok(());
        }
        let mut kept = lock(&self.kept);
        if kept.disk.is_none() {
            let (bytes, packed) = match (&kept.packed, &kept.raw) {
                (Some(packed), _) => (packed, true),
                // Not tried yet, or not worth it
                (None, Some(raw)) => (raw, false),
                (None, None) => return Ok(()),
            };
            let extent = lock(&self.shared.spill).write(bytes)?;
            self.shared.disk.fetch_add(bytes.len(), Ordering::Relaxed);
            kept.disk = Some((extent, packed));
        }
        if let Some(packed) = kept.packed.take() {
            self.shared.held.fetch_sub(packed.len(), Ordering::Relaxed);
        }
        self.drop_raw(&mut kept);
        Ok(())
    }

    pub fn matches(&self, dtype: &str, bytes: &[u8]) -> bool {
        // One which cannot be read back matches nothing, so the content is stored again
        self.fits(dtype, bytes.len()) && self.read().is_ok_and(|own| *own == *bytes)
    }

    /// Whether another blob has the same content.
    pub fn equals(&self, other: &Self) -> bool {
        self.id == other.id
            || self.fits(&other.dtype, other.len)
                && matches!((self.peek(), other.peek()), (Ok(own), Ok(its)) if own == its)
    }

    /// Whether the bytes can be copied over a buffer as they are.
    pub fn fits(&self, dtype: &str, len: usize) -> bool {
        self.len == len && *self.dtype == *dtype
    }
}

impl Drop for Blob {
    fn drop(&mut self) {
        let kept = self.kept.get_mut().unwrap_or_else(PoisonError::into_inner);
        let held = kept.raw.as_ref().map_or(0, |raw| raw.len())
            + kept.packed.as_ref().map_or(0, |packed| packed.len());
        self.shared.held.fetch_sub(held, Ordering::Relaxed);
        if let Some((extent, _)) = kept.disk.take() {
            lock(&self.shared.spill).release(extent);
            let len = usize::try_from(extent.len()).unwrap_or_default();
            self.shared.disk.fetch_sub(len, Ordering::Relaxed);
        }
        self.shared.blobs.fetch_sub(1, Ordering::Relaxed);
        self.shared.bytes.fetch_sub(self.len, Ordering::Relaxed);
    }
}

/// Bring the memory which blobs take up within a budget.
///
/// `blobs` are those of the recorded frames, the ones needed soonest first. The
/// first `ahead` of them are unpacked. Where more than `budget` bytes are held
/// then, the others are compressed from the last one on, and if that is not
/// enough, written to the temporary file. Stops early once `superseded` says so.
pub fn keep_within(
    shared: &Shared,
    blobs: &[Arc<Blob>],
    ahead: usize,
    budget: usize,
    superseded: impl Fn() -> bool,
) -> io::Result<()> {
    let (soon, later) = blobs.split_at(ahead.min(blobs.len()));
    for blob in soon {
        if superseded() {
            return Ok(());
        }
        blob.read()?;
    }
    if shared.held_bytes() <= budget {
        return Ok(());
    }
    // Some room to spare, or the next frame would be over the budget again
    let target = budget - budget / 10;
    for step in [Blob::pack, Blob::spill] {
        for blob in later.iter().rev() {
            if shared.held_bytes() <= target || superseded() {
                return Ok(());
            }
            step(blob)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlobStats {
    pub live_blobs: usize,
    pub live_bytes: usize,
    pub held_bytes: usize,
    pub disk_bytes: usize,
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
    shared: Arc<Shared>,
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
            shared: Arc::default(),
            dedup_hits: 0,
            dedup_bytes_saved: 0,
        }
    }

    /// What `keep_within` needs besides the blobs.
    pub fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.shared)
    }

    /// A blob with these bytes. `last` is what the same buffer was recorded as
    /// before, if anything.
    pub fn store(&mut self, dtype: &str, bytes: &[u8], last: Option<&Arc<Blob>>) -> Arc<Blob> {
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
        let (base, since_base) = match last {
            Some(last) if last.len == bytes.len() && *last.dtype == *dtype => match &last.base {
                None => (Some(Arc::clone(last)), 1),
                Some(base) if last.since_base < KEYFRAME_EVERY - 1 => {
                    (Some(Arc::clone(base)), last.since_base + 1)
                }
                Some(_) => (None, 0),
            },
            _ => (None, 0),
        };
        self.shared.blobs.fetch_add(1, Ordering::Relaxed);
        self.shared.bytes.fetch_add(bytes.len(), Ordering::Relaxed);
        self.shared.held.fetch_add(bytes.len(), Ordering::Relaxed);
        let blob = Arc::new(Blob {
            id: self.next_id,
            dtype,
            len: bytes.len(),
            base,
            since_base,
            kept: Mutex::new(Kept {
                raw: Some(bytes.into()),
                packed: None,
                disk: None,
                incompressible: false,
            }),
            shared: Arc::clone(&self.shared),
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
            live_blobs: self.shared.blobs.load(Ordering::Relaxed),
            live_bytes: self.shared.bytes.load(Ordering::Relaxed),
            held_bytes: self.shared.held_bytes(),
            disk_bytes: self.shared.disk.load(Ordering::Relaxed),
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
        let first = store.store("f4", b"abcd", None);
        let second = store.store("f4", b"abcd", None);
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(
            store.stats(),
            BlobStats {
                live_blobs: 1,
                live_bytes: 4,
                held_bytes: 4,
                disk_bytes: 0,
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
        let float = store.store("f4", b"abcd", None);
        let int = store.store("i4", b"abcd", None);
        assert_ne!(float.id(), int.id());
        assert!(!float.matches("i4", b"abcd"));
        assert!(float.fits("f4", 4) && !float.fits("f4", 8) && !float.fits("i4", 4));
    }

    #[test]
    fn ids_are_not_used_again() {
        let mut store = BlobStore::new();
        let first = store.store("f4", b"abcd", None).id();
        assert!(store.store("f4", b"abcd", None).id() > first);
    }

    #[test]
    fn the_lookup_table_forgets_freed_blobs() {
        let mut store = BlobStore::new();
        for index in 0..10 * FIRST_SWEEP {
            store.store("u8", &index.to_le_bytes(), None);
        }
        assert!(store.by_hash.len() <= FIRST_SWEEP + 1);
    }

    /// Records of one buffer in which a few bytes change from one to the next.
    fn moving(store: &mut BlobStore, count: u32) -> (Vec<Arc<Blob>>, Vec<Vec<u8>>) {
        let mut bytes: Vec<u8> = (0u32..4096).map(|i| (i * 7919 % 251) as u8).collect();
        let mut blobs: Vec<Arc<Blob>> = Vec::new();
        let mut contents = Vec::new();
        for index in 0..count {
            bytes[index as usize * 4..][..4].copy_from_slice(&(index + 1).to_le_bytes());
            blobs.push(store.store("u8", &bytes, blobs.last()));
            contents.push(bytes.clone());
        }
        (blobs, contents)
    }

    #[test]
    fn packed_and_spilled_bytes_come_back() {
        let mut store = BlobStore::new();
        let (blobs, contents) = moving(&mut store, 40);
        let whole = store.stats().held_bytes;
        for blob in &blobs {
            blob.pack().unwrap();
        }
        // Only the keyframes are too mixed up to pack
        assert!(store.stats().held_bytes < whole / 4);
        for (blob, content) in blobs.iter().zip(&contents) {
            assert_eq!(*blob.peek().unwrap(), content[..]);
        }
        for blob in &blobs {
            blob.spill().unwrap();
        }
        assert_eq!(store.stats().held_bytes, 0);
        assert!(store.stats().disk_bytes > 0);
        for (blob, content) in blobs.iter().zip(&contents).rev() {
            assert!(blob.matches("u8", content));
        }
        drop(blobs);
        assert_eq!(store.stats(), BlobStats::default());
    }

    #[test]
    fn the_budget_packs_what_is_needed_last() {
        let mut store = BlobStore::new();
        let (mut blobs, _) = moving(&mut store, 40);
        blobs.reverse();
        let shared = store.shared();
        let kept_raw = |blob: &Arc<Blob>| lock(&blob.kept).raw.is_some();

        keep_within(&shared, &blobs, 4, usize::MAX, || false).unwrap();
        assert!(blobs.iter().all(kept_raw));
        keep_within(&shared, &blobs, 4, 100_000, || false).unwrap();
        assert!(store.stats().held_bytes <= 100_000);
        assert!(kept_raw(&blobs[0]) && !kept_raw(&blobs[38]));
        assert_eq!(store.stats().disk_bytes, 0);

        // Packing is not enough for this one
        keep_within(&shared, &blobs, 4, 17_000, || false).unwrap();
        assert!(store.stats().disk_bytes > 0);
        assert!(blobs[..4].iter().all(kept_raw));
        // What is needed soon is unpacked again
        blobs.reverse();
        keep_within(&shared, &blobs, 4, 17_000, || false).unwrap();
        assert!(blobs[..4].iter().all(kept_raw));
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
