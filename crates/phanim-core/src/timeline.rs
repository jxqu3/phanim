//! Byte buffers recorded by the timeline.
//!
//! A recorded frame holds one [`Blob`] for the `data` and one for the
//! `uniforms` of every member. A member whose bytes did not change keeps the
//! blob of its last record. The bytes themselves are compared, since a write
//! through a NumPy view is not counted by any version.
//!
//! What an animation blended is kept as a [`Recipe`]: its two ends and how far
//! along it was. Whoever stores one has compared the bytes it gives.
//!
//! Past a memory budget, blobs are compressed and then written to a temporary
//! file, see [`keep_within`]. No bytes are ever dropped: [`Blob::read`] gets
//! them back from wherever they are.

use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use crate::geometry::BlendRules;
use crate::spill::{Extent, SpillFile};

/// How many entries the lookup table holds before it is first swept.
const FIRST_SWEEP: usize = 1024;
/// Blobs below this size stay as they are: they hold little, and packing each of
/// them would cost as much as it saves.
const MIN_PACK: usize = 256;
/// How many blobs in a row may be packed as differences from one of them. Up to
/// this many, the ratio still grows.
const KEYFRAME_EVERY: u8 = 16;
/// Buffers below this size are stored as bytes even where a recipe is known. A blob
/// alone takes about 200 bytes, and equal bytes are shared while recipes are not.
const MIN_RECIPE: usize = 1024;
/// What a blob takes up without its bytes: itself, and what allocating it, its bytes
/// and its entry in the lookup table adds.
const BLOB_RECORD: usize = size_of::<Blob>() + 72;

/// What the blobs of one store have in common.
#[derive(Debug, Default)]
pub struct Shared {
    blobs: AtomicUsize,
    /// How many of them are recipes.
    recipes: AtomicUsize,
    /// What the others hold, however they are kept.
    bytes: AtomicUsize,
    /// What they take up in memory.
    held: AtomicUsize,
    /// What the frames take up in memory besides: the blobs without their bytes, and
    /// whatever the owner of the frames counts here.
    records: AtomicUsize,
    /// What they take up in the temporary file.
    disk: AtomicUsize,
    spill: Mutex<SpillFile>,
}

impl Shared {
    pub fn held_bytes(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }

    /// All of the memory which is counted toward the budget.
    pub fn total_bytes(&self) -> usize {
        self.held_bytes() + self.records.load(Ordering::Relaxed)
    }

    pub fn add_record(&self, bytes: usize) {
        self.records.fetch_add(bytes, Ordering::Relaxed);
    }

    pub fn remove_record(&self, bytes: usize) {
        self.records.fetch_sub(bytes, Ordering::Relaxed);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // Every change under these locks is a single assignment
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How to make the bytes of a blob again.
///
/// The ends are never recipes themselves, so that a read takes one step however
/// long the video is.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub ends: Arc<[Arc<Blob>; 2]>,
    pub alpha: f64,
    pub rules: Arc<BlendRules>,
}

impl Recipe {
    /// Whether a buffer of this size is better kept as a recipe than as bytes.
    pub fn pays_off(len: usize) -> bool {
        len >= MIN_RECIPE
    }

    /// Whether a blend can have made a buffer of this kind, and is worth noting.
    fn suits(&self, dtype: &str, len: usize) -> bool {
        // The first and last frame are often what another blob holds already, and
        // may be the end of the next animation
        Self::pays_off(len)
            && Self::is_between(self.alpha)
            && self
                .ends
                .iter()
                .all(|end| end.fits(dtype, len) && end.recipe.is_none())
    }

    /// Whether this far along, a frame can be a recipe at all.
    pub fn is_between(alpha: f64) -> bool {
        alpha > 0.0 && alpha < 1.0
    }

    /// Whether it gives exactly these bytes.
    pub fn gives(&self, dtype: &str, bytes: &[u8]) -> bool {
        self.suits(dtype, bytes.len())
            && matches!(
                (self.ends[0].read(), self.ends[1].read()),
                (Ok(start), Ok(end)) if self.rules.gives(&start, &end, self.alpha, bytes)
            )
    }

    fn is(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ends, &other.ends)
            && Arc::ptr_eq(&self.rules, &other.rules)
            && self.alpha.to_bits() == other.alpha.to_bits()
    }

    fn follow(&self, len: usize, keep: bool) -> io::Result<Arc<[u8]>> {
        let (start, end) = (self.ends[0].bytes(keep)?, self.ends[1].bytes(keep)?);
        let mut bytes: Arc<[u8]> = std::iter::repeat_n(0, len).collect();
        let out = Arc::get_mut(&mut bytes).ok_or_else(|| io::Error::other("a buffer is shared"))?;
        self.rules
            .blend(&start, &end, self.alpha, out)
            .map_err(io::Error::other)?;
        Ok(bytes)
    }
}

/// Where the bytes of a blob are. At least one of the three is there, unless the
/// blob has a recipe.
#[derive(Debug, Default)]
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
    /// Makes the bytes, which are then neither compressed nor written to the file.
    recipe: Option<Recipe>,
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

    pub fn dtype(&self) -> &Arc<str> {
        &self.dtype
    }

    /// Where the memory of this blob and of its frame is counted.
    pub fn shared(&self) -> &Arc<Shared> {
        &self.shared
    }

    /// How many bytes it holds.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How to make the bytes, if that is all it holds.
    pub fn recipe(&self) -> Option<&Recipe> {
        self.recipe.as_ref()
    }

    /// The bytes, which are then kept at hand until `keep_within` packs them.
    pub fn read(&self) -> io::Result<Arc<[u8]>> {
        self.bytes(true)
    }

    /// The bytes, leaving the blob as it is.
    pub fn peek(&self) -> io::Result<Arc<[u8]>> {
        self.bytes(false)
    }

    fn bytes(&self, keep: bool) -> io::Result<Arc<[u8]>> {
        if let Some(raw) = &lock(&self.kept).raw {
            return Ok(Arc::clone(raw));
        }
        let raw = match &self.recipe {
            Some(recipe) => recipe.follow(self.len, keep)?,
            None => self.unpacked(keep)?,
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

    fn unpacked(&self, keep: bool) -> io::Result<Arc<[u8]>> {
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
        if !packed {
            return Ok(stored);
        }
        let mut bytes = lz4_flex::block::decompress(&stored, self.len).map_err(io::Error::other)?;
        if bytes.len() != self.len {
            return Err(io::Error::other("a recorded buffer is damaged"));
        }
        if let Some(base) = &self.base {
            xor(&mut bytes, &base.bytes(keep)?);
        }
        Ok(bytes.into())
    }

    fn drop_raw(&self, kept: &mut Kept) {
        if let Some(raw) = kept.raw.take() {
            self.shared.held.fetch_sub(raw.len(), Ordering::Relaxed);
        }
    }

    /// Take less memory, by compressing where that helps.
    pub fn pack(&self) -> io::Result<()> {
        if self.recipe.is_some() {
            self.drop_raw(&mut lock(&self.kept));
            return Ok(());
        }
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
        if self.recipe.is_some() {
            return self.pack();
        }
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

    /// Whether this is what storing the recipe would give.
    pub fn is_made_by(&self, recipe: &Recipe) -> bool {
        self.recipe.as_ref().is_some_and(|own| own.is(recipe))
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
        self.shared.remove_record(BLOB_RECORD);
        if self.recipe.is_some() {
            self.shared.recipes.fetch_sub(1, Ordering::Relaxed);
        } else {
            self.shared.bytes.fetch_sub(self.len, Ordering::Relaxed);
        }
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
    if shared.total_bytes() <= budget {
        return Ok(());
    }
    // Some room to spare, or the next frame would be over the budget again
    let target = budget - budget / 10;
    for step in [Blob::pack, Blob::spill] {
        for blob in later.iter().rev() {
            if shared.total_bytes() <= target || superseded() {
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
    pub live_recipes: usize,
    pub live_bytes: usize,
    pub held_bytes: usize,
    pub record_bytes: usize,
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
        let dtype = self.known_dtype(dtype);
        let (base, since_base) = match last {
            // Without its bytes a recipe would have to be followed for each difference
            Some(last) if last.recipe.is_none() && last.fits(&dtype, bytes.len()) => {
                match &last.base {
                    None => (Some(Arc::clone(last)), 1),
                    Some(base) if last.since_base < KEYFRAME_EVERY - 1 => {
                        (Some(Arc::clone(base)), last.since_base + 1)
                    }
                    Some(_) => (None, 0),
                }
            }
            _ => (None, 0),
        };
        let id = self.next_id();
        let blob = self.new_blob(id, dtype, bytes, base, since_base);
        self.by_hash.insert(hash, Arc::downgrade(&blob));
        if self.by_hash.len() > self.sweep_at {
            self.by_hash.retain(|_, blob| blob.strong_count() > 0);
            self.sweep_at = (self.by_hash.len() * 2).max(FIRST_SWEEP);
        }
        blob
    }

    /// A blob which holds how to make its `len` bytes. The caller has checked with
    /// [`Recipe::gives`] that they are the right ones.
    ///
    /// It is not found by its content, so it never becomes the end of a recipe.
    pub fn store_recipe(&mut self, dtype: &str, len: usize, recipe: Recipe) -> Arc<Blob> {
        let dtype = self.known_dtype(dtype);
        let id = self.next_id();
        self.revive_recipe(id, &dtype, len, recipe)
    }

    /// A blob which was written somewhere else and is needed again. It takes back its
    /// id, so it has to hold what it held then.
    pub(crate) fn revive(&self, id: u64, dtype: &Arc<str>, bytes: &[u8]) -> Arc<Blob> {
        self.new_blob(id, Arc::clone(dtype), bytes, None, 0)
    }

    pub(crate) fn revive_recipe(
        &self,
        id: u64,
        dtype: &Arc<str>,
        len: usize,
        recipe: Recipe,
    ) -> Arc<Blob> {
        self.shared.recipes.fetch_add(1, Ordering::Relaxed);
        self.count(Blob {
            id,
            dtype: Arc::clone(dtype),
            len,
            base: None,
            since_base: 0,
            recipe: Some(recipe),
            kept: Mutex::default(),
            shared: Arc::clone(&self.shared),
        })
    }

    fn known_dtype(&mut self, dtype: &str) -> Arc<str> {
        if let Some(known) = self.dtypes.get(dtype) {
            return Arc::clone(known);
        }
        let new: Arc<str> = Arc::from(dtype);
        self.dtypes.insert(Arc::clone(&new));
        new
    }

    fn next_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn new_blob(
        &self,
        id: u64,
        dtype: Arc<str>,
        bytes: &[u8],
        base: Option<Arc<Blob>>,
        since_base: u8,
    ) -> Arc<Blob> {
        self.shared.bytes.fetch_add(bytes.len(), Ordering::Relaxed);
        self.shared.held.fetch_add(bytes.len(), Ordering::Relaxed);
        self.count(Blob {
            id,
            dtype,
            len: bytes.len(),
            base,
            since_base,
            recipe: None,
            kept: Mutex::new(Kept {
                raw: Some(bytes.into()),
                ..Kept::default()
            }),
            shared: Arc::clone(&self.shared),
        })
    }

    fn count(&self, blob: Blob) -> Arc<Blob> {
        self.shared.blobs.fetch_add(1, Ordering::Relaxed);
        self.shared.add_record(BLOB_RECORD);
        Arc::new(blob)
    }

    pub fn stats(&self) -> BlobStats {
        BlobStats {
            live_blobs: self.shared.blobs.load(Ordering::Relaxed),
            live_recipes: self.shared.recipes.load(Ordering::Relaxed),
            live_bytes: self.shared.bytes.load(Ordering::Relaxed),
            held_bytes: self.shared.held_bytes(),
            record_bytes: self.shared.records.load(Ordering::Relaxed),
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
                live_recipes: 0,
                live_bytes: 4,
                held_bytes: 4,
                record_bytes: BLOB_RECORD,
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

    fn blend(ends: [&Arc<Blob>; 2], alpha: f64) -> (Recipe, Vec<u8>) {
        let recipe = Recipe {
            ends: Arc::new(ends.map(Arc::clone)),
            alpha,
            rules: Arc::new(BlendRules::new(4, Vec::new()).unwrap()),
        };
        let mut bytes = vec![0; ends[0].len()];
        let [start, end] = ends.map(|end| end.read().unwrap());
        recipe.rules.blend(&start, &end, alpha, &mut bytes).unwrap();
        (recipe, bytes)
    }

    fn ends(store: &mut BlobStore) -> [Arc<Blob>; 2] {
        [1_u16, 3].map(|factor| {
            let floats = (0..2000_u16).map(|i| f32::from(i * factor));
            let bytes: Vec<u8> = floats.flat_map(f32::to_le_bytes).collect();
            store.store("f4", &bytes, None)
        })
    }

    #[test]
    fn a_recipe_gives_its_bytes_from_packed_ends() {
        let mut store = BlobStore::new();
        let [start, end] = ends(&mut store);
        let (recipe, bytes) = blend([&start, &end], 0.3);
        assert!(recipe.gives("f4", &bytes) && !recipe.gives("i4", &bytes));
        let before = store.stats();
        let blob = store.store_recipe("f4", bytes.len(), recipe);
        assert_eq!(store.stats().live_bytes, before.live_bytes);
        assert_eq!(store.stats().held_bytes, before.held_bytes);

        let blobs = [start, end, blob];
        for step in [Blob::pack, Blob::spill] {
            blobs.iter().for_each(|blob| step(blob).unwrap());
            assert_eq!(*blobs[2].peek().unwrap(), bytes[..]);
        }
        assert_eq!(store.stats().held_bytes, 0);
        // Reading ahead makes the bytes, and packing lets go of them without a trace
        let disk = store.stats().disk_bytes;
        keep_within(&store.shared(), &blobs, 3, usize::MAX, || false).unwrap();
        assert!(lock(&blobs[2].kept).raw.is_some());
        blobs[2].spill().unwrap();
        assert_eq!(store.stats().disk_bytes, disk);
        assert_eq!(store.stats().held_bytes, 2 * bytes.len());
        drop(blobs);
        assert_eq!(store.stats(), BlobStats::default());
    }

    #[test]
    fn recipes_are_never_built_upon() {
        let mut store = BlobStore::new();
        let [start, end] = ends(&mut store);
        let (recipe, bytes) = blend([&start, &end], 0.5);
        let made = store.store_recipe("f4", bytes.len(), recipe);
        // Neither for the difference of the next record, nor by having the same content
        let mut next = bytes.clone();
        next[0] ^= 1;
        assert!(store.store("f4", &next, Some(&made)).base.is_none());
        let plain = store.store("f4", &bytes, Some(&made));
        assert!(plain.recipe().is_none() && plain.equals(&made));
        // Nor as an end, and the ends of a blend are no recipes either
        let (chained, bytes) = blend([&made, &end], 0.5);
        assert!(!chained.gives("f4", &bytes));
        for alpha in [0.0, 1.0] {
            let (recipe, bytes) = blend([&start, &end], alpha);
            assert!(!recipe.gives("f4", &bytes));
        }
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
