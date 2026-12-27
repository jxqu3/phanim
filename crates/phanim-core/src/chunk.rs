//! Recorded frames packed into one table.
//!
//! Each frame costs little next to a mesh, but an hour has 216000 of them, with a
//! node for each member which changed and one or two [`Blob`]s for that. Here a run of
//! frames becomes one stretch of bytes, which is a [`Blob`] itself and so is
//! compressed and moved to the temporary file like any other.
//!
//! What does not fit in bytes stays beside the table: whole nodes which all of the
//! frames share and the attributes, which are Python objects and only known by their
//! index here, and buffers which are large or in use throughout.

use std::collections::HashMap;
use std::io;
use std::sync::Arc;

use crate::geometry::BlendRules;
use crate::timeline::{Blob, BlobStore, Recipe};

/// Larger buffers stay blobs of their own. They are packed well enough alone, and are
/// then not read when another frame of the chunk is needed.
const MAX_INLINE: usize = 4096;

/// One recorded member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Which mobject it is, and which attributes it has. Up to the caller.
    pub member: u32,
    pub attributes: u32,
    pub generic: bool,
    /// Its data and its uniforms, as places in `Frames::blobs`.
    pub fields: [u32; 2],
    /// Below `Frames::held`, these name what the caller holds. The others are rows,
    /// counted from there, and come before this one.
    pub children: Vec<u32>,
}

/// A run of frames, with everything named by its place.
#[derive(Debug, Default)]
pub struct Frames {
    pub held: u32,
    /// The roots of each frame, named like children.
    pub roots: Vec<Vec<u32>>,
    pub rows: Vec<Row>,
    pub blobs: Vec<Arc<Blob>>,
}

/// The two ends of a recipe and its rules.
type Blend = (Arc<[Arc<Blob>; 2]>, Arc<BlendRules>);

/// The same as [`Frames`], in little memory.
#[derive(Debug)]
pub struct PackedFrames {
    table: Arc<Blob>,
    kept: Vec<Arc<Blob>>,
    blends: Vec<Blend>,
    dtypes: Vec<Arc<str>>,
}

const KEPT: u32 = 0;
const INLINE: u32 = 1;
const RECIPE: u32 = 2;

fn damaged() -> io::Error {
    io::Error::other("a table of recorded frames is damaged")
}

fn small(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(io::Error::other)
}

/// The place of a value in a list, where it is added if it is new.
fn place<T>(list: &mut Vec<T>, value: T, same: impl Fn(&T, &T) -> bool) -> io::Result<u32> {
    let found = list.iter().rposition(|other| same(other, &value));
    small(found.unwrap_or_else(|| {
        list.push(value);
        list.len() - 1
    }))
}

fn split(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

fn join([low, high]: [u32; 2]) -> u64 {
    u64::from(low) | u64::from(high) << 32
}

/// Numbers which are much like the one before, written as the differences.
#[derive(Default)]
struct Writer(Vec<u32>);

impl Writer {
    fn column(&mut self, values: impl Iterator<Item = u32>) {
        let mut last = 0;
        self.0.extend(values.map(|value| {
            let difference = value.wrapping_sub(last);
            last = value;
            difference
        }));
    }

    /// The first bytes of all numbers, then the second ones and so on. High bytes are
    /// mostly zero, and only pack well next to each other.
    fn bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(self.0.len() * 4);
        for plane in 0..4 {
            bytes.extend(self.0.iter().map(|word| word.to_le_bytes()[plane]));
        }
        bytes
    }
}

struct Reader {
    words: Vec<u32>,
    at: usize,
}

impl Reader {
    fn new(bytes: &[u8]) -> Self {
        let mut words = vec![0; bytes.len() / 4];
        if !words.is_empty() {
            for (plane, bytes) in bytes.chunks_exact(words.len()).enumerate() {
                for (word, byte) in words.iter_mut().zip(bytes) {
                    *word |= u32::from(*byte) << (8 * plane);
                }
            }
        }
        Self { words, at: 0 }
    }

    fn take(&mut self, count: usize) -> io::Result<&mut [u32]> {
        let start = self.at;
        self.at += count;
        self.words.get_mut(start..self.at).ok_or_else(damaged)
    }

    fn column(&mut self, count: usize) -> io::Result<Vec<u32>> {
        let mut last = 0_u32;
        let differences = self.take(count)?;
        Ok(differences
            .iter()
            .map(|difference| {
                last = last.wrapping_add(*difference);
                last
            })
            .collect())
    }

    fn columns<const N: usize>(&mut self, count: usize) -> io::Result<[Vec<u32>; N]> {
        let mut columns = [const { Vec::new() }; N];
        for column in &mut columns {
            *column = self.column(count)?;
        }
        Ok(columns)
    }

    /// Lists with these lengths, one after the other.
    fn lists(&mut self, lengths: &[u32]) -> io::Result<Vec<Vec<u32>>> {
        let total = lengths.iter().map(|length| *length as usize).sum();
        let mut values = self.column(total)?.into_iter();
        Ok(lengths
            .iter()
            .map(|length| values.by_ref().take(*length as usize).collect())
            .collect())
    }
}

/// The bytes as numbers, filled up with zeros.
fn words(bytes: &[u8]) -> Vec<u32> {
    let (whole, rest) = bytes.as_chunks::<4>();
    let mut words: Vec<u32> = whole.iter().map(|word| u32::from_le_bytes(*word)).collect();
    if !rest.is_empty() {
        let mut last = [0; 4];
        last[..rest.len()].copy_from_slice(rest);
        words.push(u32::from_le_bytes(last));
    }
    words
}

impl PackedFrames {
    pub fn new(store: &mut BlobStore, frames: &Frames) -> io::Result<Self> {
        let used = |index: usize| {
            // Rows of the frame, without what is below: the caller lists whole trees
            let mut seen = vec![false; frames.blobs.len()];
            let mut stack = frames.roots.get(index).cloned().unwrap_or_default();
            let mut visited = vec![false; frames.rows.len()];
            while let Some(link) = stack.pop() {
                let Some(row) = link.checked_sub(frames.held).map(|row| row as usize) else {
                    continue;
                };
                if !std::mem::replace(&mut visited[row], true) {
                    for field in frames.rows[row].fields {
                        seen[field as usize] = true;
                    }
                    stack.extend(&frames.rows[row].children);
                }
            }
            seen
        };
        let (first, last) = (used(0), used(frames.roots.len().saturating_sub(1)));

        // Of whom each buffer is, to find the one it differs little from
        let mut owners = vec![(0, 0); frames.blobs.len()];
        for row in &frames.rows {
            for (field, blob) in row.fields.iter().enumerate() {
                owners[*blob as usize] = (row.member, field);
            }
        }
        let mut before: HashMap<(u32, usize), (u32, Vec<u32>)> = HashMap::new();
        let (mut kept, mut blends, mut dtypes) = (Vec::new(), Vec::new(), Vec::new());
        let mut contents = Writer::default();
        // What it is, its id twice, and what depends on the first
        let mut entries: Vec<[u32; 8]> = Vec::with_capacity(frames.blobs.len());
        for (index, blob) in frames.blobs.iter().enumerate() {
            let [low, high] = split(blob.id());
            let throughout = first[index] && last[index];
            if let Some(recipe) = blob.recipe() {
                let blend = (Arc::clone(&recipe.ends), Arc::clone(&recipe.rules));
                let blend = place(&mut blends, blend, |left: &Blend, right| {
                    Arc::ptr_eq(&left.0, &right.0) && Arc::ptr_eq(&left.1, &right.1)
                })?;
                let dtype = place(&mut dtypes, Arc::clone(blob.dtype()), PartialEq::eq)?;
                let [alpha, rest] = split(recipe.alpha.to_bits());
                let len = small(blob.len())?;
                entries.push([RECIPE, low, high, dtype, len, blend, alpha, rest]);
            } else if throughout || blob.len() > MAX_INLINE {
                entries.push([KEPT, low, high, small(kept.len())?, 0, 0, 0, 0]);
                kept.push(Arc::clone(blob));
            } else {
                let own = words(&blob.peek()?);
                let last = before.get(&owners[index]);
                let last = last.filter(|(_, last)| last.len() == own.len());
                let base = last.map_or(0, |(base, _)| base + 1);
                contents.0.extend(
                    own.iter()
                        .enumerate()
                        .map(|(place, word)| word ^ last.map_or(0, |(_, last)| last[place])),
                );
                before.insert(owners[index], (small(index)?, own));
                let dtype = place(&mut dtypes, Arc::clone(blob.dtype()), PartialEq::eq)?;
                let len = small(blob.len())?;
                entries.push([INLINE, low, high, dtype, len, base, 0, 0]);
            }
        }

        let mut table = Writer(vec![
            frames.held,
            small(frames.roots.len())?,
            small(frames.rows.len())?,
            small(entries.len())?,
        ]);
        let rows = &frames.rows;
        for list in [
            frames.roots.iter().collect::<Vec<_>>(),
            rows.iter().map(|row| &row.children).collect(),
        ] {
            table.column(list.iter().map(|links| links.len() as u32));
            table.column(list.iter().flat_map(|links| links.iter().copied()));
        }
        table.column(rows.iter().map(|row| row.member));
        table.column(rows.iter().map(|row| row.attributes));
        table.column(rows.iter().map(|row| u32::from(row.generic)));
        for field in 0..2 {
            table.column(rows.iter().map(|row| row.fields[field]));
        }
        for column in 0..8 {
            table.column(entries.iter().map(|entry| entry[column]));
        }
        table.0.append(&mut contents.0);
        Ok(Self {
            table: store.store("frames", &table.bytes(), None),
            kept,
            blends,
            dtypes,
        })
    }

    /// The frames again. Buffers which were in the table are new blobs with the old ids.
    pub fn unpack(&self, store: &mut BlobStore) -> io::Result<Frames> {
        let mut table = Reader::new(&self.table.peek()?);
        let &mut [held, frames, rows, entries] = table.take(4)? else {
            return Err(damaged());
        };
        let (rows, entries) = (rows as usize, entries as usize);
        let lengths = table.column(frames as usize)?;
        let roots = table.lists(&lengths)?;
        let lengths = table.column(rows)?;
        let children = table.lists(&lengths)?;
        let [member, attributes, generic, data, uniforms] = table.columns(rows)?;
        let columns: [_; 8] = table.columns(entries)?;
        let entries = (0..entries).map(|index| columns.each_ref().map(|column| column[index]));

        let mut blobs = Vec::with_capacity(entries.len());
        let mut contents: Vec<Vec<u32>> = Vec::with_capacity(entries.len());
        for [kind, low, high, a, b, c, d, e] in entries {
            let id = join([low, high]);
            let mut content = Vec::new();
            blobs.push(if kind == KEPT {
                Arc::clone(self.kept.get(a as usize).ok_or_else(damaged)?)
            } else {
                let dtype = self.dtypes.get(a as usize).ok_or_else(damaged)?;
                let len = b as usize;
                if kind == RECIPE {
                    let (ends, rules) = self.blends.get(c as usize).ok_or_else(damaged)?;
                    let recipe = Recipe {
                        ends: Arc::clone(ends),
                        alpha: f64::from_bits(join([d, e])),
                        rules: Arc::clone(rules),
                    };
                    store.revive_recipe(id, dtype, len, recipe)
                } else {
                    content = table.take(len.div_ceil(4))?.to_vec();
                    if let Some(base) = c.checked_sub(1) {
                        let base = contents.get(base as usize).ok_or_else(damaged)?;
                        for (word, base) in content.iter_mut().zip(base) {
                            *word ^= base;
                        }
                    }
                    let bytes: Vec<u8> = content.iter().flat_map(|w| w.to_le_bytes()).collect();
                    store.revive(id, dtype, &bytes[..len])
                }
            });
            contents.push(content);
        }
        let rows = children
            .into_iter()
            .enumerate()
            .map(|(index, children)| Row {
                member: member[index],
                attributes: attributes[index],
                generic: generic[index] != 0,
                fields: [data[index], uniforms[index]],
                children,
            })
            .collect();
        Ok(Frames {
            held,
            roots,
            rows,
            blobs,
        })
    }

    /// The packed frames themselves.
    pub fn table(&self) -> &Arc<Blob> {
        &self.table
    }

    /// The buffers beside the table, those which recipes need among them.
    pub fn kept(&self) -> impl Iterator<Item = &Arc<Blob>> {
        let ends = self.blends.iter().flat_map(|(ends, _)| ends.iter());
        ends.chain(&self.kept)
    }
}

/// How many bytes of these buffers would be written into a table, at most.
pub fn inline_size(blob: &Blob) -> usize {
    if blob.recipe().is_some() || blob.len() > MAX_INLINE {
        0
    } else {
        blob.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moving(store: &mut BlobStore) -> Frames {
        let rules = Arc::new(BlendRules::new(4, Vec::new()).unwrap());
        let large: Vec<u8> = (0..2000_u16)
            .flat_map(|i| f32::from(i).to_le_bytes())
            .collect();
        let far: Vec<u8> = (0..2000_u16)
            .flat_map(|i| f32::from(i * 3).to_le_bytes())
            .collect();
        let ends = Arc::new([&large, &far].map(|bytes| store.store("f4", bytes, None)));
        let mut frames = Frames {
            held: 2,
            ..Frames::default()
        };
        // One which stays, one of an odd size, one which moves and one which is blended
        frames.blobs.push(store.store("f4", &[7; 64], None));
        for index in 0..10_u8 {
            let at = frames.blobs.len() as u32;
            let mut own = [3_u8; 41];
            own[usize::from(index)] = index;
            frames.blobs.push(store.store("u1", &own, None));
            own[40] = 200;
            frames
                .blobs
                .push(store.store("f4", &own[..40 - 8 * usize::from(index % 2)], None));
            let alpha = f64::from(index + 1) / 11.0;
            let recipe = Recipe {
                ends: Arc::clone(&ends),
                alpha,
                rules: Arc::clone(&rules),
            };
            frames
                .blobs
                .push(store.store_recipe("f4", large.len(), recipe));
            let row = frames.rows.len() as u32 + frames.held;
            frames.rows.push(Row {
                member: 5,
                attributes: u32::from(index / 3),
                generic: index == 4,
                fields: [at, 0],
                children: vec![1],
            });
            frames.rows.push(Row {
                member: 1,
                attributes: 9,
                generic: false,
                fields: [at + 1, at + 2],
                children: vec![row, 0],
            });
            frames.roots.push(vec![0, row + 1]);
        }
        // A frame without anything, and one with a large buffer
        frames.roots.push(Vec::new());
        let at = frames.blobs.len() as u32;
        frames
            .blobs
            .push(store.store("f4", &[&large[..], &[1; 4]].concat(), None));
        frames.rows.push(Row {
            member: 1,
            attributes: 9,
            generic: false,
            fields: [at, 0],
            children: Vec::new(),
        });
        frames.roots.push(vec![frames.rows.len() as u32 + 1]);
        frames
    }

    #[test]
    fn packed_frames_come_back_with_their_ids_and_bytes() {
        let mut store = BlobStore::new();
        let frames = moving(&mut store);
        let contents: Vec<_> = frames
            .blobs
            .iter()
            .map(|blob| (blob.id(), blob.dtype().clone(), blob.peek().unwrap()))
            .collect();
        let packed = PackedFrames::new(&mut store, &frames).unwrap();
        let (roots, rows) = (frames.roots.clone(), frames.rows.clone());
        let before = store.stats();
        drop(frames);
        // Only what lies beside the table is still a blob
        assert_eq!(store.stats().live_recipes, 0);
        assert!(store.stats().live_blobs <= 5);
        assert!(store.stats().record_bytes < before.record_bytes / 4);
        for step in [Blob::read, |blob: &Blob| blob.spill().and(blob.peek())] {
            step(packed.table()).unwrap();
            packed.kept().for_each(|blob| blob.spill().unwrap());
            let again = packed.unpack(&mut store).unwrap();
            assert_eq!((&again.roots, &again.rows, again.held), (&roots, &rows, 2));
            for (blob, (id, dtype, bytes)) in again.blobs.iter().zip(&contents) {
                assert_eq!((blob.id(), blob.dtype()), (*id, dtype));
                assert_eq!(blob.peek().unwrap(), *bytes);
            }
        }
        // Ids given out later do not meet them
        assert!(
            contents
                .iter()
                .all(|(id, ..)| *id < store.store("f4", b"new!", None).id())
        );
        drop(packed);
        assert_eq!(store.stats().live_blobs, 0);
        assert_eq!(store.stats().record_bytes, 0);
    }
}
