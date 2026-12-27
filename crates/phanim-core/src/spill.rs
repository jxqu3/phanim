//! A temporary file for recorded buffers which do not fit in memory.
//!
//! The file has no name to find it by and is gone when the process ends, also
//! after a crash.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

/// A stretch of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    offset: u64,
    len: u64,
}

impl Extent {
    pub fn len(self) -> u64 {
        self.len
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Default)]
pub struct SpillFile {
    file: Option<File>,
    end: u64,
    /// Stretches which were given back, by their offset. No two touch.
    free: BTreeMap<u64, u64>,
}

impl SpillFile {
    pub fn write(&mut self, bytes: &[u8]) -> io::Result<Extent> {
        let extent = self.allocate(bytes.len() as u64);
        let written = self
            .at(extent.offset)
            .and_then(|file| file.write_all(bytes));
        if let Err(error) = written {
            self.release(extent);
            return Err(error);
        }
        Ok(extent)
    }

    pub fn read(&mut self, extent: Extent) -> io::Result<Vec<u8>> {
        let len = usize::try_from(extent.len).map_err(io::Error::other)?;
        let mut bytes = vec![0; len];
        self.at(extent.offset)?.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// Give a stretch back, for a later write to use.
    pub fn release(&mut self, extent: Extent) {
        let Extent {
            mut offset,
            mut len,
        } = extent;
        if let Some((&before, &size)) = self.free.range(..offset).next_back()
            && before + size == offset
        {
            self.free.remove(&before);
            offset = before;
            len += size;
        }
        if let Some(size) = self.free.remove(&(offset + len)) {
            len += size;
        }
        if offset + len == self.end {
            self.end = offset;
            if let Some(file) = &self.file {
                // Only to give the space back to the disk
                let _ = file.set_len(offset);
            }
        } else {
            self.free.insert(offset, len);
        }
    }

    /// The smallest free stretch which is large enough, or the end of the file.
    fn allocate(&mut self, len: u64) -> Extent {
        let best = self
            .free
            .iter()
            .filter(|&(_, &size)| size >= len)
            .min_by_key(|&(_, &size)| size)
            .map(|(&offset, &size)| (offset, size));
        let Some((offset, size)) = best else {
            let offset = self.end;
            self.end += len;
            return Extent { offset, len };
        };
        self.free.remove(&offset);
        if size > len {
            self.free.insert(offset + len, size - len);
        }
        Extent { offset, len }
    }

    fn at(&mut self, offset: u64) -> io::Result<&mut File> {
        let file = match &mut self.file {
            Some(file) => file,
            empty => empty.insert(tempfile::tempfile()?),
        };
        file.seek(SeekFrom::Start(offset))?;
        Ok(file)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_given_back_are_used_again_and_join() {
        let mut spill = SpillFile::default();
        let first = spill.write(&[1; 100]).unwrap();
        let second = spill.write(&[2; 50]).unwrap();
        let third = spill.write(&[3; 100]).unwrap();
        assert_eq!(spill.read(second).unwrap(), [2; 50]);
        spill.release(first);
        spill.release(second);
        // Both together have room for this one
        let joined = spill.write(&[4; 150]).unwrap();
        assert_eq!(joined.offset, 0);
        assert_eq!(spill.read(joined).unwrap(), [4; 150]);
        assert_eq!(spill.read(third).unwrap(), [3; 100]);
        spill.release(third);
        spill.release(joined);
        assert_eq!(spill.end, 0);
        assert!(spill.free.is_empty());
    }
}
