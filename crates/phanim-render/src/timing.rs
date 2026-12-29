//! Opt-in timing of one frame's sections, on the GPU and on the CPU.
//!
//! A timestamp is written between sections of the frame's command encoder;
//! each section's time is the gap since the previous mark. Nothing is written
//! unless timing is switched on.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, MapMode, PollType, QuerySet,
    QuerySetDescriptor, QueryType, Queue,
};

/// Marks past this are left out, which only a long list of effects can reach.
const MAX_MARKS: u32 = 64;
const BUFFER_SIZE: u64 = MAX_MARKS as u64 * wgpu::QUERY_SIZE as u64;
/// How many frames may wait for their times at once.
const SLOTS: usize = 4;

/// The features a device needs for [`GpuTimer`].
pub const TIMING_FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

/// A section and its milliseconds. `"post/bloom"` is the part `bloom` of the section `post`.
pub type Section = (&'static str, f64);

/// What to do about a frame when the times of too many earlier ones are still on their way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WhenBusy {
    /// Wait for the GPU, so that every frame is timed.
    Wait,
    /// Leave the frame out, so that timing never holds up a preview.
    Skip,
}

const PENDING: u8 = 0;
const MAPPED: u8 = 1;
const FAILED: u8 = 2;

/// A frame whose times are on their way.
struct Sent {
    /// Counts up, unlike the caller's frame numbers.
    order: u64,
    frame: u64,
    labels: Vec<&'static str>,
    state: Arc<AtomicU8>,
}

struct Slot {
    read: Buffer,
    sent: Option<Sent>,
}

pub struct GpuTimer {
    queries: QuerySet,
    resolve: Buffer,
    /// Milliseconds per timestamp tick.
    tick: f64,
    when_busy: WhenBusy,
    slots: Vec<Slot>,
    /// The slot, frame and labels of the frame being encoded. The first label is unused.
    current: Option<(usize, u64, Vec<&'static str>)>,
    frames: u64,
    /// The frame read by [`Self::read_last`] before, to read it again.
    last: Vec<Section>,
}

impl GpuTimer {
    /// `None` if the device cannot time anything.
    pub fn new(device: &Device, queue: &Queue, when_busy: WhenBusy) -> Option<Self> {
        if !device.features().contains(TIMING_FEATURES) {
            return None;
        }
        let buffer = |label, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: BUFFER_SIZE,
                usage,
                mapped_at_creation: false,
            })
        };
        Some(Self {
            queries: device.create_query_set(&QuerySetDescriptor {
                label: Some("phanim timing"),
                ty: QueryType::Timestamp,
                count: MAX_MARKS,
            }),
            resolve: buffer(
                "phanim timing resolve",
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            ),
            tick: f64::from(queue.get_timestamp_period()) / 1e6,
            when_busy,
            slots: (0..SLOTS)
                .map(|_| Slot {
                    read: buffer(
                        "phanim timing read",
                        BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                    ),
                    sent: None,
                })
                .collect(),
            current: None,
            frames: 0,
            last: Vec::new(),
        })
    }

    pub fn when_busy(&self) -> WhenBusy {
        self.when_busy
    }

    /// Write the starting timestamp of a frame.
    pub fn start(&mut self, device: &Device, encoder: &mut CommandEncoder, frame: u64) {
        self.current = None;
        self.last.clear();
        if let Some(slot) = self.find_slot(device) {
            self.current = Some((slot, frame, Vec::new()));
            self.mark(encoder, "");
        }
    }

    /// A free slot, or that of the oldest frame, whose times nobody took.
    fn find_slot(&mut self, device: &Device) -> Option<usize> {
        if let Some(free) = self.slots.iter().position(|slot| slot.sent.is_none()) {
            return Some(free);
        }
        let oldest = self.by_age()[0];
        let wait = self.when_busy == WhenBusy::Wait;
        self.finish_slot(device, oldest, wait).ok()?;
        self.slots[oldest].sent.is_none().then_some(oldest)
    }

    /// The slots in use, the oldest frame first.
    fn by_age(&self) -> Vec<usize> {
        let mut used: Vec<_> = (self.slots.iter().enumerate())
            .filter_map(|(index, slot)| slot.sent.as_ref().map(|sent| (sent.order, index)))
            .collect();
        used.sort_unstable();
        used.into_iter().map(|(_, index)| index).collect()
    }

    /// End the section called `label`.
    pub fn mark(&mut self, encoder: &mut CommandEncoder, label: &'static str) {
        if let Some((_, _, labels)) = &mut self.current
            && (labels.len() as u32) < MAX_MARKS
        {
            encoder.write_timestamp(&self.queries, labels.len() as u32);
            labels.push(label);
        }
    }

    pub fn finish(&self, encoder: &mut CommandEncoder) {
        if let Some((slot, _, labels)) = &self.current {
            let count = labels.len() as u32;
            encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(
                &self.resolve,
                0,
                &self.slots[*slot].read,
                0,
                BUFFER_SIZE,
            );
        }
    }

    /// Ask for the times of the frame, once its commands are submitted.
    pub fn submitted(&mut self) {
        let Some((slot, frame, labels)) = self.current.take() else {
            return;
        };
        self.frames += 1;
        let state = Arc::new(AtomicU8::new(PENDING));
        let done = state.clone();
        let slot = &mut self.slots[slot];
        slot.read.slice(..).map_async(MapMode::Read, move |result| {
            done.store(
                if result.is_ok() { MAPPED } else { FAILED },
                Ordering::Release,
            );
        });
        slot.sent = Some(Sent {
            order: self.frames,
            frame,
            labels,
            state,
        });
    }

    /// Read a slot and free it. Returns `None` if its times are not there yet.
    fn finish_slot(
        &mut self,
        device: &Device,
        index: usize,
        wait: bool,
    ) -> Result<Option<(u64, Vec<Section>)>, String> {
        let slot = &mut self.slots[index];
        let Some(sent) = &slot.sent else {
            return Ok(None);
        };
        if sent.state.load(Ordering::Acquire) == PENDING {
            let how = if wait {
                PollType::wait_indefinitely()
            } else {
                PollType::Poll
            };
            device
                .poll(how)
                .map_err(|e| format!("device poll failed: {e}"))?;
        }
        let state = sent.state.load(Ordering::Acquire);
        if state == PENDING {
            return Ok(None);
        }
        let sent = slot.sent.take().expect("the slot is in use");
        if state == FAILED {
            return Err("failed to map timing buffer".to_string());
        }
        let ticks: Vec<u64> = {
            let view = slot
                .read
                .slice(..)
                .get_mapped_range()
                .map_err(|e| format!("mapped range failed: {e}"))?;
            view.chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8-byte chunk")))
                .collect()
        };
        slot.read.unmap();
        Ok(Some((
            sent.frame,
            sections(&sent.labels, &ticks, self.tick),
        )))
    }

    /// The frames whose times have arrived since the last call, without waiting.
    pub fn take(&mut self, device: &Device) -> Result<Vec<(u64, Vec<Section>)>, String> {
        let mut frames = Vec::new();
        for index in self.by_age() {
            match self.finish_slot(device, index, false)? {
                Some(frame) => frames.push(frame),
                // Later ones are not there either
                None => break,
            }
        }
        Ok(frames)
    }

    /// Wait for the last timed frame and return its sections.
    pub fn read_last(&mut self, device: &Device) -> Result<Vec<Section>, String> {
        for index in self.by_age() {
            if let Some((_, sections)) = self.finish_slot(device, index, true)? {
                self.last = sections;
            }
        }
        Ok(self.last.clone())
    }
}

fn sections(labels: &[&'static str], ticks: &[u64], tick: f64) -> Vec<Section> {
    (1..labels.len())
        .map(|i| {
            (
                labels[i],
                ticks[i].saturating_sub(ticks[i - 1]) as f64 * tick,
            )
        })
        .collect()
}

/// Add up the parts of each section, and sections which came more than once.
pub fn whole_sections(parts: &[Section]) -> Vec<Section> {
    let mut whole: Vec<Section> = Vec::new();
    for (label, ms) in parts {
        let name = label.split('/').next().unwrap_or(label);
        match whole.iter_mut().find(|(known, _)| *known == name) {
            Some((_, sum)) => *sum += ms,
            None => whole.push((name, *ms)),
        }
    }
    whole
}

/// How long the stages of a frame take on the CPU.
pub(crate) struct CpuTimer {
    last: Instant,
    laps: Vec<Section>,
}

impl CpuTimer {
    pub fn new() -> Self {
        Self {
            last: Instant::now(),
            laps: Vec::new(),
        }
    }

    pub fn start(&mut self) {
        self.laps.clear();
        self.last = Instant::now();
    }

    /// End the stage called `label`.
    pub fn lap(&mut self, label: &'static str) {
        let now = Instant::now();
        self.laps
            .push((label, now.duration_since(self.last).as_secs_f64() * 1e3));
        self.last = now;
    }

    pub fn laps(&self) -> &[Section] {
        &self.laps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_are_the_gaps_between_marks_and_parts_add_up() {
        let labels = ["", "scene", "post/bloom", "post/curve", "post/bloom"];
        // A clock that went back counts as no time
        let parts = sections(&labels, &[10, 30, 35, 34, 38, 0, 0], 0.5);
        assert_eq!(
            parts,
            [
                ("scene", 10.0),
                ("post/bloom", 2.5),
                ("post/curve", 0.0),
                ("post/bloom", 2.0)
            ]
        );
        assert_eq!(whole_sections(&parts), [("scene", 10.0), ("post", 4.5)]);
    }
}
