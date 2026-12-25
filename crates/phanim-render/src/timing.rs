//! Opt-in GPU timing of one frame's sections, for benchmarks.
//!
//! A timestamp is written between sections of the frame's command encoder;
//! each section's time is the gap since the previous mark. Nothing is written
//! unless timing is switched on.

use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, MapMode, PollType, QuerySet,
    QuerySetDescriptor, QueryType,
};

const MAX_MARKS: u32 = 24;
const BUFFER_SIZE: u64 = MAX_MARKS as u64 * wgpu::QUERY_SIZE as u64;

/// The features a device needs for [`GpuTimer`].
pub const TIMING_FEATURES: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY.union(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);

pub(crate) struct GpuTimer {
    queries: QuerySet,
    resolve: Buffer,
    read: Buffer,
    /// One label per mark; the first mark's label is unused.
    labels: Vec<&'static str>,
}

impl GpuTimer {
    pub(crate) fn new(device: &Device) -> Self {
        let buffer = |label, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: BUFFER_SIZE,
                usage,
                mapped_at_creation: false,
            })
        };
        Self {
            queries: device.create_query_set(&QuerySetDescriptor {
                label: Some("phanim timing"),
                ty: QueryType::Timestamp,
                count: MAX_MARKS,
            }),
            resolve: buffer(
                "phanim timing resolve",
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            ),
            read: buffer(
                "phanim timing read",
                BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            ),
            labels: Vec::new(),
        }
    }

    /// Forget the previous frame and write the starting timestamp.
    pub(crate) fn start(&mut self, encoder: &mut CommandEncoder) {
        self.labels.clear();
        self.mark(encoder, "");
    }

    /// End the section called `label`.
    pub(crate) fn mark(&mut self, encoder: &mut CommandEncoder, label: &'static str) {
        let index = self.labels.len() as u32;
        debug_assert!(
            index < MAX_MARKS,
            "no room to time '{label}', raise MAX_MARKS"
        );
        if index < MAX_MARKS {
            encoder.write_timestamp(&self.queries, index);
            self.labels.push(label);
        }
    }

    pub(crate) fn finish(&self, encoder: &mut CommandEncoder) {
        let count = self.labels.len() as u32;
        if count > 0 {
            encoder.resolve_query_set(&self.queries, 0..count, &self.resolve, 0);
            encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.read, 0, BUFFER_SIZE);
        }
    }

    /// Wait for the last timed frame and return its sections in milliseconds.
    /// `period` is the queue's nanoseconds per timestamp tick.
    pub(crate) fn read(
        &self,
        device: &Device,
        period: f32,
    ) -> Result<Vec<(&'static str, f64)>, String> {
        if self.labels.len() < 2 {
            return Ok(Vec::new());
        }
        let slice = self.read.slice(..);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(PollType::wait_indefinitely())
            .map_err(|e| format!("device poll failed: {e}"))?;
        receiver
            .recv()
            .map_err(|e| format!("timing map channel closed: {e}"))?
            .map_err(|e| format!("failed to map timing buffer: {e}"))?;
        let ticks: Vec<u64> = {
            let view = slice
                .get_mapped_range()
                .map_err(|e| format!("mapped range failed: {e}"))?;
            view.chunks_exact(8)
                .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8-byte chunk")))
                .collect()
        };
        self.read.unmap();
        Ok((1..self.labels.len())
            .map(|i| {
                let elapsed = ticks[i].saturating_sub(ticks[i - 1]);
                (self.labels[i], elapsed as f64 * f64::from(period) / 1e6)
            })
            .collect())
    }
}
