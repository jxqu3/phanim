//! Frame readback: synchronous capture and one-frame-behind ring buffers.

use std::sync::Mutex;
use std::sync::mpsc::{Receiver, channel};

use wgpu::{
    Buffer, BufferAsyncError, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Device,
    Extent3d, MapMode, Origin3d, PollType, Queue, SubmissionIndex, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo, Texture,
};

pub fn padded_row(width: u32) -> u32 {
    let row = 4 * width;
    row + ((256 - (row % 256)) % 256)
}

/// Reusable staging buffer for synchronous frame readback.
pub struct ReadbackScratch {
    buffer: Option<(u32, u32, Buffer)>,
}

impl ReadbackScratch {
    pub fn new() -> Self {
        Self { buffer: None }
    }

    fn buffer(&mut self, device: &Device, width: u32, height: u32) -> &Buffer {
        let needs_new = match &self.buffer {
            Some((w, h, _)) => *w != width || *h != height,
            None => true,
        };
        if needs_new {
            let padded = padded_row(width);
            let size = padded as u64 * height as u64;
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some("phanim readback"),
                size,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            self.buffer = Some((width, height, buffer));
        }
        &self.buffer.as_ref().unwrap().2
    }
}

impl Default for ReadbackScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Read a color texture into tightly packed rows.
pub fn read_output_rgba(
    device: &Device,
    queue: &Queue,
    texture: &Texture,
    scratch: &mut ReadbackScratch,
) -> Result<Vec<u8>, String> {
    let height = texture.height();
    // Rows are counted in RGBA8 pixels, so a half-float pixel counts as two.
    let pixel_bytes = texture.format().block_copy_size(None).unwrap_or(4);
    let width = (texture.width() * pixel_bytes).div_ceil(4);
    let padded = padded_row(width);
    let buffer = scratch.buffer(device, width, height);
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("phanim readback encoder"),
    });
    encoder.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(height),
            },
        },
        texture.size(),
    );
    queue.submit([encoder.finish()]);
    let slice = buffer.slice(..);
    let (sender, receiver) = channel();
    slice.map_async(MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(PollType::wait_indefinitely())
        .map_err(|e| format!("device poll failed: {e}"))?;
    receiver
        .recv()
        .map_err(|e| format!("readback channel failed: {e}"))?
        .map_err(|e| format!("buffer map failed: {e}"))?;
    let data = slice
        .get_mapped_range()
        .map_err(|e| format!("mapped range failed: {e}"))?;
    let row_bytes = (4 * width) as usize;
    let mut out = Vec::with_capacity(row_bytes * height as usize);
    for row in 0..height as usize {
        let start = row * padded as usize;
        out.extend_from_slice(&data[start..start + row_bytes]);
    }
    drop(data);
    buffer.unmap();
    Ok(out)
}

struct RingEntry {
    buffer: Buffer,
}

type MapReceiver = Mutex<Receiver<Result<(), BufferAsyncError>>>;

/// One frame copied off the gpu, waiting to be mapped back.
struct PendingFrame {
    buffer_index: usize,
    receiver: Option<MapReceiver>,
    /// The submission that carries this frame's copy, waited on instead of the
    /// newest one so that later frames keep copying while this is read. None
    /// when the backend cannot name a submission, as on WebGPU.
    submission: Option<SubmissionIndex>,
}

pub struct ReadbackRing {
    pub width: u32,
    pub height: u32,
    pub row: u32,
    pub padded_row: u32,
    pub behind: usize,
    buffers: Vec<RingEntry>,
    waiting: Vec<PendingFrame>,
    asked: usize,
}

impl ReadbackRing {
    pub fn new(device: &Device, width: u32, height: u32, behind: usize) -> Self {
        let row = 4 * width;
        let padded = padded_row(width);
        let behind = behind.max(1);
        let buffers = (0..=behind)
            .map(|_| RingEntry {
                buffer: device.create_buffer(&BufferDescriptor {
                    label: Some("phanim frame stream"),
                    size: padded as u64 * height as u64,
                    usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
            })
            .collect();
        Self {
            width,
            height,
            row,
            padded_row: padded,
            behind,
            buffers,
            waiting: Vec::new(),
            asked: 0,
        }
    }

    /// Ask for the current frame to be copied, and return the oldest frame if
    /// more than `behind` frames are in flight.
    pub fn send(
        &mut self,
        device: &Device,
        queue: &Queue,
        texture: &Texture,
    ) -> Result<Option<Vec<u8>>, String> {
        let index = self.asked % self.buffers.len();
        self.asked += 1;
        let buffer = &self.buffers[index].buffer;
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("phanim framestream copy"),
        });
        encoder.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_row),
                    rows_per_image: Some(self.height),
                },
            },
            Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        let submission = queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (sender, receiver) = channel();
        slice.map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        self.waiting.push(PendingFrame {
            buffer_index: index,
            receiver: Some(Mutex::new(receiver)),
            submission,
        });
        if self.waiting.len() > self.behind {
            Ok(Some(self.write_oldest(device)?))
        } else {
            Ok(None)
        }
    }

    pub fn drain(&mut self, device: &Device) -> Result<Vec<Vec<u8>>, String> {
        let mut frames = Vec::new();
        while !self.waiting.is_empty() {
            frames.push(self.write_oldest(device)?);
        }
        Ok(frames)
    }

    fn write_oldest(&mut self, device: &Device) -> Result<Vec<u8>, String> {
        let pending = self
            .waiting
            .first_mut()
            .ok_or_else(|| "no frame waiting".to_string())?;
        let index = pending.buffer_index;
        let submission = pending.submission.clone();
        let receiver = pending
            .receiver
            .take()
            .ok_or_else(|| "missing readback receiver".to_string())?;
        // Wait for this frame's copy, not for the latest submission, so the
        // copies of the frames after it keep running on the gpu meanwhile.
        let poll = match submission {
            Some(index) => PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            },
            None => PollType::wait_indefinitely(),
        };
        device
            .poll(poll)
            .map_err(|e| format!("device poll failed: {e}"))?;
        receiver
            .lock()
            .map_err(|e| format!("readback receiver lock failed: {e}"))?
            .recv()
            .map_err(|e| format!("readback channel failed: {e}"))?
            .map_err(|e| format!("buffer map failed: {e}"))?;
        self.waiting.remove(0);
        let buffer = &self.buffers[index].buffer;
        let slice = buffer.slice(..);
        let data = slice
            .get_mapped_range()
            .map_err(|e| format!("mapped range failed: {e}"))?;
        let row_bytes = self.row as usize;
        let mut out = Vec::with_capacity(row_bytes * self.height as usize);
        for row in 0..self.height as usize {
            let start = row * self.padded_row as usize;
            out.extend_from_slice(&data[start..start + row_bytes]);
        }
        drop(data);
        buffer.unmap();
        Ok(out)
    }
}
