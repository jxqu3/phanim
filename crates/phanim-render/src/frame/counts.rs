//! How much the passes of a frame draw, for the debug window.

use crate::frame::{DrawBatch, SurfaceDraw};

/// Draw calls and what they draw. Everything is drawn as a list of triangles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawCount {
    pub draws: u64,
    pub vertices: u64,
}

impl DrawCount {
    pub fn triangles(&self) -> u64 {
        self.vertices / 3
    }

    pub(super) fn add(&mut self, vertices: u32, instances: u32) {
        self.draws += 1;
        self.vertices += u64::from(vertices) * u64::from(instances);
    }

    pub(super) fn add_surfaces(&mut self, draws: &[SurfaceDraw], instances: u32) {
        for draw in draws {
            self.add(draw.vertices, instances);
        }
    }

    pub(super) fn of_batches(batches: &[DrawBatch]) -> Self {
        let mut count = Self::default();
        for pass in batches.iter().flat_map(|batch| &batch.passes) {
            let indices = pass.indexed.as_ref().map(|(_, indices)| *indices);
            count.add(indices.unwrap_or(pass.vertices), 1);
        }
        count
    }
}

/// What the last frame drew.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DrawStats {
    /// By pass, under the names of the GPU timer. Passes over the whole screen are left out.
    pub passes: Vec<(&'static str, DrawCount)>,
    /// Whether the commands of the scene were those of an earlier frame.
    pub reused_bundle: bool,
}
