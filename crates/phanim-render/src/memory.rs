//! What the memory of the GPU is used for, by the labels of what was allocated.

use std::collections::HashMap;

/// The start of each label, and what it is for. The first that fits counts.
const LABELS: &[(&str, &str)] = &[
    ("phanim shared buffer", "mobjects"),
    ("phanim surface order", "mobjects"),
    ("phanim texture", "textures"),
    ("phanim target", "frame targets"),
    ("phanim depth stencil", "frame targets"),
    ("phanim gi depth", "frame targets"),
    ("phanim bloom level", "frame targets"),
    ("phanim prepass", "frame targets"),
    ("phanim raw visibility", "frame targets"),
    ("phanim visibility", "frame targets"),
    ("phanim screen shadows", "frame targets"),
    ("phanim bounced light", "frame targets"),
    ("phanim reach of lamps", "frame targets"),
    ("phanim reflect", "frame targets"),
    ("phanim nearest depths", "frame targets"),
    ("phanim blurred scene", "frame targets"),
    ("phanim behind glass", "frame targets"),
    ("phanim nearest to glass", "frame targets"),
    ("phanim far ", "frame targets"),
    ("phanim unreflected", "frame targets"),
    ("phanim rt atrous", "frame targets"),
    ("phanim normal and depth", "frame targets"),
    ("phanim color average", "frame targets"),
    ("phanim velocity", "frame targets"),
    ("phanim temporal depth", "frame targets"),
    ("phanim shadow map", "shadow maps"),
    ("phanim shadow tints", "shadow maps"),
    ("phanim nearest shadow depths", "shadow maps"),
    ("phanim voxel", "voxels"),
    ("phanim no voxels", "voxels"),
    ("phanim filled", "voxels"),
    ("phanim restored", "voxels"),
    ("phanim kept", "voxels"),
    ("phanim bounced blocks", "voxels"),
    ("phanim empty list", "voxels"),
    ("phanim lamps", "voxels"),
    ("phanim sky", "sky"),
    ("phanim filtered sky", "sky"),
    ("phanim no sky", "sky"),
    ("phanim blas", "ray tracing"),
    ("phanim tlas", "ray tracing"),
    ("phanim rt ", "ray tracing"),
    ("phanim previous points", "ray tracing"),
    ("(wgpu-core) instances_buffer", "ray tracing"),
    ("phanim overlay", "window"),
    ("phanim present", "window"),
    ("phanim upscale", "window"),
];

/// What is not worth a group of its own.
const OTHER: &str = "other";

fn group_of(label: &str) -> &'static str {
    (LABELS.iter())
        .find(|(start, _)| label.starts_with(start))
        .map_or(OTHER, |(_, group)| group)
}

/// All allocations with the same label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryUse {
    pub group: &'static str,
    pub label: String,
    pub count: u32,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    /// What is in use, the largest first.
    pub uses: Vec<MemoryUse>,
    /// The sum of those.
    pub used_bytes: u64,
    /// With the gaps in the blocks which wgpu keeps to allocate from.
    pub reserved_bytes: u64,
}

impl MemoryReport {
    /// Of everything on a device. `None` if its backend does not keep track.
    pub fn of(device: &wgpu::Device) -> Option<Self> {
        let report = device.generate_allocator_report()?;
        let allocations = (report.allocations.into_iter()).map(|part| (part.name, part.size));
        Some(Self {
            uses: sum_up(allocations),
            used_bytes: report.total_allocated_bytes,
            reserved_bytes: report.total_reserved_bytes,
        })
    }
}

fn sum_up(allocations: impl Iterator<Item = (String, u64)>) -> Vec<MemoryUse> {
    let mut by_label: HashMap<String, (u32, u64)> = HashMap::new();
    for (label, size) in allocations {
        let (count, bytes) = by_label.entry(label).or_default();
        *count += 1;
        *bytes += size;
    }
    let mut uses: Vec<_> = (by_label.into_iter())
        .map(|(label, (count, bytes))| MemoryUse {
            group: group_of(&label),
            label,
            count,
            bytes,
        })
        .collect();
    uses.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.label.cmp(&b.label)));
    uses
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_with_the_same_label_add_up() {
        let made = [
            ("phanim texture", 5),
            ("phanim rt atrous mask", 20),
            ("phanim rt vertices", 7),
            ("phanim texture", 10),
            ("Unlabeled buffer", 1),
        ];
        let uses = sum_up(made.iter().map(|(label, size)| (label.to_string(), *size)));
        let found: Vec<_> = (uses.iter())
            .map(|part| (part.group, part.count, part.bytes))
            .collect();
        assert_eq!(
            found,
            [
                ("frame targets", 1, 20),
                ("textures", 2, 15),
                ("ray tracing", 1, 7),
                ("other", 1, 1),
            ]
        );
    }
}
