//! Bottom and top level acceleration structures for hardware ray queries.
//!
//! The renderer expands surface records into triangles on the CPU (there is no
//! compute pass in this phase), caches one BLAS per surface drawing keyed by its
//! data version, and gathers the BLASes into a TLAS with identity instance
//! transforms. Only opaque, depth-tested, non-fixed surfaces which asked for ray
//! tracing are included, and a triangle/memory budget bounds the total.

use std::collections::{HashMap, HashSet};
use std::mem::size_of;

use bytemuck::cast_slice;
use wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureInstanceFlags, AccelerationStructureUpdateMode, Blas, BlasBuildEntry,
    BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, Buffer, BufferDescriptor, BufferUsages, CommandEncoder,
    CreateBlasDescriptor, CreateTlasDescriptor, Device, IndexFormat, Queue, Tlas, TlasInstance,
    VertexFormat,
};

/// Hard cap on the triangles gathered into the TLAS.
pub const MAX_TRIANGLES: u64 = 2_000_000;
/// Hard cap on the estimated acceleration structure memory.
pub const MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Rough per-triangle cost of a BLAS beyond its input buffers, used only for
/// the memory budget estimate.
const BLAS_BYTES_PER_TRIANGLE: u64 = 64;

const VERTEX_STRIDE: u64 = 12;
const IDENTITY_TRANSFORM: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// One eligible surface drawing, as the renderer sees it after the display-list
/// walk. `data` is the drawing's record bytes and `resolution` is the surface
/// grid shape read from its uniforms.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceSource<'a> {
    pub draw_id: u64,
    pub data_version: u64,
    pub data: &'a [u8],
    pub record_size: usize,
    pub point_offset: usize,
    pub resolution: (usize, usize),
}

/// Triangles expanded from one surface, ready for a BLAS.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleMesh {
    pub vertices: Vec<[f32; 3]>,
    /// Empty for a plain triangle list (one vertex per record).
    pub indices: Vec<u32>,
}

impl TriangleMesh {
    pub fn triangle_count(&self) -> u32 {
        if self.indices.is_empty() {
            (self.vertices.len() / 3) as u32
        } else {
            (self.indices.len() / 3) as u32
        }
    }

    pub fn vertex_bytes(&self) -> u64 {
        self.vertices.len() as u64 * VERTEX_STRIDE
    }

    pub fn index_bytes(&self) -> u64 {
        self.indices.len() as u64 * size_of::<u32>() as u64
    }
}

fn read_point(
    data: &[u8],
    record_size: usize,
    point_offset: usize,
    index: usize,
) -> Option<[f32; 3]> {
    let start = index.checked_mul(record_size)?.checked_add(point_offset)?;
    let bytes = data.get(start..start + 12)?;
    let point = [
        f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        f32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
    ];
    point.iter().all(|value| value.is_finite()).then_some(point)
}

/// Expand the surface records into triangles.
///
/// A grid surface (resolution x and y above one) uses the same square table as
/// `surface_mesh.wgsl`: every square of the grid is two triangles. A
/// resolution of zero is a plain triangle list, three records per triangle.
/// Anything else (a grid resolution that does not match the record count) is
/// left out rather than guessed at.
pub fn expand_mesh(
    data: &[u8],
    record_size: usize,
    point_offset: usize,
    resolution: (usize, usize),
) -> TriangleMesh {
    let mut mesh = TriangleMesh::default();
    if record_size == 0 || point_offset + 12 > record_size {
        return mesh;
    }
    let point_count = data.len() / record_size;
    if point_count == 0 {
        return mesh;
    }
    let (nu, nv) = resolution;
    if nu > 0 {
        if nu < 2 || nv < 2 || point_count != nu * nv {
            return TriangleMesh::default();
        }
        mesh.vertices.reserve(point_count);
        for index in 0..point_count {
            let Some(point) = read_point(data, record_size, point_offset, index) else {
                return TriangleMesh::default();
            };
            mesh.vertices.push(point);
        }
        let squares = (nu - 1) * (nv - 1);
        mesh.indices.reserve(6 * squares);
        for row in 0..nu - 1 {
            for column in 0..nv - 1 {
                let base = (row * nv + column) as u32;
                let down = nv as u32;
                // SQUARE_CORNERS: (0,0) (1,0) (0,1), then (0,1) (1,0) (1,1).
                mesh.indices
                    .extend_from_slice(&[base, base + down, base + 1]);
                mesh.indices
                    .extend_from_slice(&[base + 1, base + down, base + down + 1]);
            }
        }
        return mesh;
    }
    // Triangle list: three records per triangle, a remainder is ignored.
    let triangles = point_count / 3;
    mesh.vertices.reserve(triangles * 3);
    for index in 0..triangles * 3 {
        let Some(point) = read_point(data, record_size, point_offset, index) else {
            return TriangleMesh::default();
        };
        mesh.vertices.push(point);
    }
    mesh
}

fn triangle_size(
    vertex_count: u32,
    index_count: u32,
    indexed: bool,
) -> BlasTriangleGeometrySizeDescriptor {
    BlasTriangleGeometrySizeDescriptor {
        vertex_format: VertexFormat::Float32x3,
        vertex_count,
        index_format: indexed.then_some(IndexFormat::Uint32),
        index_count: indexed.then_some(index_count),
        flags: AccelerationStructureGeometryFlags::OPAQUE,
    }
}

/// The triangle and memory caps for the acceleration structures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccelerationBudget {
    pub max_triangles: u64,
    pub max_bytes: u64,
}

impl Default for AccelerationBudget {
    fn default() -> Self {
        Self {
            max_triangles: MAX_TRIANGLES,
            max_bytes: MAX_BYTES,
        }
    }
}

/// Whether one more surface fits in the budget.
pub fn fits_budget(
    used_triangles: u64,
    used_bytes: u64,
    triangles: u64,
    bytes: u64,
    budget: &AccelerationBudget,
) -> bool {
    used_triangles.saturating_add(triangles) <= budget.max_triangles
        && used_bytes.saturating_add(bytes) <= budget.max_bytes
}

/// A readable summary of the last prepared frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccelerationStats {
    pub instances: u32,
    pub blas: u32,
    pub triangles: u64,
    pub skipped: u32,
    pub builds: u64,
}

struct BlasEntry {
    data_version: u64,
    triangle_count: u32,
    vertex_count: u32,
    index_count: u32,
    indexed: bool,
    vertex_buffer: Buffer,
    vertex_capacity: u64,
    index_buffer: Option<Buffer>,
    index_capacity: u64,
    blas: Blas,
    /// Size the BLAS was created for; a build descriptor must not exceed it.
    blas_vertex_capacity: u32,
    blas_index_capacity: u32,
    rebuild: bool,
}

/// Per-frame acceleration structure cache and TLAS.
pub struct AccelerationStructures {
    entries: HashMap<u64, BlasEntry>,
    order: Vec<u64>,
    tlas: Option<Tlas>,
    tlas_instances: u32,
    tlas_pending: bool,
    triangles: u64,
    skipped: u32,
    builds: u64,
    budget: AccelerationBudget,
    budget_warned: bool,
}

impl Default for AccelerationStructures {
    fn default() -> Self {
        Self::new(AccelerationBudget::default())
    }
}

impl AccelerationStructures {
    pub fn new(budget: AccelerationBudget) -> Self {
        Self {
            entries: HashMap::new(),
            order: Vec::new(),
            tlas: None,
            tlas_instances: 0,
            tlas_pending: false,
            triangles: 0,
            skipped: 0,
            builds: 0,
            budget,
            budget_warned: false,
        }
    }

    pub fn stats(&self) -> AccelerationStats {
        AccelerationStats {
            instances: self.order.len() as u32,
            blas: self.entries.len() as u32,
            triangles: self.triangles,
            skipped: self.skipped,
            builds: self.builds,
        }
    }

    /// The current top level acceleration structure, when one exists.
    pub fn tlas(&self) -> Option<&Tlas> {
        self.tlas.as_ref()
    }

    /// Make sure a TLAS exists for a material which binds group 3, even when
    /// the scene has no eligible geometry yet. An empty TLAS is valid and is
    /// built on the next `encode`.
    pub fn ensure_tlas(&mut self, device: &Device) {
        if self.tlas.is_none() {
            self.tlas = Some(device.create_tlas(&CreateTlasDescriptor {
                label: Some("phanim tlas"),
                max_instances: 1,
                flags: AccelerationStructureFlags::PREFER_FAST_BUILD,
                update_mode: AccelerationStructureUpdateMode::Build,
            }));
            self.tlas_instances = 1;
            self.tlas_pending = true;
        }
    }

    /// Drop every cached BLAS and the TLAS. The next frame rebuilds them.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.tlas = None;
        self.tlas_instances = 0;
        self.tlas_pending = false;
        self.triangles = 0;
        self.skipped = 0;
        self.budget_warned = false;
    }

    /// Refresh the cached BLASes for this frame's sources.
    ///
    /// Unchanged drawings only rejoin the instance list; changed ones upload
    /// their new triangles and mark their BLAS for a rebuild.
    pub fn update(&mut self, device: &Device, queue: &Queue, sources: &[SurfaceSource<'_>]) {
        let mut order = Vec::with_capacity(sources.len());
        let mut triangles_used = 0u64;
        let mut bytes_used = 0u64;
        let mut skipped = 0u32;
        let mut any_rebuild = false;
        for source in sources {
            let cached = self.entries.get(&source.draw_id);
            let (mesh, counts) = match cached {
                Some(entry) if entry.data_version == source.data_version => (
                    None,
                    (entry.vertex_count, entry.index_count, entry.triangle_count),
                ),
                _ => {
                    // Cheap pre-check from the grid shape before expanding a
                    // huge surface just to discard it.
                    let (nu, nv) = source.resolution;
                    let point_count = source
                        .data
                        .len()
                        .checked_div(source.record_size)
                        .unwrap_or(0);
                    let rough_triangles = if nu > 0 {
                        (nu.saturating_sub(1) as u64)
                            .saturating_mul(nv.saturating_sub(1) as u64)
                            .saturating_mul(2)
                    } else {
                        (point_count / 3) as u64
                    };
                    if !fits_budget(
                        triangles_used,
                        bytes_used,
                        rough_triangles,
                        rough_triangles.saturating_mul(BLAS_BYTES_PER_TRIANGLE),
                        &self.budget,
                    ) {
                        skipped += 1;
                        continue;
                    }
                    let mesh = expand_mesh(
                        source.data,
                        source.record_size,
                        source.point_offset,
                        source.resolution,
                    );
                    let counts = (
                        mesh.vertices.len() as u32,
                        mesh.indices.len() as u32,
                        mesh.triangle_count(),
                    );
                    (Some(mesh), counts)
                }
            };
            let (vertex_count, index_count, triangle_count) = counts;
            if triangle_count == 0 {
                continue;
            }
            let estimated_bytes = vertex_count as u64 * VERTEX_STRIDE
                + index_count as u64 * size_of::<u32>() as u64
                + triangle_count as u64 * BLAS_BYTES_PER_TRIANGLE;
            if !fits_budget(
                triangles_used,
                bytes_used,
                triangle_count as u64,
                estimated_bytes,
                &self.budget,
            ) {
                skipped += 1;
                continue;
            }
            triangles_used += triangle_count as u64;
            bytes_used += estimated_bytes;
            if let Some(mesh) = mesh {
                any_rebuild |=
                    self.upload(device, queue, source.draw_id, source.data_version, &mesh);
            }
            order.push(source.draw_id);
        }
        let included: HashSet<u64> = order.iter().copied().collect();
        self.entries.retain(|id, _| included.contains(id));
        if order != self.order {
            self.order = order;
            self.tlas_pending = true;
        }
        if any_rebuild {
            // A TLAS stores references to its BLASes, so it has to be built
            // again after any of them changes.
            self.tlas_pending = true;
        }
        self.triangles = triangles_used;
        self.skipped = skipped;
        if skipped > 0 {
            if !self.budget_warned {
                self.budget_warned = true;
                eprintln!(
                    "[phanim] ray tracing budget reached: {skipped} surface(s) left \
                     out of the acceleration structures"
                );
            }
        } else {
            self.budget_warned = false;
        }
    }

    /// Upload one surface's triangles, reusing buffers and the BLAS object when
    /// their sizes still fit. Returns whether the BLAS has to be rebuilt.
    fn upload(
        &mut self,
        device: &Device,
        queue: &Queue,
        id: u64,
        data_version: u64,
        mesh: &TriangleMesh,
    ) -> bool {
        let vertex_count = mesh.vertices.len() as u32;
        let index_count = mesh.indices.len() as u32;
        let indexed = index_count > 0;
        let vertex_bytes = mesh.vertex_bytes().max(4);
        let index_bytes = mesh.index_bytes();
        let entry = match self.entries.entry(id) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                let vertex_buffer = create_buffer(device, "phanim blas vertices", vertex_bytes);
                queue.write_buffer(&vertex_buffer, 0, cast_slice(&mesh.vertices));
                let index_buffer = indexed.then(|| {
                    let buffer = create_buffer(device, "phanim blas indices", index_bytes.max(4));
                    queue.write_buffer(&buffer, 0, cast_slice(&mesh.indices));
                    buffer
                });
                let blas = create_blas(device, triangle_size(vertex_count, index_count, indexed));
                slot.insert(BlasEntry {
                    data_version,
                    triangle_count: mesh.triangle_count(),
                    vertex_count,
                    index_count,
                    indexed,
                    vertex_buffer,
                    vertex_capacity: vertex_bytes,
                    index_buffer,
                    index_capacity: if indexed { index_bytes.max(4) } else { 0 },
                    blas,
                    blas_vertex_capacity: vertex_count,
                    blas_index_capacity: index_count,
                    rebuild: true,
                });
                return true;
            }
            std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
        };
        let topology_changed = entry.indexed != indexed
            || vertex_count > entry.blas_vertex_capacity
            || index_count > entry.blas_index_capacity;
        if topology_changed {
            entry.blas = create_blas(device, triangle_size(vertex_count, index_count, indexed));
            entry.blas_vertex_capacity = vertex_count;
            entry.blas_index_capacity = index_count;
        }
        if entry.vertex_capacity < vertex_bytes {
            entry.vertex_buffer = create_buffer(device, "phanim blas vertices", vertex_bytes);
            entry.vertex_capacity = vertex_bytes;
        }
        queue.write_buffer(&entry.vertex_buffer, 0, cast_slice(&mesh.vertices));
        if indexed {
            if entry.index_capacity < index_bytes.max(4) || entry.index_buffer.is_none() {
                entry.index_buffer = Some(create_buffer(
                    device,
                    "phanim blas indices",
                    index_bytes.max(4),
                ));
                entry.index_capacity = index_bytes.max(4);
            }
            queue.write_buffer(
                entry.index_buffer.as_ref().unwrap(),
                0,
                cast_slice(&mesh.indices),
            );
        } else {
            entry.index_buffer = None;
            entry.index_capacity = 0;
        }
        entry.data_version = data_version;
        entry.vertex_count = vertex_count;
        entry.index_count = index_count;
        entry.indexed = indexed;
        entry.triangle_count = mesh.triangle_count();
        entry.rebuild = true;
        true
    }

    /// Encode the pending BLAS and TLAS builds. Does nothing when nothing changed.
    pub fn encode(&mut self, device: &Device, encoder: &mut CommandEncoder) {
        let dirty: Vec<u64> = self
            .order
            .iter()
            .copied()
            .filter(|id| {
                self.entries
                    .get(id)
                    .map(|entry| entry.rebuild)
                    .unwrap_or(false)
            })
            .collect();
        if dirty.is_empty() && !self.tlas_pending {
            return;
        }
        if self.tlas_pending {
            self.prepare_tlas(device);
        }
        if dirty.is_empty() && self.tlas.is_none() {
            self.tlas_pending = false;
            return;
        }
        let sizes: Vec<BlasTriangleGeometrySizeDescriptor> = dirty
            .iter()
            .map(|id| {
                let entry = &self.entries[id];
                triangle_size(entry.vertex_count, entry.index_count, entry.indexed)
            })
            .collect();
        let builds: Vec<BlasBuildEntry<'_>> = dirty
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let entry = &self.entries[id];
                BlasBuildEntry {
                    blas: &entry.blas,
                    geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                        size: &sizes[index],
                        vertex_buffer: &entry.vertex_buffer,
                        first_vertex: 0,
                        vertex_stride: VERTEX_STRIDE,
                        index_buffer: entry.index_buffer.as_ref(),
                        first_index: entry.index_buffer.as_ref().map(|_| 0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    }]),
                }
            })
            .collect();
        match &self.tlas {
            Some(tlas) => {
                encoder.build_acceleration_structures(builds.iter(), std::iter::once(tlas))
            }
            None => encoder.build_acceleration_structures(builds.iter(), std::iter::empty()),
        }
        for id in dirty {
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.rebuild = false;
            }
        }
        self.tlas_pending = false;
        self.builds += 1;
    }

    fn prepare_tlas(&mut self, device: &Device) {
        let count = self.order.len() as u32;
        if self.tlas.is_none() && count == 0 {
            self.tlas_instances = 0;
            return;
        }
        let capacity = count.max(1);
        if self.tlas.is_none() || self.tlas_instances != capacity {
            self.tlas = Some(device.create_tlas(&CreateTlasDescriptor {
                label: Some("phanim tlas"),
                max_instances: capacity,
                flags: AccelerationStructureFlags::PREFER_FAST_BUILD,
                update_mode: AccelerationStructureUpdateMode::Build,
            }));
            self.tlas_instances = capacity;
        }
        let order = std::mem::take(&mut self.order);
        {
            let tlas = self.tlas.as_mut().unwrap();
            // Slots above the active count must be cleared when the instance
            // list shrinks but the capacity does not change.
            for index in order.len()..self.tlas_instances as usize {
                tlas[index] = None;
            }
            for (index, id) in order.iter().enumerate() {
                let entry = &self.entries[id];
                // The custom index identifies the instance to a hit shader;
                // the parallel order list maps it back to the drawing.
                tlas[index] = Some(TlasInstance::new(
                    &entry.blas,
                    IDENTITY_TRANSFORM,
                    index as u32,
                    0xFF,
                    0,
                    AccelerationStructureInstanceFlags::empty(),
                ));
            }
        }
        self.order = order;
    }
}

fn create_buffer(device: &Device, label: &str, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::BLAS_INPUT | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_blas(device: &Device, size: BlasTriangleGeometrySizeDescriptor) -> Blas {
    device.create_blas(
        &CreateBlasDescriptor {
            label: Some("phanim blas"),
            flags: AccelerationStructureFlags::PREFER_FAST_BUILD,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_data(nu: usize, nv: usize, record_size: usize, point_offset: usize) -> Vec<u8> {
        let mut data = vec![0u8; nu * nv * record_size];
        for row in 0..nu {
            for column in 0..nv {
                let at = (row * nv + column) * record_size + point_offset;
                let point = [row as f32, column as f32, 0.5];
                for (index, value) in point.iter().enumerate() {
                    data[at + 4 * index..at + 4 * index + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        data
    }

    #[test]
    fn grid_expands_to_two_triangles_per_square() {
        // 3x3 grid records at stride 20 with the point at offset 8.
        let data = grid_data(3, 3, 20, 8);
        let mesh = expand_mesh(&data, 20, 8, (3, 3));
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.triangle_count(), 8);
        assert_eq!(mesh.indices.len(), 24);
        for row in 0..3 {
            for column in 0..3 {
                assert_eq!(
                    mesh.vertices[row * 3 + column],
                    [row as f32, column as f32, 0.5]
                );
            }
        }
        // Each square: (0,0) (1,0) (0,1) then (0,1) (1,0) (1,1).
        assert_eq!(
            mesh.indices,
            [
                0, 3, 1, 1, 3, 4, // (0,0)
                1, 4, 2, 2, 4, 5, // (1,0)
                3, 6, 4, 4, 6, 7, // (0,1)
                4, 7, 5, 5, 7, 8, // (1,1)
            ]
        );
    }

    #[test]
    fn triangle_list_is_copied_record_by_record() {
        let mut data = Vec::new();
        for index in 0..7u32 {
            data.extend_from_slice(&(index as f32).to_le_bytes());
            data.extend_from_slice(&0.0f32.to_le_bytes());
            data.extend_from_slice(&0.0f32.to_le_bytes());
            data.extend_from_slice(&1.0f32.to_le_bytes());
        }
        let mesh = expand_mesh(&data, 16, 0, (0, 0));
        // Seven records make two whole triangles; the last record is ignored.
        assert_eq!(mesh.vertices.len(), 6);
        assert!(mesh.indices.is_empty());
        assert_eq!(mesh.triangle_count(), 2);
        for index in 0..6 {
            assert_eq!(mesh.vertices[index], [index as f32, 0.0, 0.0]);
        }
    }

    #[test]
    fn mismatched_grid_and_short_records_are_skipped() {
        let data = grid_data(2, 3, 16, 0);
        assert_eq!(expand_mesh(&data, 16, 0, (3, 3)).triangle_count(), 0);
        assert_eq!(expand_mesh(&data, 16, 8, (2, 3)).triangle_count(), 0);
        assert_eq!(expand_mesh(&[], 16, 0, (0, 0)).triangle_count(), 0);
    }

    #[test]
    fn non_finite_points_skip_the_surface() {
        let mut data = grid_data(2, 2, 12, 0);
        data[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert_eq!(expand_mesh(&data, 12, 0, (2, 2)).triangle_count(), 0);
    }

    #[test]
    fn budget_clamps_by_triangles_and_bytes() {
        let budget = AccelerationBudget {
            max_triangles: 10,
            max_bytes: 100,
        };
        assert!(fits_budget(0, 0, 10, 100, &budget));
        assert!(!fits_budget(0, 0, 11, 100, &budget));
        assert!(!fits_budget(0, 0, 10, 101, &budget));
        assert!(fits_budget(8, 80, 2, 20, &budget));
        assert!(!fits_budget(8, 80, 3, 20, &budget));
    }
}
