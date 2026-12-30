//! Surface triangle ordering by camera depth.

use phanim_core::transform::{self, IDENTITY, Model};

use crate::material::Material;

pub struct SurfaceOrder {
    pub version: u64,
    pub camera: [f32; 3],
    model: Model,
    pub buffer: Option<wgpu::Buffer>,
    pub count: u32,
    pub ordered: bool,
    opacity_version: u64,
    opaque: bool,
}

impl Default for SurfaceOrder {
    fn default() -> Self {
        Self::new()
    }
}

impl SurfaceOrder {
    pub fn new() -> Self {
        Self {
            version: u64::MAX,
            camera: [0.0; 3],
            model: IDENTITY,
            buffer: None,
            count: 0,
            ordered: false,
            opacity_version: u64::MAX,
            opaque: false,
        }
    }

    /// Whether the surface was opaque when it was last ordered.
    pub fn opaque(&self) -> bool {
        self.opaque
    }

    /// Scan the opacity of every vertex, unless the data is the same as the last time.
    pub fn check_opacity(&mut self, material: &Material, data: &[u8], data_version: u64) {
        if self.opacity_version != data_version {
            self.opaque = material.is_opaque(data, material.desc.record_size as usize);
            self.opacity_version = data_version;
        }
    }

    pub fn clear_cache(&mut self) {
        self.version = u64::MAX;
        self.ordered = false;
        self.count = 0;
        self.opacity_version = u64::MAX;
    }
}

/// Compute the triangle order for a surface and upload its index buffer.
/// Returns `(ordered, index_count)`.
#[allow(clippy::too_many_arguments)]
pub fn order_surface(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    material: &Material,
    data: &[u8],
    data_version: u64,
    uniforms: &[u8],
    sort_to_camera: bool,
    camera: [f32; 3],
    order: &mut SurfaceOrder,
) -> (bool, u32) {
    order.check_opacity(material, data, data_version);
    let should_sort = sort_to_camera || !order.opaque;
    if !should_sort {
        order.ordered = false;
        order.count = 0;
        // The index buffer may still be valid, but this answer is not the one a
        // later sorted request should get from the cache.
        order.version = u64::MAX;
        return (false, 0);
    }
    let model = material.model(uniforms);
    if order.buffer.is_some()
        && order.version == data_version
        && order.camera == camera
        && order.model == model
    {
        return (order.ordered, order.count);
    }
    let Some(point_offset) = material.point_offset else {
        order.ordered = false;
        order.count = 0;
        return (false, 0);
    };
    let record_size = material.desc.record_size as usize;
    if record_size == 0 {
        return (false, 0);
    }
    let point_count = data.len() / record_size;
    if point_count == 0 {
        order.ordered = false;
        order.count = 0;
        return (false, 0);
    }
    let point = |index: usize| -> [f32; 3] {
        let start = index * record_size + point_offset;
        let x = f32::from_le_bytes(data[start..start + 4].try_into().unwrap());
        let y = f32::from_le_bytes(data[start + 4..start + 8].try_into().unwrap());
        let z = f32::from_le_bytes(data[start + 8..start + 12].try_into().unwrap());
        transform::place_point(&model, [x, y, z])
    };

    let (nu, nv) = material.resolution(uniforms);
    let has_grid = nu > 1 && nv > 1 && point_count == nu * nv;
    let distance_sq = |point: [f32; 3]| -> f32 {
        let dx = point[0] - camera[0];
        let dy = point[1] - camera[1];
        let dz = point[2] - camera[2];
        dx * dx + dy * dy + dz * dz
    };
    let mut firsts: Vec<u32> = Vec::new();
    let mut distances: Vec<f32> = Vec::new();
    if has_grid {
        let squares_u = nu - 1;
        let squares_v = nv - 1;
        let count = squares_u * squares_v;
        let mut first_a = Vec::with_capacity(count);
        let mut first_b = Vec::with_capacity(count);
        let mut middle_a = Vec::with_capacity(count);
        let mut middle_b = Vec::with_capacity(count);
        for i in 0..squares_u {
            for j in 0..squares_v {
                let base = (i * nv + j) as u32;
                let a = point(i * nv + j);
                let b = point((i + 1) * nv + j);
                let c = point(i * nv + j + 1);
                let d = point((i + 1) * nv + j + 1);
                middle_a.push(distance_sq([
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ]));
                middle_b.push(distance_sq([
                    (c[0] + b[0] + d[0]) / 3.0,
                    (c[1] + b[1] + d[1]) / 3.0,
                    (c[2] + b[2] + d[2]) / 3.0,
                ]));
                first_a.push(6 * base);
                first_b.push(6 * base + 3);
            }
        }
        firsts.extend(first_a);
        firsts.extend(first_b);
        distances.extend(middle_a);
        distances.extend(middle_b);
    } else {
        let triangles = point_count / 3;
        firsts.reserve(triangles);
        distances.reserve(triangles);
        for tri in 0..triangles {
            let a = point(3 * tri);
            let b = point(3 * tri + 1);
            let c = point(3 * tri + 2);
            firsts.push((3 * tri) as u32);
            distances.push(distance_sq([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]));
        }
    }
    if firsts.is_empty() {
        order.ordered = false;
        order.count = 0;
        return (false, 0);
    }

    let mut order_indices: Vec<usize> = (0..firsts.len()).collect();
    order_indices.sort_by(|&a, &b| {
        distances[b]
            .total_cmp(&distances[a])
            .then_with(|| a.cmp(&b))
    });
    let mut indices = Vec::with_capacity(order_indices.len() * 3);
    for index in order_indices {
        let first = firsts[index];
        indices.push(first);
        indices.push(first + 1);
        indices.push(first + 2);
    }
    let bytes = bytemuck::cast_slice(&indices);
    let size = bytes.len() as u64;
    if order
        .buffer
        .as_ref()
        .is_none_or(|buffer| buffer.size() < size)
    {
        order.buffer = None;
    }
    if order.buffer.is_none() {
        order.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("phanim surface order"),
            size,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    if let Some(buffer) = &order.buffer {
        queue.write_buffer(buffer, 0, bytes);
    }
    order.version = data_version;
    order.camera = camera;
    order.model = model;
    order.count = indices.len() as u32;
    order.ordered = true;
    (true, order.count)
}
