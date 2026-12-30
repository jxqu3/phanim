//! Bottom and top level acceleration structures for hardware ray queries.
//!
//! The renderer expands surface records into triangles on the CPU (there is no
//! compute pass in this phase), caches one BLAS per surface drawing keyed by its
//! data version, and gathers the BLASes into a TLAS with identity instance
//! transforms. Depth-tested, non-fixed surfaces which asked for ray tracing
//! are included (alpha-transparent surfaces too, for shadow attenuation), and a
//! triangle/memory budget bounds the total.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::mem::size_of;

use bytemuck::{Pod, Zeroable, cast_slice};
use wgpu::{
    AccelerationStructureFlags, AccelerationStructureGeometryFlags,
    AccelerationStructureInstanceFlags, AccelerationStructureUpdateMode, Blas, BlasBuildEntry,
    BlasGeometries, BlasGeometrySizeDescriptors, BlasTriangleGeometry,
    BlasTriangleGeometrySizeDescriptor, Buffer, BufferDescriptor, BufferUsages, CommandEncoder,
    CreateBlasDescriptor, CreateTlasDescriptor, Device, IndexFormat, Queue, Tlas, TlasInstance,
    VertexFormat,
};

use crate::emitters::{EmitterTable, RtEmitter, RtEmitterTriangle};
use phanim_core::transform::{self, IDENTITY, Model};

/// Hard cap on the triangles gathered into the TLAS.
pub const MAX_TRIANGLES: u64 = 2_000_000;
/// Hard cap on the estimated acceleration structure memory.
pub const MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Rough per-triangle cost of a BLAS beyond its input buffers, used only for
/// the memory budget estimate.
const BLAS_BYTES_PER_TRIANGLE: u64 = 64;

const VERTEX_STRIDE: u64 = 12;

/// Number of fixed texture slots a hit material holds: base color,
/// metallic-roughness, normal, emissive and occlusion, in that order.
pub const RT_TEXTURE_SLOTS: usize = 5;

/// One vertex in the shader-readable hit scene: position and shading normal in
/// the mesh's own coordinates, color (alpha is opacity), texture coordinates and tangent (with the
/// bitangent sign in `w`). Four floats per vector keep the WGSL storage layout
/// free of padding surprises.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RtVertex {
    pub position: [f32; 4],
    pub normal: [f32; 4],
    pub color: [f32; 4],
    pub uv: [f32; 4],
    pub tangent: [f32; 4],
}

/// One texture slot of an RT instance: its normalized atlas rectangle
/// (`x`, `y`, width, height) and flags (present, wrap_u, wrap_v, layer).
/// Wrap modes are 0 = clamp, 1 = repeat and 2 = mirror. A missing texture
/// slot (supplied by the draw but not packed in the atlas) has present = 0
/// and layer = -1.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RtTextureSlot {
    pub rect: [f32; 4],
    pub flags: [f32; 4],
}

/// The per-instance material record a hit shader reads. `base_color` is the
/// base-color factor (white when the vertex color carries the albedo),
/// `params` holds metallic, roughness, specular and transmission strength,
/// `optics` holds IOR, Abbe number, absorption and whether the emission lights
/// no other surface (read by emitters.rs only), `emission` holds RGB and
/// strength, `pbr_rt_samples` holds the shadow, AO, spectral and emitter sample
/// counts,
/// `pbr_optics` and `pbr_optics_extra` hold the grating and thin-film fields,
/// `options` holds the RT switches and whether vertex colors are linear light
/// rather than written colors, `flags` holds the PBR model flag, whether the
/// mesh is closed, whether the base color texture has alpha and whether the
/// instance is left out of shadow and AO rays,
/// `gltf_options` holds (double_sided, alpha_cutoff, normal_scale,
/// occlusion_strength), `textures` holds the five atlas slots and `model` the
/// rows of the matrix which places the mesh, as its TLAS instance has it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct RtInstanceMaterial {
    pub base_color: [f32; 4],
    pub params: [f32; 4],
    pub optics: [f32; 4],
    pub emission: [f32; 4],
    pub pbr_rt_samples: [f32; 4],
    pub pbr_optics: [f32; 4],
    pub pbr_optics_extra: [f32; 4],
    pub options: [f32; 4],
    pub flags: [f32; 4],
    pub gltf_options: [f32; 4],
    pub textures: [RtTextureSlot; RT_TEXTURE_SLOTS],
    pub model: Model,
}

impl Default for RtInstanceMaterial {
    fn default() -> Self {
        Self::new([0.8, 0.8, 0.8], 0.0, 0.5, 0.5, 0.0, 1.5)
    }
}

impl RtInstanceMaterial {
    pub fn new(
        base_color: [f32; 3],
        metallic: f32,
        roughness: f32,
        specular: f32,
        transmission: f32,
        ior: f32,
    ) -> Self {
        Self {
            base_color: [base_color[0], base_color[1], base_color[2], 1.0],
            params: [metallic, roughness, specular, transmission],
            optics: [ior, 0.0, 0.0, 0.0],
            emission: [0.0; 4],
            pbr_rt_samples: [16.0, 16.0, 0.0, 16.0],
            pbr_optics: [0.0; 4],
            pbr_optics_extra: [1.5, 0.0, 0.0, 0.0],
            options: [1.0, 0.0, 0.0, 0.0],
            flags: [1.0, 0.0, 0.0, 0.0],
            gltf_options: [1.0, 0.0, 1.0, 1.0],
            textures: [RtTextureSlot::default(); RT_TEXTURE_SLOTS],
            model: IDENTITY,
        }
    }
}

/// One instance's slice of the shared hit scene buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RtInstanceRange {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_offset: u32,
    pub vertex_count: u32,
}

/// Shader-readable geometry and material data for one instance. Indices are
/// already offset into the global vertex list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtMesh {
    pub vertices: Vec<RtVertex>,
    pub indices: Vec<u32>,
    /// Whether the source mesh was watertight, see `TriangleMesh::closed`.
    pub closed: bool,
    /// Whether every vertex has full opacity.
    pub opaque: bool,
}

impl RtMesh {
    pub fn from_triangle_mesh(mesh: &TriangleMesh) -> Self {
        let vertices: Vec<RtVertex> = mesh
            .vertices
            .iter()
            .enumerate()
            .map(|(index, point)| {
                let normal = mesh.normals.get(index).copied().unwrap_or([0.0, 0.0, 1.0]);
                let color = mesh
                    .colors
                    .get(index)
                    .copied()
                    .unwrap_or([0.8, 0.8, 0.8, 1.0]);
                let uv = mesh.uvs.get(index).copied().unwrap_or([0.0, 0.0]);
                let tangent = mesh
                    .tangents
                    .get(index)
                    .copied()
                    .unwrap_or([1.0, 0.0, 0.0, 1.0]);
                RtVertex {
                    position: [point[0], point[1], point[2], 1.0],
                    normal: [normal[0], normal[1], normal[2], 0.0],
                    color,
                    uv: [uv[0], uv[1], 0.0, 0.0],
                    tangent,
                }
            })
            .collect();
        let indices = if mesh.indices.is_empty() {
            (0..mesh.vertices.len() as u32).collect()
        } else {
            mesh.indices.clone()
        };
        Self {
            opaque: vertices.iter().all(|vertex| vertex.color[3] >= 1.0),
            vertices,
            indices,
            closed: mesh.closed,
        }
    }
}

/// The buffers' CPU mirror, in TLAS instance order. Tests use `sample_hit` to
/// check the same instance, primitive and barycentric mapping the shader uses.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RtScene {
    pub vertices: Vec<RtVertex>,
    pub indices: Vec<u32>,
    pub instances: Vec<RtInstanceMaterial>,
    pub ranges: Vec<RtInstanceRange>,
}

/// The record uploaded for one instance. flags.y tells the shader whether it
/// bounds a volume: a closed surface drives medium entry and exit by face
/// side, an open one is a thin interface.
fn instance_record(mesh: &RtMesh, mut material: RtInstanceMaterial) -> RtInstanceMaterial {
    material.flags[1] = if mesh.closed { 1.0 } else { 0.0 };
    material
}

/// Whether every point of an instance blocks light, so that a shadow or AO ray
/// can stop at any hit without shading it.
fn blocks_light(mesh: &RtMesh, material: &RtInstanceMaterial) -> bool {
    let transmission = material.params[3];
    let cutoff = material.gltf_options[1];
    mesh.opaque
        && material.base_color[3] >= 1.0
        && transmission <= 0.0
        && cutoff < 1.0
        && material.flags[2] <= 0.0
}

/// The instance mask bit that shadow and AO rays test, `PBR_RT_SHADOW_MASK` in
/// pbr_rt.wgsl. All other rays test every bit.
pub(crate) const SHADOW_INSTANCE_MASK: u8 = 1;

fn instance_mask(material: &RtInstanceMaterial) -> u8 {
    if material.flags[3] > 0.5 {
        !SHADOW_INSTANCE_MASK
    } else {
        0xFF
    }
}

/// The stretch of the shared vertex and index buffers one mesh keeps while it
/// fits, so that other meshes do not move when it changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RtSlot {
    vertex_offset: u32,
    vertex_capacity: u32,
    index_offset: u32,
    index_capacity: u32,
}

impl RtSlot {
    fn fits(&self, mesh: &RtMesh) -> bool {
        mesh.vertices.len() <= self.vertex_capacity as usize
            && mesh.indices.len() <= self.index_capacity as usize
    }

    fn range(&self, mesh: &RtMesh) -> RtInstanceRange {
        RtInstanceRange {
            index_offset: self.index_offset,
            index_count: mesh.indices.len() as u32,
            vertex_offset: self.vertex_offset,
            vertex_count: mesh.vertices.len() as u32,
        }
    }
}

/// Hands out slots at the end of the shared buffers. Slots of removed or
/// outgrown meshes are only reclaimed when everything is packed again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RtSlots {
    vertices_used: u64,
    vertex_capacity: u64,
    indices_used: u64,
    index_capacity: u64,
}

impl RtSlots {
    /// A new slot for `mesh`, or `None` when the buffers are full.
    fn claim(&mut self, mesh: &RtMesh) -> Option<RtSlot> {
        let vertices = self.vertices_used + mesh.vertices.len() as u64;
        let indices = self.indices_used + mesh.indices.len() as u64;
        if vertices > self.vertex_capacity || indices > self.index_capacity {
            return None;
        }
        let slot = RtSlot {
            vertex_offset: self.vertices_used as u32,
            vertex_capacity: mesh.vertices.len() as u32,
            index_offset: self.indices_used as u32,
            index_capacity: mesh.indices.len() as u32,
        };
        self.vertices_used = vertices;
        self.indices_used = indices;
        Some(slot)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtHitData {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
    pub material: RtInstanceMaterial,
}

impl RtScene {
    pub fn build<'a>(parts: impl IntoIterator<Item = (&'a RtMesh, RtInstanceMaterial)>) -> Self {
        let mut scene = Self::default();
        for (mesh, material) in parts {
            let vertex_offset = scene.vertices.len() as u32;
            let index_offset = scene.indices.len() as u32;
            scene.ranges.push(RtInstanceRange {
                index_offset,
                index_count: mesh.indices.len() as u32,
                vertex_offset,
                vertex_count: mesh.vertices.len() as u32,
            });
            scene.instances.push(instance_record(mesh, material));
            scene.vertices.extend_from_slice(&mesh.vertices);
            scene
                .indices
                .extend(mesh.indices.iter().map(|&index| vertex_offset + index));
        }
        scene
    }

    pub fn sample_hit(
        &self,
        instance: u32,
        primitive: u32,
        barycentrics: [f32; 2],
    ) -> Option<RtHitData> {
        let range = *self.ranges.get(instance as usize)?;
        let material = *self.instances.get(instance as usize)?;
        if primitive >= range.index_count / 3 {
            return None;
        }
        let first = range.index_offset.checked_add(primitive.checked_mul(3)?)?;
        let index = |at: u32| -> Option<u32> {
            let value = *self.indices.get(at as usize)?;
            if value < range.vertex_offset
                || value >= range.vertex_offset.checked_add(range.vertex_count)?
            {
                return None;
            }
            Some(value)
        };
        let i0 = index(first)?;
        let i1 = index(first + 1)?;
        let i2 = index(first + 2)?;
        let v0 = *self.vertices.get(i0 as usize)?;
        let v1 = *self.vertices.get(i1 as usize)?;
        let v2 = *self.vertices.get(i2 as usize)?;
        let u = barycentrics[0];
        let v = barycentrics[1];
        let w0 = 1.0 - u - v;
        let point = interpolate3(
            [v0.position[0], v0.position[1], v0.position[2]],
            [v1.position[0], v1.position[1], v1.position[2]],
            [v2.position[0], v2.position[1], v2.position[2]],
            w0,
            u,
            v,
        );
        let normal = normalize3(interpolate3(
            [v0.normal[0], v0.normal[1], v0.normal[2]],
            [v1.normal[0], v1.normal[1], v1.normal[2]],
            [v2.normal[0], v2.normal[1], v2.normal[2]],
            w0,
            u,
            v,
        ))
        .unwrap_or([0.0, 0.0, 1.0]);
        let color = interpolate4(v0.color, v1.color, v2.color, w0, u, v);
        let uv = interpolate2(
            [v0.uv[0], v0.uv[1]],
            [v1.uv[0], v1.uv[1]],
            [v2.uv[0], v2.uv[1]],
            w0,
            u,
            v,
        );
        let tangent = interpolate4(v0.tangent, v1.tangent, v2.tangent, w0, u, v);
        Some(RtHitData {
            point,
            normal,
            color,
            uv,
            tangent,
            material,
        })
    }
}

/// Byte offsets into one surface record needed to expand the hit mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceRecordLayout {
    pub record_size: usize,
    pub point_offset: usize,
    pub normal_offset: Option<usize>,
    pub color_offset: Option<usize>,
    pub opacity_offset: Option<usize>,
    pub uv_offset: Option<usize>,
}

/// One eligible surface drawing, as the renderer sees it after the display-list
/// walk. `data` is the drawing's record bytes and `resolution` is the surface
/// grid shape read from its uniforms.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceSource<'a> {
    pub draw_id: u64,
    pub data_version: u64,
    pub data: &'a [u8],
    pub layout: SurfaceRecordLayout,
    pub resolution: (usize, usize),
    pub closed_axes: (bool, bool),
    /// Places the records' points and normals in the world.
    pub model: Model,
    pub material: RtInstanceMaterial,
}

/// The matrix to place the records by before the BLAS is built, and the one for
/// its instance. Moving an instance keeps its BLAS, but takes a matrix that can be
/// inverted, so a surface pressed flat is built from world points.
fn split_model(model: &Model) -> (Model, Model) {
    if transform::is_invertible(model) {
        (IDENTITY, *model)
    } else {
        (*model, IDENTITY)
    }
}

/// The records as a matrix places them.
fn placed_records<'a>(
    data: &'a [u8],
    layout: &SurfaceRecordLayout,
    model: &Model,
) -> Cow<'a, [u8]> {
    let size = layout.record_size;
    if *model == IDENTITY || size == 0 || layout.point_offset + 12 > size {
        return Cow::Borrowed(data);
    }
    let mut placed = data.to_vec();
    let normal_offset = layout.normal_offset.filter(|&offset| offset + 12 <= size);
    let normals = transform::Normals::new(model);
    for record in placed.chunks_exact_mut(size) {
        let mut map = |offset: usize, place: &dyn Fn([f32; 3]) -> [f32; 3]| {
            let field = &mut record[offset..offset + 12];
            let value = std::array::from_fn(|i| {
                f32::from_le_bytes(field[4 * i..4 * i + 4].try_into().unwrap())
            });
            for (bytes, value) in field.chunks_exact_mut(4).zip(place(value)) {
                bytes.copy_from_slice(&value.to_le_bytes());
            }
        };
        map(layout.point_offset, &|point| {
            transform::place_point(model, point)
        });
        if let Some(offset) = normal_offset {
            map(offset, &|normal| normals.place(normal));
        }
    }
    Cow::Owned(placed)
}

/// Triangles expanded from one surface, ready for a BLAS.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleMesh {
    pub vertices: Vec<[f32; 3]>,
    /// Empty for a plain triangle list (one vertex per record).
    pub indices: Vec<u32>,
    /// One shading normal per vertex, in the same order as `vertices`.
    pub normals: Vec<[f32; 3]>,
    /// One RGBA color per vertex, in the same order as `vertices`.
    pub colors: Vec<[f32; 4]>,
    /// One texture coordinate per vertex, in the same order as `vertices`.
    pub uvs: Vec<[f32; 2]>,
    /// One tangent per vertex (xyz, bitangent sign in w), in the same order.
    pub tangents: Vec<[f32; 4]>,
    /// Whether every edge is shared by exactly two triangles, so the mesh
    /// bounds a volume and its faces can drive ray entry and exit.
    pub closed: bool,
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

fn read_finite_vec3(
    data: &[u8],
    record_size: usize,
    offset: usize,
    index: usize,
) -> Option<[f32; 3]> {
    let start = index.checked_mul(record_size)?.checked_add(offset)?;
    let bytes = data.get(start..start + 12)?;
    let point = [
        f32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        f32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        f32::from_le_bytes(bytes[8..12].try_into().unwrap()),
    ];
    point.iter().all(|value| value.is_finite()).then_some(point)
}

fn read_record_component(
    data: &[u8],
    record_size: usize,
    offset: usize,
    component: usize,
    index: usize,
) -> Option<f32> {
    let start = index
        .checked_mul(record_size)?
        .checked_add(offset)?
        .checked_add(component.checked_mul(4)?)?;
    let bytes = data.get(start..start + 4)?;
    let value = f32::from_le_bytes(bytes.try_into().ok()?);
    value.is_finite().then_some(value)
}

fn read_vertex_color(data: &[u8], layout: &SurfaceRecordLayout, index: usize) -> [f32; 4] {
    let mut color = [0.8, 0.8, 0.8, 1.0];
    if let Some(offset) = layout.color_offset
        && let Some(rgb) = read_finite_vec3(data, layout.record_size, offset, index)
    {
        for (out, value) in color.iter_mut().zip(rgb) {
            *out = value.clamp(0.0, 1.0);
        }
        if layout.opacity_offset.is_none()
            && let Some(alpha) = read_record_component(data, layout.record_size, offset, 3, index)
        {
            color[3] = alpha.clamp(0.0, 1.0);
        }
    }
    if let Some(offset) = layout.opacity_offset
        && let Some(alpha) = read_record_component(data, layout.record_size, offset, 0, index)
    {
        color[3] = alpha.clamp(0.0, 1.0);
    }
    color
}

fn read_vertex_uv(data: &[u8], layout: &SurfaceRecordLayout, index: usize) -> [f32; 2] {
    let mut uv = [0.0, 0.0];
    if let Some(offset) = layout.uv_offset {
        for (component, value) in uv.iter_mut().enumerate() {
            if let Some(found) =
                read_record_component(data, layout.record_size, offset, component, index)
            {
                *value = found;
            }
        }
    }
    uv
}

pub(crate) fn read_point(
    data: &[u8],
    record_size: usize,
    point_offset: usize,
    index: usize,
) -> Option<[f32; 3]> {
    read_finite_vec3(data, record_size, point_offset, index)
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    let length2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if length2 <= 1e-16 || !length2.is_finite() {
        return None;
    }
    let inverse = 1.0 / length2.sqrt();
    Some([v[0] * inverse, v[1] * inverse, v[2] * inverse])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale3(a: [f32; 3], scale: f32) -> [f32; 3] {
    [a[0] * scale, a[1] * scale, a[2] * scale]
}

/// Per-vertex tangents accumulated from triangle positions and UVs, orthogonal
/// to each vertex normal. The bitangent sign is stored in `w` so normal maps
/// have a stable frame on both grid and triangle-list surfaces.
fn compute_tangents(
    vertices: &[[f32; 3]],
    indices: &[u32],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
) -> Vec<[f32; 4]> {
    let count = vertices.len();
    let mut tangent_acc = vec![[0.0f32; 3]; count];
    let mut bitangent_acc = vec![[0.0f32; 3]; count];
    let generated: Vec<u32> = if indices.is_empty() {
        (0..count as u32).collect()
    } else {
        indices.to_vec()
    };
    for triangle in generated.chunks_exact(3) {
        let corners = [
            triangle[0] as usize,
            triangle[1] as usize,
            triangle[2] as usize,
        ];
        if corners.iter().any(|&index| index >= count) {
            continue;
        }
        let [i0, i1, i2] = corners;
        let e1 = sub3(vertices[i1], vertices[i0]);
        let e2 = sub3(vertices[i2], vertices[i0]);
        let d1 = [uvs[i1][0] - uvs[i0][0], uvs[i1][1] - uvs[i0][1]];
        let d2 = [uvs[i2][0] - uvs[i0][0], uvs[i2][1] - uvs[i0][1]];
        let det = d1[0] * d2[1] - d2[0] * d1[1];
        if det.abs() <= 1e-12 {
            continue;
        }
        let inverse = 1.0 / det;
        let tangent = [
            (e1[0] * d2[1] - e2[0] * d1[1]) * inverse,
            (e1[1] * d2[1] - e2[1] * d1[1]) * inverse,
            (e1[2] * d2[1] - e2[2] * d1[1]) * inverse,
        ];
        let bitangent = [
            (e2[0] * d1[0] - e1[0] * d2[0]) * inverse,
            (e2[1] * d1[0] - e1[1] * d2[0]) * inverse,
            (e2[2] * d1[0] - e1[2] * d2[0]) * inverse,
        ];
        for index in corners {
            tangent_acc[index] = add3(tangent_acc[index], tangent);
            bitangent_acc[index] = add3(bitangent_acc[index], bitangent);
        }
    }
    let mut tangents = Vec::with_capacity(count);
    for index in 0..count {
        let normal = normals.get(index).copied().unwrap_or([0.0, 0.0, 1.0]);
        let projected = sub3(
            tangent_acc[index],
            scale3(normal, dot3(normal, tangent_acc[index])),
        );
        let tangent = normalize3(projected).unwrap_or_else(|| {
            let up = if normal[2].abs() > 0.999 {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            normalize3(cross3(up, normal)).unwrap_or([1.0, 0.0, 0.0])
        });
        let bitangent_dot = dot3(cross3(normal, tangent), bitangent_acc[index]);
        let sign = if bitangent_dot < 0.0 { -1.0 } else { 1.0 };
        tangents.push([tangent[0], tangent[1], tangent[2], sign]);
    }
    tangents
}

fn interpolate3(a: [f32; 3], b: [f32; 3], c: [f32; 3], wa: f32, wb: f32, wc: f32) -> [f32; 3] {
    [
        a[0] * wa + b[0] * wb + c[0] * wc,
        a[1] * wa + b[1] * wb + c[1] * wc,
        a[2] * wa + b[2] * wb + c[2] * wc,
    ]
}

fn interpolate4(a: [f32; 4], b: [f32; 4], c: [f32; 4], wa: f32, wb: f32, wc: f32) -> [f32; 4] {
    [
        a[0] * wa + b[0] * wb + c[0] * wc,
        a[1] * wa + b[1] * wb + c[1] * wc,
        a[2] * wa + b[2] * wb + c[2] * wc,
        a[3] * wa + b[3] * wb + c[3] * wc,
    ]
}

fn interpolate2(a: [f32; 2], b: [f32; 2], c: [f32; 2], wa: f32, wb: f32, wc: f32) -> [f32; 2] {
    [
        a[0] * wa + b[0] * wb + c[0] * wc,
        a[1] * wa + b[1] * wb + c[1] * wc,
    ]
}

fn length2(v: [f32; 3]) -> f32 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn grid_local_normal(
    vertices: &[[f32; 3]],
    nu: usize,
    nv: usize,
    row: isize,
    column: isize,
) -> [f32; 3] {
    let point = |row: isize, column: isize| -> [f32; 3] {
        let row = row.clamp(0, nu as isize - 1) as usize;
        let column = column.clamp(0, nv as isize - 1) as usize;
        vertices[row * nv + column]
    };
    let mut du = sub3(point(row + 1, column), point(row - 1, column));
    let mut dv = sub3(point(row, column + 1), point(row, column - 1));
    // Match surface_mesh.wgsl at degenerate rows or columns (poles).
    if length2(du) < 1e-16 {
        du = sub3(point(row + 1, column + 1), point(row - 1, column + 1));
    }
    if length2(du) < 1e-16 {
        du = sub3(point(row + 1, column - 1), point(row - 1, column - 1));
    }
    if length2(dv) < 1e-16 {
        dv = sub3(point(row + 1, column + 1), point(row + 1, column - 1));
    }
    if length2(dv) < 1e-16 {
        dv = sub3(point(row - 1, column + 1), point(row - 1, column - 1));
    }
    normalize3(cross3(du, dv)).unwrap_or([0.0, 0.0, 1.0])
}

fn grid_normals(
    vertices: &[[f32; 3]],
    nu: usize,
    nv: usize,
    closed_axes: (bool, bool),
) -> Vec<[f32; 3]> {
    let last_row = nu as isize - 1;
    let last_column = nv as isize - 1;
    let local = |row: isize, column: isize| grid_local_normal(vertices, nu, nv, row, column);
    let seam = |first: [f32; 3], last: [f32; 3]| -> [f32; 3] {
        let sum = [first[0] + last[0], first[1] + last[1], first[2] + last[2]];
        if length2(sum) > 1e-16 {
            normalize3(sum).unwrap_or(first)
        } else {
            first
        }
    };
    let mut normals = Vec::with_capacity(nu * nv);
    for row in 0..nu as isize {
        for column in 0..nv as isize {
            let normal = if closed_axes.0 && (row == 0 || row == last_row) {
                seam(local(0, column), local(last_row, column))
            } else if closed_axes.1 && (column == 0 || column == last_column) {
                seam(local(row, 0), local(row, last_column))
            } else {
                local(row, column)
            };
            normals.push(normal);
        }
    }
    normals
}

/// Steps per unit for `welded_position`: 20000 across the longest side of the mesh,
/// whose own coordinates may be far smaller or larger than the world's.
pub(crate) fn welding_scale(vertices: &[[f32; 3]]) -> f32 {
    let extent = (0..3)
        .map(|axis| {
            let values = || vertices.iter().map(|vertex| vertex[axis]);
            values().fold(f32::NEG_INFINITY, f32::max) - values().fold(f32::INFINITY, f32::min)
        })
        .fold(0.0, f32::max);
    if extent > 0.0 { 20000.0 / extent } else { 1.0 }
}

/// Position key for welding the duplicate vertices a grid or a triangle soup
/// has at seams and shared corners. The quantization is fine enough that
/// trigonometric seam points coincide and coarse enough not to merge distinct
/// surface points.
pub(crate) fn welded_position(vertices: &[[f32; 3]], index: u32, scale: f32) -> Option<[i64; 3]> {
    let point = *vertices.get(index as usize)?;
    if !point.iter().all(|value| value.is_finite()) {
        return None;
    }
    Some([
        (point[0] * scale).round() as i64,
        (point[1] * scale).round() as i64,
        (point[2] * scale).round() as i64,
    ])
}

/// Whether the mesh bounds a volume: every undirected edge is shared by
/// exactly two triangles after welding coincident positions. Open meshes (a
/// single quad pane, an uncapped cylinder) have boundary edges and report
/// false. Degenerate triangles at a pole are skipped.
fn mesh_is_closed(vertices: &[[f32; 3]], indices: &[u32]) -> bool {
    if vertices.len() < 3 {
        return false;
    }
    let generated: Vec<u32> = if indices.is_empty() {
        (0..vertices.len() as u32).collect()
    } else {
        indices.to_vec()
    };
    let scale = welding_scale(vertices);
    let mut edges: std::collections::HashMap<[i64; 6], u32> = std::collections::HashMap::new();
    for triangle in generated.chunks_exact(3) {
        let Some(a) = welded_position(vertices, triangle[0], scale) else {
            continue;
        };
        let Some(b) = welded_position(vertices, triangle[1], scale) else {
            continue;
        };
        let Some(c) = welded_position(vertices, triangle[2], scale) else {
            continue;
        };
        if a == b || b == c || c == a {
            continue;
        }
        for (first, second) in [(a, b), (b, c), (c, a)] {
            let key = if first <= second {
                [
                    first[0], first[1], first[2], second[0], second[1], second[2],
                ]
            } else {
                [
                    second[0], second[1], second[2], first[0], first[1], first[2],
                ]
            };
            *edges.entry(key).or_insert(0) += 1;
        }
    }
    !edges.is_empty() && edges.values().all(|&count| count == 2)
}

/// Whether a grid surface bounds a volume. A closed axis wraps, and the other
/// axis has to collapse to a point at both of its ends (the poles of a
/// sphere). A cylinder, whose open ends are circles, stays open, and so does a
/// single grid patch.
fn grid_is_closed(vertices: &[[f32; 3]], nu: usize, nv: usize, closed_axes: (bool, bool)) -> bool {
    if closed_axes.0 && closed_axes.1 {
        return true;
    }
    let scale = welding_scale(vertices);
    let same = |first: usize, second: usize| -> bool {
        match (
            welded_position(vertices, first as u32, scale),
            welded_position(vertices, second as u32, scale),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
    };
    let row_collapsed =
        |row: usize| -> bool { (1..nv).all(|column| same(row * nv, row * nv + column)) };
    let column_collapsed =
        |column: usize| -> bool { (1..nu).all(|row| same(column, row * nv + column)) };
    if closed_axes.0 {
        return column_collapsed(0) && column_collapsed(nv - 1);
    }
    if closed_axes.1 {
        return row_collapsed(0) && row_collapsed(nu - 1);
    }
    false
}

/// Whether the records of a surface bound a volume, as `TriangleMesh::closed` has it.
pub(crate) fn surface_is_closed(
    data: &[u8],
    record_size: usize,
    point_offset: usize,
    (nu, nv): (usize, usize),
    closed_axes: (bool, bool),
) -> bool {
    if record_size == 0 || point_offset.saturating_add(12) > record_size {
        return false;
    }
    let count = data.len() / record_size;
    let points: Option<Vec<_>> = (0..count)
        .map(|index| read_point(data, record_size, point_offset, index))
        .collect();
    let Some(points) = points else {
        return false;
    };
    if nu > 0 {
        nu > 1 && nv > 1 && count == nu * nv && grid_is_closed(&points, nu, nv, closed_axes)
    } else {
        mesh_is_closed(&points[..count - count % 3], &[])
    }
}

/// Expand the surface records into triangles with shading normals.
///
/// A grid surface (resolution x and y above one) uses the same square table as
/// `surface_mesh.wgsl`: every square of the grid is two triangles, and closed
/// axes average the normals across their seam. A resolution of zero is a plain
/// triangle list, three records per triangle; a stored normal field is used
/// when present, otherwise each triangle gets its face normal. Anything else (a
/// grid resolution that does not match the record count) is left out rather
/// than guessed at.
pub fn expand_mesh_with_normals(
    data: &[u8],
    layout: &SurfaceRecordLayout,
    resolution: (usize, usize),
    closed_axes: (bool, bool),
) -> TriangleMesh {
    let mut mesh = TriangleMesh::default();
    let record_size = layout.record_size;
    let point_offset = layout.point_offset;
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
        mesh.colors.reserve(point_count);
        mesh.uvs.reserve(point_count);
        for index in 0..point_count {
            let Some(point) = read_point(data, record_size, point_offset, index) else {
                return TriangleMesh::default();
            };
            mesh.vertices.push(point);
            mesh.colors.push(read_vertex_color(data, layout, index));
            mesh.uvs.push(read_vertex_uv(data, layout, index));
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
        mesh.normals = grid_normals(&mesh.vertices, nu, nv, closed_axes);
        mesh.tangents = compute_tangents(&mesh.vertices, &mesh.indices, &mesh.normals, &mesh.uvs);
        mesh.closed = grid_is_closed(&mesh.vertices, nu, nv, closed_axes);
        return mesh;
    }
    // Triangle list: three records per triangle, a remainder is ignored.
    let triangles = point_count / 3;
    mesh.vertices.reserve(triangles * 3);
    mesh.colors.reserve(triangles * 3);
    mesh.uvs.reserve(triangles * 3);
    for index in 0..triangles * 3 {
        let Some(point) = read_point(data, record_size, point_offset, index) else {
            return TriangleMesh::default();
        };
        mesh.vertices.push(point);
        mesh.colors.push(read_vertex_color(data, layout, index));
        mesh.uvs.push(read_vertex_uv(data, layout, index));
    }
    let normal_offset = layout
        .normal_offset
        .filter(|&offset| offset + 12 <= record_size);
    mesh.normals.reserve(mesh.vertices.len());
    for triangle in 0..triangles {
        let first = triangle * 3;
        let a = mesh.vertices[first];
        let b = mesh.vertices[first + 1];
        let c = mesh.vertices[first + 2];
        let face = normalize3(cross3(sub3(b, a), sub3(c, a))).unwrap_or([0.0, 0.0, 1.0]);
        for corner in 0..3 {
            let index = first + corner;
            let normal = normal_offset
                .and_then(|offset| read_finite_vec3(data, record_size, offset, index))
                .and_then(normalize3)
                .unwrap_or(face);
            mesh.normals.push(normal);
        }
    }
    mesh.tangents = compute_tangents(&mesh.vertices, &mesh.indices, &mesh.normals, &mesh.uvs);
    mesh.closed = mesh_is_closed(&mesh.vertices, &mesh.indices);
    mesh
}

/// Expand the surface records into triangles, without a stored-normal field.
pub fn expand_mesh(
    data: &[u8],
    record_size: usize,
    point_offset: usize,
    resolution: (usize, usize),
) -> TriangleMesh {
    let layout = SurfaceRecordLayout {
        record_size,
        point_offset,
        ..SurfaceRecordLayout::default()
    };
    expand_mesh_with_normals(data, &layout, resolution, (false, false))
}

fn uniform_f32(uniforms: &[u8], offset: Option<usize>, component: usize) -> Option<f32> {
    let at = offset?.checked_add(component.checked_mul(4)?)?;
    let bytes = uniforms.get(at..at + 4)?;
    let value = f32::from_le_bytes(bytes.try_into().ok()?);
    value.is_finite().then_some(value)
}

/// Byte offsets into a surface drawing's uniform block needed for the RT
/// instance material record.
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceRtOffsets {
    pub pbr_params: Option<usize>,
    pub pbr_emission: Option<usize>,
    pub pbr_transmission: Option<usize>,
    pub pbr_rt_samples: Option<usize>,
    pub pbr_optics: Option<usize>,
    pub pbr_optics_extra: Option<usize>,
    pub pbr_options: Option<usize>,
    pub pbr_light_options: Option<usize>,
    pub gltf_options: Option<usize>,
}

fn uniform_vec4(uniforms: &[u8], offset: Option<usize>, default: [f32; 4]) -> [f32; 4] {
    let mut value = default;
    if let Some(offset) = offset {
        for (component, slot) in value.iter_mut().enumerate() {
            if let Some(found) = uniform_f32(uniforms, Some(offset), component) {
                *slot = found;
            }
        }
    }
    value
}

/// Build the material record for one RT instance from the drawing's uniform
/// bytes. The base color comes from the per-vertex records, so the factor is
/// white and the vertex color carries the albedo.
pub fn surface_rt_material(uniforms: &[u8], offsets: &SurfaceRtOffsets) -> RtInstanceMaterial {
    let params = uniform_vec4(uniforms, offsets.pbr_params, [0.0, 0.5, 0.5, 0.0]);
    let emission = uniform_vec4(uniforms, offsets.pbr_emission, [0.0; 4]);
    let transmission = uniform_vec4(uniforms, offsets.pbr_transmission, [0.0, 1.5, 16.0, 0.0]);
    let rt_samples = uniform_vec4(uniforms, offsets.pbr_rt_samples, [16.0, 16.0, 0.0, 0.0]);
    let optics = uniform_vec4(uniforms, offsets.pbr_optics, [0.0; 4]);
    let optics_extra = uniform_vec4(uniforms, offsets.pbr_optics_extra, [1.5, 0.0, 0.0, 0.0]);
    let mut options = uniform_vec4(uniforms, offsets.pbr_options, [1.0, 0.0, 0.0, 0.0]);
    // In place of a seed that only the surface's own rays read. glTF stores linear colors.
    options[3] = f32::from(offsets.gltf_options.is_some());
    let light = uniform_vec4(uniforms, offsets.pbr_light_options, [1.0, 1.0, 16.0, 0.0]);
    let gltf_options = uniform_vec4(uniforms, offsets.gltf_options, [1.0, 0.0, 1.0, 1.0]);
    let samples = [rt_samples[0], rt_samples[1], rt_samples[2], light[2]];
    RtInstanceMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        params: [
            params[0].clamp(0.0, 1.0),
            params[1].clamp(0.0, 1.0),
            params[2].clamp(0.0, 1.0),
            transmission[0].clamp(0.0, 1.0),
        ],
        optics: [
            transmission[1].clamp(1.0, 3.0),
            transmission[3].max(0.0),
            rt_samples[3].max(0.0),
            if light[0] > 0.5 { 0.0 } else { 1.0 },
        ],
        emission,
        pbr_rt_samples: samples,
        pbr_optics: optics,
        pbr_optics_extra: optics_extra,
        options,
        flags: [params[3], 0.0, 0.0, if light[1] > 0.5 { 0.0 } else { 1.0 }],
        gltf_options,
        textures: [RtTextureSlot::default(); RT_TEXTURE_SLOTS],
        model: IDENTITY,
    }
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
        // Shadow rays take light away at every candidate, so a triangle must not come up twice
        flags: AccelerationStructureGeometryFlags::OPAQUE
            | AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION,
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
    /// Frames which built any acceleration structure, and BLASes built in all.
    pub builds: u64,
    pub blas_builds: u64,
    pub emitters: u32,
}

/// The shader-readable scene buffers, in the order of the ray-tracing bindings.
pub struct RtBuffers<'a> {
    pub vertices: &'a Buffer,
    pub indices: &'a Buffer,
    pub instances: &'a Buffer,
    pub ranges: &'a Buffer,
    pub emitters: &'a Buffer,
    pub emitter_triangles: &'a Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct MeshKey {
    layout: SurfaceRecordLayout,
    resolution: (usize, usize),
    closed_axes: (bool, bool),
    /// What the records were placed by, see `split_model`.
    placed_by: Model,
}

struct BlasEntry {
    data_version: u64,
    mesh_key: MeshKey,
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
    rt_mesh: RtMesh,
    rt_material: RtInstanceMaterial,
    /// See `blocks_light`; decides the instance flags in the TLAS.
    blocks_light: bool,
    /// Where `rt_mesh` lives in the shared buffers, once it was placed.
    rt_slot: Option<RtSlot>,
    rt_vertices_dirty: bool,
    rt_indices_dirty: bool,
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
    blas_builds: u64,
    budget: AccelerationBudget,
    budget_warned: bool,
    rt_vertex_buffer: Option<Buffer>,
    rt_vertex_capacity: u64,
    rt_index_buffer: Option<Buffer>,
    rt_index_capacity: u64,
    rt_instance_buffer: Option<Buffer>,
    rt_instance_capacity: u64,
    rt_range_buffer: Option<Buffer>,
    rt_range_capacity: u64,
    rt_slots: RtSlots,
    emitters: EmitterTable,
    rt_emitter_buffer: Option<Buffer>,
    rt_emitter_capacity: u64,
    rt_emitter_triangle_buffer: Option<Buffer>,
    rt_emitter_triangle_capacity: u64,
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
            blas_builds: 0,
            budget,
            budget_warned: false,
            rt_vertex_buffer: None,
            rt_vertex_capacity: 0,
            rt_index_buffer: None,
            rt_index_capacity: 0,
            rt_instance_buffer: None,
            rt_instance_capacity: 0,
            rt_range_buffer: None,
            rt_range_capacity: 0,
            rt_slots: RtSlots::default(),
            emitters: EmitterTable::default(),
            rt_emitter_buffer: None,
            rt_emitter_capacity: 0,
            rt_emitter_triangle_buffer: None,
            rt_emitter_triangle_capacity: 0,
        }
    }

    pub fn stats(&self) -> AccelerationStats {
        AccelerationStats {
            instances: self.order.len() as u32,
            blas: self.entries.len() as u32,
            triangles: self.triangles,
            skipped: self.skipped,
            builds: self.builds,
            blas_builds: self.blas_builds,
            emitters: self.emitters.count() as u32,
        }
    }

    /// Whether a drawing is traced as an open mesh, which bounds no volume.
    pub fn is_open(&self, draw_id: u64) -> bool {
        self.entries
            .get(&draw_id)
            .is_some_and(|entry| !entry.rt_mesh.closed)
    }

    /// The current top level acceleration structure, when one exists.
    pub fn tlas(&self) -> Option<&Tlas> {
        self.tlas.as_ref()
    }

    /// The shader-readable scene buffers, once a frame has filled them.
    pub fn rt_buffers(&self) -> Option<RtBuffers<'_>> {
        Some(RtBuffers {
            vertices: self.rt_vertex_buffer.as_ref()?,
            indices: self.rt_index_buffer.as_ref()?,
            instances: self.rt_instance_buffer.as_ref()?,
            ranges: self.rt_range_buffer.as_ref()?,
            emitters: self.rt_emitter_buffer.as_ref()?,
            emitter_triangles: self.rt_emitter_triangle_buffer.as_ref()?,
        })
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
        self.rt_slots = RtSlots::default();
        self.emitters.clear();
        // The next update then writes the emptied table
        self.rt_emitter_buffer = None;
        self.rt_emitter_triangle_buffer = None;
    }

    /// Refresh the cached BLASes for this frame's sources.
    ///
    /// Unchanged drawings only rejoin the instance list, and moved ones get a new
    /// matrix there; changed ones upload their new triangles and mark their BLAS
    /// for a rebuild.
    pub fn update(&mut self, device: &Device, queue: &Queue, sources: &[SurfaceSource<'_>]) {
        let mut order = Vec::with_capacity(sources.len());
        let mut triangles_used = 0u64;
        let mut bytes_used = 0u64;
        let mut skipped = 0u32;
        let mut any_rebuild = false;
        // Positions in `order` whose mesh or material changed.
        let mut changed = Vec::new();
        for source in sources {
            let (placed_by, model) = split_model(&source.model);
            let material = RtInstanceMaterial {
                model,
                ..source.material
            };
            let mesh_key = MeshKey {
                layout: source.layout,
                resolution: source.resolution,
                closed_axes: source.closed_axes,
                placed_by,
            };
            let cached = self.entries.get(&source.draw_id);
            let mut material_update = None;
            let (mesh, counts) = match cached {
                Some(entry)
                    if entry.data_version == source.data_version && entry.mesh_key == mesh_key =>
                {
                    if entry.rt_material != material {
                        material_update = Some(material);
                    }
                    (
                        None,
                        (entry.vertex_count, entry.index_count, entry.triangle_count),
                    )
                }
                _ => {
                    // Cheap pre-check from the grid shape before expanding a
                    // huge surface just to discard it.
                    let (nu, nv) = source.resolution;
                    let point_count = source
                        .data
                        .len()
                        .checked_div(source.layout.record_size)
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
                    let mesh = expand_mesh_with_normals(
                        &placed_records(source.data, &source.layout, &placed_by),
                        &source.layout,
                        source.resolution,
                        source.closed_axes,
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
                any_rebuild |= self.upload(
                    device,
                    queue,
                    source.draw_id,
                    source.data_version,
                    mesh_key,
                    &mesh,
                    material,
                );
                changed.push(order.len());
            } else if let Some(material) = material_update
                && let Some(entry) = self.entries.get_mut(&source.draw_id)
            {
                let instance_changed = entry.rt_material.model != material.model
                    || instance_mask(&entry.rt_material) != instance_mask(&material);
                entry.rt_material = material;
                let blocks_light = blocks_light(&entry.rt_mesh, &material);
                if entry.blocks_light != blocks_light || instance_changed {
                    // The TLAS holds the instance matrices, flags and masks.
                    entry.blocks_light = blocks_light;
                    self.tlas_pending = true;
                }
                changed.push(order.len());
            }
            order.push(source.draw_id);
        }
        let included: HashSet<u64> = order.iter().copied().collect();
        self.entries.retain(|id, _| included.contains(id));
        let reordered = order != self.order;
        if reordered {
            self.order = order;
        }
        if reordered || any_rebuild {
            // A TLAS stores references to its BLASes, so it has to be built
            // again after any of them changes.
            self.tlas_pending = true;
        }
        self.update_rt_scene(device, queue, &changed, reordered);
        if reordered || !changed.is_empty() || self.rt_emitter_buffer.is_none() {
            self.update_emitters(device, queue);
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

    /// List the emissive surfaces again and upload what changed.
    fn update_emitters(&mut self, device: &Device, queue: &Queue) {
        let entries = &self.entries;
        let changes = self.emitters.update(
            self.order
                .iter()
                .filter_map(|id| Some((*id, entries.get(id)?)))
                .map(|(id, entry)| (id, &entry.rt_mesh, &entry.rt_material)),
        );
        if changes.records || self.rt_emitter_buffer.is_none() {
            upload_storage_buffer(
                device,
                queue,
                &mut self.rt_emitter_buffer,
                &mut self.rt_emitter_capacity,
                "phanim rt emitters",
                cast_slice(&self.emitters.records()),
                size_of::<RtEmitter>() as u64,
                0,
            );
        }
        if changes.triangles || self.rt_emitter_triangle_buffer.is_none() {
            upload_storage_buffer(
                device,
                queue,
                &mut self.rt_emitter_triangle_buffer,
                &mut self.rt_emitter_triangle_capacity,
                "phanim rt emitter triangles",
                cast_slice(self.emitters.triangles()),
                size_of::<RtEmitterTriangle>() as u64,
                0,
            );
        }
    }

    /// Bring the shader-readable scene up to date. `changed` holds positions in
    /// the instance order. Only the meshes and records that changed are
    /// written, unless the buffers have to be packed again.
    fn update_rt_scene(
        &mut self,
        device: &Device,
        queue: &Queue,
        changed: &[usize],
        reordered: bool,
    ) {
        if self.rt_instance_buffer.is_none() || !self.place_meshes(changed) {
            self.pack_rt_scene(device, queue);
            return;
        }
        let (Some(vertex_buffer), Some(index_buffer)) =
            (&self.rt_vertex_buffer, &self.rt_index_buffer)
        else {
            return;
        };
        for &at in changed {
            let Some(entry) = self.entries.get_mut(&self.order[at]) else {
                continue;
            };
            let Some(slot) = entry.rt_slot else { continue };
            if entry.rt_vertices_dirty {
                queue.write_buffer(
                    vertex_buffer,
                    slot.vertex_offset as u64 * size_of::<RtVertex>() as u64,
                    cast_slice(&entry.rt_mesh.vertices),
                );
                entry.rt_vertices_dirty = false;
            }
            if entry.rt_indices_dirty {
                let indices: Vec<u32> = entry
                    .rt_mesh
                    .indices
                    .iter()
                    .map(|index| slot.vertex_offset + index)
                    .collect();
                queue.write_buffer(
                    index_buffer,
                    slot.index_offset as u64 * size_of::<u32>() as u64,
                    cast_slice(&indices),
                );
                entry.rt_indices_dirty = false;
            }
        }
        let record = |id: &u64| {
            let entry = self.entries.get(id)?;
            let range = entry.rt_slot?.range(&entry.rt_mesh);
            Some((instance_record(&entry.rt_mesh, entry.rt_material), range))
        };
        if reordered {
            let (instances, ranges): (Vec<_>, Vec<_>) =
                self.order.iter().filter_map(record).unzip();
            self.upload_rt_records(device, queue, &instances, &ranges);
        } else if let (Some(instance_buffer), Some(range_buffer)) =
            (&self.rt_instance_buffer, &self.rt_range_buffer)
        {
            for &at in changed {
                let Some((instance, range)) = record(&self.order[at]) else {
                    continue;
                };
                queue.write_buffer(
                    instance_buffer,
                    (at * size_of::<RtInstanceMaterial>()) as u64,
                    cast_slice(std::slice::from_ref(&instance)),
                );
                queue.write_buffer(
                    range_buffer,
                    (at * size_of::<RtInstanceRange>()) as u64,
                    cast_slice(std::slice::from_ref(&range)),
                );
            }
        }
    }

    /// Give every changed mesh a slot it fits in. Returns false when the shared
    /// buffers have no room left for one.
    fn place_meshes(&mut self, changed: &[usize]) -> bool {
        for &at in changed {
            let Some(entry) = self.entries.get_mut(&self.order[at]) else {
                continue;
            };
            if entry.rt_slot.is_some_and(|slot| slot.fits(&entry.rt_mesh)) {
                continue;
            }
            let Some(slot) = self.rt_slots.claim(&entry.rt_mesh) else {
                return false;
            };
            entry.rt_slot = Some(slot);
            entry.rt_indices_dirty = true;
        }
        true
    }

    /// Lay every mesh out from the start of the shared buffers and upload all.
    fn pack_rt_scene(&mut self, device: &Device, queue: &Queue) {
        let scene = RtScene::build(self.order.iter().filter_map(|id| {
            self.entries
                .get(id)
                .map(|entry| (&entry.rt_mesh, entry.rt_material))
        }));
        for (id, range) in self.order.iter().zip(&scene.ranges) {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.rt_slot = Some(RtSlot {
                    vertex_offset: range.vertex_offset,
                    vertex_capacity: range.vertex_count,
                    index_offset: range.index_offset,
                    index_capacity: range.index_count,
                });
                entry.rt_vertices_dirty = false;
                entry.rt_indices_dirty = false;
            }
        }
        self.upload_rt_scene(device, queue, &scene);
        self.rt_slots = RtSlots {
            vertices_used: scene.vertices.len() as u64,
            vertex_capacity: self.rt_vertex_capacity / size_of::<RtVertex>() as u64,
            indices_used: scene.indices.len() as u64,
            index_capacity: self.rt_index_capacity / size_of::<u32>() as u64,
        };
    }

    /// Upload one surface's triangles, reusing buffers and the BLAS object when
    /// their sizes still fit. Returns whether the BLAS has to be rebuilt.
    #[allow(clippy::too_many_arguments)]
    fn upload(
        &mut self,
        device: &Device,
        queue: &Queue,
        id: u64,
        data_version: u64,
        mesh_key: MeshKey,
        mesh: &TriangleMesh,
        material: RtInstanceMaterial,
    ) -> bool {
        let vertex_count = mesh.vertices.len() as u32;
        let index_count = mesh.indices.len() as u32;
        let indexed = index_count > 0;
        let vertex_bytes = mesh.vertex_bytes().max(4);
        let index_bytes = mesh.index_bytes();
        let rt_mesh = RtMesh::from_triangle_mesh(mesh);
        let blocks_light = blocks_light(&rt_mesh, &material);
        self.emitters.mesh_changed(id);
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
                    mesh_key,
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
                    rt_mesh,
                    rt_material: material,
                    blocks_light,
                    rt_slot: None,
                    rt_vertices_dirty: true,
                    rt_indices_dirty: true,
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
        entry.mesh_key = mesh_key;
        entry.vertex_count = vertex_count;
        entry.index_count = index_count;
        entry.indexed = indexed;
        entry.triangle_count = mesh.triangle_count();
        entry.rebuild = true;
        entry.rt_vertices_dirty = true;
        entry.rt_indices_dirty |= entry.rt_mesh.indices != rt_mesh.indices;
        entry.rt_mesh = rt_mesh;
        entry.rt_material = material;
        entry.blocks_light = blocks_light;
        true
    }

    fn upload_rt_scene(&mut self, device: &Device, queue: &Queue, scene: &RtScene) {
        // The first scene gets exact buffers. One that outgrows them is likely
        // to grow again, so it gets room for that.
        let limits = device.limits();
        let largest = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        upload_storage_buffer(
            device,
            queue,
            &mut self.rt_vertex_buffer,
            &mut self.rt_vertex_capacity,
            "phanim rt vertices",
            cast_slice(&scene.vertices),
            size_of::<RtVertex>() as u64,
            largest,
        );
        upload_storage_buffer(
            device,
            queue,
            &mut self.rt_index_buffer,
            &mut self.rt_index_capacity,
            "phanim rt indices",
            cast_slice(&scene.indices),
            size_of::<u32>() as u64,
            largest,
        );
        self.upload_rt_records(device, queue, &scene.instances, &scene.ranges);
    }

    fn upload_rt_records(
        &mut self,
        device: &Device,
        queue: &Queue,
        instances: &[RtInstanceMaterial],
        ranges: &[RtInstanceRange],
    ) {
        upload_storage_buffer(
            device,
            queue,
            &mut self.rt_instance_buffer,
            &mut self.rt_instance_capacity,
            "phanim rt instances",
            cast_slice(instances),
            size_of::<RtInstanceMaterial>() as u64,
            0,
        );
        upload_storage_buffer(
            device,
            queue,
            &mut self.rt_range_buffer,
            &mut self.rt_range_capacity,
            "phanim rt ranges",
            cast_slice(ranges),
            size_of::<RtInstanceRange>() as u64,
            0,
        );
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
        self.blas_builds += dirty.len() as u64;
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
                // See-through instances come up as candidates in a shadow ray,
                // which opaque ones end. Other rays override this.
                let flags = if entry.blocks_light {
                    AccelerationStructureInstanceFlags::empty()
                } else {
                    AccelerationStructureInstanceFlags::FORCE_NO_OPAQUE
                };
                // The custom index identifies the instance to a hit shader;
                // the parallel order list maps it back to the drawing.
                tlas[index] = Some(TlasInstance::new(
                    &entry.blas,
                    entry.rt_material.model,
                    index as u32,
                    instance_mask(&entry.rt_material),
                    0,
                    flags,
                ));
            }
        }
        self.order = order;
    }
}

/// Write `bytes` at the start of a storage buffer, replacing it when it is too
/// small. A replacement gets half its size as spare room, and is made once less
/// than a quarter would be left. `largest` caps the spare room; 0 means none.
#[allow(clippy::too_many_arguments)]
fn upload_storage_buffer(
    device: &Device,
    queue: &Queue,
    buffer: &mut Option<Buffer>,
    capacity: &mut u64,
    label: &str,
    bytes: &[u8],
    minimum: u64,
    largest: u64,
) {
    let needed = (bytes.len() as u64).max(minimum);
    // A full buffer that is written again is about to run out again.
    let spare = (needed + needed / 4).min(largest).max(needed);
    if buffer.is_none() || *capacity < spare {
        let size = if buffer.is_some() {
            // Whole records, because the shader reads the array's length.
            let roomy = (needed + needed / 2).min(largest) / minimum * minimum;
            roomy.max(needed)
        } else {
            needed
        };
        *buffer = Some(device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        *capacity = size;
    }
    let target = buffer.as_ref().unwrap();
    if bytes.is_empty() {
        // Zero the minimum-sized buffer so an empty scene still has a valid
        // storage binding for the RT shader.
        let zero = vec![0u8; minimum as usize];
        queue.write_buffer(target, 0, &zero);
    } else {
        queue.write_buffer(target, 0, bytes);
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
        assert_eq!(mesh.normals.len(), 9);
        for normal in &mesh.normals {
            assert_eq!(*normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn welded_edges_classify_closed_and_open_meshes() {
        let tetrahedron = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let tetrahedron_indices = [0u32, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
        assert!(mesh_is_closed(&tetrahedron, &tetrahedron_indices));
        // A model may come in any unit, and only its matrix makes it fit the scene.
        let tiny = tetrahedron.map(|point| point.map(|x| 1e-5 * x));
        assert!(mesh_is_closed(&tiny, &tetrahedron_indices));
        // The same surface with one face removed has boundary edges.
        assert!(!mesh_is_closed(&tetrahedron, &tetrahedron_indices[..9]));
        // A single quad is an open pane, not a volume.
        let quad = tetrahedron;
        assert!(!mesh_is_closed(&quad, &[0u32, 1, 2, 0, 2, 3]));
        // Coincident positions weld, so a seam split into duplicate vertices
        // still counts as one closed surface.
        let mut split = tetrahedron.to_vec();
        split.extend_from_slice(&tetrahedron);
        let mut split_indices = Vec::new();
        for (face, triangle) in tetrahedron_indices.chunks_exact(3).enumerate() {
            for &index in triangle {
                let offset = if face == 0 { 4 } else { 0 };
                split_indices.push(index + offset);
            }
        }
        assert!(mesh_is_closed(&split, &split_indices));
    }

    #[test]
    fn grid_closedness_follows_wrap_and_collapsed_ends() {
        let nu = 8;
        let nv = 6;
        let mut vertices = Vec::new();
        for row in 0..nu {
            let theta = std::f32::consts::TAU * row as f32 / nu as f32;
            for column in 0..nv {
                let phi = std::f32::consts::PI * column as f32 / (nv - 1) as f32;
                vertices.push([phi.sin() * theta.cos(), phi.sin() * theta.sin(), phi.cos()]);
            }
        }
        // The wrap axis is closed and the other axis collapses at both ends,
        // which is a sphere.
        assert!(grid_is_closed(&vertices, nu, nv, (true, false)));
        // Without the wrap it is only a patch, and without collapsed ends it
        // is an open cylinder.
        assert!(!grid_is_closed(&vertices, nu, nv, (false, false)));
        assert!(!grid_is_closed(&vertices, nu, nv, (false, true)));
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
        assert_eq!(mesh.normals.len(), 6);
        for normal in &mesh.normals {
            assert_eq!(*normal, [0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn stored_triangle_normals_feed_the_hit_scene() {
        // Two triangles with RGBA, one stored normal and one degenerate one.
        let record_size = 40;
        let points = [
            [0.0f32, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [2.0, 2.0, 0.0],
        ];
        let normals = [
            [0.0f32, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        let mut data = vec![0u8; 6 * record_size];
        for (index, point) in points.iter().enumerate() {
            let at = index * record_size;
            for (component, value) in point.iter().enumerate() {
                data[at + component * 4..at + component * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for (component, value) in normals[index].iter().enumerate() {
                let normal_at = at + 12 + component * 4;
                data[normal_at..normal_at + 4].copy_from_slice(&value.to_le_bytes());
            }
            let color_at = at + 24;
            data[color_at..color_at + 4].copy_from_slice(&0.8f32.to_le_bytes());
            data[color_at + 4..color_at + 8].copy_from_slice(&0.2f32.to_le_bytes());
            data[color_at + 8..color_at + 12].copy_from_slice(&0.1f32.to_le_bytes());
            data[color_at + 12..color_at + 16].copy_from_slice(&1.0f32.to_le_bytes());
        }
        let layout = SurfaceRecordLayout {
            record_size,
            point_offset: 0,
            normal_offset: Some(12),
            color_offset: Some(24),
            opacity_offset: None,
            uv_offset: None,
        };
        let mesh = expand_mesh_with_normals(&data, &layout, (0, 0), (false, false));
        assert_eq!(mesh.triangle_count(), 2);
        assert_eq!(mesh.normals[0], [0.0, 0.0, 1.0]);
        // A zero stored normal falls back to the geometric face normal.
        assert_eq!(mesh.normals[3], [0.0, 0.0, 1.0]);
        assert_eq!(mesh.colors[0], [0.8, 0.2, 0.1, 1.0]);
        assert_eq!(mesh.uvs[0], [0.0, 0.0]);

        let material_one = surface_rt_material(&[0u8; 32], &SurfaceRtOffsets::default());
        assert_eq!(material_one.base_color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(material_one.params, [0.0, 0.5, 0.5, 0.0]);
        assert_eq!(material_one.optics[0], 1.5);
        assert_eq!(material_one.emission, [0.0; 4]);
        assert_eq!(material_one.flags[0], 0.0);
        assert_eq!(material_one.gltf_options, [1.0, 0.0, 1.0, 1.0]);
        assert!(
            material_one
                .textures
                .iter()
                .all(|slot| slot.flags[0] == 0.0)
        );

        let mut uniforms = [0u8; 144];
        let write = |uniforms: &mut [u8], at: usize, values: [f32; 4]| {
            for (component, value) in values.iter().enumerate() {
                uniforms[at + component * 4..at + component * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
        };
        write(&mut uniforms, 0, [1.0, 0.15, 0.5, 1.0]);
        write(&mut uniforms, 16, [0.1, 0.2, 0.3, 2.0]);
        write(&mut uniforms, 32, [0.75, 1.4, 8.0, 30.0]);
        write(&mut uniforms, 48, [8.0, 12.0, 6.0, 0.03]);
        write(&mut uniforms, 64, [900.0, 2.0, 0.4, 300.0]);
        write(&mut uniforms, 80, [1.38, 0.0, 0.0, 0.0]);
        write(&mut uniforms, 96, [1.0, 0.0, 1.0, 0.5]);
        write(&mut uniforms, 112, [0.0, 0.5, 1.5, 0.75]);
        write(&mut uniforms, 128, [0.0, 0.0, 16.0, 0.0]);
        let offsets = SurfaceRtOffsets {
            pbr_params: Some(0),
            pbr_emission: Some(16),
            pbr_transmission: Some(32),
            pbr_rt_samples: Some(48),
            pbr_optics: Some(64),
            pbr_optics_extra: Some(80),
            pbr_options: Some(96),
            pbr_light_options: Some(128),
            gltf_options: Some(112),
        };
        let material_two = surface_rt_material(&uniforms, &offsets);
        assert_eq!(material_two.params, [1.0, 0.15, 0.5, 0.75]);
        assert_eq!(material_two.optics, [1.4, 30.0, 0.03, 1.0]);
        assert_eq!(material_two.emission, [0.1, 0.2, 0.3, 2.0]);
        assert_eq!(material_two.pbr_rt_samples, [8.0, 12.0, 6.0, 16.0]);
        assert_eq!(material_two.pbr_optics, [900.0, 2.0, 0.4, 300.0]);
        assert_eq!(material_two.pbr_optics_extra, [1.38, 0.0, 0.0, 0.0]);
        assert_eq!(material_two.options, [1.0, 0.0, 1.0, 1.0]);
        assert_eq!(material_two.flags[0], 1.0);
        assert_eq!(instance_mask(&material_one), 0xFF);
        assert_eq!(instance_mask(&material_two), 0xFE);
        assert_eq!(material_two.gltf_options, [0.0, 0.5, 1.5, 0.75]);

        let rt_mesh_one = RtMesh::from_triangle_mesh(&mesh);
        let rt_mesh_two = RtMesh {
            vertices: vec![RtVertex {
                position: [2.0, 0.0, 0.0, 1.0],
                normal: [0.0, 0.0, 1.0, 0.0],
                color: [0.4, 0.5, 0.6, 0.7],
                uv: [0.25, 0.75, 0.0, 0.0],
                tangent: [0.0, 1.0, 0.0, -1.0],
            }],
            indices: vec![0, 0, 0],
            closed: true,
            opaque: false,
        };
        let scene = RtScene::build([(&rt_mesh_one, material_one), (&rt_mesh_two, material_two)]);
        assert_eq!(scene.instances[1].flags[1], 1.0);
        assert_eq!(scene.ranges.len(), 2);
        assert_eq!(scene.ranges[0].index_offset, 0);
        assert_eq!(scene.ranges[1].vertex_offset, 6);
        assert_eq!(&scene.indices[6..], &[6, 6, 6]);
        let hit = scene.sample_hit(1, 0, [0.25, 0.25]).unwrap();
        assert_eq!(hit.point, [2.0, 0.0, 0.0]);
        assert_eq!(hit.normal, [0.0, 0.0, 1.0]);
        assert_eq!(hit.color, [0.4, 0.5, 0.6, 0.7]);
        assert_eq!(hit.uv, [0.25, 0.75]);
        assert_eq!(hit.tangent, [0.0, 1.0, 0.0, -1.0]);
        let mut expected_two = material_two;
        expected_two.flags[1] = 1.0;
        assert_eq!(hit.material, expected_two);
        let first = scene.sample_hit(0, 0, [0.5, 0.5]).unwrap();
        assert_eq!(first.point, [0.5, 0.5, 0.0]);
        assert_eq!(first.color, [0.8, 0.2, 0.1, 1.0]);
        assert_eq!(scene.sample_hit(0, 2, [0.5, 0.5]), None);
        assert_eq!(scene.sample_hit(3, 0, [0.0, 0.0]), None);
    }

    fn opaque_mesh(vertices: usize, indices: usize) -> RtMesh {
        RtMesh {
            vertices: vec![RtVertex::default(); vertices],
            indices: vec![0; indices],
            closed: true,
            opaque: true,
        }
    }

    #[test]
    fn slots_are_kept_while_a_mesh_fits_and_run_out() {
        let mut slots = RtSlots {
            vertex_capacity: 10,
            index_capacity: 30,
            ..RtSlots::default()
        };
        let first = slots.claim(&opaque_mesh(4, 12)).unwrap();
        let second = slots.claim(&opaque_mesh(6, 12)).unwrap();
        assert_eq!((second.vertex_offset, second.index_offset), (4, 12));
        assert!(first.fits(&opaque_mesh(3, 6)));
        assert_eq!(first.range(&opaque_mesh(3, 6)).index_count, 6);
        assert!(!first.fits(&opaque_mesh(5, 12)));
        assert!(!first.fits(&opaque_mesh(4, 15)));
        let before = slots;
        assert_eq!(slots.claim(&opaque_mesh(1, 3)), None);
        assert_eq!(slots, before);
    }

    #[test]
    fn only_surfaces_that_never_pass_light_block_it() {
        let mesh = opaque_mesh(3, 3);
        let solid = RtInstanceMaterial::default();
        assert!(blocks_light(&mesh, &solid));
        let mut faded = mesh.clone();
        faded.opaque = false;
        assert!(!blocks_light(&faded, &solid));
        let mut glass = solid;
        glass.params[3] = 0.01;
        assert!(!blocks_light(&mesh, &glass));
        let mut textured = solid;
        textured.flags[2] = 1.0;
        assert!(!blocks_light(&mesh, &textured));
    }

    #[test]
    fn separate_opacity_and_uv_feed_the_hit_scene() {
        let record_size = 40;
        let mut data = vec![0u8; 3 * record_size];
        for index in 0..3 {
            let at = index * record_size;
            for (component, value) in [index as f32, 0.0f32, 0.0f32].iter().enumerate() {
                data[at + component * 4..at + component * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for (component, value) in [0.25f32, 0.75f32].iter().enumerate() {
                let uv_at = at + 12 + component * 4;
                data[uv_at..uv_at + 4].copy_from_slice(&value.to_le_bytes());
            }
            data[at + 20..at + 24].copy_from_slice(&0.4f32.to_le_bytes());
            for (component, value) in [0.5f32, 0.5, 0.5, 0.1].iter().enumerate() {
                let color_at = at + 24 + component * 4;
                data[color_at..color_at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let layout = SurfaceRecordLayout {
            record_size,
            point_offset: 0,
            normal_offset: None,
            color_offset: Some(24),
            opacity_offset: Some(20),
            uv_offset: Some(12),
        };
        let mesh = expand_mesh_with_normals(&data, &layout, (0, 0), (false, false));
        assert_eq!(mesh.colors.len(), 3);
        assert_eq!(mesh.colors[0], [0.5, 0.5, 0.5, 0.4]);
        assert_eq!(mesh.uvs[0], [0.25, 0.75]);
    }

    #[test]
    fn tangents_follow_the_uv_frame() {
        let record_size = 32;
        let points = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let mut data = vec![0u8; 3 * record_size];
        for index in 0..3 {
            let at = index * record_size;
            for (component, value) in points[index].iter().enumerate() {
                data[at + component * 4..at + component * 4 + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for (component, value) in uvs[index].iter().enumerate() {
                let uv_at = at + 12 + component * 4;
                data[uv_at..uv_at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        let layout = SurfaceRecordLayout {
            record_size,
            point_offset: 0,
            normal_offset: None,
            color_offset: None,
            opacity_offset: None,
            uv_offset: Some(12),
        };
        let mesh = expand_mesh_with_normals(&data, &layout, (0, 0), (false, false));
        assert_eq!(mesh.tangents.len(), 3);
        for tangent in &mesh.tangents {
            assert!((tangent[0] - 1.0).abs() < 1e-5, "{tangent:?}");
            assert!(tangent[1].abs() < 1e-5, "{tangent:?}");
            assert_eq!(tangent[3], 1.0);
        }
    }

    #[test]
    fn closed_seam_normals_are_averaged_like_the_shader() {
        let nu = 5usize;
        let nv = 2usize;
        let mut data = Vec::new();
        for row in 0..nu {
            let angle = std::f32::consts::TAU * row as f32 / (nu - 1) as f32;
            for column in 0..nv {
                for value in [angle.cos(), angle.sin(), column as f32] {
                    data.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let layout = SurfaceRecordLayout {
            record_size: 12,
            point_offset: 0,
            ..SurfaceRecordLayout::default()
        };
        let open = expand_mesh_with_normals(&data, &layout, (nu, nv), (false, false));
        let closed = expand_mesh_with_normals(&data, &layout, (nu, nv), (true, false));
        let last = (nu - 1) * nv;
        assert!(open.normals[0][1].abs() > 0.5);
        assert!(open.normals[last][1].abs() > 0.5);
        assert_ne!(open.normals[0], open.normals[last]);
        for index in [0, last] {
            let normal = closed.normals[index];
            assert!((normal[0] - 1.0).abs() < 1e-5, "{normal:?}");
            assert!(normal[1].abs() < 1e-5, "{normal:?}");
        }
        // Interior normals keep the local finite-difference rule.
        assert_eq!(closed.normals[nv], open.normals[nv]);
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
