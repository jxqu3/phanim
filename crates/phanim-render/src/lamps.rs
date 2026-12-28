//! The strongest lamps of a frame, which light surfaces by a formula, see `lamps.wgsl`.
//!
//! A mesh is split into its connected pieces, since one often holds many lamps. A piece that is
//! close to a sphere, a tube or a rectangle can be listed. All others light through the voxels,
//! and so does what the list has no room for. `share` tells which part of a lamp's light the
//! formula gives, and the voxels give the rest (`voxel_store_glow`). It goes to 0 before a lamp
//! leaves the list, so that nothing pops. All of this depends on the present frame alone.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::ops::Range;

use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, Queue};

use phanim_core::transform::{self, IDENTITY, Model};

use crate::acceleration::{RtInstanceMaterial, read_point, welded_position, welding_scale};
use crate::emitters::{luminance, material_emission};

/// The constants of the same names in `lamps.wgsl`.
pub const LAMP_MOST: usize = 16;
const LAMP_SPHERE: u32 = 1;
const LAMP_TUBE: u32 = 2;
const LAMP_RECTANGLE: u32 = 3;
/// Bytes of `Lamps` there, and of `VoxelLamps` in `voxel_store.wgsl`.
const LIST_SIZE: usize = 16 + 64 * LAMP_MOST;
/// `VOXEL_BRIGHTEST`, which limits the light in the voxels.
const BRIGHTEST: f32 = 1023.0;

/// A mesh with more triangles than this is left to the voxels, as splitting it takes too long.
const MOST_TRIANGLES: usize = 200_000;
/// A lamp is all in the list once it is this much stronger than the first one left out.
const FADE: f32 = 0.5;
/// The outer share of the voxels in which lamps leave the list, at least.
const EDGE: f32 = 0.05;

type Vec3 = [f32; 3];

fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn minus(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3])
}

fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

fn scaled(a: Vec3, by: f32) -> Vec3 {
    a.map(|value| value * by)
}

/// From 0 to 1 between two values, which may be the other way around.
fn ramp(value: f32, none: f32, all: f32) -> f32 {
    let x = ((value - none) / (all - none)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// What a piece looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shape {
    kind: u32,
    center: Vec3,
    /// Of a sphere or a tube.
    radius: f32,
    /// Half of a tube, or half of both sides of a rectangle.
    axes: [Vec3; 2],
    /// The middle of the box around it, and half of the box's sides, the longest first.
    middle: Vec3,
    half: [Vec3; 3],
    area: f32,
    /// How well it fits, from 0 to 1. It fades, for meshes which change their shape.
    fit: f32,
}

impl Shape {
    fn placed(&self, model: &Model, scale: f32) -> Self {
        Self {
            kind: self.kind,
            center: transform::place_point(model, self.center),
            radius: scale * self.radius,
            axes: self.axes.map(|axis| transform::place_vector(model, axis)),
            middle: transform::place_point(model, self.middle),
            half: self.half.map(|axis| transform::place_vector(model, axis)),
            area: scale * scale * self.area,
            fit: self.fit,
        }
    }

    /// The shape of some triangles, if there is one that fits at all.
    fn of(triangles: &[[Vec3; 3]]) -> Option<Self> {
        let normal = |[a, b, c]: &[Vec3; 3]| scaled(cross(minus(*b, *a), minus(*c, *a)), 0.5);
        let largest =
            (triangles.iter()).max_by(|a, b| length(normal(a)).total_cmp(&length(normal(b))))?;
        let area: f32 = triangles
            .iter()
            .map(|corners| length(normal(corners)))
            .sum();
        if !(area > 0.0 && area.is_finite()) {
            return None;
        }

        // The box along the largest triangle and those two of its edges which are closest to a
        // right angle. That is the one of a box or a strip, however it is turned.
        let up = scaled(normal(largest), 1.0 / length(normal(largest)));
        let edges: [Vec3; 3] = std::array::from_fn(|i| {
            let edge = minus(largest[(i + 1) % 3], largest[i]);
            scaled(edge, 1.0 / length(edge).max(1e-30))
        });
        let along = (0..3)
            .min_by(|&a, &b| {
                let cosine = |i: usize| dot(edges[i], edges[(i + 1) % 3]).abs();
                cosine(a).total_cmp(&cosine(b))
            })
            .map(|i| edges[i])?;
        let frame = [along, cross(up, along), up];
        let ranges = frame.map(|axis| {
            (triangles.iter().flatten()).fold((f32::MAX, f32::MIN), |(low, high), &point| {
                let place = dot(point, axis);
                (low.min(place), high.max(place))
            })
        });
        let mut middle = [0.0; 3];
        let mut sides = [(0.0, [0.0; 3]); 3];
        for ((side, axis), (low, high)) in sides.iter_mut().zip(frame).zip(ranges) {
            *side = (0.5 * (high - low), axis);
            for i in 0..3 {
                middle[i] += 0.5 * (low + high) * axis[i];
            }
        }
        sides.sort_by(|a, b| b.0.total_cmp(&a.0));
        let [(a, long), (b, wide), (c, thin)] = sides;
        let mut shape = Self {
            kind: 0,
            center: middle,
            radius: 0.0,
            axes: [[0.0; 3]; 2],
            middle,
            half: sides.map(|(size, axis)| scaled(axis, size)),
            area,
            fit: 0.0,
        };

        // One or both sides of something flat, as seen from the front
        let seen: f32 = (triangles.iter())
            .map(|corners| dot(normal(corners), thin).abs())
            .sum();
        let front = 4.0 * a * b;
        let layers = if seen > 1.5 * front { 2.0 } else { 1.0 };
        let covered = seen / (layers * front).max(1e-30);
        let flat = ramp(c / b.max(1e-30), 0.18, 0.12) * ramp(covered, 0.6, 0.75);
        if flat > shape.fit {
            let part = covered.min(1.0).sqrt();
            shape.kind = LAMP_RECTANGLE;
            shape.axes = [scaled(long, part * a), scaled(wide, part * b)];
            shape.fit = flat;
        }

        // Whatever its section is, a tube looks as wide as a round one with the same girth
        let around: f32 = (triangles.iter())
            .map(|corners| length(cross(normal(corners), long)))
            .sum::<f32>()
            / (2.0 * a).max(1e-30);
        let girth = around / (b + c).max(1e-30);
        let tube = ramp(a / b.max(1e-30), 2.0, 2.8)
            * ramp(c / b.max(1e-30), 0.3, 0.45)
            * ramp(girth, 2.2, 2.8)
            * ramp(girth, 5.5, 4.5);
        if tube > shape.fit {
            shape.kind = LAMP_TUBE;
            shape.radius = around / std::f32::consts::TAU;
            shape.axes = [scaled(long, a), [0.0; 3]];
            shape.fit = tube;
        }

        // Anything closed and compact looks like a sphere with the same area on average
        let mut out = [0.0; 3];
        let mut centroid = [0.0; 3];
        for corners in triangles {
            let normal = normal(corners);
            let part = length(normal) / (3.0 * area);
            for i in 0..3 {
                out[i] += normal[i];
                centroid[i] += part * (corners[0][i] + corners[1][i] + corners[2][i]);
            }
        }
        let farthest = (triangles.iter().flatten())
            .map(|&point| length(minus(point, centroid)))
            .fold(0.0, f32::max);
        let four_pi = 4.0 * std::f32::consts::PI;
        let compact = area / (four_pi * farthest * farthest).max(1e-30);
        let ball = ramp(compact, 0.4, 0.5)
            * ramp(compact, 1.4, 1.2)
            * ramp(length(out) / area, 0.05, 0.02);
        if ball > shape.fit {
            shape.kind = LAMP_SPHERE;
            shape.center = centroid;
            shape.radius = (area / four_pi).sqrt();
            shape.axes = [[0.0; 3]; 2];
            shape.fit = ball;
        }
        (shape.fit > 0.0).then_some(shape)
    }
}

/// The records of a surface that glows.
pub struct LampSource<'a> {
    pub draw_id: u64,
    pub data: &'a [u8],
    pub data_version: u64,
    pub record_size: usize,
    pub point_offset: usize,
    pub resolution: (usize, usize),
    pub material: RtInstanceMaterial,
}

/// The connected pieces of a mesh, kept until it changes.
struct LampMesh {
    data_version: u64,
    resolution: (usize, usize),
    /// In the coordinates of the mesh.
    pieces: Vec<Vec<[Vec3; 3]>>,
    /// The shapes of those that have one, in the coordinates of the mesh.
    own: Vec<Shape>,
    /// The same in the world, for the last matrix that stretches them.
    stretched: Option<(Model, Vec<Shape>)>,
}

impl LampMesh {
    fn new(source: &LampSource) -> Self {
        let pieces = pieces(source);
        Self {
            data_version: source.data_version,
            resolution: source.resolution,
            own: pieces.iter().filter_map(|piece| Shape::of(piece)).collect(),
            pieces,
            stretched: None,
        }
    }

    /// All shapes as a matrix places them. They only depend on the mesh and that matrix, not on
    /// one of an earlier frame, or their rounding would tell a frame from the same one alone.
    fn placed(&mut self, model: &Model) -> Vec<Shape> {
        if let Some(scale) = transform::even_scale(&IDENTITY, model) {
            return (self.own.iter())
                .map(|shape| shape.placed(model, scale as f32))
                .collect();
        }
        if let Some((before, shapes)) = &self.stretched
            && before == model
        {
            return shapes.clone();
        }
        let shapes: Vec<Shape> = (self.pieces.iter())
            .filter_map(|triangles| {
                let placed: Vec<[Vec3; 3]> = (triangles.iter())
                    .map(|corners| corners.map(|corner| transform::place_point(model, corner)))
                    .collect();
                Shape::of(&placed)
            })
            .collect();
        self.stretched = Some((*model, shapes.clone()));
        shapes
    }
}

/// Split a surface into pieces whose triangles share corners, in the order of their first one.
fn pieces(source: &LampSource) -> Vec<Vec<[Vec3; 3]>> {
    let (size, offset) = (source.record_size, source.point_offset);
    if size == 0 || offset + 12 > size {
        return Vec::new();
    }
    let count = source.data.len() / size;
    let Some(points) = (0..count)
        .map(|index| read_point(source.data, size, offset, index))
        .collect::<Option<Vec<Vec3>>>()
    else {
        return Vec::new();
    };
    let (rows, columns) = source.resolution;
    if rows > 0 {
        // A grid is one piece, with the triangles of surface_mesh.wgsl
        let squares = rows.saturating_sub(1) * columns.saturating_sub(1);
        if squares == 0 || count != rows * columns || 2 * squares > MOST_TRIANGLES {
            return Vec::new();
        }
        let mut triangles = Vec::with_capacity(2 * squares);
        for row in 0..rows - 1 {
            for column in 0..columns - 1 {
                let base = row * columns + column;
                let [a, b, c, d] = [base, base + columns, base + 1, base + columns + 1];
                triangles.push([a, b, c].map(|index| points[index]));
                triangles.push([c, b, d].map(|index| points[index]));
            }
        }
        return vec![triangles];
    }

    let triangles = count / 3;
    if triangles > MOST_TRIANGLES {
        return Vec::new();
    }
    let scale = welding_scale(&points);
    let mut places = HashMap::new();
    let corners: Vec<usize> = (0..3 * triangles)
        .map(|index| {
            let next = places.len();
            // All points are finite here
            let place = welded_position(&points, index as u32, scale).unwrap_or_default();
            *places.entry(place).or_insert(next)
        })
        .collect();
    let mut parents: Vec<usize> = (0..places.len()).collect();
    fn root(parents: &mut [usize], mut index: usize) -> usize {
        while parents[index] != index {
            parents[index] = parents[parents[index]];
            index = parents[index];
        }
        index
    }
    for triangle in corners.chunks_exact(3) {
        let first = root(&mut parents, triangle[0]);
        for &corner in &triangle[1..] {
            let other = root(&mut parents, corner);
            parents[other] = first;
        }
    }
    let mut numbers = HashMap::new();
    let mut found: Vec<Vec<[Vec3; 3]>> = Vec::new();
    for (index, triangle) in corners.chunks_exact(3).enumerate() {
        let number = *numbers
            .entry(root(&mut parents, triangle[0]))
            .or_insert_with(|| {
                found.push(Vec::new());
                found.len() - 1
            });
        found[number].push(std::array::from_fn(|corner| points[3 * index + corner]));
    }
    found
}

/// Where lamps are looked for, and how many are listed.
#[derive(Clone, Copy, Debug)]
pub struct LampRange {
    pub most: usize,
    /// How many of them each texel of the screen traces a cone to.
    pub cones: u32,
    /// What the camera looks at, and the height of its frame.
    pub center: Vec3,
    pub height: f32,
    /// How far the voxels reach from there along each axis. Past them, nothing would block a
    /// lamp's light. It fades within the outer share `edge`.
    pub reach: f32,
    pub edge: f32,
    /// What the light is multiplied by.
    pub intensity: f32,
}

impl LampRange {
    /// How much the shape gives to the center for each unit of its light and area, and which
    /// part of it the voxels let the list have.
    fn weigh(&self, shape: &Shape) -> (f32, f32) {
        let to = minus(self.center, shape.middle);
        // The nearest place of its box
        let mut nearest = shape.middle;
        for half in shape.half {
            let size = dot(half, half);
            if size > 0.0 {
                let place = (dot(to, half) / size).clamp(-1.0, 1.0);
                for i in 0..3 {
                    nearest[i] += place * half[i];
                }
            }
        }
        let offset = minus(nearest, self.center);
        let farthest = offset.map(f32::abs).into_iter().fold(0.0, f32::max);
        let within = ((self.reach - farthest) / (self.reach * self.edge.max(EDGE))).clamp(0.0, 1.0);
        let lowest = 0.5 * self.height;
        let near = dot(offset, offset) + lowest * lowest;
        let long = dot(shape.half[0], shape.half[0]);
        // Only a part of a long lamp is near
        (1.0 / (near * (near + long)).sqrt(), within)
    }
}

/// How much of each lamp the list gives, by how strong they are, for a list with this much room.
fn shares(strengths: &[f32], most: usize) -> Vec<f32> {
    let left_out = if strengths.len() > most {
        let mut sorted = strengths.to_vec();
        let (_, &mut next, _) = sorted.select_nth_unstable_by(most, |a, b| b.total_cmp(a));
        next
    } else {
        0.0
    };
    (strengths.iter())
        .map(|&strength| {
            if strength > left_out {
                ramp(
                    (strength - left_out) / (FADE * strength),
                    0.0,
                    1.0 / (1.0 + FADE),
                )
            } else {
                0.0
            }
        })
        .collect()
}

fn put(bytes: &mut Vec<u8>, vector: Vec3, last: f32) {
    for value in [vector[0], vector[1], vector[2], last] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

fn list_bytes(count: u32, cones: u32, lamps: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(LIST_SIZE);
    for value in [count, cones, 0, 0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes.extend_from_slice(lamps);
    bytes.resize(LIST_SIZE, 0);
    bytes
}

/// What the voxels have to know of a drawing with lamps.
struct Slice {
    /// Its place in the buffer of slices.
    offset: u32,
    hash: u64,
}

pub(crate) struct LampList {
    meshes: HashMap<u64, LampMesh>,
    /// `Lamps` in `lamps.wgsl`.
    buffer: Buffer,
    written: Vec<u8>,
    count: usize,
    /// For each drawing with lamps in the list, those that belong to it, and an empty slice
    /// first for all others. See `VoxelLamps` in `voxel_store.wgsl`.
    slices: Buffer,
    slice_bytes: Vec<u8>,
    stride: usize,
    by_draw: HashMap<u64, Slice>,
    /// The drawings with a lamp that is or could be in the list, while it is full.
    contested: Vec<u64>,
}

impl LampList {
    pub fn new(device: &Device, queue: &Queue) -> Self {
        let buffer = |label, size: usize| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let alignment = device.limits().min_uniform_buffer_offset_alignment as usize;
        let stride = LIST_SIZE.next_multiple_of(alignment.max(1));
        let list = Self {
            meshes: HashMap::new(),
            buffer: buffer("phanim lamps", LIST_SIZE),
            written: list_bytes(0, 0, &[]),
            count: 0,
            slices: buffer("phanim voxel lamps", stride * (LAMP_MOST + 1)),
            slice_bytes: vec![0; stride],
            stride,
            by_draw: HashMap::new(),
            contested: Vec::new(),
        };
        queue.write_buffer(&list.buffer, 0, &list.written);
        queue.write_buffer(&list.slices, 0, &list.slice_bytes);
        list
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub fn slices(&self) -> &Buffer {
        &self.slices
    }

    /// Bytes of one slice.
    pub fn slice_size(&self) -> u64 {
        LIST_SIZE as u64
    }

    pub fn count(&self) -> usize {
        self.count
    }

    /// Where the slice of a drawing starts.
    pub fn slice_of(&self, draw_id: u64) -> u32 {
        self.by_draw.get(&draw_id).map_or(0, |slice| slice.offset)
    }

    /// Add what the list takes out of the voxels of a drawing to a hash. Returns whether that is
    /// worth keeping: while the list is full, shares change with almost every frame.
    pub fn hash_of(&self, draw_id: u64, hasher: &mut impl Hasher) -> bool {
        self.by_draw
            .get(&draw_id)
            .map(|slice| slice.hash)
            .hash(hasher);
        !self.contested.contains(&draw_id)
    }

    /// The same for all drawings together.
    pub fn hash_all(&self, hasher: &mut impl Hasher) {
        self.slice_bytes.hash(hasher);
    }

    /// List the strongest lamps of a frame. `None` empties the list.
    pub fn update<'a>(
        &mut self,
        queue: &Queue,
        range: Option<LampRange>,
        sources: impl IntoIterator<Item = LampSource<'a>>,
    ) {
        struct Found {
            draw_id: u64,
            shape: Shape,
            light: Vec3,
            strength: f32,
            within: f32,
        }
        let mut found = Vec::new();
        let mut meshes = HashMap::new();
        if let Some(range) = range.filter(|range| range.most > 0) {
            for source in sources {
                let Some(emission) = material_emission(&source.material) else {
                    continue;
                };
                let brightest = emission.into_iter().fold(0.0, f32::max);
                let light = scaled(emission, (BRIGHTEST / brightest).min(1.0));
                let mut mesh = (self.meshes.remove(&source.draw_id))
                    .filter(|mesh| {
                        mesh.data_version == source.data_version
                            && mesh.resolution == source.resolution
                    })
                    .unwrap_or_else(|| LampMesh::new(&source));
                for shape in mesh.placed(&source.material.model) {
                    let (nearness, within) = range.weigh(&shape);
                    let part = within * shape.fit;
                    let strength = luminance(light) * shape.area * nearness * part;
                    if strength > 0.0 && strength.is_finite() {
                        found.push(Found {
                            draw_id: source.draw_id,
                            shape,
                            light,
                            strength,
                            within: part,
                        });
                    }
                }
                meshes.insert(source.draw_id, mesh);
            }
        }
        self.meshes = meshes;

        let (most, cones, intensity) = range.map_or((0, 0, 0.0), |range| {
            (range.most, range.cones, range.intensity)
        });
        let most = most.min(LAMP_MOST);
        let strengths: Vec<f32> = found.iter().map(|lamp| lamp.strength).collect();
        let shares = shares(&strengths, most);
        self.contested.clear();
        if found.len() > most {
            self.contested.extend(found.iter().map(|lamp| lamp.draw_id));
            self.contested.dedup();
        }

        // They stay in the order of the scene, so that a small change of one does not move others
        // in the pattern of `fs_lamps`
        let mut lamps = Vec::new();
        let mut slices: Vec<(u64, Vec<u8>)> = Vec::new();
        for (lamp, share) in found.iter().zip(shares) {
            let share = share * lamp.within;
            if share <= 0.0 {
                continue;
            }
            let shape = &lamp.shape;
            put(&mut lamps, shape.center, f32::from_bits(shape.kind));
            put(
                &mut lamps,
                scaled(lamp.light, share * intensity),
                shape.radius,
            );
            put(&mut lamps, shape.axes[0], 0.0);
            put(&mut lamps, shape.axes[1], 0.0);

            if slices.last().is_none_or(|(id, _)| *id != lamp.draw_id) {
                slices.push((lamp.draw_id, Vec::new()));
            }
            if let Some((_, bytes)) = slices.last_mut() {
                put(bytes, shape.middle, share);
                for half in shape.half {
                    let size = length(half);
                    put(bytes, scaled(half, 1.0 / size.max(1e-30)), size);
                }
            }
        }
        self.count = lamps.len() / 64;
        let bytes = list_bytes(self.count as u32, cones, &lamps);
        if bytes != self.written {
            queue.write_buffer(&self.buffer, 0, &bytes);
            self.written = bytes;
        }

        let mut slice_bytes = vec![0; self.stride * (slices.len() + 1)];
        self.by_draw.clear();
        for (index, (draw_id, lamps)) in slices.into_iter().enumerate() {
            let offset = self.stride * (index + 1);
            let place: Range<usize> = offset..offset + LIST_SIZE;
            slice_bytes[place.clone()].copy_from_slice(&list_bytes(
                (lamps.len() / 64) as u32,
                0,
                &lamps,
            ));
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            slice_bytes[place].hash(&mut hasher);
            self.by_draw.insert(
                draw_id,
                Slice {
                    offset: offset as u32,
                    hash: hasher.finish(),
                },
            );
        }
        if slice_bytes != self.slice_bytes {
            queue.write_buffer(&self.slices, 0, &slice_bytes);
            self.slice_bytes = slice_bytes;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The triangles of a box, with its sides turned by an angle around z.
    fn box_at(center: Vec3, sides: Vec3, turn: f32) -> Vec<Vec3> {
        let (sine, cosine) = turn.sin_cos();
        let mut points = Vec::new();
        for axis in 0..3 {
            for side in [-1.0f32, 1.0] {
                let corner = |u: f32, v: f32| {
                    let mut own = [0.0; 3];
                    own[axis] = 0.5 * side * sides[axis];
                    own[(axis + 1) % 3] = 0.5 * side * u * sides[(axis + 1) % 3];
                    own[(axis + 2) % 3] = 0.5 * v * sides[(axis + 2) % 3];
                    [
                        center[0] + cosine * own[0] - sine * own[1],
                        center[1] + sine * own[0] + cosine * own[1],
                        center[2] + own[2],
                    ]
                };
                let [a, b, c, d] = [
                    corner(-1.0, -1.0),
                    corner(1.0, -1.0),
                    corner(1.0, 1.0),
                    corner(-1.0, 1.0),
                ];
                points.extend([a, b, c, a, c, d]);
            }
        }
        points
    }

    fn sphere(radius: f32, stretch: f32) -> (Vec<Vec3>, (usize, usize)) {
        let (rows, columns) = (25, 13);
        let mut points = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                let around = std::f32::consts::TAU * row as f32 / (rows - 1) as f32;
                let down = std::f32::consts::PI * column as f32 / (columns - 1) as f32;
                let wide = radius * down.sin();
                points.push([
                    wide * around.cos(),
                    wide * around.sin(),
                    -radius * stretch * down.cos(),
                ]);
            }
        }
        (points, (rows, columns))
    }

    fn mesh(points: &[Vec3], resolution: (usize, usize)) -> LampMesh {
        let data: &[u8] = bytemuck::cast_slice(points);
        LampMesh::new(&LampSource {
            draw_id: 1,
            data,
            data_version: 1,
            record_size: 12,
            point_offset: 0,
            resolution,
            material: RtInstanceMaterial::default(),
        })
    }

    fn near(a: Vec3, b: Vec3) -> bool {
        length(minus(a, b)) < 1e-3
    }

    #[test]
    fn meshes_are_split_into_pieces_with_a_shape_each() {
        let mut points = box_at([5.0, 0.0, 0.0], [4.0, 0.1, 0.1], 0.4);
        points.extend(box_at([0.0, 2.0, 1.0], [0.08, 0.8, 0.9], 0.0));
        points.extend(box_at([0.0, -3.0, 0.0], [1.0, 1.0, 1.0], 0.7));
        let shapes = mesh(&points, (0, 0)).placed(&IDENTITY);
        let kinds: Vec<u32> = shapes.iter().map(|shape| shape.kind).collect();
        assert_eq!(kinds, [LAMP_TUBE, LAMP_RECTANGLE, LAMP_SPHERE]);
        assert!(shapes.iter().all(|shape| shape.fit > 0.999));

        assert!(near(shapes[0].center, [5.0, 0.0, 0.0]));
        assert!((length(shapes[0].axes[0]) - 2.0).abs() < 1e-3);
        // As wide as a square is on average, which is 4 / pi of its side
        assert!((2.0 * shapes[0].radius - 0.4 / std::f32::consts::PI).abs() < 1e-3);
        let sides = shapes[1].axes.map(length);
        assert!((sides[0] - 0.45).abs() < 1e-3 && (sides[1] - 0.4).abs() < 1e-3);
        assert!((shapes[2].area - 6.0).abs() < 1e-3);
    }

    #[test]
    fn only_what_looks_like_its_shape_is_listed() {
        let grid = |points: &(Vec<Vec3>, (usize, usize))| mesh(&points.0, points.1);
        // By the area of an ellipsoid
        for (stretch, wider) in [(1.0, 1.0), (1.25, 1.0818)] {
            let shapes = grid(&sphere(0.3, stretch)).placed(&IDENTITY);
            assert_eq!(shapes[0].kind, LAMP_SPHERE);
            assert!(shapes[0].fit > 0.999 && near(shapes[0].center, [0.0; 3]));
            assert!((shapes[0].radius / (0.3 * wider) - 1.0).abs() < 0.03);
        }
        // A ring, and a bowl which shows its inside
        let ring: Vec<Vec3> = (0..=40)
            .flat_map(|row| {
                (0..=8).map(move |column| {
                    let around = std::f32::consts::TAU * row as f32 / 40.0;
                    let small = std::f32::consts::TAU * column as f32 / 8.0;
                    let wide = 5.0 + 0.1 * small.cos();
                    [wide * around.cos(), wide * around.sin(), 0.1 * small.sin()]
                })
            })
            .collect();
        assert!(mesh(&ring, (41, 9)).placed(&IDENTITY).is_empty());
        let (mut bowl, resolution) = sphere(1.0, 1.0);
        for point in &mut bowl {
            point[2] = point[2].min(0.0);
        }
        bowl.retain(|point| point[2] < -1e-3);
        let columns = bowl.len() / resolution.0;
        let shapes = mesh(&bowl, (resolution.0, columns)).placed(&IDENTITY);
        assert!(shapes.iter().all(|shape| shape.fit < 0.01), "{shapes:?}");
    }

    #[test]
    fn a_moved_mesh_has_the_shapes_of_one_that_is_measured_there() {
        let mut points = box_at([5.0, 0.0, 0.0], [4.0, 0.1, 0.1], 0.4);
        points.extend(box_at([0.0, 2.0, 1.0], [0.08, 0.8, 0.9], 0.0));
        let turned = [0.0, -2.0, 0.0, 1.0, 2.0, 0.0, 0.0, -4.0, 0.0, 0.0, 2.0, 3.0];
        let stretched = [1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for model in [turned, stretched] {
            let mut moved = mesh(&points, (0, 0));
            moved.placed(&IDENTITY);
            let shapes = moved.placed(&model);
            let fresh = mesh(&points, (0, 0)).placed(&model);
            assert_eq!(shapes.len(), fresh.len());
            for (a, b) in shapes.iter().zip(&fresh) {
                assert_eq!(a.kind, b.kind);
                assert!(near(a.center, b.center), "{a:?} {b:?}");
                assert!((a.area / b.area - 1.0).abs() < 1e-3);
                assert!((a.radius - b.radius).abs() < 1e-3);
                assert!((length(a.axes[0]) - length(b.axes[0])).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn shares_reach_zero_before_a_lamp_leaves_the_list() {
        assert_eq!(shares(&[0.1, 5.0], 2), [1.0, 1.0]);
        let found = shares(&[10.0, 1.001, 1.0, 0.5], 2);
        assert_eq!((found[0], found[2], found[3]), (1.0, 0.0, 0.0));
        assert!(found[1] < 1e-4);
        // Two lamps that change places do so without a jump
        let mut before = shares(&[4.0, 3.0, 0.5], 1);
        for step in 1..=400 {
            let strength = 3.0 + 0.005 * step as f32;
            let now = shares(&[4.0, strength, 0.5], 1);
            assert!(now.iter().filter(|&&share| share > 0.0).count() <= 1);
            for (a, b) in now.iter().zip(&before) {
                assert!((a - b).abs() < 0.03);
            }
            before = now;
        }
        assert!(before[1] > 0.0 && before[0] == 0.0);
    }

    #[test]
    fn the_shaders_have_the_same_constants() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../phanimlib/shaders");
        let source = crate::shader::read_shader_file("inserts/lamps.wgsl", &dir).unwrap();
        let constant = |name| crate::shader::int_constant(&source, name);
        assert_eq!(constant("LAMP_MOST"), Some(LAMP_MOST as u32));
        assert_eq!(constant("LAMP_SPHERE"), Some(LAMP_SPHERE));
        assert_eq!(constant("LAMP_TUBE"), Some(LAMP_TUBE));
        assert_eq!(constant("LAMP_RECTANGLE"), Some(LAMP_RECTANGLE));
        let volume = crate::shader::read_shader_file("inserts/voxel_volume.wgsl", &dir).unwrap();
        let brightest = crate::shader::int_constant(&volume, "VOXEL_BRIGHTEST");
        assert_eq!(brightest, Some(BRIGHTEST as u32));
    }
}
