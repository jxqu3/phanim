//! The table of emissive surfaces a ray-traced frame can sample light from.
//!
//! The shader picks an emitter from a short list of records, then one of its
//! triangles in proportion to its area through an alias table, which takes one
//! read however many triangles there are. The triangles themselves are the ones
//! already in the shared hit scene. Everything here is CPU code: the caller
//! uploads the two arrays when `update` says they changed.

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};
use phanim_core::transform::{self, Model};

use crate::acceleration::{RtInstanceMaterial, RtMesh};

/// The most emitters one frame lights with. Every pixel weighs all of them, so
/// the list has to stay short.
pub const MAX_EMITTERS: usize = 64;

/// The texture slot of the emissive map, see `RT_TEXTURE_SLOTS`.
const EMISSIVE_SLOT: usize = 3;

/// One emitter, `RtEmitter` in pbr_rt.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RtEmitter {
    pub center: [f32; 3],
    /// Distance from the segment `center - axis` to `center + axis` to the
    /// farthest vertex.
    pub radius: f32,
    /// Half the segment the emitter lies along, zero unless it is longer than wide.
    pub axis: [f32; 3],
    /// The radius of the ball with the same area, if the mesh is close enough to
    /// one to be sampled as that, or 0.
    pub ball: f32,
    /// Linear color times strength and opacity.
    pub emission: [f32; 3],
    pub area: f32,
    /// Position in the TLAS, which also names the ranges and the material.
    pub instance: u32,
    pub first_triangle: u32,
    /// Zero marks the end of the list.
    pub triangle_count: u32,
    /// Which side of its triangles shines: 1 the one their winding faces, -1
    /// the other, 0 both. A closed mesh shines outward only.
    pub side: f32,
}

/// One alias table entry, `RtEmitterTriangle` in pbr_rt.wgsl. A triangle drawn
/// uniformly is kept when a second random number is below `threshold`, and
/// swapped for `alias` otherwise. Both count within the emitter, as the
/// primitive index of a ray hit does.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct RtEmitterTriangle {
    pub threshold: f32,
    pub alias: u32,
}

/// The alias table of a list of weights, or an empty one when none is positive.
/// Entries without weight are never picked.
fn alias_table(weights: &[f64]) -> Vec<RtEmitterTriangle> {
    let total: f64 = weights.iter().sum();
    let Some(heaviest) = (0..weights.len()).max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
    else {
        return Vec::new();
    };
    if total <= 0.0 || !total.is_finite() {
        return Vec::new();
    }
    let scale = weights.len() as f64 / total;
    let mut shares: Vec<f64> = weights.iter().map(|weight| weight * scale).collect();
    let (mut small, mut large): (Vec<usize>, Vec<usize>) =
        (0..shares.len()).partition(|&index| shares[index] < 1.0);
    let mut table: Vec<RtEmitterTriangle> = (0..shares.len())
        .map(|index| RtEmitterTriangle {
            threshold: 1.0,
            alias: index as u32,
        })
        .collect();
    while let (Some(&low), Some(&high)) = (small.last(), large.last()) {
        small.pop();
        table[low] = RtEmitterTriangle {
            threshold: shares[low] as f32,
            alias: high as u32,
        };
        shares[high] -= 1.0 - shares[low];
        if shares[high] < 1.0 {
            large.pop();
            small.push(high);
        }
    }
    // Rounding can leave entries over. They keep themselves, unless they have
    // no weight at all.
    for index in small {
        if weights[index] <= 0.0 {
            table[index] = RtEmitterTriangle {
                threshold: 0.0,
                alias: heaviest as u32,
            };
        }
    }
    table
}

/// The segment through `center` that some points lie along, and how far they reach
/// from it. A strip has a long one, a ball or a square none. Half the segment is given
/// as the number of the farthest point and a share of the way there.
fn axis_and_radius(points: &[[f32; 3]], center: [f32; 3]) -> ((usize, f32), f32) {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let offsets = || {
        points
            .iter()
            .map(|point| -> [f32; 3] { std::array::from_fn(|axis| point[axis] - center[axis]) })
    };
    let (index, farthest) = offsets()
        .enumerate()
        .max_by(|&(_, a), &(_, b)| dot(a, a).total_cmp(&dot(b, b)))
        .unwrap_or_default();
    let reach = dot(farthest, farthest).sqrt();
    if reach <= 0.0 || !reach.is_finite() {
        return ((0, 0.0), 0.0);
    }
    let direction = farthest.map(|x| x / reach);
    let width = offsets()
        .map(|offset| {
            let along = dot(offset, direction);
            (dot(offset, offset) - along * along).max(0.0)
        })
        .fold(0.0, f32::max)
        .sqrt();
    let half_length = (reach - width).max(0.0);
    let radius = offsets()
        .map(|offset| {
            let along = dot(offset, direction);
            let nearest = along.clamp(-half_length, half_length);
            let rest: [f32; 3] =
                std::array::from_fn(|axis| offset[axis] - nearest * direction[axis]);
            dot(rest, rest)
        })
        .fold(0.0, f32::max)
        .sqrt();
    ((index, half_length / reach), radius)
}

/// The radius of the ball a closed mesh stands for, if it is one: its points are
/// equally far from `centroid`, and its flat triangles have nearly the area of the
/// ball. The radius is that of a ball with the area of the mesh.
fn ball_radius(points: &[[f32; 3]], centroid: [f32; 3], area: f64) -> Option<f32> {
    let mut nearest = f64::INFINITY;
    let mut farthest = 0.0f64;
    for point in points {
        let distance = (0..3)
            .map(|axis| (point[axis] as f64 - centroid[axis] as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        nearest = nearest.min(distance);
        farthest = farthest.max(distance);
    }
    let radius = (area / (4.0 * std::f64::consts::PI)).sqrt();
    (nearest > 0.995 * farthest && radius > 0.97 * farthest).then_some(radius as f32)
}

/// What an emitter's mesh contributes, kept until the mesh changes or is stretched.
/// The center and the axis are in the mesh's own coordinates, and lengths and areas as
/// `measured_by` places the mesh. `placed` gives all of them in the world.
#[derive(Debug)]
struct EmitterMesh {
    /// Tells two builds of the same drawing's mesh apart.
    revision: u64,
    measured_by: Model,
    center: [f32; 3],
    radius: f32,
    axis: [f32; 3],
    ball: f32,
    area: f32,
    /// Mean opacity over the area, so a fading lamp dims.
    opacity: f32,
    /// See `RtEmitter::side`, for a matrix which does not mirror.
    side: f32,
    triangles: Vec<RtEmitterTriangle>,
}

impl EmitterMesh {
    fn build(mesh: &RtMesh, model: &Model, revision: u64) -> Self {
        let own = |index: usize| -> [f32; 3] {
            std::array::from_fn(|axis| mesh.vertices[index].position[axis])
        };
        let points: Vec<[f32; 3]> = (0..mesh.vertices.len())
            .map(|index| transform::place_point(model, own(index)))
            .collect();
        let corner = |index: u32| {
            let index = index as usize;
            Some((points.get(index)?, mesh.vertices[index]))
        };
        let mut weights = Vec::with_capacity(mesh.indices.len() / 3);
        let mut faded_area = 0.0;
        // Of the solid the triangles bound, times six. Its sign tells whether
        // they are wound outward, which a mirrored mesh is not.
        let mut volume = 0.0;
        // In the mesh's own coordinates, weighted by the areas in the world
        let mut centroid = [0.0; 3];
        for triangle in mesh.indices.chunks_exact(3) {
            let (Some((a, first)), Some((b, second)), Some((c, third))) = (
                corner(triangle[0]),
                corner(triangle[1]),
                corner(triangle[2]),
            ) else {
                weights.push(0.0);
                continue;
            };
            let edge = |to: &[f32; 3]| -> [f64; 3] {
                std::array::from_fn(|axis| to[axis] as f64 - a[axis] as f64)
            };
            let (u, v) = (edge(b), edge(c));
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
            // Measured from the first vertex, to keep the terms small
            volume += (0..3)
                .map(|axis| (a[axis] as f64 - points[0][axis] as f64) * cross[axis])
                .sum::<f64>();
            let alpha = (first.color[3] + second.color[3] + third.color[3]) as f64 / 3.0;
            faded_area += area * alpha.clamp(0.0, 1.0);
            for (axis, sum) in centroid.iter_mut().enumerate() {
                let corners = [first, second, third].map(|vertex| vertex.position[axis] as f64);
                *sum += area * corners.iter().sum::<f64>() / 3.0;
            }
            weights.push(area);
        }
        let area: f64 = weights.iter().sum();
        let mut low = [f32::INFINITY; 3];
        let mut high = [f32::NEG_INFINITY; 3];
        for vertex in &mesh.vertices {
            for axis in 0..3 {
                low[axis] = low[axis].min(vertex.position[axis]);
                high[axis] = high[axis].max(vertex.position[axis]);
            }
        }
        let center: [f32; 3] = std::array::from_fn(|axis| 0.5 * (low[axis] + high[axis]));
        let centroid = centroid.map(|sum| (sum / area) as f32);
        let ball = mesh
            .closed
            .then(|| ball_radius(&points, transform::place_point(model, centroid), area))
            .flatten();
        // The box around a ball with an odd number of segments is off its center
        let center = if ball.is_some() { centroid } else { center };
        let ((farthest, share), radius) =
            axis_and_radius(&points, transform::place_point(model, center));
        let axis = if share > 0.0 {
            let end = own(farthest);
            std::array::from_fn(|axis| share * (end[axis] - center[axis]))
        } else {
            [0.0; 3]
        };
        let mirrored = transform::determinant(model) < 0.0;
        Self {
            revision,
            measured_by: *model,
            center,
            radius,
            axis,
            ball: ball.unwrap_or(0.0),
            area: area as f32,
            opacity: if area > 0.0 {
                (faded_area / area) as f32
            } else {
                0.0
            },
            side: if mesh.closed {
                (if mirrored { -volume } else { volume }).signum() as f32
            } else {
                0.0
            },
            triangles: alias_table(&weights),
        }
    }

    /// The emitter as a matrix places it, but for what the material and the table add.
    /// `None` if the matrix stretches the mesh, since the triangles then have to be
    /// weighed again.
    fn placed(&self, model: &Model) -> Option<RtEmitter> {
        let scale = if self.measured_by == *model {
            1.0
        } else {
            transform::even_scale(&self.measured_by, model)? as f32
        };
        let mirrored = transform::determinant(model) < 0.0;
        Some(RtEmitter {
            center: transform::place_point(model, self.center),
            radius: scale * self.radius,
            axis: transform::place_vector(model, self.axis),
            ball: scale * self.ball,
            area: scale * scale * self.area,
            triangle_count: self.triangles.len() as u32,
            side: if mirrored { -self.side } else { self.side },
            ..RtEmitter::default()
        })
    }
}

/// The light a material gives off, or `None` when it lights nothing. A surface
/// with an emissive texture is left out: its factor alone would make the whole
/// mesh a lamp.
pub(crate) fn material_emission(material: &RtInstanceMaterial) -> Option<[f32; 3]> {
    let texture = &material.textures[EMISSIVE_SLOT].flags;
    if material.flags[0] <= 0.5 || material.optics[3] > 0.5 || texture[0] > 0.5 || texture[3] < -0.5
    {
        return None;
    }
    let strength = material.emission[3].max(0.0);
    let emission: [f32; 3] =
        std::array::from_fn(|channel| material.emission[channel].max(0.0) * strength);
    emission
        .iter()
        .any(|&channel| channel > 0.0)
        .then_some(emission)
}

pub(crate) fn luminance(color: [f32; 3]) -> f32 {
    0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
}

/// Which of the two arrays an update changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmitterChanges {
    pub records: bool,
    pub triangles: bool,
}

#[derive(Debug, Default)]
pub struct EmitterTable {
    meshes: HashMap<u64, EmitterMesh>,
    next_revision: u64,
    /// The drawings and mesh revisions `triangles` was laid out from.
    laid_out: Vec<(u64, u64)>,
    records: Vec<RtEmitter>,
    triangles: Vec<RtEmitterTriangle>,
    dropped: usize,
}

impl EmitterTable {
    /// The emitters and one empty record that ends the list, because the
    /// shader only knows how large the buffer is.
    pub fn records(&self) -> Vec<RtEmitter> {
        let mut records = self.records.clone();
        records.push(RtEmitter::default());
        records
    }

    pub fn triangles(&self) -> &[RtEmitterTriangle] {
        &self.triangles
    }

    pub fn count(&self) -> usize {
        self.records.len()
    }

    /// Forget what was prepared for a drawing, because its mesh changed.
    pub fn mesh_changed(&mut self, id: u64) {
        self.meshes.remove(&id);
    }

    pub fn clear(&mut self) {
        *self = Self {
            next_revision: self.next_revision,
            ..Self::default()
        };
    }

    /// List the emitters among `instances`, which come in TLAS order as drawing
    /// id, mesh and material. Only new, changed and stretched meshes are read.
    pub fn update<'a>(
        &mut self,
        instances: impl IntoIterator<Item = (u64, &'a RtMesh, &'a RtInstanceMaterial)>,
    ) -> EmitterChanges {
        let mut ids = HashSet::new();
        let mut found = Vec::new();
        for (instance, (id, mesh, material)) in instances.into_iter().enumerate() {
            ids.insert(id);
            let Some(emission) = material_emission(material) else {
                continue;
            };
            let model = &material.model;
            let known = self.meshes.get(&id).and_then(|mesh| mesh.placed(model));
            let placed = known.unwrap_or_else(|| {
                self.next_revision += 1;
                let built = EmitterMesh::build(mesh, model, self.next_revision);
                let placed = built.placed(model).unwrap_or_default();
                self.meshes.insert(id, built);
                placed
            });
            let emission = emission.map(|channel| channel * self.meshes[&id].opacity);
            let power = luminance(emission) * placed.area;
            if placed.triangle_count == 0 || power <= 0.0 || !power.is_finite() {
                continue;
            }
            found.push((
                power,
                id,
                RtEmitter {
                    emission,
                    instance: instance as u32,
                    ..placed
                },
            ));
        }
        self.meshes.retain(|id, _| ids.contains(id));
        let dropped = found.len().saturating_sub(MAX_EMITTERS);
        if dropped > 0 {
            found.sort_by(|a, b| b.0.total_cmp(&a.0));
            found.truncate(MAX_EMITTERS);
            // Back in scene order, so that a small change in power does not
            // move the others around.
            found.sort_by_key(|(_, _, record)| record.instance);
            if self.dropped == 0 {
                eprintln!(
                    "[phanim] more than {MAX_EMITTERS} emissive surfaces: the {dropped} \
                     weakest light nothing"
                );
            }
        }
        self.dropped = dropped;

        let mut first_triangle = 0;
        let mut layout = Vec::with_capacity(found.len());
        let mut records = Vec::with_capacity(found.len());
        for (_, id, mut record) in found {
            record.first_triangle = first_triangle;
            first_triangle += record.triangle_count;
            layout.push((id, self.meshes[&id].revision));
            records.push(record);
        }
        let changes = EmitterChanges {
            records: records != self.records,
            triangles: layout != self.laid_out,
        };
        if changes.triangles {
            self.triangles.clear();
            for (id, _) in &layout {
                self.triangles.extend_from_slice(&self.meshes[id].triangles);
            }
        }
        self.records = records;
        self.laid_out = layout;
        changes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::acceleration::RtVertex;
    use phanim_core::transform::IDENTITY;

    /// A right triangle in the xy plane per entry, with legs `size` and 1.
    fn mesh(offset: f32, sizes: &[f32], alpha: f32) -> RtMesh {
        let mut mesh = RtMesh::default();
        for (index, &size) in sizes.iter().enumerate() {
            for (x, y) in [(0.0, 0.0), (size, 0.0), (0.0, 1.0)] {
                mesh.indices.push(mesh.vertices.len() as u32);
                mesh.vertices.push(RtVertex {
                    position: [offset + x, y, index as f32, 1.0],
                    color: [1.0, 1.0, 1.0, alpha],
                    ..RtVertex::default()
                });
            }
        }
        mesh
    }

    fn glowing(strength: f32) -> RtInstanceMaterial {
        RtInstanceMaterial {
            emission: [1.0, 0.5, 0.0, strength],
            ..RtInstanceMaterial::default()
        }
    }

    /// The exact chance of each entry, by adding up what the table hands out.
    fn chances(table: &[RtEmitterTriangle]) -> Vec<f64> {
        let mut chances = vec![0.0; table.len()];
        for (index, entry) in table.iter().enumerate() {
            chances[index] += entry.threshold as f64 / table.len() as f64;
            chances[entry.alias as usize] += (1.0 - entry.threshold as f64) / table.len() as f64;
        }
        chances
    }

    #[test]
    fn triangles_are_picked_in_proportion_to_their_area() {
        let many: Vec<f64> = (0..997).map(|index| ((index * 37) % 101) as f64).collect();
        for weights in [
            vec![1.0],
            vec![1.0, 0.0, 3.0],
            vec![0.0, 0.0, 1e-9],
            vec![1.0; 7],
            many,
        ] {
            let total: f64 = weights.iter().sum();
            let table = alias_table(&weights);
            assert_eq!(table.len(), weights.len());
            for (chance, weight) in chances(&table).iter().zip(&weights) {
                assert!((chance - weight / total).abs() < 1e-6);
                if *weight == 0.0 {
                    assert_eq!(*chance, 0.0);
                }
            }
        }
        assert!(alias_table(&[]).is_empty());
        assert!(alias_table(&[0.0, 0.0]).is_empty());

        let built = EmitterMesh::build(&mesh(0.0, &[1.0, 0.0, 3.0], 1.0), &IDENTITY, 1);
        assert_eq!(built.area, 2.0);
        let chances = chances(&built.triangles);
        assert!((chances[0] - 0.25).abs() < 1e-6 && chances[1] == 0.0);
    }

    #[test]
    fn closed_meshes_shine_outward_whichever_way_they_are_wound() {
        let corners = [
            [5.0, 0.0, 0.0],
            [6.0, 0.0, 0.0],
            [5.0, 1.0, 0.0],
            [5.0, 0.0, 1.0],
        ];
        let mut solid = RtMesh {
            vertices: corners
                .iter()
                .map(|&[x, y, z]| RtVertex {
                    position: [x, y, z, 1.0],
                    ..RtVertex::default()
                })
                .collect(),
            indices: vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
            closed: true,
            opaque: true,
        };
        let side = |solid: &RtMesh| EmitterMesh::build(solid, &IDENTITY, 1).side;
        assert_eq!(side(&solid), 1.0);
        solid.indices.reverse();
        assert_eq!(side(&solid), -1.0);
        solid.closed = false;
        assert_eq!(side(&solid), 0.0);
    }

    #[test]
    fn strips_have_an_axis_and_balls_are_recognized() {
        let shape = |corners: &[[f32; 3]]| RtMesh {
            vertices: corners
                .iter()
                .map(|&[x, y, z]| RtVertex {
                    position: [x + 5.0, y - 3.0, z, 1.0],
                    ..RtVertex::default()
                })
                .collect(),
            indices: vec![0, 1, 2],
            closed: true,
            opaque: true,
        };
        let rectangle =
            |x: f32, y: f32| shape(&[[-x, -y, 0.0], [x, -y, 0.0], [x, y, 0.0], [-x, y, 0.0]]);
        let build = |mesh: &RtMesh| EmitterMesh::build(mesh, &IDENTITY, 1);
        let strip = build(&rectangle(3.0, 0.1));
        let length = strip.axis.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(length > 2.7 && length < 3.0);
        // Every corner is within the radius of the segment
        assert!(strip.radius < 0.3 && length + strip.radius >= 3.0);
        let square = build(&rectangle(1.0, 1.0));
        assert!(square.axis.iter().all(|x| x.abs() < 1e-3));
        assert!((square.radius - 2.0f32.sqrt()).abs() < 1e-3);

        // Segments around, and rings from pole to pole
        let ball = |segments: u32, rings: u32, stretch: f32| {
            let mut mesh = RtMesh {
                closed: true,
                ..RtMesh::default()
            };
            for ring in 0..=rings {
                for segment in 0..=segments {
                    let polar = std::f32::consts::PI * ring as f32 / rings as f32;
                    let turn = std::f32::consts::TAU * segment as f32 / segments as f32;
                    mesh.vertices.push(RtVertex {
                        position: [
                            4.0 + 0.5 * polar.sin() * turn.cos(),
                            0.5 * polar.sin() * turn.sin(),
                            0.5 * stretch * polar.cos(),
                            1.0,
                        ],
                        ..RtVertex::default()
                    });
                }
            }
            for ring in 0..rings {
                for segment in 0..segments {
                    let first = ring * (segments + 1) + segment;
                    let below = first + segments + 1;
                    mesh.indices
                        .extend([first, below, first + 1, first + 1, below, below + 1]);
                }
            }
            mesh
        };
        let round = build(&ball(23, 11, 1.0));
        assert!(round.ball > 0.485 && round.ball < 0.5);
        assert!((round.center[0] - 4.0).abs() < 1e-4);
        assert_eq!(build(&ball(23, 11, 1.2)).ball, 0.0);
        assert_eq!(build(&ball(5, 3, 1.0)).ball, 0.0);
        assert_eq!(square.ball, 0.0);

        // Pressed into a ball by its matrix alone
        let mut pressed = IDENTITY;
        pressed[10] = 1.0 / 1.2;
        let egg = EmitterMesh::build(&ball(23, 11, 1.2), &pressed, 1);
        assert!((egg.ball - round.ball).abs() < 1e-4);
    }

    #[test]
    fn a_placed_emitter_is_the_one_built_in_its_place() {
        let solid = |model: &Model| {
            let corners = [
                [1.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ];
            RtMesh {
                vertices: corners
                    .iter()
                    .map(|&corner| {
                        let [x, y, z] = transform::place_point(model, corner);
                        RtVertex {
                            position: [x, y, z, 1.0],
                            ..RtVertex::default()
                        }
                    })
                    .collect(),
                indices: vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
                closed: true,
                opaque: true,
            }
        };
        // Quarter turns, so that the box and with it the center turn along
        let turned = [0.0, -2.0, 0.0, 5.0, 2.0, 0.0, 0.0, 6.0, 0.0, 0.0, 2.0, 7.0];
        let mirrored = turned.map(|x| -x);
        let mut stretched = turned;
        stretched[1] = -3.0;
        let built = EmitterMesh::build(&solid(&IDENTITY), &IDENTITY, 1);
        assert!(built.placed(&stretched).is_none());
        for (model, prepared) in [
            (turned, built.placed(&turned)),
            (mirrored, built.placed(&mirrored)),
            (
                stretched,
                EmitterMesh::build(&solid(&IDENTITY), &stretched, 1).placed(&stretched),
            ),
        ] {
            let found = prepared.unwrap();
            let expected = EmitterMesh::build(&solid(&model), &IDENTITY, 1)
                .placed(&IDENTITY)
                .unwrap();
            assert_eq!(found.side, expected.side);
            for (a, b) in [
                (found.radius, expected.radius),
                (found.area, expected.area),
                (found.center[0], expected.center[0]),
                (found.center[1], expected.center[1]),
                (found.center[2], expected.center[2]),
                (found.axis[0], expected.axis[0]),
                (found.axis[1], expected.axis[1]),
                (found.axis[2], expected.axis[2]),
            ] {
                assert!((a - b).abs() < 1e-4, "{found:?} {expected:?}");
            }
        }
    }

    #[test]
    fn only_surfaces_that_should_emit_are_listed() {
        let shape = mesh(0.0, &[1.0], 1.0);
        let lists = |material: RtInstanceMaterial| {
            let mut table = EmitterTable::default();
            table.update([(1, &shape, &material)]);
            table.count() == 1
        };
        assert!(lists(glowing(2.0)));
        assert!(!lists(glowing(0.0)));
        assert!(!lists(RtInstanceMaterial::default()));
        let change = |edit: fn(&mut RtInstanceMaterial)| {
            let mut material = glowing(2.0);
            edit(&mut material);
            lists(material)
        };
        assert!(!change(|material| material.emission = [0.0, 0.0, 0.0, 2.0]));
        assert!(!change(|material| material.flags[0] = 0.0));
        assert!(!change(|material| material.optics[3] = 1.0));
        assert!(!change(|material| material.textures[3].flags[0] = 1.0));
        assert!(!change(|material| material.textures[3].flags[3] = -1.0));
        assert!(change(|material| material.textures[0].flags[0] = 1.0));

        let mut table = EmitterTable::default();
        table.update([
            (1, &mesh(0.0, &[0.0], 1.0), &glowing(2.0)),
            (2, &mesh(0.0, &[1.0], 0.0), &glowing(2.0)),
        ]);
        assert_eq!(table.count(), 0);
        assert_eq!(table.records(), [RtEmitter::default()]);
    }

    #[test]
    fn the_table_follows_the_scene() {
        let none = EmitterChanges::default();
        let records_only = EmitterChanges {
            records: true,
            triangles: false,
        };
        let both = EmitterChanges {
            records: true,
            triangles: true,
        };
        let plain = RtInstanceMaterial::default();
        let (wall, near, far) = (
            mesh(0.0, &[9.0], 1.0),
            mesh(1.0, &[1.0, 3.0], 1.0),
            mesh(5.0, &[2.0], 1.0),
        );
        let mut table = EmitterTable::default();
        let scene = [
            (1, &wall, &plain),
            (2, &near, &glowing(2.0)),
            (3, &far, &glowing(1.0)),
        ];
        assert_eq!(table.update(scene), both);
        assert_eq!(table.update(scene), none);
        let records = table.records();
        assert_eq!((records[0].instance, records[1].instance), (1, 2));
        assert_eq!(
            (records[0].area, records[0].emission),
            (2.0, [2.0, 1.0, 0.0])
        );
        assert_eq!(
            (records[1].first_triangle, records[1].triangle_count),
            (2, 1)
        );
        assert_eq!(records[2].triangle_count, 0);
        assert_eq!(table.triangles().len(), 3);

        // Recoloring the light rewrites only the records
        let scene = [
            (1, &wall, &plain),
            (2, &near, &glowing(4.0)),
            (3, &far, &glowing(1.0)),
        ];
        assert_eq!(table.update(scene), records_only);
        assert_eq!(table.records()[0].emission, [4.0, 2.0, 0.0]);

        // So does moving it, while a stretch weighs its triangles again
        let mut placed = glowing(4.0);
        placed.model[3] = 7.0;
        let scene = [
            (1, &wall, &plain),
            (2, &near, &placed),
            (3, &far, &glowing(1.0)),
        ];
        assert_eq!(table.update(scene), records_only);
        assert_eq!(table.records()[0].center, [9.5, 0.5, 0.5]);
        placed.model[0] = 2.0;
        let scene = [
            (1, &wall, &plain),
            (2, &near, &placed),
            (3, &far, &glowing(1.0)),
        ];
        assert_eq!(table.update(scene), both);
        assert_eq!(table.records()[0].area, 4.0);

        // Another mesh is read again
        let moved = mesh(2.0, &[1.0, 3.0], 0.5);
        table.mesh_changed(2);
        let scene = [(2, &moved, &glowing(4.0)), (3, &far, &glowing(1.0))];
        assert_eq!(table.update(scene), both);
        let record = table.records()[0];
        assert_eq!((record.center, record.instance), ([3.5, 0.5, 0.5], 0));
        assert_eq!(record.emission, [2.0, 1.0, 0.0]);

        // One leaves, then the rest
        assert_eq!(table.update([(3, &far, &glowing(1.0))]), both);
        assert_eq!((table.count(), table.triangles().len()), (1, 1));
        assert_eq!(table.update([(1, &wall, &plain)]), both);
        assert_eq!((table.count(), table.triangles().len()), (0, 0));
    }

    #[test]
    fn the_weakest_emitters_are_dropped_past_the_limit() {
        let shape = mesh(0.0, &[1.0], 1.0);
        let materials: Vec<_> = (0..MAX_EMITTERS + 2)
            .map(|index| glowing(if index == 3 || index == 40 { 0.5 } else { 1.0 }))
            .collect();
        let mut table = EmitterTable::default();
        table.update(
            materials
                .iter()
                .enumerate()
                .map(|(index, material)| (index as u64, &shape, material)),
        );
        let records = table.records();
        assert_eq!(table.count(), MAX_EMITTERS);
        assert!(records.iter().all(|record| record.emission[0] != 0.5));
        assert!(
            records[..MAX_EMITTERS]
                .windows(2)
                .all(|pair| pair[0].instance < pair[1].instance)
        );
    }
}
