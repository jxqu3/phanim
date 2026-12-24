//! The table of emissive surfaces a ray-traced frame can sample light from.
//!
//! The shader picks an emitter from a short list of records, then one of its
//! triangles in proportion to its area through an alias table, which takes one
//! read however many triangles there are. The triangles themselves are the ones
//! already in the shared hit scene. Everything here is CPU code: the caller
//! uploads the two arrays when `update` says they changed.

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};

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
    /// Distance from `center` to the farthest vertex.
    pub radius: f32,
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

/// What an emitter's mesh contributes, kept until the mesh changes.
#[derive(Debug)]
struct EmitterMesh {
    /// Tells two builds of the same drawing's mesh apart.
    revision: u64,
    center: [f32; 3],
    radius: f32,
    area: f32,
    /// Mean opacity over the area, so a fading lamp dims.
    opacity: f32,
    /// See `RtEmitter::side`.
    side: f32,
    triangles: Vec<RtEmitterTriangle>,
}

impl EmitterMesh {
    fn build(mesh: &RtMesh, revision: u64) -> Self {
        let corner = |index: u32| mesh.vertices.get(index as usize);
        let mut weights = Vec::with_capacity(mesh.indices.len() / 3);
        let mut faded_area = 0.0;
        // Of the solid the triangles bound, times six. Its sign tells whether
        // they are wound outward, which a mirrored mesh is not.
        let mut volume = 0.0;
        for triangle in mesh.indices.chunks_exact(3) {
            let (Some(a), Some(b), Some(c)) = (
                corner(triangle[0]),
                corner(triangle[1]),
                corner(triangle[2]),
            ) else {
                weights.push(0.0);
                continue;
            };
            let edge = |to: &[f32; 4]| -> [f64; 3] {
                std::array::from_fn(|axis| to[axis] as f64 - a.position[axis] as f64)
            };
            let (u, v) = (edge(&b.position), edge(&c.position));
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
            // Measured from the first vertex, to keep the terms small
            volume += (0..3)
                .map(|axis| {
                    (a.position[axis] as f64 - mesh.vertices[0].position[axis] as f64) * cross[axis]
                })
                .sum::<f64>();
            let alpha = (a.color[3] + b.color[3] + c.color[3]) as f64 / 3.0;
            faded_area += area * alpha.clamp(0.0, 1.0);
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
        let radius = mesh
            .vertices
            .iter()
            .map(|vertex| {
                (0..3)
                    .map(|axis| (vertex.position[axis] - center[axis]).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .fold(0.0, f32::max);
        Self {
            revision,
            center,
            radius,
            area: area as f32,
            opacity: if area > 0.0 {
                (faded_area / area) as f32
            } else {
                0.0
            },
            side: if mesh.closed {
                volume.signum() as f32
            } else {
                0.0
            },
            triangles: alias_table(&weights),
        }
    }
}

/// The light a material gives off, or `None` when it lights nothing. A surface
/// with an emissive texture is left out: its factor alone would make the whole
/// mesh a lamp.
fn material_emission(material: &RtInstanceMaterial) -> Option<[f32; 3]> {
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

fn luminance(color: [f32; 3]) -> f32 {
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
    /// id, mesh and material. Only new and changed meshes are read.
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
            let prepared = self.meshes.entry(id).or_insert_with(|| {
                self.next_revision += 1;
                EmitterMesh::build(mesh, self.next_revision)
            });
            let emission = emission.map(|channel| channel * prepared.opacity);
            let power = luminance(emission) * prepared.area;
            if prepared.triangles.is_empty() || power <= 0.0 || !power.is_finite() {
                continue;
            }
            found.push((
                power,
                id,
                RtEmitter {
                    center: prepared.center,
                    radius: prepared.radius,
                    emission,
                    area: prepared.area,
                    instance: instance as u32,
                    triangle_count: prepared.triangles.len() as u32,
                    side: prepared.side,
                    ..RtEmitter::default()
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

        let built = EmitterMesh::build(&mesh(0.0, &[1.0, 0.0, 3.0], 1.0), 1);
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
        assert_eq!(EmitterMesh::build(&solid, 1).side, 1.0);
        solid.indices.reverse();
        assert_eq!(EmitterMesh::build(&solid, 1).side, -1.0);
        solid.closed = false;
        assert_eq!(EmitterMesh::build(&solid, 1).side, 0.0);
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

        // Moving and fading it reads the mesh again
        let moved = mesh(2.0, &[1.0, 3.0], 0.5);
        table.mesh_changed(2);
        let scene = [(2, &moved, &glowing(4.0)), (3, &far, &glowing(1.0))];
        assert_eq!(table.update(scene), both);
        let record = table.records()[0];
        assert_eq!((record.center, record.instance), ([3.5, 0.5, 0.5], 0));
        assert_eq!(record.emission, [2.0, 1.0, 0.0]);
        let reach = moved
            .vertices
            .iter()
            .map(|vertex| {
                (0..3)
                    .map(|axis| (vertex.position[axis] - record.center[axis]).powi(2))
                    .sum::<f32>()
                    .sqrt()
            })
            .fold(0.0, f32::max);
        assert_eq!(record.radius, reach);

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
