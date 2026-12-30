//! Decides when glass and other surfaces to look through are drawn, and what comes after them.
//!
//! They are drawn from far to near once all that is solid is there. What writes no depth, or lets
//! others through itself, takes its place between them. So every draw of a frame has a stage, and
//! the order of the frame is sorted by it. Stage 0 is the scene pass, the only one of most frames.

use std::ops::Range;

use phanim_core::transform::placed_bounds;

use crate::acceleration::surface_is_closed;
use crate::frame::{Changes, DrawState, replace};
use crate::material::{DrawingKind, Material};
use crate::renderer::{BufferKey, FrameInput, Renderer};

/// The versions of the data and uniforms of a surface, and its lowest and highest corner with them.
pub(super) type KnownBounds = ((u64, u64), [[f32; 3]; 2]);

/// What a surface that others are seen through does to them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SeeThrough {
    #[default]
    No,
    /// Covers them by its alpha, as glTF materials with `alphaMode: BLEND` do.
    Blends,
    /// Bends their light.
    Glass,
}

/// How a draw finds its stage.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// Always in the scene pass.
    Solid,
    SeeThrough(SeeThrough, Seen),
    /// By its distance to the camera.
    Between(f32),
    /// By the order of the scene alone, since it is not depth tested.
    Flat,
}

/// Where a surface is, as the camera sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seen {
    distance: f32,
    /// The lowest and highest x and y on the screen, from -1 to 1.
    area: [f32; 4],
}

const WHOLE_SCREEN: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// Surfaces next to each other on the screen, which are drawn at once, and what follows them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Group {
    pub stages: Range<u32>,
    /// Those of them that bend light, by their place in the draws of the frame.
    pub glass: Vec<usize>,
    /// Whether they show what was drawn up to now, or only what the group before showed.
    pub copies: bool,
}

impl DrawState {
    /// Whether nothing is seen through this surface. Known after `Renderer::sync_draws`.
    pub(super) fn is_solid(&self) -> bool {
        self.surface_order.opaque() && self.see_through == SeeThrough::No
    }

    /// The box around it in the world, or `None` if it holds no points.
    fn bounds(&mut self, material: &Material) -> Option<[[f32; 3]; 2]> {
        let versions = (self.data_version, self.uniform_version);
        if let Some((known, bounds)) = &self.bounds
            && *known == versions
        {
            return Some(*bounds);
        }
        let record_size = material.desc.record_size as usize;
        let model = material.model(&self.uniforms);
        let bounds = placed_bounds(&self.data, record_size, material.point_offset?, &model).ok()?;
        self.bounds = Some((versions, bounds));
        Some(bounds)
    }

    /// Whether the mesh of a surface has an edge, and so holds no volume.
    fn is_open(&mut self, material: &Material) -> bool {
        if let Some((version, open)) = self.open
            && version == self.data_version
        {
            return open;
        }
        let open = !surface_is_closed(
            &self.data,
            material.desc.record_size as usize,
            material.point_offset.unwrap_or(usize::MAX),
            material.resolution(&self.uniforms),
            material.closed_axes(&self.uniforms),
        );
        self.open = Some((self.data_version, open));
        open
    }
}

impl Renderer {
    /// Give every draw its stage and sort the order by it. An order without anything to look
    /// through stays as it is.
    pub(super) fn place_see_through(
        &mut self,
        frame: &FrameInput,
        order: &mut Vec<usize>,
    ) -> Changes {
        let mut changes = Changes::default();
        let mut found = false;
        for input in &frame.draws {
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get_mut(&input.id),
            ) else {
                continue;
            };
            let kind = if input.depth_test {
                material.see_through(&state.uniforms)
            } else {
                SeeThrough::No
            };
            found |= kind != SeeThrough::No;
            changes |= replace(&mut state.see_through, kind);
        }
        let mut stages = vec![0; order.len()];
        self.groups.clear();
        if found {
            let places: Vec<Place> = (order.iter())
                .map(|&index| self.place_of(frame, index))
                .collect();
            (stages, self.groups) = plan(&places, frame.glass_layers);
            for group in &mut self.groups {
                for member in &mut group.glass {
                    *member = order[*member];
                }
            }
        }
        for (&index, &stage) in order.iter().zip(&stages) {
            if let Some(state) = self.draws.get_mut(&frame.draws[index].id) {
                changes |= replace(&mut state.stage, stage);
            }
        }
        if found {
            let mut sorted: Vec<_> = stages.into_iter().zip(order.iter().copied()).collect();
            sorted.sort_by_key(|&(stage, _)| stage);
            *order = sorted.into_iter().map(|(_, index)| index).collect();
        }
        changes
    }

    fn place_of(&mut self, frame: &FrameInput, index: usize) -> Place {
        let input = &frame.draws[index];
        let (Some(material), Some(state)) = (
            self.materials.get(input.material_key),
            self.draws.get_mut(&input.id),
        ) else {
            return Place::Solid;
        };
        // Everything is in front of a sky, and the noise of traced surfaces has to reach the denoiser
        if material.is_sky || material.desc.ray_tracing {
            return Place::Solid;
        }
        if !input.depth_test || state.is_fixed_in_frame(material) {
            return Place::Flat;
        }
        if state.see_through == SeeThrough::No && material.desc.kind == DrawingKind::Surface {
            state
                .surface_order
                .check_opacity(material, &state.data, state.data_version);
            if state.surface_order.opaque() {
                return Place::Solid;
            }
        }
        let Some(bounds) = state.bounds(material) else {
            return Place::Solid;
        };
        let mut seen = View::of(&self.frame_uniforms).see(bounds);
        if material.styled_vertices {
            // Only the GPU knows where it is
            seen.area = WHOLE_SCREEN;
        }
        match state.see_through {
            SeeThrough::No => Place::Between(seen.distance),
            kind => Place::SeeThrough(kind, seen),
        }
    }

    /// Tell each glass surface whether it is a pane, as rays which hit it know already. After
    /// the uniforms were uploaded.
    pub(super) fn mark_panes(&mut self, frame: &FrameInput) {
        for &index in self.groups.iter().flat_map(|group| &group.glass) {
            let input = &frame.draws[index];
            let (Some(material), Some(state)) = (
                self.materials.get(input.material_key),
                self.draws.get_mut(&input.id),
            ) else {
                continue;
            };
            let key = BufferKey::Uniform(material.desc.uniform_size);
            if let Some(field) = material.uniform_layout.field("pbr_light_options")
                && let Some(buffer) = self.shared_buffers.get_mut(&key)
            {
                let open = f32::from(state.is_open(material));
                let at = state.uniform_offset + field.offset as u64 + 12;
                buffer.amend(&self.queue, at, &open.to_le_bytes());
            }
        }
    }
}

/// How the camera looks at the scene, see `project_point.wgsl`.
struct View {
    columns: [[f32; 3]; 4],
    rescale: [f32; 3],
}

impl View {
    fn of(frame_uniforms: &[u8]) -> Self {
        let read = |index: usize| {
            f32::from_le_bytes(frame_uniforms[4 * index..4 * index + 4].try_into().unwrap())
        };
        Self {
            columns: std::array::from_fn(|column| {
                std::array::from_fn(|row| read(4 * column + row))
            }),
            rescale: std::array::from_fn(|axis| read(16 + axis)),
        }
    }

    /// The x, y and w of clip space.
    fn project(&self, point: [f32; 3]) -> [f32; 3] {
        let scaled: [f32; 3] = std::array::from_fn(|row| {
            let [x, y, z, shift] = std::array::from_fn(|column| self.columns[column][row]);
            (x * point[0] + y * point[1] + z * point[2] + shift) * self.rescale[row]
        });
        [scaled[0], scaled[1], 1.0 - scaled[2]]
    }

    /// The box between two corners. Its middle decides how far away it is.
    fn see(&self, [low, high]: [[f32; 3]; 2]) -> Seen {
        let middle = std::array::from_fn(|axis| 0.5 * (low[axis] + high[axis]));
        // Off the axis of the camera, w is not the distance
        let [x, y, w] = self.project(middle);
        let z = w / self.rescale[2];
        let across = [x / self.rescale[0], y / self.rescale[1]];
        let distance = (z * z + across[0] * across[0] + across[1] * across[1]).sqrt();

        let mut area = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for corner in 0..8 {
            let point = std::array::from_fn(|axis| {
                if corner >> axis & 1 == 0 {
                    low[axis]
                } else {
                    high[axis]
                }
            });
            let [x, y, w] = self.project(point);
            if w.is_nan() || w <= 1e-4 {
                return Seen {
                    distance,
                    area: WHOLE_SCREEN,
                };
            }
            area[0] = area[0].min(x / w);
            area[1] = area[1].min(y / w);
            area[2] = area[2].max(x / w);
            area[3] = area[3].max(y / w);
        }
        Seen { distance, area }
    }
}

fn overlap(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// The stage of each draw, and the groups that make up all stages but the first. `layers` is how
/// often glass may take a new look at what is behind it.
fn plan(places: &[Place], layers: u32) -> (Vec<u32>, Vec<Group>) {
    let mut sorted: Vec<(usize, SeeThrough, Seen)> = (places.iter().enumerate())
        .filter_map(|(index, place)| match place {
            Place::SeeThrough(kind, seen) => Some((index, *kind, *seen)),
            _ => None,
        })
        .collect();
    let Some(first) = sorted.iter().map(|&(index, ..)| index).min() else {
        return (vec![0; places.len()], Vec::new());
    };
    sorted.sort_by(|a, b| b.2.distance.total_cmp(&a.2.distance));
    // Each surface has a stage, and what comes between it and the next one
    let last = 2 * sorted.len() as u32;
    let mut stages: Vec<u32> = (places.iter().enumerate())
        .map(|(index, place)| match place {
            Place::Solid | Place::SeeThrough(..) => 0,
            Place::Between(distance) => {
                2 * sorted.partition_point(|(.., seen)| seen.distance > *distance) as u32
            }
            Place::Flat => {
                if index > first {
                    last
                } else {
                    0
                }
            }
        })
        .collect();
    for (at, &(index, ..)) in sorted.iter().enumerate() {
        stages[index] = 2 * at as u32 + 1;
    }

    let mut groups: Vec<Group> = Vec::new();
    let mut areas = Vec::new();
    for (at, &(index, kind, seen)) in sorted.iter().enumerate() {
        let stage = 2 * at as u32 + 1;
        let is_apart =
            !stages.contains(&(stage - 1)) && !areas.iter().any(|&area| overlap(area, seen.area));
        if groups.is_empty() || !is_apart {
            groups.push(Group {
                stages: stage..stage,
                glass: Vec::new(),
                copies: false,
            });
            areas.clear();
        }
        areas.push(seen.area);
        if let Some(group) = groups.last_mut() {
            group.stages.end = stage + 2;
            if kind == SeeThrough::Glass {
                group.glass.push(index);
            }
        }
    }
    // The nearest ones matter most
    let bending: Vec<usize> = (groups.iter().enumerate())
        .filter(|(_, group)| !group.glass.is_empty())
        .map(|(at, _)| at)
        .collect();
    for (at, &group) in bending.iter().enumerate() {
        let from_the_end = bending.len() - at;
        groups[group].copies = at == 0 || from_the_end < layers.max(1) as usize;
    }
    (stages, groups)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glass(distance: f32, x: f32) -> Place {
        let area = [x - 0.1, -0.1, x + 0.1, 0.1];
        Place::SeeThrough(SeeThrough::Glass, Seen { distance, area })
    }

    fn stages(places: &[Place]) -> Vec<u32> {
        plan(places, 2).0
    }

    #[test]
    fn a_frame_without_glass_has_one_stage() {
        let places = [Place::Flat, Place::Solid, Place::Between(1.0)];
        assert_eq!(plan(&places, 2), (vec![0; 3], Vec::new()));
    }

    #[test]
    fn labels_are_drawn_between_the_glass_they_stand_between() {
        let places = [
            glass(3.0, 0.0),
            Place::Between(2.0),
            glass(5.0, 0.0),
            Place::Between(4.0),
            Place::Between(9.0),
            Place::Solid,
        ];
        assert_eq!(stages(&places), [3, 4, 1, 2, 0, 0]);
    }

    #[test]
    fn what_is_not_depth_tested_keeps_its_place_before_or_after_glass() {
        let places = [
            Place::Flat,
            glass(3.0, 0.0),
            Place::Flat,
            Place::Between(1.0),
        ];
        assert_eq!(stages(&places), [0, 1, 2, 2]);
    }

    #[test]
    fn glass_side_by_side_shares_a_group() {
        let apart = plan(&[glass(3.0, 0.0), glass(2.0, 0.5)], 1).1;
        assert_eq!(apart.len(), 1);
        assert_eq!(
            (apart[0].stages.clone(), &apart[0].glass),
            (1..5, &vec![0, 1])
        );
        let label_between = [glass(3.0, 0.0), Place::Between(2.5), glass(2.0, 0.5)];
        assert_eq!(plan(&label_between, 1).1.len(), 2);
        assert_eq!(plan(&[glass(3.0, 0.0), glass(2.0, 0.1)], 1).1.len(), 2);
    }

    #[test]
    fn the_nearest_glass_shows_what_is_behind_it_first() {
        let stacked: Vec<_> = (1..=4).map(|i| glass(i as f32, 0.0)).collect();
        for (layers, copies) in [
            (0, [true, false, false, false]),
            (1, [true, false, false, false]),
            (2, [true, false, false, true]),
            (3, [true, false, true, true]),
            (9, [true; 4]),
        ] {
            let groups = plan(&stacked, layers).1;
            let found: Vec<_> = groups.iter().map(|group| group.copies).collect();
            assert_eq!(found, copies, "{layers}");
        }
    }

    #[test]
    fn a_box_is_seen_where_the_camera_projects_it() {
        // The camera stands at z = 2 and looks down, w is 1 - z / 2
        let mut uniforms = vec![0.0f32; 20];
        for i in [0, 5, 10, 15] {
            uniforms[i] = 1.0;
        }
        uniforms[16..19].copy_from_slice(&[1.0, 1.0, 0.5]);
        let view = View::of(bytemuck::cast_slice(&uniforms));
        let seen = view.see([[-1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]);
        assert_eq!(seen.area, [-1.0, 0.0, 1.0, 1.0]);
        assert!((seen.distance - 4.25f32.sqrt()).abs() < 1e-6);
        // One that reaches behind the camera may be anywhere
        assert_eq!(view.see([[0.0; 3], [0.1, 0.1, 3.0]]).area, WHOLE_SCREEN);
    }
}
