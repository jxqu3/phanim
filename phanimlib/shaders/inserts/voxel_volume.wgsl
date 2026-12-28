/*
Cubes of voxels which hold the light that surfaces send out, for light that bounces, see
crates/phanim-render/src/voxels.rs.

They lie within each other, each twice as wide as the one before. All have the same number of
voxels, and lie one after the other along z in the same textures.

Surfaces have two sides, and a wall without thickness keeps both of them within one voxel. So
each voxel has two colors, for the side its normal points to and for the other one.
*/

/* One cube, while it is filled. */
struct VoxelVolume {
    // The lowest corner, and how wide a voxel is
    low: vec3f,
    voxel: f32,
    // Voxels along each side
    count: u32,
    // Which of the cubes it is
    cube: u32,
    // 1 while surfaces are also lit by what the cubes hold already, for the second bounce
    adds_bounce: u32,
}

const VOXEL_MOST_CUBES: u32 = 3u;

/* All of them, for the cones that are traced through them. */
struct VoxelGrid {
    // The lowest corner of each, and how wide its voxels are
    cubes: array<vec4f, VOXEL_MOST_CUBES>,
    // Cones use a cube only this far from here along each axis. This moves with the camera,
    // while the cubes themselves move in steps.
    center: vec3f,
    // The outer share of that in which more and more cones leave the cube
    edge: f32,
    reach: vec4f,
    // The share of cones that use each cube
    shares: vec4f,
    cube_count: u32,
    count: u32,
    // How many cones each texel of the screen traces
    cones: u32,
    // What light that bounces is multiplied by
    intensity: f32,
    // The same for that of the sky, 0 without one
    sky_light: f32,
}

// While surfaces are drawn, each voxel has sums of fixed-point numbers, which do not depend on
// the order the GPU draws in. First come the fragments of both sides for all voxels, then for
// each the color of one side, of the other, and the normal.
const VOXEL_SIDES: u32 = 2u;
const VOXEL_SUMS: u32 = 9u;
// Neither can a sum of colors overflow with these three, nor one of normals: fragments past the
// most are left out, and brighter light is limited. voxels.rs tests it.
const VOXEL_MOST_FRAGMENTS: u32 = 1024u;
const VOXEL_BRIGHTEST: u32 = 1023u;
const VOXEL_STEPS: u32 = 4096u;

// Light that surfaces send out by themselves is kept apart from what they reflect, since what
// shines into a cone and what blocks it follow different rules: walls must not let light
// through, but a lamp must count only once. Blocks of 2 by 2 by 2 voxels have sums of their own
// for it, after all others: the light, weighed by the area it comes from, that area, the area
// of all surfaces, and what is seen of the area along each axis, with its sign and without.
// Areas are in units of the side of a block. They are weighed by the sum of the parts of the
// normal, which is what the axes see of them together.
const VOXEL_GLOW_SUMS: u32 = 11u;
const VOXEL_GLOW_LIGHT_STEPS: u32 = 1024u;
const VOXEL_GLOW_AREA_STEPS: u32 = 65536u;
// The target that surfaces are drawn into, see voxels.rs, which tests them
const VOXEL_PIXELS: u32 = 2u;
const VOXEL_SAMPLES: u32 = 4u;

// What lies next to each other along x in the blurred levels: six directions of what surfaces
// reflect, see voxels.wgsl, and three tiles of what glows. Those have the light and its area,
// the area with its sign and that of all surfaces, and the area without its sign.
const VOXEL_TILES: u32 = 9u;
const VOXEL_GLOW_TILE: u32 = 6u;

fn voxel_glow_at(block: vec3u, count: u32) -> u32 {
    return count * count * count * (VOXEL_SIDES + VOXEL_SUMS)
        + VOXEL_GLOW_SUMS * voxel_index(block, count / 2u);
}

fn voxel_index(place: vec3u, count: u32) -> u32 {
    return place.x + count * (place.y + count * place.z);
}

fn voxel_sums_at(index: u32, count: u32) -> u32 {
    return count * count * count * VOXEL_SIDES + VOXEL_SUMS * index;
}

/* Of the two directions at right angles to a surface, the one that its voxel keeps. */
fn voxel_canonical(normal: vec3f) -> vec3f {
    // No common direction of a wall is at a right angle to this one
    return select(normal, -normal, dot(normal, vec3f(1.0, 0.618, 0.414)) < 0.0);
}

/* How much of the light that travels a voxel's width blocks, by the cosine to the voxel's mean
normal. A sheet is one voxel thick along the axis it faces most and thicker along others, where
each of its voxels blocks less, so that crossing it adds up to 1 from everywhere, see
voxel_add. A short mean normal says that several surfaces meet, which block all directions. */
fn voxel_blocks(cosine: f32, normal: vec3f) -> f32 {
    let size = abs(normal);
    let sheet = abs(cosine) / max(max(size.x, max(size.y, size.z)), 1e-3);
    return clamp(mix(1.0, sheet, min(length(normal), 1.0)), 0.0, 1.0);
}

/* Put what light meets behind what it has met. Alphas add up instead of being multiplied,
because parts of the same sheet lie next to each other, and must not let light through. */
fn voxel_add(met: vec4f, next: vec4f) -> vec4f {
    return met + next * min(1.0, (1.0 - met.a) / max(next.a, 1e-6));
}
