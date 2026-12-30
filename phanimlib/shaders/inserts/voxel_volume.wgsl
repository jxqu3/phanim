/*
Cubes of voxels which hold the light that surfaces send out, for light that bounces, see
crates/phanim-render/src/voxels.rs.

They lie within each other, each twice as wide as the one before. All have the same number of
voxels, and lie one after the other along z in the same textures.

Surfaces have two sides, and a wall without thickness keeps both of them within one voxel. So
each voxel has two colors, for the side its normal points to and for the other one.

They are drawn as materials, which know nothing of light (voxel_store.wgsl), then averaged and
filtered (voxels.wgsl), and lit in between, once for each bounce (voxel_light.wgsl).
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
    // How many voxels and blocks the list of those that are kept has room for
    kept_room: u32,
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
    // How many cones each texel that traces some has
    cones: u32,
    // What light that bounces is multiplied by
    intensity: f32,
    // The even light from everywhere, where nothing blocks it
    ambient: vec3f,
    // What the light of the sky is multiplied by, 0 without one
    sky_light: f32,
    // Cones are traced for every texel of the prepass, or every second along both axes
    cone_step: u32,
}

// While surfaces are drawn, each voxel has sums of fixed-point numbers, which do not depend on
// the order the GPU draws in. First come the fragments of both sides for all voxels, with 16 bits
// for each side. Then for each voxel what one side reflects, the same for the other, the normal,
// how far the surface lies from the center along it, in voxels, how metallic it is, and whether it
// was built with that normal or the opposite one.
const VOXEL_SIDES: u32 = 2u;
const VOXEL_COUNTS: u32 = 1u;
const VOXEL_SUMS: u32 = 12u;
// No sum can overflow with these, see voxels.rs. Fragments past the most would be left out, and
// which ones depends on the GPU. So this is far more than any scene has.
const VOXEL_MOST_FRAGMENTS: u32 = 16384u;
const VOXEL_STEPS: u32 = 4096u;

// Light that surfaces send out by themselves is kept apart from what they reflect, since what
// shines into a cone and what blocks it follow different rules: walls must not let light
// through, but a lamp must count only once. Blocks of 2 by 2 by 2 voxels have sums of their own
// for it, after all others: the light, weighed by the area it comes from, that area, the area
// of all surfaces, what is seen of the area along each axis, with its sign and without, and what
// is left of the light without that of lamps.wgsl.
// Areas are in units of the side of a block. They are weighed by the sum of the parts of the
// normal, which is what the axes see of them together.
const VOXEL_GLOW_SUMS: u32 = 14u;
// Brighter light is limited, and so are surfaces which cross a block more often than this
const VOXEL_BRIGHTEST: u32 = 1023u;
const VOXEL_GLOW_MOST_AREA: u32 = 1024u;
const VOXEL_GLOW_LIGHT_STEPS: u32 = 1024u;
const VOXEL_GLOW_AREA_STEPS: u32 = 65536u;
// The target that surfaces are drawn into, see voxels.rs, which tests them
const VOXEL_PIXELS: u32 = 2u;
const VOXEL_SAMPLES: u32 = 4u;

// What lies next to each other along x in the blurred levels: six directions of what surfaces
// reflect, see voxels.wgsl, and three tiles of what glows. Those have the light and its area,
// the area with its sign, and the area without its sign and that of all surfaces. The last two are
// for metals: their color with how much metal there is, and their normal with how much there is of
// all surfaces.
const VOXEL_TILES: u32 = 11u;
const VOXEL_GLOW_TILE: u32 = 6u;
const VOXEL_METAL_TILE: u32 = 9u;

fn voxel_glow_at(block: vec3u, count: u32) -> u32 {
    return count * count * count * (VOXEL_COUNTS + VOXEL_SUMS)
        + VOXEL_GLOW_SUMS * voxel_index(block, count / 2u);
}

/* Voxels lie in bricks of 4 by 4 by 4, which keeps those of a surface close to each other in
memory, however it is turned. */
fn voxel_index(place: vec3u, count: u32) -> u32 {
    let brick = place / 4u;
    let within = place % 4u;
    let bricks = count / 4u;
    return 64u * (brick.x + bricks * (brick.y + bricks * brick.z))
        + within.x + 4u * (within.y + 4u * within.z);
}

fn voxel_sums_at(index: u32, count: u32) -> u32 {
    return count * count * count * VOXEL_COUNTS + VOXEL_SUMS * index;
}

/* The place of a voxel or a block from its index. */
fn voxel_place(index: u32, count: u32) -> vec3u {
    let bricks = count / 4u;
    let brick = index / 64u;
    return 4u * vec3u(brick % bricks, (brick / bricks) % bricks, brick / (bricks * bricks))
        + (vec3u(index) / vec3u(1u, 4u, 16u)) % 4u;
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
