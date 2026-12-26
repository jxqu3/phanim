/*
A cube of voxels which holds the light that surfaces send out, for light that bounces, see
crates/phanim-render/src/voxels.rs.

Surfaces have two sides, and a wall without thickness keeps both of them within one voxel. So
each voxel has two colors, for the side its normal points to and for the other one.
*/
struct VoxelVolume {
    // The lowest corner, and how wide a voxel is
    low: vec3f,
    voxel: f32,
    // Voxels along each side of the cube
    count: u32,
    // 0 gives both sides their average, to compare with
    two_sided: u32,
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
