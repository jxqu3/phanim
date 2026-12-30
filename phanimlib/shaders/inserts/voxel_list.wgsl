/*
Lists of voxels, so that later passes only work on those that hold something. Their order is up to
the GPU, so nothing may depend on it.

Each voxel with a surface has VOXEL_LIST_WORDS words. The first fragment in it writes its index.
voxels.wgsl turns that into its place, followed by what its two sides reflect.
*/
// Lists of voxels are worked through in groups of this many, in rows of so many groups, since a
// GPU need not take more than 65535 along one axis
const VOXEL_LIST_GROUP: u32 = 64u;
const VOXEL_LIST_ROW: u32 = 1024u;

/* The place in a list of a thread that was started for one of its entries. */
fn voxel_list_place(thread: vec3u) -> u32 {
    return thread.x + thread.y * VOXEL_LIST_GROUP * VOXEL_LIST_ROW;
}

/* How long a list is. Starts with the arguments of an indirect dispatch over it. */
struct VoxelListSize {
    row: atomic<u32>,
    rows: atomic<u32>,
    one: u32,
    entries: atomic<u32>,
}

const VOXEL_LIST_WORDS: u32 = 3u;
// Each block of 2 by 2 by 2 voxels with a surface has its index, and where its first voxel is in the
// list of voxels
const VOXEL_BLOCK_WORDS: u32 = 2u;
// The place takes 24 bits, enough for 256 voxels along each side, and the rest is for how far the
// surface lies from the center of its voxel, which is less than one voxel
const VOXEL_PLACE_BITS: u32 = 24u;

fn voxel_packed_place(index: u32, away: f32) -> u32 {
    let steps = i32(round(127.0 * clamp(away, -1.0, 1.0)));
    return index | (bitcast<u32>(steps) << VOXEL_PLACE_BITS);
}

fn voxel_unpacked_index(packed: u32) -> u32 {
    return packed & ((1u << VOXEL_PLACE_BITS) - 1u);
}

fn voxel_unpacked_away(packed: u32) -> f32 {
    return f32(bitcast<i32>(packed) >> VOXEL_PLACE_BITS) / 127.0;
}

/* What a surface reflects in 10 bits for each color, by the root, which keeps dark ones exact. */
fn voxel_packed_share(share: vec3f) -> u32 {
    let steps = vec3u(round(1023.0 * sqrt(clamp(share, vec3f(0.0), vec3f(1.0)))));
    return steps.x | (steps.y << 10u) | (steps.z << 20u);
}

fn voxel_unpacked_share(packed: u32) -> vec3f {
    let steps = (vec3u(packed) >> vec3u(0u, 10u, 20u)) & vec3u(1023u);
    let root = vec3f(steps) / 1023.0;
    return root * root;
}

/* Light with one exponent for all colors (RGB9E5). */
fn voxel_packed_light(light: vec3f) -> u32 {
    let bounded = clamp(light, vec3f(0.0), vec3f(65408.0));
    let brightest = max(bounded.r, max(bounded.g, bounded.b));
    var exponent = clamp(i32(floor(log2(max(brightest, 1e-9)))) + 1, -15, 16);
    // Rounding up may need the next one
    if (round(brightest * exp2(f32(9 - exponent))) > 511.0) {
        exponent = min(exponent + 1, 16);
    }
    let steps = vec3u(min(round(bounded * exp2(f32(9 - exponent))), vec3f(511.0)));
    return steps.x | (steps.y << 9u) | (steps.z << 18u) | (u32(exponent + 15) << 27u);
}

fn voxel_unpacked_light(packed: u32) -> vec3f {
    let steps = (vec3u(packed) >> vec3u(0u, 9u, 18u)) & vec3u(511u);
    return vec3f(steps) * exp2(f32(packed >> 27u) - 24.0);
}
