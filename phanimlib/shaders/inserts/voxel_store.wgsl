
/*
The end of the voxel shader of a material, which shader::voxel_variant makes of its main one:
what a fragment stores in place of returning it.
*/
#INSERT voxel_list.wgsl

@group(3) @binding(0) var<uniform> voxel_volume: VoxelVolume;
@group(3) @binding(1) var<storage, read_write> voxel_sums: array<atomic<u32>>;
// See voxel_list.wgsl
@group(3) @binding(2) var<storage, read_write> voxel_filled: array<u32>;
@group(3) @binding(3) var<storage, read_write> voxel_filled_size: VoxelListSize;

/* The box around a lamp of the surface that is drawn, whose light the screen has a formula for. */
struct VoxelLamp {
    middle: vec3f,
    // How much of its light that gives
    share: f32,
    // The directions of the box, with half of its sides
    sides: array<vec4f, 3>,
}

struct VoxelLamps {
    count: u32,
    each: array<VoxelLamp, LAMP_MOST>,
}

@group(3) @binding(4) var<uniform> voxel_lamps: VoxelLamps;

// How far from its triangle a fragment may lie, in voxels: half the diagonal of a pixel
const VOXEL_LAMP_MARGIN: f32 = 0.36;

/* How much of the light of a place must not come from the voxels. */
fn voxel_listed_share(point: vec3f) -> f32 {
    let margin = VOXEL_LAMP_MARGIN * voxel_volume.voxel;
    var share = 0.0;
    // Boxes next to each other may both hold it, so the one counts that it is deepest in
    var nearest = margin;
    for (var i = 0u; i < voxel_lamps.count; i++) {
        let offset = point - voxel_lamps.each[i].middle;
        var outside = -1e30;
        for (var side = 0; side < 3; side++) {
            let half = voxel_lamps.each[i].sides[side];
            outside = max(outside, abs(dot(offset, half.xyz)) - half.w);
        }
        if (outside < nearest) {
            nearest = outside;
            share = voxel_lamps.each[i].share;
        }
    }
    return share;
}

/* Look along one of the axes, and hand on which one as the depth, since nothing tests it. */
fn voxel_position(point: vec3f, axis: u32) -> vec4f {
    let place = (point - voxel_volume.low) / (voxel_volume.voxel * f32(voxel_volume.count));
    let seen = select(select(place.xy, place.zx, axis == 1u), place.yz, axis == 0u);
    return vec4f(2.0 * seen - 1.0, (f32(axis) + 0.5) / 3.0, 1.0);
}

/* Whether the view along this axis is the one a triangle faces most. At a tie both are, since
rounding might leave it out of both. */
fn voxel_is_best_view(depth: f32, triangle: vec3f) -> bool {
    let faces = abs(triangle);
    return faces[u32(clamp(3.0 * depth, 0.0, 2.0))]
        >= 0.999 * max(faces.x, max(faces.y, faces.z));
}

// Which share of the color of a fragment is light and not what it reflects. pbr_finish sets it,
// and what is not lit at all counts as glowing.
var<private> voxel_glows: vec3f = vec3f(1.0);
var<private> voxel_reflects: vec3f = vec3f(0.0);
var<private> voxel_metallic: f32 = 0.0;

/* What stands in for the lighting of a PBR surface: how much it reflects, since voxels are lit
later. A metal is lit as a matte surface of its color, but keeps how metallic it is for cones that
follow what it mirrors, see voxel_met_metal. */
fn pbr_voxel_lighting(albedo: vec3f, metallic: f32) -> vec3f {
    voxel_metallic = clamp(metallic, 0.0, 1.0);
    voxel_reflects = clamp(albedo, vec3f(0.0), vec3f(1.0));
    return voxel_reflects;
}

/* Tell what a fragment reflects from its emission and from lamps of the shader's own. */
fn voxel_split(color: vec3f, emission: vec3f) {
    let all = max(color + emission, vec3f(1e-6));
    voxel_glows = clamp((emission + max(color - voxel_reflects, vec3f(0.0))) / all, vec3f(0.0), vec3f(1.0));
}

/* Add what a fragment sends out by itself. Its triangle is the area of a pixel on it. */
fn voxel_store_glow(light: vec3f, point: vec3f, normal: vec3f, triangle: vec3f, samples: u32) {
    let place = vec3u((point - voxel_volume.low) / voxel_volume.voxel);
    let faces = abs(triangle);
    let drawn = faces >= vec3f(0.999 * max(faces.x, max(faces.y, faces.z)));
    let views = dot(vec3f(1.0), select(vec3f(0.0), vec3f(1.0), drawn));
    let side = 2.0 * voxel_volume.voxel;
    let area = normal * length(triangle) / (side * side * views)
        * f32(countOneBits(samples)) / f32(VOXEL_SAMPLES);
    let weight = dot(abs(area), vec3f(1.0));
    let first = voxel_glow_at(place / 2u, voxel_volume.count);
    let steps = f32(VOXEL_GLOW_AREA_STEPS);
    let rounded = u32(round(weight * steps));
    // Sums without an area would not be emptied
    if (rounded == 0u) {
        return;
    }
    let drawn_before = atomicAdd(&voxel_sums[first + 4u], rounded);
    if (drawn_before >= VOXEL_GLOW_MOST_AREA * VOXEL_GLOW_AREA_STEPS) {
        return;
    }
    let brightest = max(light.r, max(light.g, light.b));
    if (brightest <= 0.0) {
        return;
    }
    let bounded = light * min(1.0, f32(VOXEL_BRIGHTEST) / brightest);
    atomicAdd(&voxel_sums[first + 3u], rounded);
    let left = 1.0 - voxel_listed_share(point);
    for (var i = 0u; i < 3u; i++) {
        atomicAdd(
            &voxel_sums[first + i],
            u32(round(bounded[i] * weight * f32(VOXEL_GLOW_LIGHT_STEPS))),
        );
        atomicAdd(
            &voxel_sums[first + 11u + i],
            u32(round(left * bounded[i] * weight * f32(VOXEL_GLOW_LIGHT_STEPS))),
        );
        let turned = i32(round(area[i] * steps));
        atomicAdd(&voxel_sums[first + 5u + i], bitcast<u32>(turned));
        atomicAdd(&voxel_sums[first + 8u + i], u32(abs(turned)));
    }
}

/* samples are those of the pixel that the triangle covers, 0 for its second side, since both
glow alike. */
fn voxel_store(color: vec4f, point: vec3f, normal: vec3f, triangle: vec3f, samples: u32) {
    let count = voxel_volume.count;
    let place = floor((point - voxel_volume.low) / voxel_volume.voxel);
    if (any(place < vec3f(0.0)) || any(place >= vec3f(f32(count)))) {
        return;
    }
    let index = voxel_index(vec3u(place), count);
    let kept = voxel_canonical(normal);
    let side = select(0u, 1u, dot(kept, normal) < 0.0);
    let found = atomicAdd(&voxel_sums[index], 1u << (16u * side));
    if (found == 0u) {
        let entry = atomicAdd(&voxel_filled_size.entries, 1u);
        let group = entry / VOXEL_LIST_GROUP;
        atomicMax(&voxel_filled_size.row, min(group + 1u, VOXEL_LIST_ROW));
        atomicMax(&voxel_filled_size.rows, group / VOXEL_LIST_ROW + 1u);
        voxel_filled[VOXEL_LIST_WORDS * entry] = index;
    }
    if (((found >> (16u * side)) & 0xffffu) >= VOXEL_MOST_FRAGMENTS) {
        return;
    }
    if (samples > 0u) {
        let light = max(color.rgb * voxel_glows, vec3f(0.0));
        voxel_store_glow(light, point, normal, triangle, samples);
    }
    let reflected = clamp(color.rgb * (1.0 - voxel_glows), vec3f(0.0), vec3f(1.0));
    let steps = vec3u(round(reflected * f32(VOXEL_STEPS)));
    let turned = vec3i(round(kept * f32(VOXEL_STEPS)));
    let center = voxel_volume.low + (place + 0.5) * voxel_volume.voxel;
    let away = i32(round(dot(point - center, kept) / voxel_volume.voxel * f32(VOXEL_STEPS)));
    let first = voxel_sums_at(index, count);
    for (var i = 0u; i < 3u; i++) {
        atomicAdd(&voxel_sums[first + 3u * side + i], steps[i]);
        atomicAdd(&voxel_sums[first + 6u + i], bitcast<u32>(turned[i]));
    }
    atomicAdd(&voxel_sums[first + 9u], bitcast<u32>(away));
    atomicAdd(&voxel_sums[first + 10u], u32(round(voxel_metallic * f32(VOXEL_STEPS))));
    // The second side has no samples, and has the opposite of the normal it was built with
    let is_kept = (side == 0u) == (samples > 0u);
    atomicAdd(&voxel_sums[first + 11u], bitcast<u32>(select(-1, 1, is_kept)));
}
