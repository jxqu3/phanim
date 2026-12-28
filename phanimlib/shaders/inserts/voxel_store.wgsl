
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

/* What stands in for the lighting of a PBR surface: how much it reflects, since voxels are lit
later. A metal counts as a matte surface of its color. */
fn pbr_voxel_lighting(albedo: vec3f) -> vec3f {
    voxel_reflects = clamp(albedo, vec3f(0.0), vec3f(1.0));
    return voxel_reflects;
}

/* Tell what a fragment reflects from its emission and from lamps of the shader's own. */
fn voxel_split(color: vec3f, emission: vec3f) {
    let all = max(color + emission, vec3f(1e-6));
    voxel_glows = clamp((emission + max(color - voxel_reflects, vec3f(0.0))) / all, vec3f(0.0), vec3f(1.0));
}

/* Add what a fragment sends out by itself. Its triangle is the area of a pixel on it. */
fn voxel_store_glow(light: vec3f, place: vec3u, normal: vec3f, triangle: vec3f, samples: u32) {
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
    for (var i = 0u; i < 3u; i++) {
        atomicAdd(
            &voxel_sums[first + i],
            u32(round(bounded[i] * weight * f32(VOXEL_GLOW_LIGHT_STEPS))),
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
        voxel_store_glow(light, vec3u(place), normal, triangle, samples);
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
}
