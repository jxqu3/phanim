
/*
The end of the voxel shader of a material, which shader::voxel_variant makes of its main one:
what a fragment stores in place of returning it.
*/
@group(3) @binding(0) var<uniform> voxel_volume: VoxelVolume;
@group(3) @binding(1) var<storage, read_write> voxel_sums: array<atomic<u32>>;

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

// Which share of the color of a fragment is not reflected. pbr_finish sets it, and what is not
// lit at all counts as glowing.
var<private> voxel_glows: vec3f = vec3f(1.0);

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
    atomicAdd(&voxel_sums[first + 4u], u32(round(weight * steps)));
    let brightest = max(light.r, max(light.g, light.b));
    if (brightest <= 0.0) {
        return;
    }
    let bounded = light * min(1.0, f32(VOXEL_BRIGHTEST) / brightest);
    atomicAdd(&voxel_sums[first + 3u], u32(round(weight * steps)));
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
    if (atomicAdd(&voxel_sums[VOXEL_SIDES * index + side], 1u) >= VOXEL_MOST_FRAGMENTS) {
        return;
    }
    if (samples > 0u) {
        let light = max(color.rgb * voxel_glows, vec3f(0.0));
        voxel_store_glow(light, vec3u(place), normal, triangle, samples);
    }
    let reflected = color.rgb * (1.0 - voxel_glows);
    let brightest = max(reflected.r, max(reflected.g, reflected.b));
    let light = reflected * min(1.0, f32(VOXEL_BRIGHTEST) / max(brightest, 1e-6));
    let steps = vec3u(round(light * f32(VOXEL_STEPS)));
    let turned = vec3i(round(kept * f32(VOXEL_STEPS)));
    let first = voxel_sums_at(index, count);
    for (var i = 0u; i < 3u; i++) {
        atomicAdd(&voxel_sums[first + 3u * side + i], steps[i]);
        atomicAdd(&voxel_sums[first + 6u + i], bitcast<u32>(turned[i]));
    }
}

// Cones of each fragment for the second bounce. Fragments next to each other have other ones,
// which repeat every CELLS half voxels.
const VOXEL_BOUNCE_CONES: i32 = 4;
const VOXEL_BOUNCE_CELLS: i32 = 4;

/* The light that reaches a surface from the others, and from the sky past them. */
fn voxel_bounce(point: vec3f, normal: vec3f) -> vec3f {
    let half_voxels = vec3i(floor(2.0 * point / voxel_volume.voxel));
    let cell = half_voxels & vec3i(VOXEL_BOUNCE_CELLS - 1);
    let place = cell.x + VOXEL_BOUNCE_CELLS * (cell.y + VOXEL_BOUNCE_CELLS * cell.z);
    let places = VOXEL_BOUNCE_CELLS * VOXEL_BOUNCE_CELLS * VOXEL_BOUNCE_CELLS;
    var light = vec3f(0.0);
    for (var i = 0; i < VOXEL_BOUNCE_CONES; i++) {
        let index = f32(i * places + place);
        let direction = voxel_direction(normal, index, f32(VOXEL_BOUNCE_CONES * places));
        let met = voxel_trace(
            point, normal, direction, VOXEL_FOOTPRINT,
            fract((index + 0.5) * VOXEL_PLASTIC_RATIO), fract((index + 0.5) * VOXEL_PLASTIC_SQUARE),
        );
        light += met.rgb + (1.0 - min(met.a, 1.0)) * voxel_sky(direction);
    }
    return light / f32(VOXEL_BOUNCE_CONES);
}

/* What a PBR surface sends out to all sides, as light that bounces: that of the three lights,
and for the second bounce also what the other surfaces send to it.
A metal counts as a matte surface of its color. Emission is added by the shader as always. */
fn pbr_voxel_lighting(albedo: vec3f, point: vec3f, normal_in: vec3f) -> vec3f {
    let normal = pbr_safe_normal(normal_in, vec3f(0.0, 0.0, 1.0));
    let visible = pbr_shadows(point, normal);
    let light = visible.x * max(dot(normal, pbr_safe_normal(frame.light_position - point, normal)), 0.0)
            * frame.key_color.a * written_to_linear(frame.key_color.rgb)
        + visible.y * max(dot(normal, pbr_safe_normal(frame.fill_position - point, normal)), 0.0)
            * frame.fill_intensity * written_to_linear(frame.fill_color.rgb)
        + visible.z * max(dot(normal, pbr_safe_normal(frame.rim_position - point, normal)), 0.0)
            * frame.rim_intensity * written_to_linear(frame.rim_color.rgb);
    var color = albedo * light / PBR_PI;
    if (voxel_volume.adds_bounce > 0u) {
        color += albedo * voxel_bounce(point, normal);
    }
    return color;
}
