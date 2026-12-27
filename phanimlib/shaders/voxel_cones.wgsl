/*
The light that reaches each place of the prepass from the surfaces around it, by tracing a few
cones through the voxel volume (Crassin and others, 2011).

rgb is what a white matte surface there reflects. Alpha is how much of its surroundings is open,
which is where light from the sky comes from.

A few cones wide enough to fill the hemisphere would leak, and blur a whole room into one texel.
So fs_trace takes narrow ones, in other directions for each texel of a pattern that repeats
every PATTERN texels, and fs_blur averages over exactly one period of it, as in
ambient_occlusion.wgsl. No noise is left, and no frame depends on another.
*/
#INSERT frame_uniforms.wgsl
#INSERT screen_surface.wgsl
#INSERT voxel_volume.wgsl

@group(0) @binding(1) var<uniform> volume: VoxelVolume;
// See inserts/prepass.wgsl
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var depths: texture_2d<f32>;
// See voxels.wgsl
@group(0) @binding(4) var voxel_colors: texture_3d<f32>;
@group(0) @binding(5) var voxel_normals: texture_3d<f32>;
@group(0) @binding(6) var voxel_levels: texture_3d<f32>;
@group(0) @binding(7) var voxel_sampler: sampler;
// What fs_trace has drawn, for fs_blur
@group(0) @binding(8) var traced: texture_2d<f32>;

const PATTERN: i32 = 4;
// Cones for each texel. All those of a pattern together spread evenly over the hemisphere, by
// the cosine to the normal, so that each counts the same.
const CONES: i32 = 6;
const GOLDEN_RATIO: f32 = 0.61803398875;
const TAU: f32 = 6.28318530718;
// How wide a sample is, as a share of the distance along its cone. Wider ones are smoother
// around small lamps, but reach through walls, see PLANS/PLAN.md, phase IV-B.
const FOOTPRINT: f32 = 0.35;
// The widest sample, as a share of the volume. One which holds both the floor and the ceiling of
// a room shows only the back of the one that is met first.
const WIDEST: f32 = 0.125;
// How far off the surface cones start, in voxels, or they would meet it
const START_ABOVE: f32 = 1.0;
// Where the first sample lies along the cone, in voxels
const START_ALONG: f32 = 1.0;
// The space between samples, in texels
const STRIDE: f32 = 1.5;
// Samples can miss a part of a thin wall, so what they find counts for more than that
const COUNTED: f32 = 1.5;
// A cone which is as good as blocked ends
const OPAQUE: f32 = 0.98;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

/* How much a sample finds of the surface that its cone started from, which it may still
touch. The distance to it is in texels, and so is how far a blended texel reaches, which is
farther if the surface leans. */
fn own_blocks(distance: f32, normal: vec3f) -> f32 {
    let size = abs(normal);
    let most = max(size.x, max(size.y, size.z));
    return clamp(1.0 + (0.5 * (size.x + size.y + size.z) - distance) / most, 0.0, 1.0);
}

/* What is left of a sample without a surface that blocks some of it by itself. A sample that is
blocked completely stays so, since a wall may stand on that surface. */
fn without_own(found: vec4f, own: f32) -> vec4f {
    let left = clamp((found.a - own) / max(1.0 - own, 0.05), 0.0, 1.0);
    return found * left / max(found.a, 1e-4);
}

/* The voxels themselves around a place from 0 to 1, as seen along a direction. */
fn sample_voxels(place: vec3f, direction: vec3f, start: vec3f, start_normal: vec3f) -> vec4f {
    let half_texel = 0.5 / f32(volume.count);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let low = vec3f(0.5 * inside.x, inside.yz);
    let one = textureSampleLevel(voxel_colors, voxel_sampler, low, 0.0);
    let other = textureSampleLevel(voxel_colors, voxel_sampler, low + vec3f(0.5, 0.0, 0.0), 0.0);
    // Over the filled voxels alone, since empty ones have no normal
    let normal = textureSampleLevel(voxel_normals, voxel_sampler, inside, 0.0).xyz
        / max(one.a, 1e-3);
    let cosine = dot(normal, direction);
    let certain = cosine / max(length(normal), 1e-3);
    let found = mix(one, other, clamp(0.5 + 4.0 * certain, 0.0, 1.0))
        * voxel_blocks(cosine, normal);
    let away = dot(place - start, start_normal) * f32(volume.count) + START_ABOVE;
    return without_own(
        found,
        own_blocks(away, start_normal) * voxel_blocks(dot(direction, start_normal), start_normal),
    );
}

/* The same for a blurred level, where 0 is the first of them. */
fn sample_level(
    place: vec3f, direction: vec3f, level: f32, start: vec3f, start_normal: vec3f,
) -> vec4f {
    let half_texel = 0.5 * exp2(ceil(level)) / f32(volume.count / 2u);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let tile = select(vec3f(0.0, 2.0, 4.0), vec3f(1.0, 3.0, 5.0), direction < vec3f(0.0));
    let shares = abs(direction);
    let away = dot(place - start, start_normal) * f32(volume.count) + START_ABOVE;
    let own = own_blocks(away / exp2(level + 1.0), start_normal);
    // Of one that leans, some axes show the front, though the cone leaves it
    let size = abs(start_normal);
    let shown = size / max(size.x, max(size.y, size.z));
    var sum = vec4f(0.0);
    for (var axis = 0; axis < 3; axis++) {
        let at = vec3f((tile[axis] + inside.x) / 6.0, inside.yz);
        let found = textureSampleLevel(voxel_levels, voxel_sampler, at, level);
        sum += shares[axis] * without_own(found, own * shown[axis]);
    }
    return sum;
}

fn trace_cone(start: vec3f, direction: vec3f, normal: vec3f) -> vec4f {
    let step = 1.0 / f32(volume.count);
    let last_level = log2(WIDEST * f32(volume.count));
    var met = vec4f(0.0);
    var along = START_ALONG * step;
    while (met.a < OPAQUE) {
        let place = start + along * direction;
        if (any(place < vec3f(0.0)) || any(place > vec3f(1.0))) {
            break;
        }
        // Whole levels only, which cost half as much as blended ones. The pattern hides it.
        let level = clamp(round(log2(FOOTPRINT * along / step)), 0.0, last_level);
        let texel = step * exp2(level);
        var found: vec4f;
        if (level < 1.0) {
            found = sample_voxels(place, direction, start, normal);
        } else {
            found = sample_level(place, direction, level - 1.0, start, normal);
        }
        // What is found is met along the width of a texel
        met = voxel_add(met, found * STRIDE * COUNTED);
        along += STRIDE * texel;
    }
    return met;
}

@fragment
fn fs_trace(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let normal = normalize(textureLoad(normals, pixel, 0).xyz);
    let seen = screen_place((vec2f(pixel) + 0.5) / vec2f(textureDimensions(depths)), w);
    // frame.view turns and scales evenly, so its transpose undoes it but for the scale
    let turn = mat3x3f(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
    let point = frame.camera_position + (seen * turn) / dot(turn[0], turn[0]);

    let size = volume.voxel * f32(volume.count);
    let start = (point + START_ABOVE * volume.voxel * normal - volume.low) / size;
    if (any(start < vec3f(0.0)) || any(start > vec3f(1.0))) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(normal.z) < 0.7);
    let tangent = normalize(cross(helper, normal));
    let other = cross(normal, tangent);
    let cell = pixel % PATTERN;
    let place_in_pattern = ((cell.x + cell.y) % PATTERN) * PATTERN + cell.x;
    var sum = vec4f(0.0);
    for (var i = 0; i < CONES; i++) {
        // A spiral of Fibonacci
        let index = f32(i * PATTERN * PATTERN + place_in_pattern);
        let away = (index + 0.5) / f32(CONES * PATTERN * PATTERN);
        let angle = TAU * fract(index * GOLDEN_RATIO);
        let direction = sqrt(1.0 - away) * normal
            + sqrt(away) * (cos(angle) * tangent + sin(angle) * other);
        sum += trace_cone(start, direction, normal);
    }
    sum /= f32(CONES);
    return vec4f(sum.rgb, 1.0 - min(sum.a, 1.0));
}

@fragment
fn fs_blur(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let size = vec2i(textureDimensions(depths));
    let place = screen_place((vec2f(pixel) + 0.5) / vec2f(size), w);
    let normal = textureLoad(normals, pixel, 0).xyz;
    let view_normal = normalize((frame.view * vec4f(normal, 0.0)).xyz);
    let texel_size = screen_texel_size(w, f32(size.y));
    var sum = vec4f(0.0);
    var weights = 0.0;
    // One period, centered on the pixel by halving the texels at both ends
    let half = PATTERN / 2;
    for (var y = -half; y <= half; y++) {
        for (var x = -half; x <= half; x++) {
            let other = pixel + vec2i(x, y);
            if (any(other < vec2i(0)) || any(other >= size)) {
                continue;
            }
            let other_w = textureLoad(depths, other, 0).r;
            if (other_w <= 0.0) {
                continue;
            }
            let ends = select(vec2f(1.0), vec2f(0.5), abs(vec2i(x, y)) == vec2i(half));
            let other_place = screen_place((vec2f(other) + 0.5) / vec2f(size), other_w);
            let weight = ends.x * ends.y
                * screen_same_surface(place, view_normal, other_place, texel_size);
            sum += weight * textureLoad(traced, other, 0);
            weights += weight;
        }
    }
    return sum / max(weights, 1e-6);
}
