/*
The light that reaches each place of the prepass from the surfaces around it, by tracing a few
cones through the voxel volume (Crassin and others, 2011).

rgb is what a white matte surface there reflects, also of the sky where a cone meets nothing.
Alpha is how much of its surroundings is open.

A few cones wide enough to fill the hemisphere would leak, and blur a whole room into one texel.
So fs_trace takes narrow ones, in other directions for each texel of a pattern that repeats
every PATTERN texels, and the blurs average over whole periods of it, as in
ambient_occlusion.wgsl. No noise is left, and no frame depends on another.
*/
#INSERT frame_uniforms.wgsl
#INSERT screen_surface.wgsl
#INSERT sky_filter.wgsl
#INSERT voxel_trace.wgsl

@group(0) @binding(1) var<uniform> voxel_grid: VoxelGrid;
// See inserts/prepass.wgsl
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var depths: texture_2d<f32>;
// See voxels.wgsl
@group(0) @binding(4) var voxel_colors: texture_3d<f32>;
@group(0) @binding(5) var voxel_normals: texture_3d<f32>;
@group(0) @binding(6) var voxel_levels: texture_3d<f32>;
@group(0) @binding(7) var voxel_sampler: sampler;
// What the pass before has drawn, for the blurs
@group(0) @binding(8) var traced: texture_2d<f32>;
// See environment.wgsl
@group(0) @binding(9) var sky_cube: texture_cube<f32>;

// A power of two. The blurs are made for 8.
const PATTERN: i32 = 8;
// How far a surface may bend away from its plane and still be blurred, for each texel
const CURVED: f32 = 0.25;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

/* The voxels themselves, see voxel_sample_level. */
fn voxel_finest(
    cube: u32, place: vec3f, direction: vec3f, away: f32, start_normal: vec3f,
) -> vec4f {
    let half_texel = 0.5 / f32(voxel_grid.count);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let depth = (f32(cube) + inside.z) / f32(voxel_grid.cube_count);
    let low = vec3f(0.5 * inside.x, inside.y, depth);
    let one = textureSampleLevel(voxel_colors, voxel_sampler, low, 0.0);
    // Most of a volume is empty. Both sides have the same alpha.
    if (one.a <= 0.0) {
        return vec4f(0.0);
    }
    let other = textureSampleLevel(voxel_colors, voxel_sampler, low + vec3f(0.5, 0.0, 0.0), 0.0);
    // Over the filled voxels alone, since empty ones have no normal
    let normal = textureSampleLevel(
        voxel_normals, voxel_sampler, vec3f(inside.xy, depth), 0.0,
    ).xyz / max(one.a, 1e-3);
    let cosine = dot(normal, direction);
    let certain = cosine / max(length(normal), 1e-3);
    let found = mix(one, other, clamp(0.5 + 4.0 * certain, 0.0, 1.0))
        * voxel_blocks(cosine, normal);
    return voxel_without_own(
        found,
        voxel_own_blocks(away, start_normal)
            * voxel_blocks(dot(direction, start_normal), start_normal),
    );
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

    let cell = pixel % PATTERN;
    // The order of Bayer, in which texels next to each other are far apart
    var place_in_pattern = 0;
    for (var bit = 1; bit < PATTERN; bit *= 2) {
        let odd = vec2i((cell.x ^ cell.y) & bit, cell.y & bit) / bit;
        place_in_pattern = 4 * place_in_pattern + 2 * odd.x + odd.y;
    }
    // All cones of a pattern together spread evenly over the hemisphere
    let cones = i32(voxel_grid.cones);
    let all_cones = f32(cones * PATTERN * PATTERN);
    var light = vec3f(0.0);
    var open = 0.0;
    for (var i = 0; i < cones; i++) {
        let index = f32(i * PATTERN * PATTERN + place_in_pattern);
        let direction = voxel_direction(normal, index, all_cones);
        let met = voxel_trace(
            point, normal, direction, VOXEL_FOOTPRINT,
            fract((index + 0.5) * VOXEL_PLASTIC_RATIO), fract((index + 0.5) * VOXEL_PLASTIC_SQUARE),
        );
        let left = 1.0 - min(met.a, 1.0);
        light += met.rgb * voxel_grid.intensity + left * voxel_sky(direction);
        open += left;
    }
    return vec4f(light, open) / f32(cones);
}

/* Average what is drawn on the same surface around a pixel, with weights of 1, 2 and 1 along both
axes. That removes whatever repeats every two steps. */
fn blur(position: vec4f, step: i32) -> vec4f {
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
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let other = pixel + step * vec2i(x, y);
            if (any(other < vec2i(0)) || any(other >= size)) {
                continue;
            }
            // 16 bits of depth are enough here, and come with the normal
            let found = textureLoad(normals, other, 0);
            if (found.w <= 0.0) {
                continue;
            }
            let ends = select(vec2f(1.0), vec2f(0.5), abs(vec2i(x, y)) == vec2i(1));
            let other_place = screen_place((vec2f(other) + 0.5) / vec2f(size), found.w);
            // A curved surface leaves its plane, but turns only a little
            let facing = max(dot(normal, found.xyz), 0.0);
            let reach = texel_size * (1.0 + CURVED * f32(step) * length(vec2f(vec2i(x, y))));
            let weight = ends.x * ends.y * pow(facing, 8.0)
                * screen_same_surface(place, view_normal, other_place, reach);
            sum += weight * textureLoad(traced, other, 0);
            weights += weight;
        }
    }
    return sum / max(weights, 1e-6);
}

/* The three blurs follow each other, for what repeats every 2, 4 and PATTERN texels. Voxels change
what the cones find almost as often as the pattern repeats, and these weights also remove most of
what is only close to it, where an even average would leave a grid. */
@fragment
fn fs_blur_2(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 1);
}

@fragment
fn fs_blur_4(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 2);
}

@fragment
fn fs_blur_8(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 4);
}
