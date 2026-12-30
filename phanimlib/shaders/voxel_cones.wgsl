/*
The light that reaches each place of the prepass from the surfaces around it, by tracing a few
cones through the voxel volume (Crassin and others, 2011).

rgb is what a white matte surface there reflects, also of the sky and the ambient light where a
cone meets nothing. Alpha is how much of its surroundings is open.

A few cones wide enough to fill the hemisphere would leak, and blur a whole room into one texel.
So fs_trace takes narrow ones, in other directions for each texel of a pattern that repeats
every PATTERN texels, and the blurs average over whole periods of it, as in
ambient_occlusion.wgsl. No noise is left, and no frame depends on another.

With a voxel_grid.cone_step of 2, all of that is done for every second texel of the prepass along
both axes, and fs_widen fills in the others.
*/
#INSERT frame_uniforms.wgsl
#INSERT screen_surface.wgsl
#INSERT sky_filter.wgsl
const VOXEL_BLENDS_LEVELS: bool = false;
const VOXEL_FINDS_METALS: bool = false;
#INSERT voxel_trace.wgsl
#INSERT lamps.wgsl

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
@group(0) @binding(10) var<uniform> lamps: Lamps;
// How much of the lamps' light gets there, for the blurs
@group(0) @binding(11) var lamps_reach: texture_2d<f32>;

// A power of two. The blurs are made for 8.
const PATTERN: i32 = 8;
// How wide cones to lamps are, as a share of the lamp, and at least. They end at other places of
// it for each texel, which together cover it.
const LAMP_FOOTPRINT: f32 = 0.5;
const LAMP_LEAST_FOOTPRINT: f32 = 0.3;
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

/* A place that the prepass has drawn, or w = 0. */
struct Seen {
    point: vec3f,
    w: f32,
    normal: vec3f,
    // The place of its texel in the pattern
    number: i32,
}

/* The place that a texel of the prepass shows, for a cell of the pattern. */
fn seen_at(texel: vec2i, pixel: vec2i) -> Seen {
    var seen: Seen;
    seen.w = textureLoad(depths, texel, 0).r;
    if (seen.w <= 0.0) {
        return seen;
    }
    seen.normal = normalize(textureLoad(normals, texel, 0).xyz);
    seen.point = screen_point((vec2f(texel) + 0.5) / vec2f(textureDimensions(depths)), seen.w);

    let cell = pixel % PATTERN;
    // The order of Bayer, in which texels next to each other are far apart
    for (var bit = 1; bit < PATTERN; bit *= 2) {
        let odd = vec2i((cell.x ^ cell.y) & bit, cell.y & bit) / bit;
        seen.number = 4 * seen.number + 2 * odd.x + odd.y;
    }
    return seen;
}

@fragment
fn fs_trace(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let seen = seen_at(i32(voxel_grid.cone_step) * pixel, pixel);
    if (seen.w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    // All cones of a pattern together spread evenly over the hemisphere
    let cones = i32(voxel_grid.cones);
    let all_cones = f32(cones * PATTERN * PATTERN);
    var light = vec3f(0.0);
    var open = 0.0;
    for (var i = 0; i < cones; i++) {
        let index = f32(i * PATTERN * PATTERN + seen.number);
        let direction = voxel_direction(seen.normal, index, all_cones);
        let met = voxel_trace(
            seen.point, seen.normal, direction, VOXEL_FOOTPRINT,
            fract((index + 0.5) * VOXEL_PLASTIC_RATIO), fract((index + 0.5) * VOXEL_PLASTIC_SQUARE),
        );
        let left = 1.0 - min(met.a, 1.0);
        light += met.rgb * voxel_grid.intensity + left * voxel_sky(direction);
        open += left;
    }
    return vec4f(light, open) / f32(cones);
}

struct Lit {
    @location(0) light: vec4f,
    // How much of the lamps' light gets there
    @location(1) reach: f32,
}

/* The light of the listed lamps, which fs_trace adds to. What nothing blocks is exact. A texel
looks for shadows only on the way to a few lamps, chosen by how much light they give there, so the
time does not grow with their number. Which ones, and which places of them, repeats with the
pattern. */
@fragment
fn fs_lamps(@builtin(position) position: vec4f) -> Lit {
    let pixel = vec2i(position.xy);
    let seen = seen_at(i32(voxel_grid.cone_step) * pixel, pixel);
    if (seen.w <= 0.0) {
        return Lit(vec4f(0.0), 1.0);
    }
    var lights: array<vec4f, LAMP_MOST>;
    var all_light = vec4f(0.0);
    for (var i = 0u; i < lamps.count; i++) {
        let light = lamp_share(lamps.each[i], seen.point, seen.normal) * lamps.each[i].light;
        lights[i] = vec4f(light, dot(light, LAMP_LUMINANCE));
        all_light += lights[i];
    }
    if (all_light.a <= 0.0) {
        return Lit(vec4f(0.0), 1.0);
    }

    let cones = min(lamps.cones, lamps.count);
    let traces_all = cones == lamps.count;
    var traced = vec4f(0.0);
    var reached = vec4f(0.0);
    var lamp = 0u;
    var below = 0.0;
    for (var i = 0u; i < cones; i++) {
        let index = f32(i * u32(PATTERN * PATTERN)) + f32(seen.number) + 0.5;
        var light = lights[i];
        if (traces_all) {
            lamp = i;
        } else {
            // Equal steps along the sum of all, so one walk serves all cones
            let step = all_light.a / f32(cones);
            let place = (f32(i) + (f32(seen.number) + 0.5) / f32(PATTERN * PATTERN)) * step;
            while (lamp + 1u < lamps.count && place >= below + lights[lamp].a) {
                below += lights[lamp].a;
                lamp++;
            }
            light = lights[lamp] * step / max(lights[lamp].a, 1e-20);
        }
        if (light.a <= 0.0) {
            continue;
        }
        let square = fract(index * vec2f(VOXEL_PLASTIC_RATIO, VOXEL_PLASTIC_SQUARE));
        let way = lamp_place(lamps.each[lamp], seen.point, seen.normal, square);
        let width = LAMP_FOOTPRINT * lamp_width(lamps.each[lamp]) / max(length(way), 1e-6);
        let reaches = voxel_reaches(
            seen.point, seen.normal, way, lamps.each[lamp].radius,
            lamp_facing(lamps.each[lamp]),
            clamp(width, LAMP_LEAST_FOOTPRINT, VOXEL_FOOTPRINT),
            fract(index * VOXEL_GOLDEN_RATIO), square.x,
        );
        traced += light;
        reached += reaches * light;
    }
    let reach = select(1.0, reached.a / max(traced.a, 1e-20), traced.a > 0.0);
    // The others are as visible as those on average, so light that nothing blocks has no pattern
    let light = reached.rgb + reach * (all_light.rgb - traced.rgb);
    return Lit(vec4f(light, 0.0), reach);
}

/* Average what is drawn on the same surface around a pixel, with weights of 1, 2 and 1 along both
axes. That removes whatever repeats every two steps. */
fn blur(position: vec4f, step: i32, with_lamps: bool) -> Lit {
    let apart = i32(voxel_grid.cone_step);
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, apart * pixel, 0).r;
    if (w <= 0.0) {
        return Lit(vec4f(0.0, 0.0, 0.0, 1.0), 1.0);
    }
    let size = vec2i(textureDimensions(depths));
    let place = screen_place((vec2f(apart * pixel) + 0.5) / vec2f(size), w);
    let normal = textureLoad(normals, apart * pixel, 0).xyz;
    let view_normal = normalize((frame.view * vec4f(normal, 0.0)).xyz);
    let texel_size = f32(apart) * screen_texel_size(w, f32(size.y));
    var sum = vec4f(0.0);
    var arrived = 0.0;
    var weights = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let other = pixel + step * vec2i(x, y);
            let texel = apart * other;
            if (any(texel < vec2i(0)) || any(texel >= size)) {
                continue;
            }
            // 16 bits of depth are enough here, and come with the normal
            let found = textureLoad(normals, texel, 0);
            if (found.w <= 0.0) {
                continue;
            }
            let ends = select(vec2f(1.0), vec2f(0.5), abs(vec2i(x, y)) == vec2i(1));
            let other_place = screen_place((vec2f(texel) + 0.5) / vec2f(size), found.w);
            // A curved surface leaves its plane, but turns only a little
            let facing = max(dot(normal, found.xyz), 0.0);
            let reach = texel_size * (1.0 + CURVED * f32(step) * length(vec2f(vec2i(x, y))));
            let weight = ends.x * ends.y * pow(facing, 8.0)
                * screen_same_surface(place, view_normal, other_place, reach);
            sum += weight * textureLoad(traced, other, 0);
            if (with_lamps) {
                arrived += weight * textureLoad(lamps_reach, other, 0).r;
            }
            weights += weight;
        }
    }
    return Lit(sum / max(weights, 1e-6), arrived / max(weights, 1e-6));
}

/* The three blurs follow each other, for what repeats every 2, 4 and PATTERN texels. Voxels change
what the cones find almost as often as the pattern repeats, and these weights also remove most of
what is only close to it, where an even average would leave a grid. */
@fragment
fn fs_blur_2(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 1, false).light;
}

@fragment
fn fs_blur_4(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 2, false).light;
}

@fragment
fn fs_blur_8(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return blur(position, 4, false).light;
}

/* The same for frames with lamps. The last one leaves lamps_reach next to the ambient
occlusion. */
@fragment
fn fs_blur_lamps_2(@builtin(position) position: vec4f) -> Lit {
    return blur(position, 1, true);
}

@fragment
fn fs_blur_lamps_4(@builtin(position) position: vec4f) -> Lit {
    return blur(position, 2, true);
}

struct LitLast {
    @location(0) light: vec4f,
    @location(1) reach: vec4f,
}

@fragment
fn fs_blur_lamps_8(@builtin(position) position: vec4f) -> LitLast {
    let lit = blur(position, 4, true);
    return LitLast(lit.light, vec4f(0.0, lit.reach, 0.0, 0.0));
}

/* The light at every texel of the prepass, from that of the nearest ones that cones were traced
for. */
@fragment
fn fs_widen(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let apart = i32(voxel_grid.cone_step);
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let size = vec2i(textureDimensions(depths));
    let place = screen_place((vec2f(pixel) + 0.5) / vec2f(size), w);
    let normal = textureLoad(normals, pixel, 0).xyz;
    let view_normal = normalize((frame.view * vec4f(normal, 0.0)).xyz);
    let traced_size = vec2i(textureDimensions(traced));
    let first = pixel / apart;
    let last = min(first + 1, traced_size - 1);
    let right_lower = textureLoad(normals, apart * last, 0);
    let left_lower = textureLoad(normals, apart * vec2i(first.x, last.y), 0);
    let right_upper = textureLoad(normals, apart * vec2i(last.x, first.y), 0);
    let left_upper = textureLoad(normals, apart * first, 0);
    let found = transpose(mat4x4f(left_lower, right_lower, right_upper, left_upper));
    let low = (vec2f(apart * first) + 0.5) / vec2f(size);
    let high = (vec2f(apart * last) + 0.5) / vec2f(size);
    let shift = screen_blend(
        mix(vec4f(low.x), vec4f(high.x), SCREEN_RIGHT),
        mix(vec4f(low.y), vec4f(high.y), SCREEN_LOWER),
        found[3], normal.x * found[0] + normal.y * found[1] + normal.z * found[2],
        vec2f(pixel % apart) / f32(apart), place, view_normal,
        f32(apart) * screen_texel_size(w, f32(size.y)),
    );
    let at = (vec2f(first) + 0.5 + shift) / vec2f(traced_size);
    return textureSampleLevel(traced, voxel_sampler, at, 0.0);
}
