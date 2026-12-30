/*
The raster shadows of the key, fill and rim light, for PBR surfaces (pbr.wgsl) and for voxels
(voxel_light.wgsl). Whoever inserts this has the frame and the lighting uniforms.
*/
// The key, fill and rim light, which have a layer of the shadow map each
const PBR_LIGHTS: u32 = 3u;
const PBR_SHADOW_SEARCH_TAPS: i32 = 16;
// Both kinds of taps, where shadows are only looked up along thin lines, see pbr_is_thin
const PBR_SHADOW_THIN_SEARCH_TAPS: i32 = 8;
const PBR_SHADOW_THIN_TAPS: f32 = 32.0;
// How often the search for them is narrowed down first
const PBR_SHADOW_NARROWINGS: i32 = 4;
// Half-shadows are not wider than those of something at this share of the distance
const PBR_SHADOW_NEAREST: f32 = 0.25;
// Turned off for voxels, see voxel_light.rs, which are wider than the edge of most shadows
const PBR_SOFT_SHADOWS: bool = true;

@group(0) @binding(1) var shadow_sampler: sampler_comparison;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
// Blends the comparisons of four texels
@group(0) @binding(8) var shadow_soft_sampler: sampler_comparison;
// The nearest depth of 2 by 2 texels of the shadow map, then of 4 by 4 and so on
@group(0) @binding(9) var shadow_nearest: texture_2d_array<f32>;

// What glass lets through on the way from each light, and how far from the light the nearest of it is,
// see shadow_tint.wgsl
@group(0) @binding(18) var shadow_tints: texture_2d_array<f32>;
// Only pipelines for frames with such shadows turn this on
override PBR_HAS_TINTS: bool = false;
const PBR_TINT_SEARCH_TAPS: i32 = 8;
const PBR_TINT_TAPS: i32 = 16;

// The normal before normal mapping, for shaders that have one. See pbr_horizon.
var<private> pbr_surface_normal: vec3f = vec3f(0.0);
// How much of each light gets here, as far as that is known already, or below 0
var<private> pbr_known_shadows: vec3f = vec3f(-1.0);
// Whether that is known all around here, and only not good enough for this pixel. Then it is on
// a narrow edge, where fewer taps leave no bands.
var<private> pbr_is_thin: bool = false;
// Whether surfaces take all that they need of the screen as it is there, also at the edges of
// shadows. Only pipelines for surfaces in the prepass turn this on, see pbr_read_blended.
override PBR_ONLY_SCREEN: bool = false;

fn pbr_safe_normal(direction: vec3f, fallback: vec3f) -> vec3f {
    let length2 = dot(direction, direction);
    if (length2 < 1e-12) {
        return fallback;
    }
    return direction * inverseSqrt(length2);
}

/* How much of a light reaches a point, from the light's raster shadow map. The normal has
to face the light. Points outside the map are lit. */
fn pbr_shadow(light: u32, point: vec3f, normal_in: vec3f, light_position: vec3f) -> f32 {
    // The tangent of the cone's half-angle, the bias, the radius of the light and the most
    // taps of the filter for soft shadows
    let settings = lighting.shadow_settings[light];
    if (settings.x <= 0.0) {
        return 1.0;
    }
    // A normal map would shift neighboring pixels by different amounts
    let mapped = all(pbr_surface_normal == vec3f(0.0));
    let normal = select(pbr_surface_normal, normal_in, mapped);
    let first = 4u * light;
    let view = mat4x4f(
        lighting.shadow_columns[first], lighting.shadow_columns[first + 1u],
        lighting.shadow_columns[first + 2u], lighting.shadow_columns[first + 3u],
    );
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    let softness = max(frame.shadow_softness, 0.0);
    let is_soft = PBR_SOFT_SHADOWS && settings.z > 0.0;
    let rings = select(clamp(ceil(softness), 0.0, 4.0), 0.0, is_soft);

    // Look up the shadow a little above the surface, as far as the depth of a slanted surface
    // may differ within the taps of the filter, or the surface would shadow itself
    let n_dot_l = dot(normal, pbr_safe_normal(light_position - point, normal));
    let slant = sqrt(clamp(1.0 - n_dot_l * n_dot_l, 0.0, 1.0));
    let texel_size = 2.0 * settings.x * max((view * vec4f(point, 1.0)).w, 0.0) * texel;
    let above = point + normal * texel_size * (0.5 + (1.5 + rings) * slant);

    let clip = view * vec4f(above, 1.0);
    if (clip.w <= 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let reference = ndc.z - settings.y;
    if (is_soft) {
        // How the depth of the surface's plane changes across the map, which is linear
        let across = vec3f(view[0].x, view[1].x, view[2].x);
        let up = vec3f(view[0].y, view[1].y, view[2].y);
        let height = max(dot(normal, light_position - above), 1e-3 * clip.w);
        let slope = vec2f(dot(normal, across), -dot(normal, up))
            * (2.0 * settings.x * settings.x * lighting.shadow_depth[light].y / height);
        return pbr_soft_shadow(light, uv, reference, clip.w, slope, texel);
    }
    if (softness <= 0.0) {
        return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, light, reference);
    }
    // The taps sit one texel apart (spaced taps skip texels and show a comb pattern) and
    // softness adds rings of taps: 1 is 3x3, 2 is 5x5, up to 9x9.
    let radius = i32(rings);
    var visibility = 0.0;
    var samples = 0.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            visibility += textureSampleCompareLevel(
                shadow_map, shadow_sampler,
                uv + vec2f(f32(x), f32(y)) * texel,
                light, reference,
            );
            samples += 1.0;
        }
    }
    return visibility / samples;
}

/* The nearest depth in the four texels of a level of shadow_nearest around a place. */
fn pbr_shadow_nearest(light: u32, uv: vec2f, level: i32) -> f32 {
    let size = vec2f(textureDimensions(shadow_nearest, level));
    let last = vec2i(size) - 1;
    let low = vec2i(floor(uv * size - 0.5));
    let first = clamp(low, vec2i(0), last);
    let second = clamp(low + 1, vec2i(0), last);
    return min(
        min(
            textureLoad(shadow_nearest, first, light, level).r,
            textureLoad(shadow_nearest, second, light, level).r,
        ),
        min(
            textureLoad(shadow_nearest, vec2i(first.x, second.y), light, level).r,
            textureLoad(shadow_nearest, vec2i(second.x, first.y), light, level).r,
        ),
    );
}

/* The shadow of a light with a radius: look for what is in the way, take the width of the
half-shadow from how far away that is, and filter the map with this width (PCSS). The pattern
of the taps is the same for every pixel, since nothing would hide the noise of another one.
slope is how the depth of the surface changes with uv. Only where that brings a tap nearer to
the light it counts, so that a surface which curves away does not shadow itself. */
fn pbr_soft_shadow(
    light: u32, uv: vec2f, reference: f32, distance: f32, slope: vec2f, texel: f32,
) -> f32 {
    let settings = lighting.shadow_settings[light];
    let depth = lighting.shadow_depth[light];
    // The half-shadow of something at a distance d from the light has this radius on the map,
    // times 1 / d - 1 / distance. Depth is linear in 1 / d.
    let light_size = settings.z / (2.0 * settings.x);
    let size = f32(textureDimensions(shadow_map).x);
    let last_level = i32(textureNumLevels(shadow_nearest)) - 1;

    // Narrow the search down to the half-shadow of the nearest thing within it
    var search = light_size * (1.0 / PBR_SHADOW_NEAREST - 1.0) / distance;
    for (var i = 0; i < PBR_SHADOW_NARROWINGS; i++) {
        let level = i32(ceil(log2(max(search * size, 1.0))));
        let nearest = pbr_shadow_nearest(light, uv, min(level, last_level));
        if (nearest >= reference) {
            return 1.0;
        }
        search = min(
            search, light_size * ((depth.x - nearest) / depth.y - 1.0 / distance),
        );
    }

    // Steps of the golden angle spread the taps evenly over a disk
    let turn = mat2x2f(-0.73736888, 0.67549029, -0.67549029, -0.73736888);
    var direction = vec2f(1.0, 0.0);
    var width = texel;
    if (search > 2.0 * texel) {
        let looks = select(PBR_SHADOW_SEARCH_TAPS, PBR_SHADOW_THIN_SEARCH_TAPS, pbr_is_thin);
        // Each tap reads the nearest depth of about its share of the disk, so nothing thin
        // slips through
        let level = clamp(i32(log2(search * size / sqrt(f32(looks)))), 0, last_level);
        let level_size = vec2f(textureDimensions(shadow_nearest, level));
        // What the depth of the surface changes by from the center of such a texel
        let slack = dot(abs(slope), 0.5 / level_size - 0.5 * texel);
        var blockers = 0.0;
        var blocker_depth = 0.0;
        for (var i = 0; i < looks; i++) {
            let place = uv + direction * search
                * sqrt((f32(i) + 0.5) / f32(looks));
            direction = turn * direction;
            let cell = clamp(floor(place * level_size), vec2f(0.0), level_size - 1.0);
            let found = textureLoad(shadow_nearest, vec2i(cell), light, level).r;
            let shift = (cell + 0.5) / level_size - uv;
            if (found < reference + min(dot(slope, shift), 0.0) - slack) {
                blockers += 1.0;
                blocker_depth += found;
            }
        }
        if (blockers > 0.0) {
            let inverse = (depth.x - blocker_depth / blockers) / depth.y;
            width = max(light_size * (inverse - 1.0 / distance), texel);
        }
    }

    // Each tap blends across two texels. With more space between them there would be bands.
    let most_taps = select(settings.w, min(settings.w, PBR_SHADOW_THIN_TAPS), pbr_is_thin);
    let taps = i32(clamp(3.0 * width * size, 8.0, max(most_taps, 8.0)));
    direction = vec2f(1.0, 0.0);
    var visibility = 0.0;
    for (var i = 0; i < taps; i++) {
        // From the rim inwards: where all of that is dark, so is the rest
        if (3 * i > taps && visibility == 0.0) {
            return 0.0;
        }
        let shift = direction * width * sqrt(1.0 - (f32(i) + 0.5) / f32(taps));
        direction = turn * direction;
        visibility += textureSampleCompareLevel(
            shadow_map, shadow_soft_sampler, uv + shift, light,
            reference + min(dot(slope, shift), 0.0),
        );
    }
    return visibility / f32(taps);
}

/* What a texel of shadow_tints lets through to a place this far from the light. */
fn pbr_tint_at(light: u32, texel: vec2f, distance: f32) -> vec3f {
    let last = vec2f(textureDimensions(shadow_tints)) - 1.0;
    let found = textureLoad(shadow_tints, vec2i(clamp(texel, vec2f(0.0), last)), light, 0);
    return select(vec3f(1.0), found.rgb, found.a < distance);
}

/* The color of the light that glass in its way lets through. */
fn pbr_shadow_tint(light: u32, point: vec3f, normal: vec3f) -> vec3f {
    let settings = lighting.shadow_settings[light];
    if (settings.x <= 0.0) {
        return vec3f(1.0);
    }
    let first = 4u * light;
    let view = mat4x4f(
        lighting.shadow_columns[first], lighting.shadow_columns[first + 1u],
        lighting.shadow_columns[first + 2u], lighting.shadow_columns[first + 3u],
    );
    let size = f32(textureDimensions(shadow_tints).x);
    let texel_size = 2.0 * settings.x * max((view * vec4f(point, 1.0)).w, 0.0) / size;
    let clip = view * vec4f(point + texel_size * normal, 1.0);
    if (clip.w <= 1e-6) {
        return vec3f(1.0);
    }
    let uv = vec2f(0.5 + 0.5 * clip.x / clip.w, 0.5 - 0.5 * clip.y / clip.w);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) {
        return vec3f(1.0);
    }
    let place = uv * size;
    // 16 bits hold the distance to a two thousandth
    let distance = 0.998 * clip.w - texel_size;
    let turn = mat2x2f(-0.73736888, 0.67549029, -0.67549029, -0.73736888);
    var direction = vec2f(1.0, 0.0);
    var width = 0.0;
    if (settings.z > 0.0) {
        // As pbr_soft_shadow does: how far away is what is in the way?
        let light_size = settings.z / (2.0 * settings.x) * size;
        let search = light_size * (1.0 / PBR_SHADOW_NEAREST - 1.0) / clip.w;
        let last = vec2f(size - 1.0);
        var nearest = distance;
        for (var i = 0; i < PBR_TINT_SEARCH_TAPS; i++) {
            let shift = direction * search * sqrt(f32(i) / f32(PBR_TINT_SEARCH_TAPS));
            direction = turn * direction;
            let texel = vec2i(clamp(place + shift, vec2f(0.0), last));
            nearest = min(nearest, textureLoad(shadow_tints, texel, light, 0).a);
        }
        width = light_size * (1.0 / max(nearest, 1e-6) - 1.0 / distance);
    }
    if (width <= 1.0) {
        // Blend the four nearest texels
        let corner = floor(place - 0.5);
        let along = place - 0.5 - corner;
        let upper = mix(
            pbr_tint_at(light, corner, distance),
            pbr_tint_at(light, corner + vec2f(1.0, 0.0), distance), along.x,
        );
        let lower = mix(
            pbr_tint_at(light, corner + vec2f(0.0, 1.0), distance),
            pbr_tint_at(light, corner + vec2f(1.0, 1.0), distance), along.x,
        );
        return mix(upper, lower, along.y);
    }
    var sum = vec3f(0.0);
    for (var i = 0; i < PBR_TINT_TAPS; i++) {
        let shift = direction * width * sqrt((f32(i) + 0.5) / f32(PBR_TINT_TAPS));
        direction = turn * direction;
        sum += pbr_tint_at(light, place + shift, distance);
    }
    return sum / f32(PBR_TINT_TAPS);
}

fn pbr_light_position(light: u32) -> vec3f {
    if (light == 1u) {
        return frame.fill_position;
    }
    return select(frame.light_position, frame.rim_position, light == 2u);
}

/* pbr_shadow of the key, fill and rim light, where they reach this side of the surface. */
fn pbr_shadows(point: vec3f, normal: vec3f) -> vec3f {
    var visibility = vec3f(1.0);
    for (var light = 0u; light < PBR_LIGHTS; light++) {
        if (lighting.shadow_settings[light].x <= 0.0) {
            continue;
        }
        let position = pbr_light_position(light);
        if (dot(normal, position - point) > 0.0) {
            var visible = pbr_known_shadows[light];
            if (!PBR_ONLY_SCREEN && visible < 0.0) {
                visible = pbr_shadow(light, point, normal, position);
            }
            visibility = select(
                visibility, vec3f(visible), vec3u(light) == vec3u(0u, 1u, 2u),
            );
        }
    }
    return visibility;
}
