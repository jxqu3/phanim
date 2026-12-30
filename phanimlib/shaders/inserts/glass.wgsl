/*
Glass without ray tracing: what is seen through a surface with transmission, from the picture of all
that was drawn before it. shader::glass_variant puts this into pbr.wgsl, only for the pass of glass,
see crates/phanim-render/src/glass.rs.

A ray is bent where it enters, by the normal of the surface, and again where it leaves. The far side
was drawn ahead, so its place is known without tracing: the plane of the far side at one pixel tells
where to look next. From there the ray goes on across the screen, as reflections do, and where the
screen has nothing, it shows the voxels and the sky.

This pass has no use for what was found on the screen for solid surfaces, so three of those bindings
hold what it reads instead, which keeps within the 16 textures of small GPUs:
- screen_visibility is the picture behind the glass, with blurred levels,
- screen_normals the nearest depths of all that is solid, with smaller levels, and
- screen_bounced the normal and depth of the far side of each pixel's glass, 0 where there is none.
*/
#INSERT screen_trace.wgsl

// How often the plane of the far side is asked where the ray leaves
const GLASS_STEPS: i32 = 3;
// How far before the far side something solid is within the glass, as a share of the way through
// and in pixels
const GLASS_LEAST_INSIDE: f32 = 0.02;
const GLASS_LEAST_PIXELS: f32 = 2.0;
// The least cosine between a normal and the direction to the camera
const GLASS_LEAST_FACING: f32 = 0.02;
// Pixels at the edge of the screen in which a bent ray fades to what is around, as a share of it
const GLASS_EDGE_FADE: f32 = 0.05;
// The same for rays that turn back towards the camera, by the cosine to the line of sight
const GLASS_TURNS_BACK: f32 = 0.25;
// How far the picture is blurred for each part of alpha, as a share of the distance to it. As
// LOBE_WIDTH in reflections.wgsl.
const GLASS_LOBE_WIDTH: f32 = 0.8;
// The most levels by which it is blurred where neighboring pixels look far apart. At the edges
// between two faces they do too, but nothing there needs a blur.
const GLASS_MOST_SPREAD_LEVELS: f32 = 2.0;
// Reflections of voxels sharper than this would show them as blocks. Where they are only a small
// share of the light, wider and faster ones look the same.
const GLASS_LEAST_CONE_ROUGHNESS: f32 = 0.2;
const GLASS_FAINT_CONE_ROUGHNESS: f32 = 0.45;
const GLASS_FAINT_SHARE: f32 = 0.3;
// As GRAZING_ABOVE in reflections.wgsl
const GLASS_GRAZING_ABOVE: f32 = 1.0;
const GLASS_CONE_WIDENING: f32 = 2.0;
const GLASS_WIDEST_CONE: f32 = 1.0;

fn screen_nearest(texel: vec2i, level: i32) -> f32 {
    return screen_unpacked_depth(textureLoad(screen_normals, texel, level).rg);
}

fn screen_nearest_size(level: i32) -> vec2i {
    return vec2i(textureDimensions(screen_normals, level));
}

fn screen_nearest_levels() -> i32 {
    return i32(textureNumLevels(screen_normals));
}

/* The far side of the glass at a pixel. */
struct GlassFarSide {
    is_there: bool,
    point: vec3f,
    // Towards the camera, so into the glass
    normal: vec3f,
}

fn glass_far_side(place: vec2f, size: vec2f) -> GlassFarSide {
    let pixel = clamp(floor(place), vec2f(0.0), size - 1.0);
    let found = textureLoad(screen_bounced, vec2i(pixel), 0);
    let w = screen_unpacked_depth(found.zw);
    var far: GlassFarSide;
    far.is_there = w > 0.0;
    far.point = screen_point((pixel + 0.5) / size, w);
    far.normal = pbr_unpacked_normal(found.xy);
    return far;
}

/* A ray that has passed through the glass, or met something in it. */
struct GlassRay {
    point: vec3f,
    direction: vec3f,
    // What is left of its light, and what it gathered on the way
    left: vec3f,
    light: vec3f,
    // Whether the far side reflected all of it
    turned: bool,
    // Of the surface that it left last, on the side that it is on now
    normal: vec3f,
    // The place on the screen of something solid within the glass, with 1 / w, or 0
    inside: vec3f,
}

/* Follow a ray from the point where it enters to where it leaves. */
fn glass_pass(point: vec3f, normal: vec3f, view_dir: vec3f, size: vec2f, roughness: f32) -> GlassRay {
    let ior = clamp(mob.pbr_transmission.y, 1.0, 3.0);
    var ray = GlassRay(point, -view_dir, vec3f(1.0), vec3f(0.0), false, -normal, vec3f(0.0));
    let own = pixel_of(point, size);
    let across = glass_far_side(own.xy, size);
    // A pane has one side, and light goes straight on through it
    if (mob.pbr_light_options.w > 0.5 || !across.is_there) {
        return ray;
    }
    let bent = normalize(refract(-view_dir, normal, 1.0 / ior));
    var inside = distance(point, across.point);
    var leaves = -bent;
    for (var i = 0; i < GLASS_STEPS; i++) {
        let far = glass_far_side(pixel_of(point + inside * bent, size).xy, size);
        if (!far.is_there) {
            // Beside the glass, so it was too far
            inside *= 0.5;
            continue;
        }
        let to = far.point - point;
        let slope = dot(bent, far.normal);
        let along = select(dot(to, bent), dot(to, far.normal) / slope, slope < -0.05);
        inside = clamp(along, 0.0, 2.0 * length(to));
        leaves = far.normal;
    }
    ray.point = point + inside * bent;

    // Something solid may stand within
    let end = pixel_of(ray.point, size);
    let pixel = screen_texel_size(1.0 / end.z, size.y) / length(frame.view[0].xyz);
    let least = max(GLASS_LEAST_INSIDE * inside, GLASS_LEAST_PIXELS * pixel);
    let last = vec2i(size) - 1;
    let solid = min(
        screen_nearest(clamp(vec2i(own.xy), vec2i(0), last), 0),
        screen_nearest(clamp(vec2i(end.xy), vec2i(0), last), 0),
    );
    if (solid < 0.999 / end.z) {
        let hit = trace_screen(ScreenRay(own, end - own), size, false);
        let met = own + hit.along * (end - own);
        let place = screen_point(met.xy / size, 1.0 / met.z);
        // What the glass stands on is behind it, though it is as far away as its far side
        if (hit.certain > 0.5 && dot(place - ray.point, leaves) > least) {
            ray.inside = met;
            inside = min(distance(point, place), inside);
        }
    }
    ray.left = vec3f(exp(-max(mob.pbr_rt_samples.w, 0.0) * inside));
    ray.direction = bent;
    if (ray.inside.z > 0.0) {
        return ray;
    }

    let cosine = clamp(-dot(bent, leaves), 0.0, 1.0);
    let reflectance = pbr_fresnel_dielectric(cosine, ior);
    let reflected = reflect(bent, leaves);
    if (reflectance >= 1.0) {
        ray.direction = reflected;
        // Or it would meet what the glass stands on
        ray.point += least * leaves;
        ray.turned = true;
        ray.normal = leaves;
        return ray;
    }
    ray.light = ray.left * reflectance * pbr_environment(reflected, roughness);
    ray.left *= 1.0 - reflectance;
    ray.direction = normalize(refract(bent, leaves, ior));
    ray.normal = -leaves;
    return ray;
}

/* What the voxels and the sky show in a direction, which is this share of the light of the glass. */
fn glass_surroundings(
    point: vec3f, normal: vec3f, direction: vec3f, roughness: f32, share: f32,
) -> vec3f {
    let sky = pbr_environment(direction, roughness);
    if (!PBR_TRACES_VOXELS || lighting.has_gi <= 0.0) {
        return sky;
    }
    let least = mix(
        GLASS_FAINT_CONE_ROUGHNESS, GLASS_LEAST_CONE_ROUGHNESS, min(share / GLASS_FAINT_SHARE, 1.0),
    );
    let rough = max(roughness, least);
    let footprint = min(GLASS_CONE_WIDENING * rough * rough, GLASS_WIDEST_CONE);
    let cube = min(voxel_cube_at(point, 0u, 0.5), voxel_grid.cube_count - 1u);
    let above = GLASS_GRAZING_ABOVE * voxel_grid.cubes[cube].w
        * (1.0 - max(dot(direction, normal), 0.0));
    let met = voxel_trace(point + above * normal, normal, direction, footprint, 0.5, 0.5);
    return met.rgb * voxel_grid.intensity + (1.0 - min(met.a, 1.0)) * sky;
}

/* The picture that a ray from a point shows, where what it meets is known. spread is the squared
angle between the directions of neighboring pixels. */
fn glass_picture(from_point: vec3f, met: vec3f, size: vec2f, alpha: f32, spread: f32) -> vec3f {
    let uv = met.xy / size;
    // In pixels at the place it meets. What is infinitely far away is that for both.
    let away = distance(screen_point(uv, 1.0 / met.z), from_point) * length(frame.view[0].xyz)
        / screen_texel_size(1.0 / met.z, size.y);
    let spread_level = clamp(log2(max(0.5 * away * sqrt(spread), 1.0)), 0.0, GLASS_MOST_SPREAD_LEVELS);
    let lobe_level = log2(max(away * GLASS_LOBE_WIDTH * alpha, 1.0));
    let level = max(spread_level, lobe_level);
    // Four samples half a texel away hide the squares of the smaller levels
    let beside = 0.5 * exp2(level) * min(level, 1.0) / size;
    var sum = vec3f(0.0);
    for (var i = 0; i < 4; i++) {
        let side = vec2f(f32(2 * (i % 2) - 1), f32(2 * (i / 2) - 1));
        sum += textureSampleLevel(screen_visibility, brdf_sampler, uv + side * beside, level).rgb;
    }
    return 0.25 * sum;
}

/* Everything that is seen through the glass, before its color tints it. */
fn glass_seen(point: vec3f, normal: vec3f, view_dir: vec3f, roughness: f32) -> vec3f {
    let size = vec2f(textureDimensions(screen_visibility));
    let ior = clamp(mob.pbr_transmission.y, 1.0, 3.0);
    // A facet that leans by some angle turns a reflected ray by twice that, but one that passes
    // through only by ior - 1 times that. The other side of the glass does so once more.
    let alpha = roughness * roughness * min((ior - 1.0) * sqrt(0.5), 1.0);
    let ray = glass_pass(point, normal, view_dir, size, roughness);
    let across = dpdx(ray.direction);
    let down = dpdy(ray.direction);
    let spread = max(dot(across, across), dot(down, down));

    if (ray.inside.z > 0.0) {
        return ray.light + ray.left * glass_picture(point, ray.inside, size, alpha, spread);
    }
    let own = pixel_of(point, size);
    let last = vec2i(size) - 1;
    if (all(ray.point == point)) {
        // Straight on, where the picture is right for sure
        let behind = screen_nearest(clamp(vec2i(own.xy), vec2i(0), last), 0);
        let met = vec3f(own.xy, 1.0 / behind);
        return ray.light + ray.left * glass_picture(point, met, size, alpha, 0.0);
    }

    // As fs_screen in reflections.wgsl does
    let start = pixel_of(ray.point, size);
    let scale = length(frame.view[0].xyz);
    let turn = -(frame.view * vec4f(ray.direction, 0.0)).z * frame.frame_rescale_factors.z;
    let far = 1e3 / (scale * frame.frame_rescale_factors.y) / start.z;
    let longest = select(far, min(far, 0.95 / (start.z * -turn)), turn < 0.0);
    let way = pixel_of(ray.point + longest * ray.direction, size) - start;
    let hit = trace_screen(ScreenRay(start, way), size, ray.turned);
    var met = start + hit.along * way;
    var certain = hit.certain;
    let end = start + way;
    if (certain <= 0.0 && all(end.xy >= vec2f(0.0)) && all(end.xy < size)
        && screen_nearest(vec2i(end.xy), 0) >= SCREEN_NOTHING) {
        // It passes everything and goes on to the background
        met = end;
        certain = 1.0;
    }
    certain *= smoothstep(0.0, GLASS_TURNS_BACK, dot(ray.direction, -view_dir));
    // At the edge of the screen it fades as far as the glass has bent it
    let edge = clamp(min(met.xy, size - met.xy) / (GLASS_EDGE_FADE * size), vec2f(0.0), vec2f(1.0));
    let moved = clamp(length((met.xy - own.xy) / size) / GLASS_EDGE_FADE, 0.0, 1.0);
    certain *= mix(1.0, edge.x * edge.y, moved);

    var light = vec3f(0.0);
    if (certain < 1.0) {
        let before = pbr_reflection_spread;
        pbr_reflection_spread = min(spread / 16.0, PBR_MOST_WIDENING);
        light = glass_surroundings(
            ray.point, ray.normal, ray.direction, sqrt(alpha), 1.0 - certain,
        );
        pbr_reflection_spread = before;
    }
    if (certain > 0.0) {
        light = mix(light, glass_picture(ray.point, met, size, alpha, spread), certain);
    }
    return ray.light + ray.left * light;
}

/* The light of a surface with transmission. lit is that of the same surface without any, if it
shows, see PBR_IS_GLASS. */
fn pbr_glass(
    lit: vec3f, albedo: vec3f, roughness: f32, highlight_roughness: f32, point: vec3f,
    normal_in: vec3f, view_dir: vec3f, key: vec3f, fill: vec3f, rim: vec3f,
) -> vec3f {
    let facing = dot(normal_in, view_dir);
    let normal = normalize(normal_in + max(GLASS_LEAST_FACING - facing, 0.0) * view_dir);
    let ior = clamp(mob.pbr_transmission.y, 1.0, 3.0);
    let reflectance = pbr_fresnel_dielectric(clamp(dot(normal, view_dir), 0.0, 1.0), 1.0 / ior);
    let seen = glass_seen(point, normal, view_dir, roughness) * albedo;
    let around = glass_surroundings(
        point, normal, reflect(-view_dir, normal), roughness, reflectance,
    );

    // Highlights of the lights, without the color of the glass
    let ratio = (ior - 1.0) / (ior + 1.0);
    let f0 = vec3f(ratio * ratio);
    var highlights = pbr_light_sum(
        vec3f(0.0), 0.0, highlight_roughness, f0, point, normal, view_dir, key, fill, rim,
        vec3f(1.0), 0.0, false,
    );
    if (PBR_HAS_LAMPS && pbr_lamps_reach > 0.0) {
        highlights += pbr_lamps_reach
            * pbr_lamp_highlights(highlight_roughness, f0, point, normal, view_dir);
    }
    return mix(lit, mix(seen, around, reflectance) + highlights, clamp(mob.pbr_transmission.x, 0.0, 1.0));
}
