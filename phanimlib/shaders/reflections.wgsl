/*
What surfaces reflect of their surroundings, added to the scene after it was drawn. The scene
pass leaves it out and tells how much of it each surface reflects, see PBR_REFLECTS_LATER in
pbr.wgsl.

fs_cones finds what the voxels show of it, at the size of the prepass. fs_surroundings adds the
sky where they are open, and the lamps. Both read one direction for each pixel, and what is
blurred already by the roughness of the surface.

fs_screen, fs_resolve and fs_smooth replace that by what is on the screen. The first follows one ray
of the lobe of each pixel, and the others blend those of the pixels around it. Neighbors have different
rays, but each block of 8 by 8 has the same ones, so there is no noise.

The first bind group is that of the scene pass.
*/
#INSERT frame_uniforms.wgsl
#INSERT color_space.wgsl
#INSERT lighting_uniforms.wgsl
#INSERT sky_filter.wgsl
#INSERT screen_surface.wgsl
#INSERT screen_trace.wgsl
const VOXEL_BLENDS_LEVELS: bool = true;
const VOXEL_FINDS_METALS: bool = true;
#INSERT voxel_trace.wgsl
#INSERT lamps.wgsl
#INSERT pbr_environment.wgsl

// As in pbr.wgsl
@group(0) @binding(10) var screen_visibility: texture_2d<f32>;
@group(0) @binding(11) var screen_normals: texture_2d<f32>;
@group(0) @binding(12) var screen_bounced: texture_2d<f32>;
@group(0) @binding(13) var voxel_levels: texture_3d<f32>;
@group(0) @binding(14) var<uniform> voxel_grid: VoxelGrid;
@group(0) @binding(15) var voxel_sampler: sampler;

// How much each pixel reflects, and see reflection_data.wgsl
@group(1) @binding(0) var shares: texture_2d<f32>;
@group(1) @binding(1) var surfaces: texture_2d<f32>;
@group(1) @binding(2) var places: texture_2d<f32>;
// What the pass before has found
@group(1) @binding(3) var found_before: texture_2d<f32>;
// See reflection_levels.wgsl
@group(1) @binding(4) var nearest_depths: texture_2d<f32>;
@group(1) @binding(5) var scene_light: texture_2d<f32>;
// What fs_resolve and fs_smooth have in their place: where the rays of fs_screen end, and their light,
// which fs_resolve has blended for fs_smooth
@group(1) @binding(4) var ray_ends: texture_2d<f32>;
@group(1) @binding(5) var ray_light: texture_2d<f32>;

// Voxels are too coarse for sharper reflections than this, and would show as blocks
const LEAST_CONE_ROUGHNESS: f32 = 0.2;
// How wide a cone is, as a share of the distance along it, for each part of alpha. The widest one
// is as wide as the hemisphere allows.
const CONE_WIDENING: f32 = 2.0;
const WIDEST_CONE: f32 = 1.0;
const LEAST_CONE: f32 = 0.12;
// How much farther off the surface cones start that hardly rise from it, in voxels. They would meet
// the voxels of a curved one.
const GRAZING_ABOVE: f32 = 1.0;
// How often a cone is turned by metals that mirror each other, and the least share of it that is
// worth another one
const MOST_TURNS: u32 = 2u;
const LEAST_METAL: f32 = 0.02;
// How much wider it gets on one that bends, which turns a direction twice as far as its normal
const BEND_WIDENING: f32 = 2.0;
// The least cosine between a normal and the direction to the camera
const LEAST_FACING: f32 = 0.05;
// The lobe of a rough surface is as wide as the hemisphere, where one cone stands for too little.
// Between these, what the cones for diffuse light have found takes over.
const EVEN_FROM: f32 = 0.4;
const EVEN_TO: f32 = 0.8;

// The cosine between a ray and the normal of what it meets, from which on that is another side than
// the picture shows
const OTHER_SIDE: f32 = 0.7;
// The roughness between which rays fade out, since the screen shows too little of a wide lobe
const FADES_FROM: f32 = 0.5;
const FADES_TO: f32 = 0.7;
// The roughness between which the highlights of lamps take the place of their picture
const LAMP_FROM: f32 = 0.1;
const LAMP_TO: f32 = 0.25;
// The outer share of the screen in which they do
const EDGE_FADE: f32 = 0.08;
// The same for rays that turn back towards the camera, by the cosine to the line of sight. They
// would meet the sides of things that cannot be seen.
const TURNS_BACK: f32 = 0.25;
// Pixels along each side of the blocks which share the rays of a lobe. fs_resolve blends a quarter of
// them, and fs_smooth the quarters.
const RAY_BLOCK: i32 = 8;
// How many pixels wide a lobe is where fs_smooth starts to blend the quarters, and where it blends all.
// It would only blur a narrower one, such as that of a mirror.
const SMOOTH_FROM: f32 = 0.5;
const SMOOTH_TO: f32 = 1.0;
// How wide it is where only the four quarters count, which hold each ray of a block once. In a narrower
// one, a small highlight would then show four times, so the pixels between them fill the gaps.
const QUARTERS_FROM: f32 = 1.5;
const QUARTERS_TO: f32 = 3.0;
// The part of the lobe that has rays. The few beyond it would show as dots.
const LOBE_PART: f32 = 0.8;
// How far the scene is blurred for one ray, for each part of alpha, as a share of the distance to it.
// Together the rays of a block are as wide as the lobe.
const RAY_WIDTH: f32 = 1.0;
// The most that a ray of another pixel counts, where the own one counts 1
const MOST_WEIGHT: f32 = 2.0;
// Where rays end that meet nothing, as a share of the distance to the camera
const FAR_AWAY: f32 = 1e3;
// The most that reflections differ between pixels, in alpha squared. See PBR_MOST_WIDENING.
const MOST_SPREAD: f32 = 0.18;

fn screen_nearest(texel: vec2i, level: i32) -> f32 {
    return textureLoad(nearest_depths, texel, level).r;
}

fn screen_nearest_size(level: i32) -> vec2i {
    return vec2i(textureDimensions(nearest_depths, level));
}

fn screen_nearest_levels() -> i32 {
    return i32(textureNumLevels(nearest_depths));
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

/* The voxels themselves are finer than any of these cones needs. */
fn voxel_finest(
    cube: u32, place: vec3f, direction: vec3f, away: f32, start_normal: vec3f,
) -> vec4f {
    return voxel_sample_level(cube, place, direction, 0.0, away, start_normal);
}

/* A normal at the edge of a curved surface may point away from the camera, and what it reflects would
come from inside. Turn it until the surface is seen edge-on. */
fn facing_normal(normal: vec3f, view_dir: vec3f) -> vec3f {
    let away = dot(normal, view_dir);
    return normalize(normal + max(LEAST_FACING - away, 0.0) * view_dir);
}

/* What metals in the way of a cone mirror, beyond the light they have as matte surfaces, which the
cone has found already. Voxels do not know how rough they are, so they count as rough as the
surface that shows them, and only their bends make the cone wider. To be called after voxel_trace,
for a cone along this direction. */
fn mirrored_light(first_direction: vec3f, footprint: f32, roughness: f32) -> vec3f {
    var direction = first_direction;
    var metals: array<VoxelMetal, MOST_TURNS>;
    var lights: array<vec3f, MOST_TURNS>;
    var width = footprint;
    var turns = 0u;
    while (turns < MOST_TURNS && voxel_met_metal.share > LEAST_METAL) {
        let metal = voxel_met_metal;
        // Seen from behind, a sheet mirrors too
        let seen = select(metal.normal, -metal.normal, dot(metal.normal, direction) > 0.0);
        let normal = facing_normal(normalize(seen - 1e-4 * metal.share * direction), -direction);
        // A mean normal is shorter the more the metal bends, which spreads what it mirrors
        let bend = 1.0 - min(length(metal.normal) / metal.share, 1.0);
        width = min(width + BEND_WIDENING * bend, WIDEST_CONE);
        direction = reflect(direction, normal);
        let met = voxel_trace(metal.point / metal.share, normal, direction, width, 0.5, 0.5);
        metals[turns] = metal;
        lights[turns] = met.rgb * voxel_grid.intensity
            + (1.0 - min(met.a, 1.0)) * pbr_environment(direction, roughness);
        turns++;
    }
    var more = vec3f(0.0);
    while (turns > 0u) {
        turns--;
        // The matte light has that of the three lights, whose highlights the mirrored one lacks
        more = max(
            metals[turns].color * (lights[turns] + more)
                - metals[turns].matte_light * voxel_grid.intensity,
            vec3f(0.0),
        );
    }
    return more;
}

/* How much of a cone with the lobe of a surface is open, and the light it meets, for each texel
of the prepass. */
@fragment
fn fs_cones(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let texel = vec2i(position.xy);
    let seen = textureLoad(screen_normals, texel, 0);
    if (seen.w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let uv = position.xy / vec2f(textureDimensions(screen_normals));
    let size = vec2i(textureDimensions(surfaces));
    let pixel = min(vec2i(uv * vec2f(size)), size - 1);
    // A pixel at the edge may show something else, but one of its neighbors does not
    var surface = textureLoad(surfaces, pixel, 0);
    if (surface.w <= 0.0) {
        surface = textureLoad(surfaces, max(pixel - 1, vec2i(0)), 0);
    }
    if (surface.w <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    let point = screen_point(uv, seen.w);
    let view_dir = normalize(frame.camera_position - point);
    let normal = facing_normal(normalize(seen.xyz), view_dir);
    let direction = reflect(-view_dir, normal);
    let roughness = max(surface.z, LEAST_CONE_ROUGHNESS);
    let footprint = clamp(CONE_WIDENING * roughness * roughness, LEAST_CONE, WIDEST_CONE);
    let cube = min(voxel_cube_at(point, 0u, 0.5), voxel_grid.cube_count - 1u);
    let above = GRAZING_ABOVE * voxel_grid.cubes[cube].w * (1.0 - max(dot(direction, normal), 0.0));
    let met = voxel_trace(point + above * normal, normal, direction, footprint, 0.5, 0.5);
    var light = met.rgb * voxel_grid.intensity;
    // Rougher surfaces show none of this, see fs_surroundings
    if (surface.z < EVEN_TO) {
        light += mirrored_light(direction, footprint, roughness);
    }
    return vec4f(light, 1.0 - min(met.a, 1.0));
}

/* A pixel with a surface that reflects. */
struct Reflecting {
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    roughness: f32,
    // The clip w
    w: f32,
}

fn reflecting_at(position: vec2f, surface: vec4f) -> Reflecting {
    var at: Reflecting;
    at.w = textureLoad(places, vec2i(position), 0).r;
    at.point = screen_point(position / vec2f(textureDimensions(surfaces)), at.w);
    at.view_dir = normalize(frame.camera_position - at.point);
    at.normal = facing_normal(pbr_unpacked_normal(surface.xy), at.view_dir);
    at.roughness = clamp(surface.z, PBR_MIN_ROUGHNESS, 1.0);
    return at;
}

/* How much normals vary around a pixel, as the squared angle between two of them. */
fn bend_at(pixel: vec2i, normal: vec3f) -> f32 {
    let size = vec2i(textureDimensions(surfaces));
    var bend = 0.0;
    // Of the neighbors to both sides, the one that differs less is on the same surface
    for (var axis = 0; axis < 2; axis++) {
        let step = vec2i(1 - axis, axis);
        var least = 2.0;
        for (var side = -1; side <= 1; side += 2) {
            let other = pixel + side * step;
            if (any(other < vec2i(0)) || any(other >= size)) {
                continue;
            }
            let next = textureLoad(surfaces, other, 0);
            if (next.w > 0.0) {
                let turn = pbr_unpacked_normal(next.xy) - normal;
                least = min(least, dot(turn, turn));
            }
        }
        bend = max(bend, select(least, 0.0, least >= 2.0));
    }
    return bend;
}

struct Surroundings {
    // For the scene
    @location(0) added: vec4f,
    // The same before the surface takes its share of it, and which part of it lamps are
    @location(1) light: vec4f,
}

/* What the voxels and the prepass have found for a pixel: the light and openness of its cone, and
how much light of the lamps gets there. bounced is what a white matte surface reflects. */
struct Nearby {
    cone: vec4f,
    bounced: vec3f,
    lamps_reach: f32,
}

fn nearby(position: vec2f, at: Reflecting) -> Nearby {
    if (lighting.has_gi <= 0.0) {
        return Nearby(vec4f(0.0, 0.0, 0.0, 1.0), vec3f(0.0), 0.0);
    }
    // As pbr_read_blended in pbr.wgsl does
    let size = vec2f(textureDimensions(screen_normals));
    let uv = position / vec2f(textureDimensions(surfaces));
    let first = floor(uv * size - 0.5);
    let u = (clamp(first.x + SCREEN_RIGHT, vec4f(0.0), vec4f(size.x - 1.0)) + 0.5) / size.x;
    let v = (clamp(first.y + SCREEN_LOWER, vec4f(0.0), vec4f(size.y - 1.0)) + 0.5) / size.y;
    let middle = (first + 1.0) / size;
    let facing = at.normal.x * textureGather(0, screen_normals, brdf_sampler, middle)
        + at.normal.y * textureGather(1, screen_normals, brdf_sampler, middle)
        + at.normal.z * textureGather(2, screen_normals, brdf_sampler, middle);
    let shift = screen_blend(
        u, v, textureGather(3, screen_normals, brdf_sampler, middle), facing,
        uv * size - 0.5 - first, screen_place(uv, at.w),
        normalize((frame.view * vec4f(at.normal, 0.0)).xyz), screen_texel_size(at.w, size.y),
    );
    let place = (first + 0.5 + shift) / size;
    return Nearby(
        textureSampleLevel(found_before, brdf_sampler, place, 0.0),
        textureSampleLevel(screen_bounced, brdf_sampler, place, 0.0).rgb,
        textureSampleLevel(screen_visibility, brdf_sampler, place, 0.0).g,
    );
}

@fragment
fn fs_surroundings(@builtin(position) position: vec4f) -> Surroundings {
    let share = textureLoad(shares, vec2i(position.xy), 0).rgb;
    let surface = textureLoad(surfaces, vec2i(position.xy), 0);
    if (surface.w <= 0.0 || all(share <= vec3f(0.0))) {
        return Surroundings(vec4f(0.0), vec4f(0.0));
    }
    let at = reflecting_at(position.xy, surface);
    let ray = reflect(-at.view_dir, at.normal);
    // A reflected direction turns twice as far as the normal, see pbr_measure_reflection
    let bend = bend_at(vec2i(position.xy), pbr_unpacked_normal(surface.xy));
    pbr_reflection_spread = min(4.0 * bend / 16.0, MOST_SPREAD);
    let near = nearby(position.xy, at);
    var light = near.cone.rgb + near.cone.a * pbr_environment(ray, at.roughness);
    if (lighting.has_gi > 0.0) {
        light = mix(light, near.bounced, smoothstep(EVEN_FROM, EVEN_TO, at.roughness));
    }
    var of_lamps = 0.0;
    if (near.lamps_reach > 0.0) {
        // As pbr_highlight_roughness has it
        let alpha = at.roughness * at.roughness;
        let widened = sqrt(sqrt(min(alpha * alpha + min(bend, MOST_SPREAD), 1.0)));
        var lit = vec3f(0.0);
        for (var i = 0u; i < lamps.count; i++) {
            lit += lamps.each[i].light * pbr_lamp_lobe(
                lamps.each[i], widened, at.point, at.normal, at.view_dir, ray,
            ).lobe;
        }
        // The share is that of light from everywhere, for which the lobe adds up to this
        let table = pbr_table(max(dot(at.normal, at.view_dir), 1e-3), widened);
        lit *= near.lamps_reach / max(table.x + table.y, 1e-3);
        light += lit;
        of_lamps = dot(lit, vec3f(1.0)) / max(dot(light, vec3f(1.0)), 1e-6);
    }
    light = min(light, vec3f(MAX_LIGHT));
    return Surroundings(vec4f(share * light, 0.0), vec4f(light, of_lamps));
}

/* Which of the rays of a lobe a pixel follows, as two numbers from 0 to 1. Those of a block are spread
evenly, and so are those of all its smaller blocks. */
fn ray_square(pixel: vec2i) -> vec2f {
    var index = 0;
    for (var bit = 0u; bit < firstTrailingBit(u32(RAY_BLOCK)); bit++) {
        let side = (pixel >> vec2u(bit)) & vec2i(1);
        index = 4 * index + 2 * (side.x ^ side.y) + side.y;
    }
    let count = f32(RAY_BLOCK * RAY_BLOCK);
    return vec2f(
        (f32(index) + 0.5) / count * LOBE_PART, fract(f32(index) * VOXEL_GOLDEN_RATIO),
    );
}

/* A half direction of the lobe. */
fn lobe_half(at: Reflecting, square: vec2f) -> vec3f {
    // Along the line of sight, so that neighbors have nearly the same axes
    var tangent = at.view_dir - dot(at.view_dir, at.normal) * at.normal;
    if (dot(tangent, tangent) < 1e-8) {
        let axis = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(at.normal.x) > 0.7);
        tangent = cross(at.normal, axis);
    }
    let basis = mat3x3f(normalize(tangent), cross(at.normal, normalize(tangent)), at.normal);
    return basis * ggx_visible_normal(at.view_dir * basis, at.roughness * at.roughness, square);
}

/* How dense the half directions of a surface are around this one. */
fn lobe_density(at: Reflecting, half_dir: vec3f) -> f32 {
    let sine = cross(at.normal, half_dir);
    return ggx_distribution(
        max(dot(at.normal, half_dir), 0.0), dot(sine, sine), at.roughness * at.roughness,
    );
}

struct RayFound {
    // The light times how sure it is, and that
    @location(0) light: vec4f,
    // Where the ray ends in the scene, and how dense the lobe is there, 0 if there is no ray
    @location(1) end: vec4f,
}

/* What the screen shows along one ray of the lobe. */
@fragment
fn fs_screen(@builtin(position) position: vec4f) -> RayFound {
    let pixel = vec2i(position.xy);
    let share = textureLoad(shares, pixel, 0).rgb;
    let surface = textureLoad(surfaces, pixel, 0);
    var found = RayFound(vec4f(0.0), vec4f(0.0));
    if (surface.w <= 0.0 || surface.z >= FADES_TO || all(share <= vec3f(0.0))) {
        return found;
    }
    let at = reflecting_at(position.xy, surface);
    let half_dir = lobe_half(at, ray_square(pixel));
    let direction = reflect(-at.view_dir, half_dir);
    if (dot(direction, at.normal) <= 0.0) {
        return found;
    }
    found.end = vec4f(
        at.point + FAR_AWAY * length(frame.camera_position - at.point) * direction,
        lobe_density(at, half_dir),
    );
    // By the middle of the lobe, or neighbors would differ
    let middle = reflect(-at.view_dir, at.normal);
    var certain = (1.0 - smoothstep(FADES_FROM, FADES_TO, at.roughness))
        * smoothstep(0.0, TURNS_BACK, dot(middle, -at.view_dir));
    if (certain <= 0.0) {
        return found;
    }

    let size = vec2f(textureDimensions(surfaces));
    let scale = length(frame.view[0].xyz);
    let texel_size = screen_texel_size(at.w, size.y) / scale;
    // Off its own surface, which the depths have in steps
    let point = at.point + texel_size * at.normal;
    let start = pixel_of(point, size);
    // How clip w changes along the ray. It ends far away, or before it gets behind the camera.
    let turn = -(frame.view * vec4f(direction, 0.0)).z * frame.frame_rescale_factors.z;
    let far = 1e3 / (scale * frame.frame_rescale_factors.y) / start.z;
    let longest = select(far, min(far, 0.95 / (start.z * -turn)), turn < 0.0);
    var ray: ScreenRay;
    ray.start = start;
    ray.way = pixel_of(point + longest * direction, size) - start;
    let hit = trace_screen(ray, size, true);
    certain *= hit.certain;
    if (certain <= 0.0) {
        return found;
    }

    let met = start + hit.along * ray.way;
    let uv = met.xy / size;
    // If the ray meets a surface from behind, the picture shows its other side
    let other = textureLoad(surfaces, vec2i(met.xy), 0);
    if (other.w > 0.0) {
        let turned = dot(pbr_unpacked_normal(other.xy), direction);
        certain *= 1.0 - smoothstep(0.0, OTHER_SIDE, turned);
        // A ray does not meet what it leaves, such as the floor it comes from
        if (hit.beside && turned >= 0.0) {
            return found;
        }
    }
    let edge = min(uv, 1.0 - uv) / EDGE_FADE;
    certain *= clamp(edge.x, 0.0, 1.0) * clamp(edge.y, 0.0, 1.0);

    let end = screen_point(uv, 1.0 / met.z);
    let alpha = at.roughness * at.roughness;
    // Seen at a low angle, a lobe is as much narrower to the sides
    let narrowed = max(dot(at.view_dir, half_dir), 0.0);
    let bend = bend_at(pixel, pbr_unpacked_normal(surface.xy));
    let width = distance(end, at.point)
        * sqrt(RAY_WIDTH * RAY_WIDTH * alpha * alpha * narrowed + bend);
    let pixels = width * scale / screen_texel_size(1.0 / met.z, size.y);
    let level = log2(max(pixels, 1.0));
    let light = textureSampleLevel(scene_light, brdf_sampler, uv, level).rgb;
    found.light = certain * vec4f(light, 1.0);
    found.end = vec4f(end, found.end.w);
    return found;
}

/* The light along the rays around a pixel, and how sure it is. A ray of another pixel counts by how much denser the lobe of this one is towards where it ends (Stachowiak, 2015). So
a mirror stays sharp, and so does what touches the surface. */
@fragment
fn fs_resolve(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let share = textureLoad(shares, pixel, 0).rgb;
    let surface = textureLoad(surfaces, pixel, 0);
    if (surface.w <= 0.0 || surface.z >= FADES_TO || all(share <= vec3f(0.0))) {
        return vec4f(0.0);
    }
    let at = reflecting_at(position.xy, surface);
    let size = vec2i(textureDimensions(surfaces));
    let side = RAY_BLOCK / 2;
    var sum = vec4f(0.0);
    var weights = 0.0;
    for (var i = 0; i < side * side; i++) {
        let other = pixel + vec2i(i % side, i / side) - side / 2;
        if (any(other < vec2i(0)) || any(other >= size)) {
            continue;
        }
        let end = textureLoad(ray_ends, other, 0);
        let way = end.xyz - at.point;
        if (end.w <= 0.0 || dot(way, at.normal) <= 0.0) {
            continue;
        }
        let half_dir = normalize(normalize(way) + at.view_dir);
        let weight = min(lobe_density(at, half_dir) / end.w, MOST_WEIGHT);
        sum += weight * textureLoad(ray_light, other, 0);
        weights += weight;
    }
    if (weights <= 0.0) {
        return vec4f(0.0);
    }
    return sum / weights;
}

/* What the screen shows of the reflection, in place of what fs_surroundings found. The pixels
which this reads have blended all rays of a block together. */
@fragment
fn fs_smooth(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let share = textureLoad(shares, pixel, 0).rgb;
    let surface = textureLoad(surfaces, pixel, 0);
    if (surface.w <= 0.0 || surface.z >= FADES_TO || all(share <= vec3f(0.0))) {
        return vec4f(0.0);
    }
    let at = reflecting_at(position.xy, surface);
    let size = vec2i(textureDimensions(surfaces));
    let scale = length(frame.view[0].xyz);
    let texel_size = screen_texel_size(at.w, f32(size.y)) / scale;
    let away = distance(frame.camera_position, at.point);
    let facing = max(dot(at.view_dir, at.normal), 0.0);
    // The light of the quarters and of the pixels between them, and their weights
    var sums = array<vec4f, 2>();
    var weights = vec2f(0.0);
    // How far the nearest of the rays goes
    var nearest = distance(textureLoad(ray_ends, pixel, 0).xyz, at.point);
    for (var i = 0; i < 9; i++) {
        let side = vec2i(i % 3, i / 3) - 1;
        let other = pixel + (RAY_BLOCK / 4) * side;
        if (any(other < vec2i(0)) || any(other >= size)) {
            continue;
        }
        let next = textureLoad(surfaces, other, 0);
        let end = textureLoad(ray_ends, other, 0);
        if (next.w <= 0.0 || end.w <= 0.0) {
            continue;
        }
        nearest = min(nearest, distance(end.xyz, at.point));
        let place = screen_point(
            (vec2f(other) + 0.5) / vec2f(size), textureLoad(places, other, 0).r,
        );
        let same = clamp(2.0 - abs(dot(place - at.point, at.normal)) / texel_size, 0.0, 1.0);
        let turn = pbr_unpacked_normal(next.xy) - at.normal;
        let alpha = at.roughness * at.roughness;
        let between = select(1, 0, all(side != vec2i(0)));
        let part = 1.0 / f32((1 + abs(side.x)) * (1 + abs(side.y)));
        let weight = part * same * max(1.0 - dot(turn, turn) / (alpha * alpha), 0.0);
        sums[between] += weight * textureLoad(ray_light, other, 0);
        weights[between] += weight;
    }
    var found = textureLoad(ray_light, pixel, 0);
    if (weights.x > 0.0) {
        // Seen from the camera, by way of the surface
        let width = 2.0 * at.roughness * at.roughness * sqrt(facing) * nearest * away
            / ((away + nearest) * texel_size);
        let filled = 1.0 - smoothstep(QUARTERS_FROM, QUARTERS_TO, width);
        let blended = (sums[0] + filled * sums[1]) / (weights.x + filled * weights.y);
        found = mix(found, blended, smoothstep(SMOOTH_FROM, SMOOTH_TO, width));
    }
    let before = textureLoad(found_before, pixel, 0);
    // The highlight of a lamp is exact, and a blurred picture of it is not
    let kept = 1.0 - before.a * smoothstep(LAMP_FROM, LAMP_TO, at.roughness);
    return vec4f(share * kept * (found.rgb - found.a * before.rgb), 0.0);
}
