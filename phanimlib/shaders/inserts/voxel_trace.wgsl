/*
Traces cones through the voxel cubes. Whoever inserts this declares voxel_grid, voxel_levels,
voxel_sampler and sky_cube, voxel_finest for the voxels themselves, and VOXEL_BLENDS_LEVELS, for
cones that no blur follows: they change their level gradually, and start with the blurred ones.
VOXEL_FINDS_METALS is for those that follow what metals mirror, see voxel_met_metal.
*/
#INSERT voxel_volume.wgsl

const VOXEL_TAU: f32 = 6.28318530718;
const VOXEL_GOLDEN_RATIO: f32 = 0.61803398875;
// These two spread the first samples of the cones and the cubes they use, independently of
// their angles and of each other
const VOXEL_PLASTIC_RATIO: f32 = 0.7548776662;
const VOXEL_PLASTIC_SQUARE: f32 = 0.5698402910;
// The cones around a normal are those around POLE, turned. Neighboring normals then have nearly
// the same ones, or a curved surface would show a seam. Only around the opposite of POLE does this
// fail, so it is a direction that few surfaces face. TANGENT is at a right angle to it.
const VOXEL_POLE: vec3f = vec3f(0.48, -0.64, 0.6);
const VOXEL_TANGENT: vec3f = vec3f(0.8, 0.6, 0.0);
// How wide a sample is, as a share of the distance along its cone. Wider ones are smoother
// around small lamps, but reach through walls, see PLANS/RASTER_UPGRADE.md, phase IV-B.
const VOXEL_FOOTPRINT: f32 = 0.35;
// The widest sample, as a share of the volume. One which holds both the floor and the ceiling of
// a room shows only the back of the one that is met first. pbr_quality.py moves cubes in steps
// of this size, so that no sample changes with them.
const VOXEL_WIDEST_PARTS: u32 = 8u;
// How far off the surface cones start, in voxels, or they would meet it
const VOXEL_START_ABOVE: f32 = 1.0;
// Where the first sample lies along the cone, in voxels
const VOXEL_START_ALONG: f32 = 1.0;
// The space between samples, in texels. With more than 1 they skip parts of what they pass, which
// shows as stripes.
const VOXEL_STRIDE: f32 = 1.0;
// A wall that fills much of a sample counts for up to this much more, since it must not let light
// through. Small lamps fill little, and would be too bright.
const VOXEL_WALL_BLOCKS: f32 = 1.5;
// How many levels up a lamp is looked at to tell whether it is closed
const VOXEL_GLOW_WIDER: f32 = 2.0;
// How much of a cone lamps can cover. A little more than all of it, since what is found of one
// wall varies from cone to cone, and only the average is right.
const VOXEL_MOST_COVERED: f32 = 1.3;
// The most by which a lamp counts more on a surface than where its cones start. Low ones would
// otherwise leave spots.
const VOXEL_MOST_FROM_SURFACE: f32 = 2.0;
// How far before a lamp the cone to it ends, in voxels. Closer ones would meet what it hangs on.
const VOXEL_LAMP_CLEAR: f32 = 1.0;
// What such a cone may meet without a shadow. It passes close to walls next to it, which would leave
// dark lines in corners. Walls in its way add up to more than 1.
const VOXEL_LAMP_GRAZES: f32 = 0.3;
// A cone which is as good as blocked ends
const VOXEL_OPAQUE: f32 = 0.98;
// Which level of the sky a cone sees. Sharper ones would leave a pattern under a small sun.
const VOXEL_SKY_ROUGHNESS: f32 = 0.5;

/* How much a sample finds of the surface that its cone started from, which it may still
touch. The distance to it is in texels, and so is how far a blended texel reaches, which is
farther if the surface leans. */
fn voxel_own_blocks(distance: f32, normal: vec3f) -> f32 {
    let size = abs(normal);
    let most = max(size.x, max(size.y, size.z));
    return clamp(1.0 + (0.5 * (size.x + size.y + size.z) - distance) / most, 0.0, 1.0);
}

/* What is left of a sample without a surface that blocks some of it by itself. A sample that is
blocked completely stays so, since a wall may stand on that surface. */
fn voxel_without_own(found: vec4f, own: f32) -> vec4f {
    let left = clamp((found.a - own) / max(1.0 - own, 0.05), 0.0, 1.0);
    return found * left / max(found.a, 1e-4);
}

/* The area within reach of a sample of what glows, along each axis, and in alpha that of all
surfaces. Most samples find none of either, and this one read spares them the others. */
fn voxel_surfaces(cube: u32, place: vec3f, level: f32) -> vec4f {
    let half_texel = 0.5 * exp2(level) / f32(voxel_grid.count / 2u);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let at = vec3f(
        (f32(VOXEL_GLOW_TILE + 2u) + inside.x) / f32(VOXEL_TILES), inside.y,
        (f32(cube) + inside.z) / f32(voxel_grid.cube_count),
    );
    return textureSampleLevel(voxel_levels, voxel_sampler, at, level);
}

/* A blurred level of a cube around a place from 0 to 1 in it, as seen along a direction, where 0
is the first of them. away is how far the place is above the surface that the cone started from,
in voxels. */
fn voxel_sample_level(
    cube: u32, place: vec3f, direction: vec3f, level: f32, away: f32, start_normal: vec3f,
) -> vec4f {
    let half_texel = 0.5 * exp2(level) / f32(voxel_grid.count / 2u);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let depth = (f32(cube) + inside.z) / f32(voxel_grid.cube_count);
    let tile = select(vec3f(0.0, 2.0, 4.0), vec3f(1.0, 3.0, 5.0), direction < vec3f(0.0));
    let shares = abs(direction);
    let own = voxel_own_blocks(away / exp2(level + 1.0), start_normal);
    // Of one that leans, some axes show the front, though the cone leaves it
    let size = abs(start_normal);
    let shown = size / max(size.x, max(size.y, size.z));
    var sum = vec4f(0.0);
    for (var axis = 0; axis < 3; axis++) {
        let at = vec3f((tile[axis] + inside.x) / f32(VOXEL_TILES), inside.y, depth);
        let found = textureSampleLevel(voxel_levels, voxel_sampler, at, level);
        sum += shares[axis] * voxel_without_own(found, own * shown[axis]);
    }
    return sum;
}

/* What glows at a place, as seen along a direction. */
struct VoxelGlow {
    light: vec3f,
    // How much of a voxel's face is covered by surfaces that show their front, and by others
    front: f32,
    back: f32,
    // The share of all surfaces there that glows
    share: f32,
    // From 0 for a closed lamp, which has as many fronts as backs around here, to 1 for a sheet
    // that both sides are seen of, or for a part of something large
    open: f32,
}

/* surfaces is what voxel_surfaces finds there, of which some glow. away is how far the place is
above the surface that the cone started from, in voxels. */
fn voxel_sample_glow(
    cube: u32, place: vec3f, direction: vec3f, level: f32, away: f32, start_normal: vec3f,
    surfaces: vec4f,
) -> VoxelGlow {
    let half_texel = 0.5 * exp2(level) / f32(voxel_grid.count / 2u);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let step = 1.0 / f32(VOXEL_TILES);
    let at = vec3f(
        (f32(VOXEL_GLOW_TILE) + inside.x) * step, inside.y,
        (f32(cube) + inside.z) / f32(voxel_grid.cube_count),
    );
    var glow: VoxelGlow;
    let light = textureSampleLevel(voxel_levels, voxel_sampler, at, level);
    if (light.a <= 0.0) {
        return glow;
    }
    var turned = textureSampleLevel(
        voxel_levels, voxel_sampler, at + vec3f(step, 0.0, 0.0), level,
    ).xyz;
    var seen = surfaces.xyz;
    // Without the surface that the cone starts from. A closed lamp on it has no such part.
    let most_own = voxel_own_blocks(away / exp2(level + 1.0), start_normal);
    let own = start_normal * clamp(dot(turned, start_normal), -most_own, most_own);
    turned -= own;
    seen = max(seen - abs(own), abs(turned));
    // The front of a surface less its back. For both together, this is exact for a flat
    // surface, for a sphere and for half of one, wherever they are seen from. Walls that meet and
    // whose normals point to different sides look like one that is slanted, and lose some light.
    let front_less_back = -dot(turned, direction);
    let hidden = dot(seen * seen - turned * turned, direction * direction);
    let both = sqrt(front_less_back * front_less_back + max(hidden, 0.0));
    glow.light = light.rgb / light.a;
    glow.front = 0.5 * (both + front_less_back);
    glow.back = 0.5 * (both - front_less_back);
    // Voxels which hold only a part of a small lamp cannot tell, but wider ones do
    let widest = log2(f32(voxel_grid.count / VOXEL_WIDEST_PARTS));
    let wider = min(level + VOXEL_GLOW_WIDER, max(level, widest));
    let half_wider = 0.5 * exp2(wider) / f32(voxel_grid.count / 2u);
    let around = clamp(place, vec3f(half_wider), vec3f(1.0 - half_wider));
    let near = vec3f(
        (f32(VOXEL_GLOW_TILE + 1u) + around.x) * step, around.y,
        (f32(cube) + around.z) / f32(voxel_grid.cube_count),
    );
    let around_turned = textureSampleLevel(voxel_levels, voxel_sampler, near, wider).xyz;
    let around_seen = textureSampleLevel(
        voxel_levels, voxel_sampler, near + vec3f(step, 0.0, 0.0), wider,
    ).xyz;
    glow.open = clamp(length(around_turned) / max(length(around_seen), 1e-6), 0.0, 1.0);
    glow.share = clamp(light.a / max(surfaces.a, 1e-6), 0.0, 1.0);
    return glow;
}

/* How much is seen of a surface that a cone meets. Behind the front of a lamp lies its back, or
the other way around for one that is seen from within, and must not count again, at whatever
size of voxel. So what was met of one side hides as much of the other. unpaired is that,
positive for fronts. */
fn voxel_shown_glow(unpaired: ptr<function, f32>, front: f32, back: f32) -> f32 {
    let is_front = *unpaired > 0.0 || (*unpaired == 0.0 && front >= back);
    let first = select(back, front, is_front);
    let second = select(front, back, is_front);
    let open = abs(*unpaired) + first;
    let shown = first + max(second - open, 0.0);
    *unpaired += front - back;
    return shown;
}

/* Cones start above their surface. This is how much light a small lamp gives to the surface
itself, for each part that it gives to the start. */
fn voxel_from_surface(from_start: vec3f, from_point: vec3f, normal: vec3f) -> f32 {
    let near = dot(from_start, from_start);
    let far = dot(from_point, from_point);
    let share = dot(from_point, normal) / max(dot(from_start, normal), 1e-6)
        * near * sqrt(near) / max(far * sqrt(far), 1e-12);
    return min(share, VOXEL_MOST_FROM_SURFACE);
}

/* The finest cube from first on that a cone with this spread uses at a point, or cube_count. */
fn voxel_cube_at(point: vec3f, first: u32, spread: f32) -> u32 {
    let offset = abs(point - voxel_grid.center);
    let farthest = max(offset.x, max(offset.y, offset.z));
    var cube = first;
    while (cube < voxel_grid.cube_count) {
        if (spread < voxel_grid.shares[cube]
            && farthest <= voxel_grid.reach[cube] * (1.0 - voxel_grid.edge * spread)) {
            break;
        }
        cube++;
    }
    return cube;
}

/* The metal that a cone has met, for the caller to follow what it mirrors. All are sums over the
samples, weighed by how much each blocks. */
struct VoxelMetal {
    share: f32,
    // The share times the color
    color: vec3f,
    // The light it has as a matte surface, which is part of what voxel_trace returns
    matte_light: vec3f,
    normal: vec3f,
    // Where it is
    point: vec3f,
}

var<private> voxel_met_metal: VoxelMetal;

/* Add the metal of a sample. blocks is how much of the cone it blocks, and light what it adds. */
fn voxel_meet_metal(cube: u32, place: vec3f, level: f32, at: vec3f, blocks: f32, light: vec3f) {
    let half_texel = 0.5 * exp2(level) / f32(voxel_grid.count / 2u);
    let inside = clamp(place, vec3f(half_texel), vec3f(1.0 - half_texel));
    let corner = vec3f(
        (f32(VOXEL_METAL_TILE) + inside.x) / f32(VOXEL_TILES), inside.y,
        (f32(cube) + inside.z) / f32(voxel_grid.cube_count),
    );
    let color = textureSampleLevel(voxel_levels, voxel_sampler, corner, level);
    if (color.a <= 0.0) {
        return;
    }
    let next = corner + vec3f(1.0 / f32(VOXEL_TILES), 0.0, 0.0);
    let normal = textureSampleLevel(voxel_levels, voxel_sampler, next, level);
    let part = blocks / max(normal.a, 1e-6);
    let share = part * color.a;
    voxel_met_metal.share += share;
    voxel_met_metal.color += part * color.rgb;
    voxel_met_metal.matte_light += light * color.a / max(normal.a, 1e-6);
    voxel_met_metal.normal += part * normal.xyz;
    voxel_met_metal.point += share * at;
}

/* The light that a cone meets on its way from a point of a surface, and in alpha how much of it
is blocked.

shift, from 0 to 1, moves the samples along the cone. If it differs between cones, neither the
space between samples nor the change from one level to the next shows as a band. Likewise spread
decides which cubes the cone uses, so that the average over many cones changes gradually from
one to the next. */
fn voxel_trace(
    point: vec3f, normal: vec3f, direction: vec3f, footprint: f32, shift: f32, spread: f32,
) -> vec4f {
    var met = vec4f(0.0);
    voxel_met_metal = VoxelMetal();
    var cube = voxel_cube_at(point, 0u, spread);
    if (cube >= voxel_grid.cube_count) {
        return met;
    }
    let last_level = log2(f32(voxel_grid.count / VOXEL_WIDEST_PARTS));
    let first_voxel = voxel_grid.cubes[cube].w;
    let start = point + VOXEL_START_ABOVE * first_voxel * normal;
    var along = (VOXEL_START_ALONG + (shift - 0.5) * VOXEL_STRIDE) * first_voxel;
    // Lamps must not block their own light. So it is only blocked by surfaces that do not glow,
    // and by how much of the cone is covered by lamps that were seen already.
    var blocked = 0.0;
    var covered = 0.0;
    var unpaired = 0.0;
    var glowing = vec3f(0.0);
    var last_step = VOXEL_STRIDE * first_voxel;
    while (blocked < VOXEL_OPAQUE && (met.a < VOXEL_OPAQUE || covered < VOXEL_MOST_COVERED)) {
        let at = start + along * direction;
        cube = voxel_cube_at(at, cube, spread);
        if (cube >= voxel_grid.cube_count) {
            break;
        }
        let voxel = voxel_grid.cubes[cube].w;
        let place = (at - voxel_grid.cubes[cube].xyz) / (voxel * f32(voxel_grid.count));
        let away = dot(at - point, normal) / voxel;
        // Whole levels only, which cost half as much as blended ones. Cones change it in
        // different places, so that their average is blended.
        let wanted = log2(footprint * along / voxel) + shift;
        let level = clamp(
            select(floor(wanted), wanted - 0.5, VOXEL_BLENDS_LEVELS),
            select(0.0, 1.0, VOXEL_BLENDS_LEVELS), last_level,
        );
        let glow_level = max(level - 1.0, 0.0);
        let surfaces = voxel_surfaces(cube, place, glow_level);
        if (surfaces.a <= 0.0) {
            last_step = VOXEL_STRIDE * voxel * exp2(level);
            along += last_step;
            continue;
        }
        var found: vec4f;
        if (level < 1.0) {
            found = voxel_finest(cube, place, direction, away, normal);
        } else {
            found = voxel_sample_level(cube, place, direction, level - 1.0, away, normal);
        }
        // What is found is met along the width of a texel
        let blocks = VOXEL_STRIDE * (1.0 + VOXEL_WALL_BLOCKS * found.a);
        let before = met;
        met = voxel_add(met, found * blocks);
        if (VOXEL_FINDS_METALS && met.a > before.a) {
            let added = met - before;
            voxel_meet_metal(cube, place, max(level - 1.0, 0.0), at, added.a, added.rgb);
        }
        // Where no surface is, none glows. The finest voxels are smaller than glowing ones, and
        // close to its start a sample leaves out the surface there.
        var glow: VoxelGlow;
        let glows = any(surfaces.xyz > vec3f(0.0));
        if (glows && (found.a > 0.0 || level < 1.0 || away < 2.0 * exp2(level))) {
            glow = voxel_sample_glow(
                cube, place, direction, glow_level, away, normal, surfaces,
            );
        }
        if (glow.share > 0.0) {
            // A sample stands for half the way to those next to it. Steps get longer, so all of
            // the way to the next one would add light. Glowing voxels are twice as wide.
            let step = VOXEL_STRIDE * voxel * exp2(level);
            let width = 0.5 * (last_step + step) / (2.0 * voxel * exp2(glow_level));
            let paired = voxel_shown_glow(&unpaired, width * glow.front, width * glow.back);
            // Half of a closed lamp is seen from everywhere
            let seen = mix(0.5 * width * (glow.front + glow.back), paired, glow.open);
            let shown = min(seen, VOXEL_MOST_COVERED - covered);
            covered += shown;
            glowing += (1.0 - blocked) * shown * glow.light
                * voxel_from_surface(at - start, at - point, normal);
        }
        blocked += found.a * blocks * (1.0 - glow.share);
        last_step = VOXEL_STRIDE * voxel * exp2(level);
        along += last_step;
    }
    return met + vec4f(glowing, 0.0);
}

/* How much of the light of a lamp reaches a surface, by tracing a cone to one of its places.

way leads there from the point, and radius is how far before it the lamp itself begins. The cone
gets narrower again on its last part, so that it leaves out what the lamp is fixed to, but not a
wall in front of it. That is measured along facing, the normal of a flat lamp, if it is not zero.
footprint, shift and spread are as for voxel_trace. */
fn voxel_reaches(
    point: vec3f, normal: vec3f, way: vec3f, radius: f32, facing: vec3f, footprint: f32,
    shift: f32, spread: f32,
) -> f32 {
    var cube = voxel_cube_at(point, 0u, spread);
    if (cube >= voxel_grid.cube_count) {
        return 1.0;
    }
    let last_level = log2(f32(voxel_grid.count / VOXEL_WIDEST_PARTS));
    let first_voxel = voxel_grid.cubes[cube].w;
    let start = VOXEL_START_ABOVE * first_voxel * normal;
    let distance = length(way - start);
    let direction = (way - start) / max(distance, 1e-6);
    let end = distance - radius;
    let slope = select(1.0, abs(dot(direction, facing)), any(facing != vec3f(0.0)));
    var along = (VOXEL_START_ALONG + (shift - 0.5) * VOXEL_STRIDE) * first_voxel;
    var blocked = 0.0;
    while (blocked < VOXEL_OPAQUE) {
        let at = point + start + along * direction;
        cube = voxel_cube_at(at, cube, spread);
        if (cube >= voxel_grid.cube_count) {
            break;
        }
        let voxel = voxel_grid.cubes[cube].w;
        let left = slope * (end - along);
        if (left < VOXEL_LAMP_CLEAR * voxel) {
            break;
        }
        let place = (at - voxel_grid.cubes[cube].xyz) / (voxel * f32(voxel_grid.count));
        let away = dot(at - point, normal) / voxel;
        let width = min(footprint * along, 0.5 * left) / voxel;
        let level = clamp(floor(log2(width) + shift), 0.0, last_level);
        var found = 0.0;
        if (voxel_surfaces(cube, place, max(level - 1.0, 0.0)).a <= 0.0) {
        } else if (level < 1.0) {
            found = voxel_finest(cube, place, direction, away, normal).a;
        } else {
            found = voxel_sample_level(cube, place, direction, level - 1.0, away, normal).a;
        }
        blocked += found * VOXEL_STRIDE * (1.0 + VOXEL_WALL_BLOCKS * found);
        along += VOXEL_STRIDE * voxel * exp2(level);
    }
    return 1.0 - clamp((blocked - VOXEL_LAMP_GRAZES) / (1.0 - VOXEL_LAMP_GRAZES), 0.0, 1.0);
}

/* What a cone sees where nothing blocks it: the ambient light, and the sky. */
fn voxel_sky(direction: vec3f) -> vec3f {
    if (voxel_grid.sky_light <= 0.0) {
        return voxel_grid.ambient;
    }
    let level = sky_level(VOXEL_SKY_ROUGHNESS, textureNumLevels(sky_cube));
    let sky = textureSampleLevel(sky_cube, voxel_sampler, direction, level).rgb;
    return voxel_grid.ambient + sky * voxel_grid.sky_light;
}

/* Turn a direction as POLE has to be turned to become the normal. */
fn voxel_turned_to(normal: vec3f, direction: vec3f) -> vec3f {
    return direction - dot(direction, normal) / max(1.0 + dot(VOXEL_POLE, normal), 1e-4)
        * (VOXEL_POLE + normal);
}

/* One of count directions which spread evenly over the hemisphere, by the cosine to the normal,
so that each counts the same: a spiral of Fibonacci. */
fn voxel_direction(normal: vec3f, index: f32, count: f32) -> vec3f {
    let tangent = voxel_turned_to(normal, VOXEL_TANGENT);
    let away = (index + 0.5) / count;
    let angle = VOXEL_TAU * fract(index * VOXEL_GOLDEN_RATIO);
    return sqrt(1.0 - away) * normal
        + sqrt(away) * (cos(angle) * tangent + sin(angle) * cross(normal, tangent));
}
