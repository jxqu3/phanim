/*
What becomes of the sums in a voxel volume once all surfaces are drawn, see
inserts/voxel_store.wgsl.

average_sums turns them into the colors of both sides, with 1 as alpha where there is a surface,
and empties them for the next time. The coarser levels are made six times, for light that travels
along each axis both ways, so that a wall shows only the side that is met first. They lie next to
each other along x in one texture: +x, -x, +y, -y, +z, -z. The cubes do so along z.
*/
#INSERT voxel_volume.wgsl

const GROUP: u32 = 4u;
const DIRECTIONS: u32 = 6u;

@group(0) @binding(0) var<uniform> volume: VoxelVolume;
@group(0) @binding(1) var<storage, read_write> sums: array<u32>;
// One side in the lower half of x, the other in the upper half
@group(0) @binding(2) var written_colors: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var written_normals: texture_storage_3d<rgba8snorm, write>;

@group(0) @binding(4) var colors: texture_3d<f32>;
@group(0) @binding(5) var normals: texture_3d<f32>;
@group(0) @binding(6) var written_level: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var finer_level: texture_3d<f32>;

@compute @workgroup_size(GROUP, GROUP, GROUP)
fn average_sums(@builtin(global_invocation_id) place: vec3u) {
    let count = volume.count;
    if (any(place >= vec3u(count))) {
        return;
    }
    let index = voxel_index(place, count);
    let found = vec2u(sums[VOXEL_SIDES * index], sums[VOXEL_SIDES * index + 1u]);
    var colors = array<vec3f, 2>();
    var normal = vec3f(0.0);
    let filled = found.x + found.y > 0u;
    if (filled) {
        let first = voxel_sums_at(index, count);
        let added = vec2f(min(found, vec2u(VOXEL_MOST_FRAGMENTS)));
        for (var i = 0u; i < 3u; i++) {
            colors[0][i] = f32(sums[first + i]);
            colors[1][i] = f32(sums[first + 3u + i]);
            normal[i] = f32(bitcast<i32>(sums[first + 6u + i]));
        }
        for (var i = 0u; i < VOXEL_SUMS; i++) {
            sums[first + i] = 0u;
        }
        sums[VOXEL_SIDES * index] = 0u;
        sums[VOXEL_SIDES * index + 1u] = 0u;
        let share = 1.0 / f32(VOXEL_STEPS);
        normal *= share / (added.x + added.y);
        colors[0] *= share / max(added.x, 1.0);
        colors[1] *= share / max(added.y, 1.0);
    }
    let alpha = select(0.0, 1.0, filled);
    let target_place = place + vec3u(0u, 0u, volume.cube * count);
    textureStore(written_colors, target_place, vec4f(colors[0], alpha));
    textureStore(written_colors, target_place + vec3u(count, 0u, 0u), vec4f(colors[1], alpha));
    textureStore(written_normals, target_place, vec4f(normal, 0.0));
}

/* The corner of a block of 2 by 2 by 2 voxels that light meets first or last in a column. */
fn child(direction: u32, column: u32, is_last: bool) -> vec3u {
    let axis = direction / 2u;
    var corner = vec3u(0u);
    corner[axis] = select(0u, 1u, is_last != (direction % 2u == 1u));
    corner[(axis + 1u) % 3u] = column % 2u;
    corner[(axis + 2u) % 3u] = column / 2u;
    return corner;
}

@compute @workgroup_size(GROUP, GROUP, GROUP)
fn shrink_voxels(@builtin(global_invocation_id) place: vec3u) {
    let count = volume.count;
    if (any(place >= vec3u(count / 2u))) {
        return;
    }
    var sides: array<array<vec4f, 2>, 8>;
    var turned: array<vec3f, 8>;
    for (var i = 0u; i < 8u; i++) {
        let voxel = 2u * place + vec3u(i % 2u, (i / 2u) % 2u, i / 4u + volume.cube * count);
        sides[i][0] = textureLoad(colors, voxel, 0);
        if (sides[i][0].a > 0.0) {
            sides[i][1] = textureLoad(colors, voxel + vec3u(count, 0u, 0u), 0);
            turned[i] = textureLoad(normals, voxel, 0).xyz;
        }
    }
    for (var direction = 0u; direction < DIRECTIONS; direction++) {
        var sum = vec4f(0.0);
        let ahead = select(1.0, -1.0, direction % 2u == 1u);
        for (var column = 0u; column < 4u; column++) {
            var met = vec4f(0.0);
            for (var depth = 0u; depth < 2u; depth++) {
                let corner = child(direction, column, depth == 1u);
                let i = corner.x + 2u * corner.y + 4u * corner.z;
                let cosine = ahead * turned[i][direction / 2u];
                // Light that travels against the normal meets the side it points to
                let color = select(sides[i][1], sides[i][0], cosine < 0.0);
                met = voxel_add(met, color * voxel_blocks(cosine, turned[i]));
            }
            sum += 0.25 * met;
        }
        let tile = vec3u(direction, 0u, volume.cube) * (count / 2u);
        textureStore(written_level, place + tile, sum);
    }
}

@compute @workgroup_size(GROUP, GROUP, GROUP)
fn shrink_level(@builtin(global_invocation_id) place: vec3u) {
    let finer = textureDimensions(finer_level).y;
    if (any(place >= vec3u(finer / 2u))) {
        return;
    }
    for (var direction = 0u; direction < DIRECTIONS; direction++) {
        let tile = 2u * place + vec3u(direction, 0u, volume.cube) * finer;
        var sum = vec4f(0.0);
        for (var column = 0u; column < 4u; column++) {
            let first = textureLoad(finer_level, tile + child(direction, column, false), 0);
            let last = textureLoad(finer_level, tile + child(direction, column, true), 0);
            sum += 0.25 * voxel_add(first, last);
        }
        textureStore(
            written_level, place + vec3u(direction, 0u, volume.cube) * (finer / 2u), sum,
        );
    }
}
