/*
What becomes of the sums in a voxel volume once all surfaces are drawn, see
inserts/voxel_store.wgsl.

Each voxel that holds a surface is in a list, see inserts/voxel_list.wgsl. average_sums turns its
sums into a normal and what its sides reflect, for voxel_light.wgsl, and empties them for the next
time. list_blocks makes another list, of the blocks of 2 by 2 by 2 voxels which hold one, for all
that works on those. clear_level and clear_voxels empty the textures by the lists of the last time.

The coarser levels are made six times, for light that travels
along each axis both ways, so that a wall shows only the side that is met first. They lie next to
each other along x in one texture: +x, -x, +y, -y, +z, -z. The cubes do so along z.

What glows has three tiles next to them, and metals have two, which hold means. There nothing blocks anything: coarser levels only add
up areas, so that a lamp has the same power in all of them.

list_kept and list_glow save the sums of surfaces that stay as they are, and restore_kept and
restore_glow put them back in a later frame, see voxel_keep.rs. Sums are whole numbers, so this gives the same as drawing again.
*/
#INSERT voxel_volume.wgsl
#INSERT voxel_list.wgsl

const GROUP: u32 = 4u;
const DIRECTIONS: u32 = 6u;
const GLOW_TILES: u32 = 3u;
const METAL_TILES: u32 = 2u;

@group(0) @binding(0) var<uniform> volume: VoxelVolume;
@group(0) @binding(1) var<storage, read_write> sums: array<u32>;
// One side in the lower half of x, the other in the upper half
@group(0) @binding(2) var written_colors: texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var written_normals: texture_storage_3d<rgba8snorm, write>;

@group(0) @binding(4) var colors: texture_3d<f32>;
@group(0) @binding(5) var normals: texture_3d<f32>;
@group(0) @binding(6) var written_level: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var finer_level: texture_3d<f32>;

@group(0) @binding(8) var<storage, read_write> filled: array<u32>;
@group(0) @binding(9) var<storage, read_write> filled_next: VoxelListSize;
@group(0) @binding(10) var<storage, read> filled_size: array<u32, 4>;
// An index and all sums, first for each voxel in the order of the list above, then from the end on
// for each block
@group(0) @binding(11) var<storage, read_write> kept: array<u32>;
@group(0) @binding(12) var<storage, read_write> kept_glows: VoxelListSize;
@group(0) @binding(13) var<storage, read> kept_before: array<u32>;
// How many there are of what a pass puts back, or for average_sums, of what was
@group(0) @binding(14) var<storage, read> kept_size: array<u32, 4>;

// The blocks with a surface, see VOXEL_BLOCK_WORDS
@group(0) @binding(15) var<storage, read_write> filled_blocks: array<u32>;
@group(0) @binding(16) var<storage, read_write> blocks_next: VoxelListSize;
@group(0) @binding(17) var<storage, read> blocks_size: array<u32, 4>;

// Reads the mean of eight texels from between them
@group(0) @binding(18) var level_sampler: sampler;

const KEPT_WORDS: u32 = 15u;

/* Once all colors have their alpha. The first voxel of a block that holds a surface lists it. */
@compute @workgroup_size(VOXEL_LIST_GROUP)
fn list_blocks(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= filled_size[3]) {
        return;
    }
    let count = volume.count;
    let voxel = voxel_place(voxel_unpacked_index(filled[VOXEL_LIST_WORDS * place]), count);
    let corner = voxel % 2u;
    let own = corner.x + 2u * corner.y + 4u * corner.z;
    let block = voxel - corner + vec3u(0u, 0u, volume.cube * count);
    for (var i = 0u; i < own; i++) {
        if (textureLoad(colors, block + vec3u(i % 2u, (i / 2u) % 2u, i / 4u), 0).a > 0.0) {
            return;
        }
    }
    let entry = atomicAdd(&blocks_next.entries, 1u);
    let group = entry / VOXEL_LIST_GROUP;
    atomicMax(&blocks_next.row, min(group + 1u, VOXEL_LIST_ROW));
    atomicMax(&blocks_next.rows, group / VOXEL_LIST_ROW + 1u);
    filled_blocks[VOXEL_BLOCK_WORDS * entry] = voxel_index(voxel / 2u, count / 2u);
    filled_blocks[VOXEL_BLOCK_WORDS * entry + 1u] = place;
}

/* The block at a place of the list, or one past all of them. */
fn listed_block(thread: vec3u) -> vec3u {
    let entry = voxel_list_place(thread);
    if (entry < blocks_size[3]) {
        return voxel_place(filled_blocks[VOXEL_BLOCK_WORDS * entry], volume.count / 2u);
    }
    return vec3u(volume.count);
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn clear_level(@builtin(global_invocation_id) thread: vec3u) {
    let block = listed_block(thread);
    if (block.x < volume.count) {
        for (var i = 0u; i < VOXEL_TILES; i++) {
            let tile = vec3u(i, 0u, volume.cube) * (volume.count / 2u);
            textureStore(written_level, block + tile, vec4f(0.0));
        }
    }
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn clear_voxels(@builtin(global_invocation_id) thread: vec3u) {
    let entry = voxel_list_place(thread);
    if (entry >= filled_size[3]) {
        return;
    }
    let count = volume.count;
    let index = voxel_unpacked_index(filled[VOXEL_LIST_WORDS * entry]);
    let texel = voxel_place(index, count) + vec3u(0u, 0u, volume.cube * count);
    textureStore(written_colors, texel, vec4f(0.0));
    textureStore(written_colors, texel + vec3u(count, 0u, 0u), vec4f(0.0));
    textureStore(written_normals, texel, vec4f(0.0));
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn average_sums(@builtin(global_invocation_id) thread: vec3u) {
    let entry = VOXEL_LIST_WORDS * voxel_list_place(thread);
    if (entry >= VOXEL_LIST_WORDS * filled_size[3]) {
        return;
    }
    let count = volume.count;
    let index = filled[entry];
    let first = voxel_sums_at(index, count);
    var all_sums = array<u32, VOXEL_SUMS>();
    let place = voxel_list_place(thread);
    let is_kept = place < kept_size[3];
    if (is_kept) {
        for (var i = 0u; i < VOXEL_SUMS; i++) {
            all_sums[i] = kept_before[KEPT_WORDS * place + 2u + i];
        }
    }
    // Most of what is kept has nothing else drawn over it
    if (!is_kept || sums[index] != kept_before[KEPT_WORDS * place + 1u]) {
        for (var i = 0u; i < VOXEL_SUMS; i++) {
            all_sums[i] += sums[first + i];
            sums[first + i] = 0u;
        }
    }
    let fragments = vec2u(sums[index] & 0xffffu, sums[index] >> 16u);
    let added = vec2f(min(fragments, vec2u(VOXEL_MOST_FRAGMENTS)));
    var reflects = array<vec3f, 2>();
    var normal = vec3f(0.0);
    for (var i = 0u; i < 3u; i++) {
        reflects[0][i] = f32(all_sums[i]);
        reflects[1][i] = f32(all_sums[3u + i]);
        normal[i] = f32(bitcast<i32>(all_sums[6u + i]));
    }
    let share = 1.0 / f32(VOXEL_STEPS);
    let mean = share / (added.x + added.y);
    let away = f32(bitcast<i32>(all_sums[9])) * mean;
    sums[index] = 0u;
    filled[entry] = voxel_packed_place(index, away);
    filled[entry + 1u] = voxel_packed_share(reflects[0] * share / max(added.x, 1.0));
    filled[entry + 2u] = voxel_packed_share(reflects[1] * share / max(added.y, 1.0));
    let texel = voxel_place(index, count) + vec3u(0u, 0u, volume.cube * count);
    // The sign says which way the surface was built
    let metallic = f32(all_sums[10]) * mean;
    let built = select(-1.0, 1.0, bitcast<i32>(all_sums[11]) >= 0);
    textureStore(written_normals, texel, vec4f(normal * mean, built * metallic));
}

/* List the sums of all voxels that hold a surface. */
@compute @workgroup_size(VOXEL_LIST_GROUP)
fn list_kept(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= min(filled_size[3], volume.kept_room)) {
        return;
    }
    let entry = KEPT_WORDS * place;
    let index = filled[VOXEL_LIST_WORDS * place];
    kept[entry] = index;
    kept[entry + 1u] = sums[index];
    let first = voxel_sums_at(index, volume.count);
    for (var i = 0u; i < VOXEL_SUMS; i++) {
        kept[entry + 2u + i] = sums[first + i];
    }
}

/* The same for the blocks that surfaces cross, whether they glow or could cover a lamp. If both
do not fit, this may overwrite the others, and none is used. */
@compute @workgroup_size(GROUP, GROUP, GROUP)
fn list_glow(@builtin(global_invocation_id) place: vec3u) {
    let count = volume.count;
    if (any(place >= vec3u(count / 2u))) {
        return;
    }
    let first = voxel_glow_at(place, count);
    if (sums[first + 4u] == 0u) {
        return;
    }
    let next = atomicAdd(&kept_glows.entries, 1u);
    let group = next / VOXEL_LIST_GROUP;
    atomicMax(&kept_glows.row, min(group + 1u, VOXEL_LIST_ROW));
    atomicMax(&kept_glows.rows, group / VOXEL_LIST_ROW + 1u);
    if (next < volume.kept_room) {
        let entry = KEPT_WORDS * (volume.kept_room - 1u - next);
        kept[entry] = voxel_index(place, count / 2u);
        for (var i = 0u; i < VOXEL_GLOW_SUMS; i++) {
            kept[entry + 1u + i] = sums[first + i];
        }
    }
}

/* Fill the empty list with the voxels that were listed. Their fragments mark them as filled, and
average_sums takes the other sums from the list. */
@compute @workgroup_size(VOXEL_LIST_GROUP)
fn restore_kept(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= kept_size[3]) {
        return;
    }
    let entry = KEPT_WORDS * place;
    let index = kept_before[entry];
    filled[VOXEL_LIST_WORDS * place] = index;
    sums[index] = kept_before[entry + 1u];
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn restore_glow(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= kept_size[3]) {
        return;
    }
    let count = volume.count;
    let entry = KEPT_WORDS * (volume.kept_room - 1u - place);
    let first = voxel_glow_at(voxel_place(kept_before[entry], count / 2u), count);
    for (var i = 0u; i < VOXEL_GLOW_SUMS; i++) {
        sums[first + i] = kept_before[entry + 1u + i];
    }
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

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn shrink_voxels(@builtin(global_invocation_id) thread: vec3u) {
    let count = volume.count;
    let place = listed_block(thread);
    if (place.x >= count) {
        return;
    }
    var sides: array<array<vec4f, 2>, 8>;
    var turned: array<vec3f, 8>;
    var metals = array<vec4f, METAL_TILES>();
    for (var i = 0u; i < 8u; i++) {
        let voxel = 2u * place + vec3u(i % 2u, (i / 2u) % 2u, i / 4u + volume.cube * count);
        sides[i][0] = textureLoad(colors, voxel, 0);
        if (sides[i][0].a > 0.0) {
            sides[i][1] = textureLoad(colors, voxel + vec3u(count, 0u, 0u), 0);
            let normal = textureLoad(normals, voxel, 0);
            turned[i] = normal.xyz;
            metals[0].a += 0.125 * abs(normal.w);
            metals[1] += 0.125 * vec4f(normal.w * normal.xyz, 1.0);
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
    if (metals[0].a > 0.0) {
        // The color of the first voxel stands for all of the block
        let voxel = VOXEL_LIST_WORDS * filled_blocks[VOXEL_BLOCK_WORDS * voxel_list_place(thread) + 1u];
        let color = max(voxel_unpacked_share(filled[voxel + 1u]), voxel_unpacked_share(filled[voxel + 2u]));
        metals[0] = vec4f(color * metals[0].a, metals[0].a);
    }
    for (var i = 0u; i < METAL_TILES; i++) {
        let tile = vec3u(VOXEL_METAL_TILE + i, 0u, volume.cube) * (count / 2u);
        textureStore(written_level, place + tile, metals[i]);
    }
}

/* What glows in a block of voxels, by the sums from this one on that have its light. */
fn store_glow(place: vec3u, light: u32) {
    let first = voxel_glow_at(place, volume.count);
    var tiles = array<vec4f, GLOW_TILES>();
    if (sums[first + 4u] > 0u) {
        let share = 1.0 / f32(VOXEL_GLOW_AREA_STEPS);
        for (var i = 0u; i < 3u; i++) {
            tiles[0][i] = f32(sums[first + light + i]) / f32(VOXEL_GLOW_LIGHT_STEPS);
            tiles[1][i] = f32(bitcast<i32>(sums[first + 5u + i])) * share;
            tiles[2][i] = f32(sums[first + 8u + i]) * share;
        }
        tiles[0].a = f32(sums[first + 3u]) * share;
        // Lamps whose light is all in lamps.wgsl only block, like other surfaces
        if (all(tiles[0].rgb <= vec3f(0.0))) {
            tiles = array<vec4f, GLOW_TILES>();
        }
        tiles[2].a = f32(sums[first + 4u]) * share;
    }
    for (var i = 0u; i < GLOW_TILES; i++) {
        let tile = vec3u(VOXEL_GLOW_TILE + i, 0u, volume.cube) * (volume.count / 2u);
        textureStore(written_level, place + tile, tiles[i]);
    }
}

/* With all lamps, for further bounces. */
@compute @workgroup_size(VOXEL_LIST_GROUP)
fn average_all_glow(@builtin(global_invocation_id) thread: vec3u) {
    let place = listed_block(thread);
    if (place.x < volume.count) {
        store_glow(place, 0u);
    }
}

/* Without the light that lamps.wgsl gives, for the screen. This empties the sums, so it comes
last. */
@compute @workgroup_size(VOXEL_LIST_GROUP)
fn average_glow(@builtin(global_invocation_id) thread: vec3u) {
    let place = listed_block(thread);
    if (place.x >= volume.count) {
        return;
    }
    store_glow(place, 11u);
    let first = voxel_glow_at(place, volume.count);
    for (var i = 0u; i < VOXEL_GLOW_SUMS; i++) {
        sums[first + i] = 0u;
    }
}

/* All cubes at once, whose levels lie one after the other along z. */
@compute @workgroup_size(GROUP, GROUP, GROUP)
fn shrink_level(@builtin(global_invocation_id) place: vec3u) {
    let size = textureDimensions(finer_level).yyz;
    if (any(place >= size / 2u)) {
        return;
    }
    let between = (2.0 * vec3f(place) + 1.0) / vec3f(textureDimensions(finer_level));
    let step = vec3f(1.0 / f32(VOXEL_TILES), 0.0, 0.0);
    for (var i = VOXEL_GLOW_TILE; i < VOXEL_TILES; i++) {
        let mean = textureSampleLevel(finer_level, level_sampler, between + f32(i) * step, 0.0);
        // Of what glows the sum of all eight. The face of a voxel grows by four.
        let grows = select(2.0, 1.0, i >= VOXEL_METAL_TILE);
        textureStore(written_level, place + vec3u(i * size.x / 2u, 0u, 0u), grows * mean);
    }
    for (var direction = 0u; direction < DIRECTIONS; direction += 2u) {
        // Most is empty. What blocks light does so both ways.
        let mean = textureSampleLevel(
            finer_level, level_sampler, between + f32(direction) * step, 0.0,
        );
        if (mean.a > 0.0) {
            shrink_direction(place, direction, size.x);
            shrink_direction(place, direction + 1u, size.x);
        } else {
            let tile = vec3u(direction * size.x / 2u, 0u, 0u);
            textureStore(written_level, place + tile, vec4f(0.0));
            textureStore(written_level, place + tile + vec3u(size.x / 2u, 0u, 0u), vec4f(0.0));
        }
    }
}

fn shrink_direction(place: vec3u, direction: u32, size: u32) {
    let tile = vec3u(direction * size, 0u, 0u);
    var sum = vec4f(0.0);
    for (var column = 0u; column < 4u; column++) {
        let first = 2u * place + tile + child(direction, column, false);
        let last = 2u * place + tile + child(direction, column, true);
        sum += 0.25 * voxel_add(
            textureLoad(finer_level, first, 0), textureLoad(finer_level, last, 0),
        );
    }
    textureStore(written_level, place + tile / 2u, sum);
}
