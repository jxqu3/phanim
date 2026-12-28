/*
Lights the voxels that hold a surface, whatever number of surfaces and fragments made them.

light_voxels writes the light of the three lights to both sides of each. After the levels were made
of that, trace_bounce looks for what reaches each block of 2 by 2 by 2 voxels from all others.
add_bounce and store_bounce write the sum of both. Those are two passes since a pass cannot read a
texture that it writes.

It uses the bindings of pbr.wgsl for what both read.
*/
#INSERT frame_uniforms.wgsl
#INSERT color_space.wgsl
#INSERT lighting_uniforms.wgsl
#INSERT sky_filter.wgsl
#INSERT voxel_trace.wgsl
#INSERT voxel_list.wgsl
#INSERT raster_shadows.wgsl

@group(0) @binding(7) var sky_cube: texture_cube<f32>;
// What the first bounce has left
@group(0) @binding(13) var voxel_levels: texture_3d<f32>;
@group(0) @binding(14) var<uniform> voxel_grid: VoxelGrid;
@group(0) @binding(15) var voxel_sampler: sampler;

// See voxels.wgsl
@group(1) @binding(0) var<uniform> volume: VoxelVolume;
@group(1) @binding(1) var<storage, read_write> filled: array<u32>;
@group(1) @binding(2) var<storage, read> filled_size: array<u32, 4>;
@group(1) @binding(3) var normals: texture_3d<f32>;
@group(1) @binding(4) var colors: texture_3d<f32>;
@group(1) @binding(5) var written_colors: texture_storage_3d<rgba16float, write>;
// What reaches both sides of each block, and the normal of the first one. Only blocks with a
// surface have something, and one cube after the other uses them.
@group(1) @binding(6) var<storage, read_write> blocks: array<u32>;

@group(1) @binding(7) var<storage, read_write> filled_blocks: array<u32>;
@group(1) @binding(8) var<storage, read> blocks_size: array<u32, 4>;

const BLOCK_WORDS: u32 = 3u;

const PI: f32 = 3.14159265359;
// Cones of each side of a block for the second bounce. Blocks next to each other have other ones,
// which repeat every CELLS blocks. cell_number is made for 4.
const BOUNCE_CONES: i32 = 1;
const BOUNCE_CELLS: i32 = 4;
// Where several surfaces meet in a voxel, their mean place may lie behind one of them. So their
// shadow is looked up this much farther out, in voxels, the more their normals differ.
const SHADOW_ABOVE: f32 = 0.5;

/* The surface in a voxel of the list. */
struct Filled {
    // In the first half of the colors
    texel: vec3u,
    point: vec3f,
    // Of length 1, and the mean of all fragments, which is shorter where they differ
    normal: vec3f,
    mean_normal: vec3f,
}

fn filled_at(entry: u32) -> Filled {
    let packed = filled[entry];
    let place = voxel_place(voxel_unpacked_index(packed), volume.count);
    var found: Filled;
    found.texel = place + vec3u(0u, 0u, volume.cube * volume.count);
    found.mean_normal = textureLoad(normals, found.texel, 0).xyz;
    found.normal = pbr_safe_normal(found.mean_normal, vec3f(0.0, 0.0, 1.0));
    found.point = volume.low + volume.voxel
        * (vec3f(place) + 0.5 + voxel_unpacked_away(packed) * found.normal);
    return found;
}

/* What a white, matte surface sends to all sides of the light of the three lights. */
fn direct_light(point: vec3f, normal: vec3f, mean_normal: vec3f) -> vec3f {
    let above = SHADOW_ABOVE * volume.voxel * (1.0 - min(length(mean_normal), 1.0));
    let visible = pbr_shadows(point + above * normal, normal);
    let key = max(dot(mean_normal, pbr_safe_normal(frame.light_position - point, normal)), 0.0);
    let fill = max(dot(mean_normal, pbr_safe_normal(frame.fill_position - point, normal)), 0.0);
    let rim = max(dot(mean_normal, pbr_safe_normal(frame.rim_position - point, normal)), 0.0);
    return (visible.x * key * frame.key_color.a * written_to_linear(frame.key_color.rgb)
        + visible.y * fill * frame.fill_intensity * written_to_linear(frame.fill_color.rgb)
        + visible.z * rim * frame.rim_intensity * written_to_linear(frame.rim_color.rgb)) / PI;
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn light_voxels(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= filled_size[3]) {
        return;
    }
    let entry = VOXEL_LIST_WORDS * place;
    let voxel = filled_at(entry);
    for (var side = 0u; side < VOXEL_SIDES; side++) {
        let reflects = voxel_unpacked_share(filled[entry + 1u + side]);
        var light = vec3f(0.0);
        if (any(reflects > vec3f(0.0))) {
            let ahead = select(-1.0, 1.0, side == 0u);
            light = reflects * direct_light(
                voxel.point, ahead * voxel.normal, ahead * voxel.mean_normal,
            );
        }
        textureStore(
            written_colors, voxel.texel + vec3u(side * volume.count, 0u, 0u), vec4f(light, 1.0),
        );
    }
}

/* The blurred levels are enough here, and spare two more textures. */
fn voxel_finest(
    cube: u32, place: vec3f, direction: vec3f, away: f32, start_normal: vec3f,
) -> vec4f {
    return voxel_sample_level(cube, place, direction, 0.0, away, start_normal);
}

/* A place in the pattern of cells. The 16 cells of any layer have numbers that spread evenly over
all 64, or a wall would only look into some directions. This adds and multiplies in the field of
four elements, where two layers share no more than they must. */
fn cell_number(cell: vec3u) -> u32 {
    let doubled = (((cell >> vec3u(1u)) ^ cell) & vec3u(1u)) * 2u + (cell >> vec3u(1u));
    let tripled = doubled ^ cell;
    let first = cell.x ^ cell.y ^ cell.z;
    let second = cell.x ^ doubled.y ^ tripled.z;
    return 16u * first + 4u * second + cell.x;
}

/* The light that reaches a surface from the others, and from the sky past them. */
fn bounced_light(point: vec3f, normal: vec3f) -> vec3f {
    let cell = vec3i(floor(point / (2.0 * volume.voxel))) & vec3i(BOUNCE_CELLS - 1);
    let place = i32(cell_number(vec3u(cell)));
    let places = BOUNCE_CELLS * BOUNCE_CELLS * BOUNCE_CELLS;
    var light = vec3f(0.0);
    for (var i = 0; i < BOUNCE_CONES; i++) {
        let index = f32(i * places + place);
        let direction = voxel_direction(normal, index, f32(BOUNCE_CONES * places));
        let met = voxel_trace(
            point, normal, direction, VOXEL_FOOTPRINT,
            fract((index + 0.5) * VOXEL_PLASTIC_RATIO), fract((index + 0.5) * VOXEL_PLASTIC_SQUARE),
        );
        light += met.rgb + (1.0 - min(met.a, 1.0)) * voxel_sky(direction);
    }
    return light / f32(BOUNCE_CONES);
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn trace_bounce(@builtin(global_invocation_id) thread: vec3u) {
    let listed = voxel_list_place(thread);
    if (listed >= blocks_size[3]) {
        return;
    }
    let count = volume.count;
    let block = voxel_place(filled_blocks[listed], count / 2u);
    var first = vec3f(0.0);
    var normal = vec3f(0.0);
    var place = vec3f(0.0);
    var found = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let voxel = 2u * block + vec3u(i % 2u, (i / 2u) % 2u, i / 4u);
        let texel = voxel + vec3u(0u, 0u, volume.cube * count);
        if (textureLoad(colors, texel, 0).a <= 0.0) {
            continue;
        }
        let other = textureLoad(normals, texel, 0).xyz;
        if (found == 0.0) {
            first = other;
        }
        // Voxels next to each other may keep opposite sides
        normal += select(other, -other, dot(first, other) < 0.0);
        place += vec3f(voxel) + 0.5;
        found += 1.0;
    }
    normal = pbr_safe_normal(normal, vec3f(0.0, 0.0, 1.0));
    let point = volume.low + volume.voxel * place / found;
    let entry = BLOCK_WORDS * voxel_index(block, count / 2u);
    blocks[entry] = voxel_packed_light(bounced_light(point, normal));
    blocks[entry + 1u] = voxel_packed_light(bounced_light(point, -normal));
    blocks[entry + 2u] = pack4x8snorm(vec4f(normal, 0.0));
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn add_bounce(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= filled_size[3]) {
        return;
    }
    let entry = VOXEL_LIST_WORDS * place;
    let count = volume.count;
    let voxel = voxel_place(voxel_unpacked_index(filled[entry]), count);
    let texel = voxel + vec3u(0u, 0u, volume.cube * count);
    let block = BLOCK_WORDS * voxel_index(voxel / 2u, count / 2u);
    let turned = dot(
        textureLoad(normals, texel, 0).xyz, unpack4x8snorm(blocks[block + 2u]).xyz,
    ) < 0.0;
    for (var side = 0u; side < VOXEL_SIDES; side++) {
        let reaches = voxel_unpacked_light(blocks[block + select(side, 1u - side, turned)]);
        let light = textureLoad(colors, texel + vec3u(side * count, 0u, 0u), 0).rgb
            + voxel_unpacked_share(filled[entry + 1u + side]) * reaches;
        filled[entry + 1u + side] = voxel_packed_light(light);
    }
}

@compute @workgroup_size(VOXEL_LIST_GROUP)
fn store_bounce(@builtin(global_invocation_id) thread: vec3u) {
    let place = voxel_list_place(thread);
    if (place >= filled_size[3]) {
        return;
    }
    let entry = VOXEL_LIST_WORDS * place;
    let texel = voxel_place(voxel_unpacked_index(filled[entry]), volume.count)
        + vec3u(0u, 0u, volume.cube * volume.count);
    for (var side = 0u; side < VOXEL_SIDES; side++) {
        let light = voxel_unpacked_light(filled[entry + 1u + side]);
        textureStore(
            written_colors, texel + vec3u(side * volume.count, 0u, 0u), vec4f(light, 1.0),
        );
    }
}
