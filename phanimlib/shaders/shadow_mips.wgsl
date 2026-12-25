/*
Makes the levels of shadow_nearest. Each texel holds the nearest depth of those it covers in
the shadow map or the level above, so pbr_soft_shadow can ask what is in the way within an area.
Drawn once per level, by crates/phanim-render/src/shadow_mips.rs.
*/
@group(0) @binding(0) var larger: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) f32 {
    let size = vec2i(textureDimensions(larger));
    let first = 2 * vec2i(position.xy);
    // The last texel of a level also covers what is left over of an odd size
    let last = select(first + 1, size - 1, first + 3 >= size);
    var nearest = 1.0;
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            nearest = min(nearest, textureLoad(larger, min(vec2i(x, y), size - 1), 0).r);
        }
    }
    return nearest;
}
