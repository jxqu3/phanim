/*
The smaller levels of what screen-space reflections read, each from the one before, see
crates/phanim-render/src/reflections.rs.
*/
@group(0) @binding(0) var larger: texture_2d<f32>;
@group(0) @binding(1) var smooth_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

/* The nearest depth of the four texels below this one. The last row and column also hold what
is left over where the larger size is odd, or rays would miss it. */
@fragment
fn fs_nearest(@builtin(position) position: vec4f) -> @location(0) f32 {
    let size = vec2i(textureDimensions(larger));
    let texel = vec2i(position.xy);
    let last = select(vec2i(1), vec2i(2), 2 * texel + 3 == size);
    var nearest = 1e30;
    for (var y = 0; y <= last.y; y++) {
        for (var x = 0; x <= last.x; x++) {
            let other = min(2 * texel + vec2i(x, y), size - 1);
            nearest = min(nearest, textureLoad(larger, other, 0).r);
        }
    }
    return nearest;
}

/* A smooth average with the weights 1, 3, 3 and 1 along both axes, in four blended samples. */
@fragment
fn fs_light(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(larger));
    let middle = 2.0 * position.xy / size;
    let away = 0.75 / size;
    var sum = vec4f(0.0);
    for (var i = 0; i < 4; i++) {
        let side = vec2f(f32(2 * (i % 2) - 1), f32(2 * (i / 2) - 1));
        sum += textureSampleLevel(larger, smooth_sampler, middle + side * away, 0.0);
    }
    return 0.25 * sum;
}
