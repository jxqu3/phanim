/*
What glass.wgsl needs of the scene that was drawn before it, see
crates/phanim-render/src/glass.rs. For a scene without antialiasing, glass.rs replaces the type of the first texture.
*/
#INSERT packing.wgsl

// Each entry point reads one of these three
@group(0) @binding(0) var depths: texture_depth_multisampled_2d;
@group(0) @binding(0) var larger: texture_2d<f32>;
// The scene with its reflections and without them
@group(0) @binding(2) var with_reflections: texture_2d<f32>;
@group(0) @binding(3) var without_reflections: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

fn sample_count() -> u32 {
    return textureNumSamples(depths);
}

/* The nearest clip w of all samples, packed. */
@fragment
fn fs_depths(@builtin(position) position: vec4f) -> @location(0) vec4f {
    var depth = 1.0;
    for (var i = 0; i < i32(sample_count()); i++) {
        depth = min(depth, textureLoad(depths, vec2i(position.xy), i));
    }
    // The inverse of project_point.wgsl's mapping. The depth of an empty place is 1.
    let w = select(0.1 / max(1.1 - 2.0 * depth, 1e-6), SCREEN_NOTHING, depth >= 0.9);
    return vec4f(screen_packed_depth(w), 0.0, 0.0);
}

/* The nearest of the four texels below this one, as fs_nearest in reflection_levels.wgsl. */
@fragment
fn fs_nearest(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let size = vec2i(textureDimensions(larger));
    let texel = vec2i(position.xy);
    let last = select(vec2i(1), vec2i(2), 2 * texel + 3 == size);
    var nearest = SCREEN_NOTHING;
    for (var y = 0; y <= last.y; y++) {
        for (var x = 0; x <= last.x; x++) {
            let other = min(2 * texel + vec2i(x, y), size - 1);
            nearest = min(nearest, screen_unpacked_depth(textureLoad(larger, other, 0).rg));
        }
    }
    return vec4f(screen_packed_depth(nearest), 0.0, 0.0);
}

/* What reflections.wgsl has added to a pixel, for each of its samples. */
@fragment
fn fs_reflections(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    return vec4f(
        textureLoad(with_reflections, pixel, 0).rgb - textureLoad(without_reflections, pixel, 0).rgb,
        0.0,
    );
}
