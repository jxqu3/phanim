struct PositionOutput {
    @builtin(position) position: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> PositionOutput {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)
    );
    var out: PositionOutput;
    out.position = vec4f(corners[index], 0.0, 1.0);
    return out;
}

struct DepthOutput {
    @builtin(frag_depth) depth: f32,
}

@group(0) @binding(0) var source_depth: texture_depth_2d;

@fragment
fn fs_main(@builtin(position) position: vec4f) -> DepthOutput {
    let dims = vec2i(textureDimensions(source_depth));
    let coord = clamp(
        vec2i(position.xy), vec2i(0), dims - vec2i(1)
    );
    var out: DepthOutput;
    out.depth = textureLoad(source_depth, coord, 0);
    return out;
}
