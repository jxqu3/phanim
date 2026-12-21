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

@group(0) @binding(0) var source_depth: texture_depth_multisampled_2d;

@fragment
fn fs_main(@builtin(position) position: vec4f) -> DepthOutput {
    var out: DepthOutput;
    // Resolve to the nearest sample, matching the depth resolve WebGPU does
    // for a multisampled depth attachment. Reading sample 0 alone would treat
    // a silhouette pixel as background whenever its first sample is.
    let coord = vec2i(position.xy);
    let count = textureNumSamples(source_depth);
    var nearest = 1.0;
    for (var sample = 0u; sample < count; sample++) {
        nearest = min(nearest, textureLoad(source_depth, coord, sample));
    }
    out.depth = nearest;
    return out;
}
