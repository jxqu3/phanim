/*
The shadow of glass, see inserts/shadow_tint.wgsl. The rest is as in inserts/shadow_pass.wgsl.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
// Has color_space.wgsl, and what a style may call
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl
#INSERT shadow_tint.wgsl

struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) color: vec4f,
    @location(2) distance: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> ShadowOutput {
    var out: ShadowOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    out.position = frame.shadow_view_proj * vec4f(vertex.point, 1.0);
    out.clip_distances = project_point(vertex.point).clip_distances;
    out.color = read_vec4(vertex.index, DATA_OFFSET_rgba);
    out.distance = out.position.w;
    return out;
}

@fragment
fn fs_main(in: ShadowOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    return shadow_tint(vec4f(written_to_linear(in.color.rgb), in.color.a), in.distance);
}
