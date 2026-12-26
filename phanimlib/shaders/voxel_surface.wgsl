/*
What bounces light in place of a surface whose own shader has no voxel variant, see
shader::voxel_variant: the colors of its vertices.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) color: vec4f,
    @location(2) point: vec3f,
    @location(3) normal: vec3f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        return out;
    }
    out.clip_distances = project_point(vertex.point).clip_distances;
    out.color = read_vec4(vertex.index, DATA_OFFSET_rgba);
    out.point = vertex.point;
    out.normal = vertex.normal;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    return written_to_light(in.color);
}
