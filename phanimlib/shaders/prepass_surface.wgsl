/*
The prepass of every surface without a variant of its own, which prepass_gltf.wgsl is. It reads
the same surface vertices as surface.wgsl, vertex styles included.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
// Not used here, but a vertex style may call what it declares
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl
#INSERT prepass.wgsl

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) normal: vec3f,
    @location(2) point: vec3f,
    @location(3) w: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let projection = project_point(vertex.point);
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.normal = vertex.normal;
    out.point = vertex.point;
    out.w = projection.position.w;
    return out;
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> PrepassOutput {
    var normal = select(-in.normal, in.normal, front_facing);
    // The normal of the triangle, where that of the surface is too slow to compile
    let flat_normal = cross(dpdx(in.point), dpdy(in.point));
    clip_test(in.clip_distances);
    if (HAS_SURFACE_VERTEX_STYLE && !NEEDS_STYLED_NORMAL) {
        let away = dot(flat_normal, frame.camera_position - in.point) < 0.0;
        normal = select(flat_normal, -flat_normal, away);
    }
    return prepass_output(pbr_safe_normal(normal, vec3f(0.0, 0.0, 1.0)), in.w);
}
