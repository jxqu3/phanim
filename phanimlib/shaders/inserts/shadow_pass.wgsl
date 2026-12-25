/*
A depth-only pass over a surface grid from a light's point of view. It
reads the same surface vertices as surface.wgsl, so a grid and a triangle-list
surface both cast shadows, and writes only clip depth into the shadow map.
The fragment stage cuts away whatever the mobject's clip planes exclude, so a
clipped surface does not cast a shadow.

Each light has a layer of the map and draws it with a frame block of its own, whose
shadow_view_proj is the light's.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT clip_test.wgsl

struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> ShadowOutput {
    var out: ShadowOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        out.clip_distances = vec4f(1.0);
        return out;
    }
    out.position = frame.shadow_view_proj * vec4f(vertex.point, 1.0);
    out.clip_distances = project_point(vertex.point).clip_distances;
    return out;
}

@fragment
fn fs_main(in: ShadowOutput) {
    clip_test(in.clip_distances);
}
