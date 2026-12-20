/*
A depth-only pass over a surface grid from the key light's point of view. It
reads the same surface vertices as surface.wgsl, so a grid and a triangle-list
surface both cast shadows, and writes only clip depth into the shadow map.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT surface_mesh.wgsl

struct ShadowOutput {
    @builtin(position) position: vec4f,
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
    return out;
}
