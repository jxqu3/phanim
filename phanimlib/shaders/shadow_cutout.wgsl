/*
The shadow pass of a glTF surface with an alpha cutoff (MASK materials), which leaves out
what gltf_surface.wgsl cuts away. The rest is as in inserts/shadow_pass.wgsl.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT clip_test.wgsl

// TEXTURES

struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) uv: vec2f,
    @location(2) alpha: f32,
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
    out.uv = read_vec2(vertex.index, DATA_OFFSET_im_coords);
    out.alpha = read_vec4(vertex.index, DATA_OFFSET_rgba).a
        * read_float(vertex.index, DATA_OFFSET_opacity);
    return out;
}

@fragment
fn fs_main(in: ShadowOutput) {
    let alpha = textureSample(BaseColorTexture, image_sampler, in.uv).a * in.alpha;
    clip_test(in.clip_distances);
    if (alpha < mob.gltf_options.y) { discard; }
}
