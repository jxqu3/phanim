/*
The shadow of a glTF surface that light passes through, see inserts/shadow_tint.wgsl. The rest is
as in shadow_cutout.wgsl.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT clip_test.wgsl
#INSERT color_space.wgsl
#INSERT shadow_tint.wgsl

// TEXTURES

struct ShadowOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
    @location(3) distance: f32,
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
    out.uv = read_vec2(vertex.index, DATA_OFFSET_im_coords);
    out.color = read_vec4(vertex.index, DATA_OFFSET_rgba);
    out.color.a *= read_float(vertex.index, DATA_OFFSET_opacity);
    out.distance = out.position.w;
    return out;
}

@fragment
fn fs_main(in: ShadowOutput) -> @location(0) vec4f {
    let texel = textureSample(BaseColorTexture, image_sampler, in.uv);
    clip_test(in.clip_distances);
    let color = in.color * vec4f(srgb_to_linear(texel.rgb), texel.a);
    if (mob.gltf_options.y > 0.0 && color.a < mob.gltf_options.y) { discard; }
    return shadow_tint(color, in.distance);
}
