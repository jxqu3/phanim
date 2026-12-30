/*
The prepass of a glTF surface, which leaves out what gltf_surface.wgsl does: the back of
single-sided surfaces, and what an alpha cutoff cuts away.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT clip_test.wgsl
#INSERT packing.wgsl
#INSERT prepass.wgsl

// TEXTURES

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) alpha: f32,
    @location(4) w: f32,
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
    out.uv = read_vec2(vertex.index, DATA_OFFSET_im_coords);
    out.alpha = read_vec4(vertex.index, DATA_OFFSET_rgba).a
        * read_float(vertex.index, DATA_OFFSET_opacity);
    out.w = projection.position.w;
    return out;
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> PrepassOutput {
    let alpha = textureSample(BaseColorTexture, image_sampler, in.uv).a * in.alpha;
    clip_test(in.clip_distances);
    let double_sided = mob.gltf_options.x > 0.5;
    if (!double_sided && !front_facing && !PREPASS_FINDS_FAR) { discard; }
    if (mob.gltf_options.y > 0.0 && alpha < mob.gltf_options.y) { discard; }
    let normal = normalize(in.normal);
    return prepass_output(select(-normal, normal, front_facing), in.w);
}
