/*
A surface is a grid of points, whose mesh and whose normals are both worked out from the
grid itself rather than handed over, see surface_mesh.wgsl.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl

struct VertexOutput {
    // Drawn twice, see build_depth_pipeline in pipeline.rs, and both have to agree
    @builtin(position) @invariant position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) color: vec4f,
    @location(2) point: vec3f,
    @location(3) normal: vec3f,
}

/* PBR surfaces are lit per fragment, since a specular lobe interpolated from
the grid corners is wrong at the scale of a highlight. Legacy surfaces keep
their vertex lighting exactly as before. */
fn surface_vertex_color(color_in: vec4f, point: vec3f, normal: vec3f) -> vec4f {
    let color = apply_color_function(color_in, point, normal);
    if (mob.pbr_params.w > 0.5) {
        return color;
    }
    return add_light(color, point, normal);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let point = vertex.point;
    let normal = vertex.normal;
    let projection = project_point(point);
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.point = point;
    out.normal = normal;
    out.color = surface_vertex_color(
        read_vec4(vertex.index, DATA_OFFSET_rgba), point, normal,
    );
    return out;
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    var color = written_to_light(in.color);
    let point = in.point;
    // A surface is opaque, so a face seen from behind shows its own side: light
    // from the other side of it cannot reach that face.
    let normal = select(-in.normal, in.normal, front_facing);
    if (mob.pbr_params.w > 0.5) {
        color = pbr_shade(
            color.rgb, mob.pbr_params.x, mob.pbr_params.y, mob.pbr_params.z,
            mob.pbr_emission, point, normal, color.a,
        );
    }
    ///// INSERT FILL FRAGMENT COLOR HERE /////
    return bounded_light(color);
}
