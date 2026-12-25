/* Camera-oriented framework for user-supplied procedural skybox shaders. */
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT quad_corners.wgsl
#INSERT clip_test.wgsl
#INSERT color_space.wgsl
#INSERT sky_cube.wgsl

///// INSERT PROCEDURAL SKYBOX FUNCTIONS HERE /////

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) im_coords: vec2f,
    @location(2) opacity: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    if (index >= VERTS_PER_QUAD) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let corner = quad_corner(index);
    let projection = project_point(read_vec3(corner, DATA_OFFSET_point));
    out.clip_distances = projection.clip_distances;
    out.im_coords = read_vec2(corner, DATA_OFFSET_im_coords);
    // Cover the whole view at the far depth plane, as in skybox.wgsl
    out.position = vec4f(2.0 * out.im_coords.x - 1.0, 1.0 - 2.0 * out.im_coords.y, 1.0, 1.0);
    out.opacity = read_float(corner, DATA_OFFSET_opacity);
    return out;
}

fn skybox_light(direction: vec3f) -> vec4f {
    // environment.rs knows this call, to tell whether the code of a sky reads the time
    return bounded_light(procedural_skybox_color(direction, frame.time, mob.style_params));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    let screen = vec2f(2.0 * in.im_coords.x - 1.0, 1.0 - 2.0 * in.im_coords.y);
    let aspect = frame.frame_rescale_factors.y / frame.frame_rescale_factors.x;
    let tan_half_fov = tan(frame.fovy * 0.5);
    let camera_direction = normalize(vec3f(
        screen.x * aspect * tan_half_fov,
        screen.y * tan_half_fov,
        -1.0,
    ));
    let world_to_camera = mat3x3f(
        frame.view[0].xyz,
        frame.view[1].xyz,
        frame.view[2].xyz,
    );
    let direction = normalize(transpose(world_to_camera) * camera_direction);
    var color = skybox_light(direction);
    color.a *= in.opacity;
    return color;
}

/* The same sky, drawn into the cube map which lights PBR surfaces. */
@fragment
fn fs_environment(in: SkyFaceOutput) -> @location(0) vec4f {
    let color = skybox_light(sky_face_direction(in.face, in.place));
    return vec4f(color.rgb * color.a, 1.0);
}
