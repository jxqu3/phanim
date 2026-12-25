/*
The cube map which holds the sky as light, see environment.wgsl. A shader of a sky also has
an fs_environment, which draws one face of it after vs_environment.
*/

/* The direction through a place on a face. The place goes from -1 to 1, to the right and down. */
fn sky_face_direction(face: u32, place: vec2f) -> vec3f {
    var direction: vec3f;
    switch face {
        case 0u: { direction = vec3f(1.0, -place.y, -place.x); }
        case 1u: { direction = vec3f(-1.0, -place.y, place.x); }
        case 2u: { direction = vec3f(place.x, 1.0, place.y); }
        case 3u: { direction = vec3f(place.x, -1.0, -place.y); }
        case 4u: { direction = vec3f(place.x, -place.y, 1.0); }
        default: { direction = vec3f(-place.x, -place.y, -1.0); }
    }
    return normalize(direction);
}

struct SkyFaceOutput {
    @builtin(position) position: vec4f,
    @location(0) place: vec2f,
    @location(1) @interpolate(flat) face: u32,
}

@vertex
fn vs_environment(
    @builtin(vertex_index) index: u32,
    @builtin(instance_index) face: u32,
) -> SkyFaceOutput {
    var out: SkyFaceOutput;
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    out.place = 2.0 * corner - 1.0;
    out.position = vec4f(out.place.x, -out.place.y, 0.0, 1.0);
    out.face = face;
    return out;
}
