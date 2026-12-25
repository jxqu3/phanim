/*
Places on what the prepass has drawn, see prepass_surface.wgsl, measured from the camera in the
units of frame.view. The mapping is the inverse of project_point.wgsl's.
*/

/* The place seen at a uv of the screen, at a clip w. */
fn screen_place(uv: vec2f, w: f32) -> vec3f {
    let ndc = vec2f(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    return vec3f(ndc * w, -w) / frame.frame_rescale_factors;
}

/* How large a texel of a target with this many rows is at a clip w. */
fn screen_texel_size(w: f32, rows: f32) -> f32 {
    return 2.0 * w / (frame.frame_rescale_factors.y * rows);
}

/* Whether two places are on the same surface, from 0 to 1: how near the second one is to the
plane of the first. The prepass keeps the depth beside the normal in 16 bits. */
fn screen_same_surface(place: vec3f, normal: vec3f, other: vec3f, texel_size: f32) -> f32 {
    let tolerance = texel_size + 0.002 * abs(place.z);
    return clamp(2.0 - abs(dot(normal, other - place)) / tolerance, 0.0, 1.0);
}
