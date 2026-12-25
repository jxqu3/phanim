/* A dark room with three soft light panels, see StudioSkybox. */

/* How much of a panel is seen in a direction. The panel faces the middle of the room, and its
half size is that of the picture one unit away. */
fn studio_panel(direction: vec3f, toward: vec3f, half_size: vec2f, softness: f32) -> f32 {
    let ahead = normalize(toward);
    let distance = dot(direction, ahead);
    if (distance <= 0.0) {
        return 0.0;
    }
    let right = normalize(cross(ahead, vec3f(0.0, 0.0, 1.0)));
    let place = vec2f(dot(direction, right), dot(direction, cross(right, ahead))) / distance;
    let inside = 1.0 - smoothstep(half_size - softness, half_size + softness, abs(place));
    return inside.x * inside.y;
}

fn procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) -> vec4f {
    // Darker toward the floor
    let up = 0.5 + 0.5 * direction.z;
    var light = vec3f(params.w * mix(0.35, 1.3, up * up));
    light += params.x * vec3f(1.0, 0.97, 0.92)
        * studio_panel(direction, vec3f(-0.8, -0.7, 0.8), vec2f(0.55, 0.4), 0.08);
    light += params.y * vec3f(0.9, 0.95, 1.0)
        * studio_panel(direction, vec3f(1.0, -0.35, 0.25), vec2f(0.35, 0.7), 0.12);
    light += params.z * studio_panel(direction, vec3f(0.35, 1.0, 0.55), vec2f(0.9, 0.12), 0.05);
    return vec4f(light, 1.0);
}
