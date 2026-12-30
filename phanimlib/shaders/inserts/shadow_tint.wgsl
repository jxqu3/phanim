/*
The end of a shader that draws glass from a light's point of view: how much of the light each
surface lets through, and how far from the light it is. The first is multiplied and the second the
least of all, so nothing has to be sorted. Ray-traced shadows do the same in
pbr_rt_surface_transmittance.
*/
/* color is linear, with the opacity in alpha. */
fn shadow_tint(color: vec4f, distance: f32) -> vec4f {
    let transmission = clamp(mob.pbr_transmission.x, 0.0, 1.0);
    let tint = select(vec3f(1.0), color.rgb, transmission > 0.001);
    let alpha = clamp(color.a, 0.0, 1.0);
    return vec4f(vec3f(1.0 - alpha) + alpha * transmission * tint, distance);
}
