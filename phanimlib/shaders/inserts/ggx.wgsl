/*
The GGX microfacet distribution, with alpha as the roughness squared. brdf_table.wgsl averages
what pbr.wgsl shades with, so both take it from here.
*/

/* The distribution of normals. sin2 is the squared sine between the normal and the half
direction: taken from a cross product it stays exact for smooth surfaces, where 1 - cos * cos
is lost to rounding. */
fn ggx_distribution(n_dot_h: f32, sin2: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * a2 + sin2;
    return a2 / max(3.14159265359 * d * d, 1e-20);
}

/* The masking of Smith toward one direction, which leaves 1 / (1 + it) visible. */
fn ggx_lambda(cos_theta: f32, alpha: f32) -> f32 {
    let cos2 = max(cos_theta * cos_theta, 1e-8);
    return 0.5 * (sqrt(1.0 + alpha * alpha * max(1.0 - cos2, 0.0) / cos2) - 1.0);
}

/* The share of the light which leaves, out of what the viewer's side does not mask: the weight
of a direction sampled from the visible normals. Masking and shadowing are height-correlated. */
fn ggx_sample_weight(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let view = ggx_lambda(n_dot_v, alpha);
    return (1.0 + view) / (1.0 + view + ggx_lambda(n_dot_l, alpha));
}

/* The masking and shadowing term, already divided by 4 * n_dot_v * n_dot_l. */
fn ggx_visibility(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let both = 1.0 + ggx_lambda(n_dot_v, alpha) + ggx_lambda(n_dot_l, alpha);
    return 1.0 / max(4.0 * n_dot_v * n_dot_l * both, 1e-7);
}

/* A half direction from the normals visible to the viewer (Dupuy and Benyoub, 2023), around
+z. square holds two numbers from 0 to 1. */
fn ggx_visible_normal(view: vec3f, alpha: f32, square: vec2f) -> vec3f {
    let stretched = normalize(vec3f(view.xy * alpha, view.z));
    let z = (1.0 - square.x) * (1.0 + stretched.z) - stretched.z;
    let radial = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let angle = square.y * 6.28318530718;
    let cap = vec3f(cos(angle) * radial, sin(angle) * radial, z) + stretched;
    return normalize(vec3f(cap.xy * alpha, max(cap.z, 1e-5)));
}
