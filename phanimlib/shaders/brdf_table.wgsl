/*
How much light a GGX surface reflects toward the viewer under even light from everywhere, for
pbr_reflectance in inserts/pbr.wgsl. Drawn once: x is n_dot_v and y the roughness, from 0 at the
first texel's center to 1 at the last one's. A surface with the reflectance f0 at normal incidence
and Schlick's Fresnel reflects f0 * red + green, before light that bounces more than once.
*/
#INSERT ggx.wgsl

// Read by brdf_table.rs
const BRDF_TABLE_SIZE: u32 = 64u;
const SAMPLES: u32 = 1024u;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)
    );
    return vec4f(corners[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec2f {
    let place = floor(position.xy) / f32(BRDF_TABLE_SIZE - 1u);
    let n_dot_v = max(place.x, 1e-3);
    let alpha = max(place.y * place.y, 1e-4);
    let view = vec3f(sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v);
    var sum = vec2f(0.0);
    for (var i = 0u; i < SAMPLES; i++) {
        let square = vec2f(
            (f32(i) + 0.5) / f32(SAMPLES), f32(reverseBits(i)) * 2.3283064365e-10,
        );
        let half_dir = ggx_visible_normal(view, alpha, square);
        let v_dot_h = max(dot(view, half_dir), 0.0);
        let n_dot_l = 2.0 * v_dot_h * half_dir.z - view.z;
        if (n_dot_l > 0.0) {
            let fresnel = pow(1.0 - v_dot_h, 5.0);
            sum += vec2f(1.0 - fresnel, fresnel) * ggx_sample_weight(n_dot_v, n_dot_l, alpha);
        }
    }
    return sum / f32(SAMPLES);
}
