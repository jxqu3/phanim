/*
What surfaces reflect of the sky and of the lamps, for pbr.wgsl and reflections.wgsl. Whoever
inserts this has the frame and lighting uniforms, sky_filter.wgsl and lamps.wgsl.
*/

// See brdf_table.wgsl
@group(0) @binding(3) var brdf_table: texture_2d<f32>;
@group(0) @binding(4) var brdf_sampler: sampler;
@group(0) @binding(7) var sky_cube: texture_cube<f32>;
@group(0) @binding(16) var<uniform> lamps: Lamps;

// How much reflections vary within this pixel, in the units of alpha squared
var<private> pbr_reflection_spread: f32 = 0.0;

/* The even light from everywhere, apart from the sky's. A sky takes the place of the built-in
one, but not of one that the scene set. The legacy lighting mixes its written color instead. */
fn pbr_ambient_light() -> vec3f {
    return written_to_linear(frame.ambient_color) * clamp(frame.ambient_intensity, 0.0, 1.0)
        * lighting.ambient_share;
}

fn pbr_table(n_dot_v: f32, roughness: f32) -> vec2f {
    // The first and the last texel hold the values of 0 and 1 at their centers
    let size = vec2f(textureDimensions(brdf_table));
    let place = clamp(vec2f(n_dot_v, roughness), vec2f(0.0), vec2f(1.0));
    return textureSampleLevel(
        brdf_table, brdf_sampler, (place * (size - 1.0) + 0.5) / size, 0.0,
    ).rg;
}

/* What light that bounces more than once between the microfacets adds to the
specular term, as a factor (Turquin, 2019). Without it rough metals are dark. */
fn pbr_compensation(f0: vec3f, table: vec2f) -> vec3f {
    return 1.0 + f0 * (1.0 / max(table.x + table.y, 1e-3) - 1.0);
}

/* The sky as a surface of this roughness reflects it. As far as there is none, a studio
gradient stands in, or a metal would reflect nothing but the three point lights and read as
black. Roughness fades the gradient toward the scene ambient. */
fn pbr_environment(reflection: vec3f, roughness: f32) -> vec3f {
    let up = clamp(reflection.z * 0.5 + 0.5, 0.0, 1.0);
    // Neutral, so a metal's own reflectance is what tints its reflection.
    let studio = mix(vec3f(0.04), vec3f(0.20), up) * (1.0 - lighting.sky_cover);
    let ambient = pbr_ambient_light();
    let even = mix(studio, ambient, clamp(roughness, 0.0, 1.0));
    if (lighting.sky_light <= 0.0) {
        return even;
    }
    let alpha = roughness * roughness;
    let blurred = sqrt(sqrt(min(alpha * alpha + pbr_reflection_spread, 1.0)));
    let level = sky_level(blurred, textureNumLevels(sky_cube));
    let sky = textureSampleLevel(sky_cube, brdf_sampler, reflection, level).rgb;
    return even + sky * lighting.sky_light;
}

/* What a lamp adds to the highlight of a surface, but for its light and the Fresnel term. */
struct PbrLampLobe {
    lobe: f32,
    v_dot_h: f32,
}

/* The place of a lamp that a mirror would show stands for all of it, in a highlight that is as much
weaker as the lamp makes it wider (Karis, 2013). */
fn pbr_lamp_lobe(
    lamp: Lamp, roughness: f32, point: vec3f, normal: vec3f, view_dir: vec3f, ray: vec3f,
) -> PbrLampLobe {
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let found = lamp_highlight(lamp, point, ray);
    let light_dir = found.to * inverseSqrt(max(dot(found.to, found.to), 1e-20));
    let n_dot_l = dot(normal, light_dir);
    if (n_dot_l <= 0.0) {
        return PbrLampLobe(0.0, 1.0);
    }
    let between = light_dir + view_dir;
    let half_dir = between * inverseSqrt(max(dot(between, between), 1e-20));
    let sine = cross(normal, half_dir);
    let wide = vec2f(alpha2) + found.widening * found.widening;
    let lobe = ggx_distribution(max(dot(normal, half_dir), 0.0), dot(sine, sine), alpha)
        * ggx_visibility(max(dot(normal, view_dir), 1e-3), n_dot_l, alpha)
        * alpha2 * inverseSqrt(wide.x * wide.y);
    return PbrLampLobe(found.size * n_dot_l * lobe, max(dot(view_dir, half_dir), 0.0));
}
