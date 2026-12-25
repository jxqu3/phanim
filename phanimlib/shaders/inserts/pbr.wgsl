/*
Physically based shading for the opt-in PBR material path.

A mobject selects this instead of the legacy lighting by setting the last
component of mob.pbr_params. The material fields are metallic, roughness and a
dielectric specular scale; emission is added after the reflected light. The
three scene lights and the ambient term come from the same frame block the
legacy path reads.

Material colors are linear light, so callers convert written ones. The colors of
the lights are written and converted here.
*/
#INSERT color_space.wgsl
#INSERT lighting_uniforms.wgsl
#INSERT sky_filter.wgsl

const PBR_PI: f32 = 3.14159265359;
// World-space offset along the normal before the shadow lookup, which keeps a
// surface from shadowing itself on grazing faces.
const PBR_SHADOW_NORMAL_OFFSET: f32 = 0.02;
// The most that normals varying within a pixel add to alpha squared.
const PBR_MOST_WIDENING: f32 = 0.18;

@group(0) @binding(1) var shadow_sampler: sampler_comparison;
@group(0) @binding(2) var shadow_map: texture_depth_2d;
// See brdf_table.wgsl
@group(0) @binding(3) var brdf_table: texture_2d<f32>;
@group(0) @binding(4) var brdf_sampler: sampler;
// The sky as light, see environment.wgsl. They hold nothing while lighting.sky_light is 0.
@group(0) @binding(6) var<uniform> sky_diffuse: array<vec4f, 9>;
@group(0) @binding(7) var sky_cube: texture_cube<f32>;

// The normal before normal mapping, for shaders that have one. See pbr_horizon.
var<private> pbr_surface_normal: vec3f = vec3f(0.0);
// How much reflections vary within this pixel, in the units of alpha squared
var<private> pbr_reflection_spread: f32 = 0.0;

///// INSERT PBR RAY TRACING /////

/* The even light from everywhere, apart from the sky's. A sky takes the place of the built-in
one, but not of one that the scene set. The legacy lighting mixes its written color instead. */
fn pbr_ambient_light() -> vec3f {
    return written_to_linear(frame.ambient_color) * clamp(frame.ambient_intensity, 0.0, 1.0)
        * lighting.ambient_share;
}

/* The light of the sky that a white, diffuse surface reflects. */
fn pbr_sky_diffuse(n: vec3f) -> vec3f {
    let light = sky_diffuse[0].rgb
        + sky_diffuse[1].rgb * n.x + sky_diffuse[2].rgb * n.y + sky_diffuse[3].rgb * n.z
        + sky_diffuse[4].rgb * (n.x * n.y) + sky_diffuse[5].rgb * (n.y * n.z)
        + sky_diffuse[6].rgb * (n.z * n.x) + sky_diffuse[7].rgb * (3.0 * n.z * n.z - 1.0)
        + sky_diffuse[8].rgb * (n.x * n.x - n.y * n.y);
    return max(light, vec3f(0.0)) * lighting.sky_light;
}

/* All light that comes from no lamp, for the diffuse term. */
fn pbr_indirect_light(normal: vec3f) -> vec3f {
    return pbr_ambient_light() + pbr_sky_diffuse(normal);
}

/* Whether what this surface shows stays in place on it, so that ray-traced
previews can average it over frames. What is seen in a mirror or through glass
moves otherwise. Only the uniforms count: the pass that draws motion data, see
temporal_surface.wgsl, must come to the same answer without reading textures. */
fn pbr_can_average_frames() -> bool {
    let metallic = mob.pbr_params.x;
    let roughness = mob.pbr_params.y;
    let reflects = mob.pbr_options.z > 0.5 && (metallic > 0.01 || roughness < 0.4);
    return !reflects && mob.pbr_transmission.x <= 0.001;
}

fn pbr_safe_normal(direction: vec3f, fallback: vec3f) -> vec3f {
    let length2 = dot(direction, direction);
    if (length2 < 1e-12) {
        return fallback;
    }
    return direction * inverseSqrt(length2);
}

/* Dielectric reflectance is 0.04 at the usual IOR of 1.5, so a specular of
0.5 gives that. Metals take their reflectance from the base color. */
fn pbr_f0(albedo: vec3f, metallic: f32, specular: f32) -> vec3f {
    let dielectric = vec3f(0.08 * clamp(specular, 0.0, 1.0));
    return mix(dielectric, albedo, clamp(metallic, 0.0, 1.0));
}

fn pbr_fresnel_schlick(cos_theta: f32, f0: vec3f) -> vec3f {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3f(1.0) - f0) * f;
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

/* The share of even light from everywhere that the specular term reflects toward
the viewer. The rest is left to the diffuse term. */
fn pbr_reflectance(f0: vec3f, n_dot_v: f32, roughness: f32) -> vec3f {
    let table = pbr_table(n_dot_v, roughness);
    return (f0 * table.x + table.y) * pbr_compensation(f0, table);
}

/* The roughness for the highlights of the lights, widened by how much the normal
varies within the pixel (Kaplanyan and others, 2016), or they would sparkle on
fine detail. MSAA only smooths edges. Reflections keep the material's roughness,
which would blur every curved mirror. Takes screen derivatives, so call it
where all pixels do. */
fn pbr_highlight_roughness(normal: vec3f, roughness: f32) -> f32 {
    let across = dpdx(normal);
    let down = dpdy(normal);
    let variance = 0.25 * (dot(across, across) + dot(down, down));
    let alpha = roughness * roughness;
    return sqrt(sqrt(min(
        alpha * alpha + min(2.0 * variance, PBR_MOST_WIDENING), 1.0,
    )));
}

/* Remember how much the reflected direction varies within the pixel, so that pbr_environment
reads a level of the sky that does not flicker on small or strongly curved mirrors. Takes
screen derivatives, as pbr_highlight_roughness does. */
fn pbr_measure_reflection(direction: vec3f) {
    let across = dpdx(direction);
    let down = dpdy(direction);
    let widest = max(dot(across, across), dot(down, down));
    // Half of a lobe lies within about four times its alpha
    pbr_reflection_spread = min(widest / 16.0, PBR_MOST_WIDENING);
}

/* Fades out reflections that point into the surface, where a normal map tilts the normal. */
fn pbr_horizon(direction: vec3f) -> f32 {
    let above = clamp(1.0 + dot(direction, pbr_surface_normal), 0.0, 1.0);
    return above * above;
}

/* The shared direct-light BRDF for one light whose direction reaches the
surface. Diffuse and specular are separate so a coating can reweight the
specular term without changing the diffuse term. */
struct PbrBrdfTerms {
    diffuse: vec3f,
    specular: vec3f,
    // The specular term without its Fresnel weight
    lobe: vec3f,
    fresnel: vec3f,
};

fn pbr_brdf_terms(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_dir: vec3f,
    n_dot_l: f32,
) -> PbrBrdfTerms {
    let half_dir = pbr_safe_normal(light_dir + view_dir, normal);
    let n_dot_v = max(dot(normal, view_dir), 1e-3);
    let n_dot_h = max(dot(normal, half_dir), 0.0);
    let v_dot_h = max(dot(view_dir, half_dir), 0.0);
    let sine = cross(normal, half_dir);
    let alpha = roughness * roughness;

    let table = pbr_table(n_dot_v, roughness);
    let compensation = pbr_compensation(f0, table);
    let reflectance = (f0 * table.x + table.y) * compensation;
    var terms: PbrBrdfTerms;
    terms.diffuse = (vec3f(1.0) - reflectance)
        * (1.0 - clamp(metallic, 0.0, 1.0)) * albedo / PBR_PI;
    terms.fresnel = pbr_fresnel_schlick(v_dot_h, f0);
    terms.lobe = ggx_distribution(n_dot_h, dot(sine, sine), alpha)
        * ggx_visibility(n_dot_v, n_dot_l, alpha) * compensation;
    terms.specular = terms.lobe * terms.fresnel;
    return terms;
}

fn pbr_direct_light(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_position: vec3f,
    light_color: vec3f,
    light_intensity: f32,
) -> vec3f {
    if (light_intensity <= 0.0) {
        return vec3f(0.0);
    }
    let to_light = light_position - point;
    let light_dir = pbr_safe_normal(to_light, normal);
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3f(0.0);
    }
    let terms = pbr_brdf_terms(
        albedo, metallic, roughness, f0, normal, view_dir, light_dir, n_dot_l,
    );
    return (terms.diffuse + terms.specular)
        * light_color * light_intensity * n_dot_l;
}

/* The specular term under a thin-film coating, which tints it by its
normalized Airy color. When use_film_reflectance is true (a transmissive
surface), its average reflectance also replaces the Schlick Fresnel weight of
the specular lobe. */
fn pbr_coated_specular(
    terms: PbrBrdfTerms,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
) -> vec3f {
    let weight = select(
        terms.fresnel,
        vec3f(clamp(film_reflectance, 0.0, 1.0)),
        use_film_reflectance,
    );
    return terms.lobe * weight * film_color;
}

/* A direct light on a thin-film coated surface. The film leaves diffuse light
untinted. */
fn pbr_direct_light_coated(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_position: vec3f,
    light_color: vec3f,
    light_intensity: f32,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
) -> vec3f {
    if (light_intensity <= 0.0) {
        return vec3f(0.0);
    }
    let to_light = light_position - point;
    let light_dir = pbr_safe_normal(to_light, normal);
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3f(0.0);
    }
    let terms = pbr_brdf_terms(
        albedo, metallic, roughness, f0, normal, view_dir, light_dir, n_dot_l,
    );
    let specular = pbr_coated_specular(
        terms, film_color, film_reflectance, use_film_reflectance,
    );
    return (terms.diffuse + specular) * light_color * light_intensity * n_dot_l;
}

/* The sum of the three scene lights with one visibility per light. The film
arguments let the coated ray-traced path use this same sum; an uncoated
surface passes a white film color, reflectance 0 and false. */
fn pbr_light_sum(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    key_visibility: vec3f,
    fill_visibility: vec3f,
    rim_visibility: vec3f,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
) -> vec3f {
    var color = pbr_direct_light_coated(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.light_position, written_to_linear(frame.key_color.rgb), frame.key_color.a,
        film_color, film_reflectance, use_film_reflectance,
    ) * key_visibility;
    color += pbr_direct_light_coated(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.fill_position, written_to_linear(frame.fill_color.rgb), frame.fill_intensity,
        film_color, film_reflectance, use_film_reflectance,
    ) * fill_visibility;
    color += pbr_direct_light_coated(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.rim_position, written_to_linear(frame.rim_color.rgb), frame.rim_intensity,
        film_color, film_reflectance, use_film_reflectance,
    ) * rim_visibility;
    return color;
}

fn pbr_directional_light(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_direction: vec3f,
    light_color: vec3f,
) -> vec3f {
    let light_dir = pbr_safe_normal(light_direction, normal);
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3f(0.0);
    }
    let terms = pbr_brdf_terms(
        albedo, metallic, roughness, f0, normal, view_dir, light_dir, n_dot_l,
    );
    return (terms.diffuse + terms.specular) * light_color * n_dot_l;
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

fn pbr_ambient(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    normal: vec3f,
    view_dir: vec3f,
) -> vec3f {
    let ambient = pbr_indirect_light(normal);
    let n_dot_v = max(dot(normal, view_dir), 0.0);
    let reflectance = pbr_reflectance(f0, n_dot_v, roughness);
    let diffuse = albedo * ambient * (1.0 - clamp(metallic, 0.0, 1.0))
        * (vec3f(1.0) - reflectance);
    let reflection = reflect(-view_dir, normal);
    return diffuse + reflectance * pbr_environment(reflection, roughness)
        * pbr_horizon(reflection);
}

/* Visibility of a point from the key light, from the raster shadow map. The
lookup offsets the point along its normal, then runs a PCF kernel. Softness 0
is one tap; otherwise the taps sit one texel apart (spaced taps skip texels
and show a comb pattern) and softness adds rings of taps: 1 is 3x3, 2 is 5x5,
up to 9x9. Points outside the map are lit. */
fn pbr_shadow(point: vec3f, normal: vec3f, n_dot_l: f32) -> f32 {
    if (frame.shadow_enabled < 0.5) {
        return 1.0;
    }
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let offset_point = point + normal * PBR_SHADOW_NORMAL_OFFSET * (1.0 + 2.0 * slope);
    let clip = frame.shadow_view_proj * vec4f(offset_point, 1.0);
    if (clip.w <= 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let reference = ndc.z - frame.shadow_bias;
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    let softness = max(frame.shadow_softness, 0.0);
    if (softness <= 0.0) {
        return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, reference);
    }
    let radius = i32(clamp(ceil(softness), 1.0, 4.0));
    var visibility = 0.0;
    var samples = 0.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            visibility += textureSampleCompareLevel(
                shadow_map, shadow_sampler,
                uv + vec2f(f32(x), f32(y)) * texel,
                reference,
            );
            samples += 1.0;
        }
    }
    return visibility / samples;
}

/* The reflected light of the three scene lights plus ambient, with the ambient
term scaled by ambient_scale (occlusion maps scale only indirect light). */
fn pbr_lighting_ex(
    albedo: vec3f,
    metallic: f32,
    roughness_in: f32,
    specular: f32,
    point: vec3f,
    normal_in: vec3f,
    ambient_scale: f32,
) -> vec3f {
    ///// INSERT PBR RAY TRACING LIGHTING /////
    // Surface normals are interpolated across the fragment, so their length is
    // not one between vertices. The PBR terms assume a unit normal.
    let normal = pbr_safe_normal(normal_in, vec3f(0.0, 0.0, 1.0));
    let roughness = clamp(roughness_in, PBR_MIN_ROUGHNESS, 1.0);
    let f0 = pbr_f0(albedo, metallic, specular);
    let view_dir = pbr_safe_normal(frame.camera_position - point, normal);
    pbr_measure_reflection(reflect(-view_dir, normal));

    // Only the key light is shadowed; fill and rim stay unshadowed as
    // artistic lights. Skip the shadow lookup when the key light does not
    // reach this point, since the direct term is zero there.
    let key_dir = pbr_safe_normal(frame.light_position - point, normal);
    let key_n_dot_l = max(dot(normal, key_dir), 0.0);
    var key_visibility = 1.0;
    if (frame.key_color.a > 0.0 && key_n_dot_l > 0.0) {
        key_visibility = pbr_shadow(point, normal, key_n_dot_l);
    }
    let color = pbr_light_sum(
        albedo, metallic, pbr_highlight_roughness(normal, roughness), f0, point, normal, view_dir,
        vec3f(key_visibility), vec3f(1.0), vec3f(1.0), vec3f(1.0), 0.0, false,
    ) + pbr_ambient(albedo, metallic, roughness, f0, normal, view_dir) * ambient_scale;
    return color;
}

/* The reflected light of the three scene lights plus ambient. Shaders with
their own procedural material can call this, add their own lights, and then
finish with pbr_finish. */
fn pbr_lighting(
    albedo: vec3f,
    metallic: f32,
    roughness_in: f32,
    specular: f32,
    point: vec3f,
    normal_in: vec3f,
) -> vec3f {
    return pbr_lighting_ex(
        albedo, metallic, roughness_in, specular, point, normal_in, 1.0,
    );
}

/* Add emission. The result stays linear light. */
fn pbr_finish(color: vec3f, emission: vec4f, alpha: f32) -> vec4f {
    ///// INSERT PBR NOISE /////
    return bounded_light(vec4f(color + emission.rgb * max(emission.a, 0.0), alpha));
}

fn pbr_shade(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    specular: f32,
    emission: vec4f,
    point: vec3f,
    normal: vec3f,
    alpha: f32,
) -> vec4f {
    let color = pbr_lighting(albedo, metallic, roughness, specular, point, normal);
    return pbr_finish(color, emission, alpha);
}
