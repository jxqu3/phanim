/*
Physically based shading for the opt-in PBR material path.

A mobject selects this instead of the legacy lighting by setting the last
component of mob.pbr_params. The material fields are metallic, roughness and a
dielectric specular scale; emission is added after the reflected light. The
three scene lights and the ambient term come from the same frame block the
legacy path reads, so no new binding is needed.

Colors are treated as linear during the lighting sum and are tone mapped and
gamma encoded once at the end, since the color target is an 8-bit unorm
texture rather than an sRGB one.
*/

const PBR_PI: f32 = 3.14159265359;
// Below this, the GGX denominator gets too small to trust and a mirror would
// turn into a firefly.
const PBR_MIN_ROUGHNESS: f32 = 0.035;
// HDR radiance is stored in an Rgba16Float target, whose largest finite value
// is 65504. Very bright specular peaks can exceed that, become Inf, and then
// turn into NaN in the display pass tone map. Clamp just below the format limit
// in linear space, where the value is still meaningful.
const PBR_HDR_MAX: f32 = 60000.0;
// World-space offset along the normal before the shadow lookup, which keeps a
// surface from shadowing itself on grazing faces.
const PBR_SHADOW_NORMAL_OFFSET: f32 = 0.02;

@group(0) @binding(1) var shadow_sampler: sampler_comparison;
@group(0) @binding(2) var shadow_map: texture_depth_2d;

///// INSERT PBR RAY TRACING /////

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

fn pbr_distribution_ggx(n_dot_h: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_PI * d * d, 1e-6);
}

fn pbr_geometry_schlick_ggx(n_dot_x: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return n_dot_x / max(n_dot_x * (1.0 - k) + k, 1e-6);
}

fn pbr_geometry_smith(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    return pbr_geometry_schlick_ggx(n_dot_v, roughness)
        * pbr_geometry_schlick_ggx(n_dot_l, roughness);
}

fn pbr_fresnel_schlick(cos_theta: f32, f0: vec3f) -> vec3f {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3f(1.0) - f0) * f;
}

/* The shared direct-light BRDF for one light whose direction reaches the
surface. Diffuse and specular are separate so a coating can reweight the
specular term without changing the diffuse term. */
struct PbrBrdfTerms {
    diffuse: vec3f,
    specular: vec3f,
    ndf_geometry: f32,
    fresnel: vec3f,
    denominator: f32,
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
    let n_dot_v = max(dot(normal, view_dir), 1e-4);
    let n_dot_h = max(dot(normal, half_dir), 0.0);
    let v_dot_h = max(dot(view_dir, half_dir), 0.0);

    let ndf = pbr_distribution_ggx(n_dot_h, roughness);
    let geometry = pbr_geometry_smith(n_dot_v, n_dot_l, roughness);
    let fresnel = pbr_fresnel_schlick(v_dot_h, f0);
    var terms: PbrBrdfTerms;
    terms.diffuse = (vec3f(1.0) - fresnel)
        * (1.0 - clamp(metallic, 0.0, 1.0)) * albedo / PBR_PI;
    terms.ndf_geometry = ndf * geometry;
    terms.fresnel = fresnel;
    terms.denominator = max(4.0 * n_dot_v * n_dot_l, 1e-4);
    terms.specular = (terms.ndf_geometry * terms.fresnel) / terms.denominator;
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

/* A direct light on a thin-film coated surface. The film tints the specular
term by its normalized Airy color and leaves diffuse light untinted. When
use_film_reflectance is true (a transmissive surface), its average
reflectance also replaces the Schlick Fresnel weight of the specular lobe. */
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
    let weight = select(
        terms.fresnel,
        vec3f(clamp(film_reflectance, 0.0, 1.0)),
        use_film_reflectance,
    );
    let specular = (terms.ndf_geometry * (weight * film_color))
        / terms.denominator;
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
        frame.light_position, frame.key_color.rgb, frame.key_color.a,
        film_color, film_reflectance, use_film_reflectance,
    ) * key_visibility;
    color += pbr_direct_light_coated(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.fill_position, frame.fill_color.rgb, frame.fill_intensity,
        film_color, film_reflectance, use_film_reflectance,
    ) * fill_visibility;
    color += pbr_direct_light_coated(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.rim_position, frame.rim_color.rgb, frame.rim_intensity,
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

/* A studio gradient standing in for an environment map until image-based
lighting lands. Without it a metal reflects nothing but the three point lights
and reads as black. Roughness fades it toward the scene ambient. It is sampled
with the reflection direction, not the normal, so the reflection moves with the
view as a real one does. */
fn pbr_environment(reflection: vec3f, roughness: f32) -> vec3f {
    let up = clamp(reflection.z * 0.5 + 0.5, 0.0, 1.0);
    // Neutral, so a metal's own reflectance is what tints its reflection.
    let sky = mix(vec3f(0.04), vec3f(0.20), up);
    let ambient = frame.ambient_color * clamp(frame.ambient_intensity, 0.0, 1.0);
    return mix(sky, ambient, clamp(roughness, 0.0, 1.0));
}

fn pbr_ambient(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    normal: vec3f,
    view_dir: vec3f,
) -> vec3f {
    let ambient = frame.ambient_color * clamp(frame.ambient_intensity, 0.0, 1.0);
    let n_dot_v = max(dot(normal, view_dir), 0.0);
    let fresnel = pbr_fresnel_schlick(n_dot_v, f0);
    let diffuse = albedo * ambient * (1.0 - clamp(metallic, 0.0, 1.0));
    let reflection = reflect(-view_dir, normal);
    return diffuse + fresnel * pbr_environment(reflection, roughness);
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
        albedo, metallic, roughness, f0, point, normal, view_dir,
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

fn pbr_aces_tonemap(color_in: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    let mapped = (color_in * (a * color_in + b))
        / (color_in * (c * color_in + d) + e);
    return clamp(mapped, vec3f(0.0), vec3f(1.0));
}

/* Add emission, then tone map and gamma encode into the 8-bit unorm target.
The HDR material variant replaces the marker with an early return of the
linear radiance, so the final display pass can tone map only PBR pixels. */
fn pbr_finish(color_in: vec3f, emission: vec4f, alpha: f32) -> vec4f {
    var color = color_in + emission.rgb * max(emission.a, 0.0);
    ///// INSERT PBR NOISE /////
    ///// INSERT PBR FINISH OVERRIDE /////
    color = pbr_aces_tonemap(color);
    color = pow(max(color, vec3f(0.0)), vec3f(1.0 / 2.2));
    return vec4f(clamp(color, vec3f(0.0), vec3f(1.0)), alpha);
}

/* The HDR variant of pbr_finish: keep linear radiance for the display pass,
but bound it first. NaN (which never compares equal to itself) is mapped to
black because a later tone map would turn it into an undefined value. */
fn pbr_hdr_finish(color_in: vec3f, emission: vec4f, alpha: f32) -> vec4f {
    var color = color_in + emission.rgb * max(emission.a, 0.0);
    if (any(color != color)) {
        color = vec3f(0.0);
    }
    return vec4f(clamp(color, vec3f(0.0), vec3f(PBR_HDR_MAX)), alpha);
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
