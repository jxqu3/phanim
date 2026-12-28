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
#INSERT screen_surface.wgsl
#INSERT voxel_trace.wgsl

const PBR_PI: f32 = 3.14159265359;
// World-space offset along the normal where a ray starts, which keeps a
// surface from meeting itself.
const PBR_SHADOW_NORMAL_OFFSET: f32 = 0.02;
// The key, fill and rim light, which have a layer of the shadow map each
const PBR_LIGHTS: u32 = 3u;
const PBR_SHADOW_SEARCH_TAPS: i32 = 16;
// How often the search for them is narrowed down first
const PBR_SHADOW_NARROWINGS: i32 = 4;
// Half-shadows are not wider than those of something at this share of the distance
const PBR_SHADOW_NEAREST: f32 = 0.25;
// The voxel shader of a material turns this off, see shader::voxel_variant: a voxel is wider
// than the edge of most shadows
const PBR_SOFT_SHADOWS: bool = true;
// The most that normals varying within a pixel add to alpha squared.
const PBR_MOST_WIDENING: f32 = 0.18;

@group(0) @binding(1) var shadow_sampler: sampler_comparison;
@group(0) @binding(2) var shadow_map: texture_depth_2d_array;
// See brdf_table.wgsl
@group(0) @binding(3) var brdf_table: texture_2d<f32>;
@group(0) @binding(4) var brdf_sampler: sampler;
// The sky as light, see environment.wgsl. They hold nothing while lighting.sky_light is 0.
@group(0) @binding(6) var<uniform> sky_diffuse: array<vec4f, 9>;
@group(0) @binding(7) var sky_cube: texture_cube<f32>;
// Blends the comparisons of four texels
@group(0) @binding(8) var shadow_soft_sampler: sampler_comparison;
// The nearest depth of 2 by 2 texels of the shadow map, then of 4 by 4 and so on
@group(0) @binding(9) var shadow_nearest: texture_2d_array<f32>;
// What ambient_occlusion.wgsl has found, and the normals and depths it belongs to, see
// prepass.wgsl. They hold nothing while lighting.ao_strength is 0.
@group(0) @binding(10) var screen_visibility: texture_2d<f32>;
@group(0) @binding(11) var screen_normals: texture_2d<f32>;
// What voxel_cones.wgsl has found at the same places. It holds nothing while
// lighting.has_gi is 0.
@group(0) @binding(12) var screen_bounced: texture_2d<f32>;
// The voxels that it was found in, for surfaces which the prepass leaves out
@group(0) @binding(13) var voxel_levels: texture_3d<f32>;
@group(0) @binding(14) var<uniform> voxel_grid: VoxelGrid;
@group(0) @binding(15) var voxel_sampler: sampler;

// The normal before normal mapping, for shaders that have one. See pbr_horizon.
var<private> pbr_surface_normal: vec3f = vec3f(0.0);
// How much reflections vary within this pixel, in the units of alpha squared
var<private> pbr_reflection_spread: f32 = 0.0;
// How much light from all around gets here past what is near. See pbr_read_screen.
var<private> pbr_open: f32 = 1.0;
// Whether light bounces, and what of it and of the sky's light a white, diffuse surface reflects
var<private> pbr_has_bounced: bool = false;
var<private> pbr_bounced_light: vec3f = vec3f(0.0);

// The cones of a surface that is not in the prepass. No blur would hide a pattern there, so
// they are the same everywhere, and wide enough to fill the hemisphere.
// Only their pipelines turn that on, since the code slows down every surface that has it.
override PBR_TRACES_VOXELS: bool = false;
const PBR_WIDE_CONES: i32 = 6;
const PBR_WIDE_FOOTPRINT: f32 = 1.0;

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
    var light = pbr_bounced_light;
    if (!pbr_has_bounced) {
        light = pbr_sky_diffuse(normal);
    }
    return (pbr_ambient_light() + light) * pbr_open;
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
        * pbr_horizon(reflection) * pbr_open;
}

/* Surfaces have no use for the voxels themselves, which would take two more textures. */
fn voxel_finest(
    cube: u32, place: vec3f, direction: vec3f, away: f32, start_normal: vec3f,
) -> vec4f {
    return voxel_sample_level(cube, place, direction, 0.0, away, start_normal);
}

/* The light that voxel_cones.wgsl finds, for a place that it left out. */
fn pbr_trace_bounced(point: vec3f, normal: vec3f) -> vec3f {
    var light = vec3f(0.0);
    for (var i = 0; i < PBR_WIDE_CONES; i++) {
        let direction = voxel_direction(normal, f32(i), f32(PBR_WIDE_CONES));
        let met = voxel_trace(
            point, normal, direction, PBR_WIDE_FOOTPRINT, 0.5,
            (f32(i) + 0.5) / f32(PBR_WIDE_CONES),
        );
        light += met.rgb * voxel_grid.intensity
            + (1.0 - min(met.a, 1.0)) * voxel_sky(direction);
    }
    return light / f32(PBR_WIDE_CONES);
}

/* Read what was found on the screen about the light that reaches a point from all around: how
much nearby things block, and what bounces off them. Only texels of the prepass that show the
same surface count, or there would be halos around whatever is in front. */
fn pbr_read_screen(point: vec3f, normal_in: vec3f) {
    if ((lighting.ao_strength <= 0.0 && lighting.has_gi <= 0.0) || mob.is_fixed_in_frame > 0.0) {
        return;
    }
    pbr_has_bounced = lighting.has_gi > 0.0;
    let mapped = all(pbr_surface_normal == vec3f(0.0));
    let normal = select(pbr_surface_normal, normal_in, mapped);
    let scaled = (frame.view * vec4f(point, 1.0)).xyz * frame.frame_rescale_factors;
    let w = 1.0 - scaled.z;
    if (w <= 1e-4) {
        return;
    }
    let uv = vec2f(0.5 + 0.5 * scaled.x / w, 0.5 - 0.5 * scaled.y / w);
    let size = vec2i(textureDimensions(screen_visibility));
    let place = screen_place(uv, w);
    let view_normal = pbr_safe_normal((frame.view * vec4f(normal, 0.0)).xyz, vec3f(0.0, 0.0, 1.0));
    let texel_size = screen_texel_size(w, f32(size.y));
    let grid = uv * vec2f(size) - 0.5;
    let first = vec2i(floor(grid));

    // The four nearest texels, and the ones around them if none of these fits, as in a corner
    // between two other surfaces
    for (var ring = 0; ring < 2; ring++) {
        var sum = 0.0;
        var bounced = vec3f(0.0);
        var weights = 0.0;
        for (var y = -ring; y <= 1 + ring; y++) {
            for (var x = -ring; x <= 1 + ring; x++) {
                let texel = first + vec2i(x, y);
                if (any(texel < vec2i(0)) || any(texel >= size)) {
                    continue;
                }
                let found = textureLoad(screen_normals, texel, 0);
                if (found.w <= 0.0) {
                    continue;
                }
                let other = screen_place((vec2f(texel) + 0.5) / vec2f(size), found.w);
                let near = max(1.0 + f32(ring) - abs(grid - vec2f(texel)), vec2f(0.0));
                let facing = max(dot(found.xyz, normal), 0.0);
                let weight = near.x * near.y * (0.05 + facing * facing * facing * facing)
                    * screen_same_surface(place, view_normal, other, texel_size);
                sum += weight * textureLoad(screen_visibility, texel, 0).r;
                if (pbr_has_bounced) {
                    bounced += weight * textureLoad(screen_bounced, texel, 0).rgb;
                }
                weights += weight;
            }
        }
        if (weights > 1e-3) {
            pbr_open = mix(1.0, sum / weights, lighting.ao_strength);
            pbr_bounced_light = bounced / weights;
            return;
        }
    }
    // See-through surfaces are not in the prepass. Tiny opaque ones may be missing too, and get
    // the light of the sky as if nothing was in its way.
    pbr_has_bounced = pbr_has_bounced && PBR_TRACES_VOXELS;
    if (pbr_has_bounced) {
        pbr_bounced_light = pbr_trace_bounced(point, normal);
    }
}

/* How much of a light reaches a point, from the light's raster shadow map. The normal has
to face the light. Points outside the map are lit. */
fn pbr_shadow(light: u32, point: vec3f, normal_in: vec3f, light_position: vec3f) -> f32 {
    // The tangent of the cone's half-angle, the bias, the radius of the light and the most
    // taps of the filter for soft shadows
    let settings = lighting.shadow_settings[light];
    if (settings.x <= 0.0) {
        return 1.0;
    }
    // A normal map would shift neighboring pixels by different amounts
    let mapped = all(pbr_surface_normal == vec3f(0.0));
    let normal = select(pbr_surface_normal, normal_in, mapped);
    let first = 4u * light;
    let view = mat4x4f(
        lighting.shadow_columns[first], lighting.shadow_columns[first + 1u],
        lighting.shadow_columns[first + 2u], lighting.shadow_columns[first + 3u],
    );
    let texel = 1.0 / f32(textureDimensions(shadow_map).x);
    let softness = max(frame.shadow_softness, 0.0);
    let is_soft = PBR_SOFT_SHADOWS && settings.z > 0.0;
    let rings = select(clamp(ceil(softness), 0.0, 4.0), 0.0, is_soft);

    // Look up the shadow a little above the surface, as far as the depth of a slanted surface
    // may differ within the taps of the filter, or the surface would shadow itself
    let n_dot_l = dot(normal, pbr_safe_normal(light_position - point, normal));
    let slant = sqrt(clamp(1.0 - n_dot_l * n_dot_l, 0.0, 1.0));
    let texel_size = 2.0 * settings.x * max((view * vec4f(point, 1.0)).w, 0.0) * texel;
    let above = point + normal * texel_size * (0.5 + (1.5 + rings) * slant);

    let clip = view * vec4f(above, 1.0);
    if (clip.w <= 1e-6) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let reference = ndc.z - settings.y;
    if (is_soft) {
        // How the depth of the surface's plane changes across the map, which is linear
        let across = vec3f(view[0].x, view[1].x, view[2].x);
        let up = vec3f(view[0].y, view[1].y, view[2].y);
        let height = max(dot(normal, light_position - above), 1e-3 * clip.w);
        let slope = vec2f(dot(normal, across), -dot(normal, up))
            * (2.0 * settings.x * settings.x * lighting.shadow_depth[light].y / height);
        return pbr_soft_shadow(light, uv, reference, clip.w, slope, texel);
    }
    if (softness <= 0.0) {
        return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, light, reference);
    }
    // The taps sit one texel apart (spaced taps skip texels and show a comb pattern) and
    // softness adds rings of taps: 1 is 3x3, 2 is 5x5, up to 9x9.
    let radius = i32(rings);
    var visibility = 0.0;
    var samples = 0.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            visibility += textureSampleCompareLevel(
                shadow_map, shadow_sampler,
                uv + vec2f(f32(x), f32(y)) * texel,
                light, reference,
            );
            samples += 1.0;
        }
    }
    return visibility / samples;
}

/* The nearest depth in the four texels of a level of shadow_nearest around a place. */
fn pbr_shadow_nearest(light: u32, uv: vec2f, level: i32) -> f32 {
    let size = vec2f(textureDimensions(shadow_nearest, level));
    let last = vec2i(size) - 1;
    let low = vec2i(floor(uv * size - 0.5));
    let first = clamp(low, vec2i(0), last);
    let second = clamp(low + 1, vec2i(0), last);
    return min(
        min(
            textureLoad(shadow_nearest, first, light, level).r,
            textureLoad(shadow_nearest, second, light, level).r,
        ),
        min(
            textureLoad(shadow_nearest, vec2i(first.x, second.y), light, level).r,
            textureLoad(shadow_nearest, vec2i(second.x, first.y), light, level).r,
        ),
    );
}

/* The shadow of a light with a radius: look for what is in the way, take the width of the
half-shadow from how far away that is, and filter the map with this width (PCSS). The pattern
of the taps is the same for every pixel, since nothing would hide the noise of another one.
slope is how the depth of the surface changes with uv. Only where that brings a tap nearer to
the light it counts, so that a surface which curves away does not shadow itself. */
fn pbr_soft_shadow(
    light: u32, uv: vec2f, reference: f32, distance: f32, slope: vec2f, texel: f32,
) -> f32 {
    let settings = lighting.shadow_settings[light];
    let depth = lighting.shadow_depth[light];
    // The half-shadow of something at a distance d from the light has this radius on the map,
    // times 1 / d - 1 / distance. Depth is linear in 1 / d.
    let light_size = settings.z / (2.0 * settings.x);
    let size = f32(textureDimensions(shadow_map).x);
    let last_level = i32(textureNumLevels(shadow_nearest)) - 1;

    // Narrow the search down to the half-shadow of the nearest thing within it
    var search = light_size * (1.0 / PBR_SHADOW_NEAREST - 1.0) / distance;
    for (var i = 0; i < PBR_SHADOW_NARROWINGS; i++) {
        let level = i32(ceil(log2(max(search * size, 1.0))));
        let nearest = pbr_shadow_nearest(light, uv, min(level, last_level));
        if (nearest >= reference) {
            return 1.0;
        }
        search = min(
            search, light_size * ((depth.x - nearest) / depth.y - 1.0 / distance),
        );
    }

    // Steps of the golden angle spread the taps evenly over a disk
    let turn = mat2x2f(-0.73736888, 0.67549029, -0.67549029, -0.73736888);
    var direction = vec2f(1.0, 0.0);
    var width = texel;
    if (search > 2.0 * texel) {
        // Each tap reads the nearest depth of about its share of the disk, so nothing thin
        // slips through
        let level = clamp(i32(log2(search * size * 0.25)), 0, last_level);
        let level_size = vec2f(textureDimensions(shadow_nearest, level));
        // What the depth of the surface changes by from the center of such a texel
        let slack = dot(abs(slope), 0.5 / level_size - 0.5 * texel);
        var blockers = 0.0;
        var blocker_depth = 0.0;
        for (var i = 0; i < PBR_SHADOW_SEARCH_TAPS; i++) {
            let place = uv + direction * search
                * sqrt((f32(i) + 0.5) / f32(PBR_SHADOW_SEARCH_TAPS));
            direction = turn * direction;
            let cell = clamp(floor(place * level_size), vec2f(0.0), level_size - 1.0);
            let found = textureLoad(shadow_nearest, vec2i(cell), light, level).r;
            let shift = (cell + 0.5) / level_size - uv;
            if (found < reference + min(dot(slope, shift), 0.0) - slack) {
                blockers += 1.0;
                blocker_depth += found;
            }
        }
        if (blockers > 0.0) {
            let inverse = (depth.x - blocker_depth / blockers) / depth.y;
            width = max(light_size * (inverse - 1.0 / distance), texel);
        }
    }

    // Each tap blends across two texels. With more space between them there would be bands.
    let taps = i32(clamp(3.0 * width * size, 8.0, max(settings.w, 8.0)));
    direction = vec2f(1.0, 0.0);
    var visibility = 0.0;
    for (var i = 0; i < taps; i++) {
        // From the rim inwards: where all of that is dark, so is the rest
        if (3 * i > taps && visibility == 0.0) {
            return 0.0;
        }
        let shift = direction * width * sqrt(1.0 - (f32(i) + 0.5) / f32(taps));
        direction = turn * direction;
        visibility += textureSampleCompareLevel(
            shadow_map, shadow_soft_sampler, uv + shift, light,
            reference + min(dot(slope, shift), 0.0),
        );
    }
    return visibility / f32(taps);
}

/* pbr_shadow of the key, fill and rim light, where they reach this side of the surface. */
fn pbr_shadows(point: vec3f, normal: vec3f) -> vec3f {
    var visibility = vec3f(1.0);
    for (var light = 0u; light < PBR_LIGHTS; light++) {
        if (lighting.shadow_settings[light].x <= 0.0) {
            continue;
        }
        var position = frame.light_position;
        if (light == 1u) {
            position = frame.fill_position;
        } else if (light == 2u) {
            position = frame.rim_position;
        }
        if (dot(normal, position - point) > 0.0) {
            let visible = pbr_shadow(light, point, normal, position);
            visibility = select(
                visibility, vec3f(visible), vec3u(light) == vec3u(0u, 1u, 2u),
            );
        }
    }
    return visibility;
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

    let visibility = pbr_shadows(point, normal);
    pbr_read_screen(point, normal);
    let color = pbr_light_sum(
        albedo, metallic, pbr_highlight_roughness(normal, roughness), f0, point, normal, view_dir,
        vec3f(visibility.x), vec3f(visibility.y), vec3f(visibility.z), vec3f(1.0), 0.0, false,
    ) + pbr_ambient(albedo, metallic, roughness, f0, normal, view_dir)
        * ambient_scale;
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
