/*
Physically based shading for the opt-in PBR material path.

A mobject selects this instead of the legacy lighting by setting the last
component of mob.pbr_params. The material fields are metallic, roughness and a
dielectric specular scale; emission is added after the reflected light. The
three scene lights and the ambient term come from the same frame block the
legacy path reads.

Material colors are linear light, so callers convert written ones. The colors of
the lights in the frame block are written, and lighting.light_colors has them converted.
*/
#INSERT color_space.wgsl
#INSERT lighting_uniforms.wgsl
#INSERT sky_filter.wgsl
#INSERT screen_surface.wgsl
#INSERT voxel_trace.wgsl
#INSERT lamps.wgsl
#INSERT raster_shadows.wgsl

const PBR_PI: f32 = 3.14159265359;
// World-space offset along the normal where a ray starts, which keeps a
// surface from meeting itself.
const PBR_SHADOW_NORMAL_OFFSET: f32 = 0.02;
// The most that normals varying within a pixel add to alpha squared.
const PBR_MOST_WIDENING: f32 = 0.18;

// See brdf_table.wgsl
@group(0) @binding(3) var brdf_table: texture_2d<f32>;
@group(0) @binding(4) var brdf_sampler: sampler;
// The sky as light, see environment.wgsl. They hold nothing while lighting.sky_light is 0.
@group(0) @binding(6) var<uniform> sky_diffuse: array<vec4f, 9>;
@group(0) @binding(7) var sky_cube: texture_cube<f32>;
// What ambient_occlusion.wgsl has found, how much light of the lamps gets there, and the normals and depths it belongs to, see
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
@group(0) @binding(16) var<uniform> lamps: Lamps;
// What screen_shadows.wgsl has found of the three lights at the places of the prepass
@group(0) @binding(17) var screen_shadows: texture_2d<f32>;

// How much reflections vary within this pixel, in the units of alpha squared
var<private> pbr_reflection_spread: f32 = 0.0;
// Where texels next to each other differ by more than this in how much of a light gets there, an
// edge of a shadow is too sharp for their size
const PBR_SHADOW_STEP: f32 = 0.1;
// How much light from all around gets here past what is near. See pbr_read_screen.
var<private> pbr_open: f32 = 1.0;
// Whether light bounces, and what of it, of the sky's and of the ambient light a white, diffuse
// surface reflects
var<private> pbr_has_bounced: bool = false;
var<private> pbr_bounced_light: vec3f = vec3f(0.0);
// How much of the ambient light gets past what light bounces between
var<private> pbr_ambient_reach: f32 = 1.0;

// How much of the light of the lamps gets here, for their highlights, 0 where they give none
var<private> pbr_lamps_reach: f32 = 0.0;
// Only pipelines for frames with lamps turn this on
override PBR_HAS_LAMPS: bool = false;

// The cones of a surface that is not in the prepass. No blur would hide a pattern there, so
// they are the same everywhere, and wide enough to fill the hemisphere.
// Only their pipelines turn that on, since the code slows down every surface that has it.
override PBR_TRACES_VOXELS: bool = false;
const PBR_WIDE_CONES: i32 = 6;
const PBR_WIDE_FOOTPRINT: f32 = 1.0;
const PBR_LAMP_FOOTPRINT: f32 = 0.5;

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
        light = pbr_ambient_light() + pbr_sky_diffuse(normal);
    }
    return light * pbr_open;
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

/* What of the BRDF is the same for all lights. */
struct PbrSurfaceTerms {
    n_dot_v: f32,
    compensation: vec3f,
    diffuse: vec3f,
};

fn pbr_surface_terms(
    albedo: vec3f, metallic: f32, roughness: f32, f0: vec3f, normal: vec3f, view_dir: vec3f,
) -> PbrSurfaceTerms {
    var surface: PbrSurfaceTerms;
    surface.n_dot_v = max(dot(normal, view_dir), 1e-3);
    let table = pbr_table(surface.n_dot_v, roughness);
    surface.compensation = pbr_compensation(f0, table);
    let reflectance = (f0 * table.x + table.y) * surface.compensation;
    surface.diffuse = (vec3f(1.0) - reflectance)
        * (1.0 - clamp(metallic, 0.0, 1.0)) * albedo / PBR_PI;
    return surface;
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
    let surface = pbr_surface_terms(albedo, metallic, roughness, f0, normal, view_dir);
    return pbr_lit_terms(surface, roughness, f0, normal, view_dir, light_dir, n_dot_l);
}

fn pbr_lit_terms(
    surface: PbrSurfaceTerms,
    roughness: f32,
    f0: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_dir: vec3f,
    n_dot_l: f32,
) -> PbrBrdfTerms {
    let half_dir = pbr_safe_normal(light_dir + view_dir, normal);
    let n_dot_h = max(dot(normal, half_dir), 0.0);
    let v_dot_h = max(dot(view_dir, half_dir), 0.0);
    let sine = cross(normal, half_dir);
    let alpha = roughness * roughness;

    var terms: PbrBrdfTerms;
    terms.diffuse = surface.diffuse;
    terms.fresnel = pbr_fresnel_schlick(v_dot_h, f0);
    terms.lobe = ggx_distribution(n_dot_h, dot(sine, sine), alpha)
        * ggx_visibility(surface.n_dot_v, n_dot_l, alpha) * surface.compensation;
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
    return pbr_light_coated(
        pbr_surface_terms(albedo, metallic, roughness, f0, normal, view_dir),
        roughness, f0, point, normal, view_dir, light_position, vec4f(light_color, light_intensity),
        film_color, film_reflectance, use_film_reflectance,
    );
}

/* The same for a light with its intensity in alpha. */
fn pbr_light_coated(
    surface: PbrSurfaceTerms,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    light_position: vec3f,
    light: vec4f,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
) -> vec3f {
    if (light.a <= 0.0) {
        return vec3f(0.0);
    }
    let to_light = light_position - point;
    let light_dir = pbr_safe_normal(to_light, normal);
    let n_dot_l = max(dot(normal, light_dir), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3f(0.0);
    }
    let terms = pbr_lit_terms(surface, roughness, f0, normal, view_dir, light_dir, n_dot_l);
    let specular = pbr_coated_specular(
        terms, film_color, film_reflectance, use_film_reflectance,
    );
    return (terms.diffuse + specular) * light.rgb * light.a * n_dot_l;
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
    let surface = pbr_surface_terms(albedo, metallic, roughness, f0, normal, view_dir);
    var color = pbr_light_coated(
        surface, roughness, f0, point, normal, view_dir,
        frame.light_position, lighting.light_colors[0],
        film_color, film_reflectance, use_film_reflectance,
    ) * key_visibility;
    color += pbr_light_coated(
        surface, roughness, f0, point, normal, view_dir,
        frame.fill_position, lighting.light_colors[1],
        film_color, film_reflectance, use_film_reflectance,
    ) * fill_visibility;
    color += pbr_light_coated(
        surface, roughness, f0, point, normal, view_dir,
        frame.rim_position, lighting.light_colors[2],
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
    let ambient = pbr_ambient_light() * pbr_ambient_reach;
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

/* What a surface reflects of the lamps, apart from the diffuse part, which comes from the screen.
The place of a lamp that a mirror would show stands for all of it, in a highlight that is as much
weaker as the lamp makes it wider (Karis, 2013). */
fn pbr_lamp_highlights(roughness: f32, f0: vec3f, point: vec3f, normal: vec3f, view_dir: vec3f) -> vec3f {
    let n_dot_v = max(dot(normal, view_dir), 1e-3);
    let ray = reflect(-view_dir, normal);
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    var light = vec3f(0.0);
    for (var i = 0u; i < lamps.count; i++) {
        let found = lamp_highlight(lamps.each[i], point, ray);
        let light_dir = pbr_safe_normal(found.to, normal);
        let n_dot_l = dot(normal, light_dir);
        if (n_dot_l <= 0.0) {
            continue;
        }
        let half_dir = pbr_safe_normal(light_dir + view_dir, normal);
        let sine = cross(normal, half_dir);
        let wide = vec2f(alpha2) + found.widening * found.widening;
        let lobe = ggx_distribution(max(dot(normal, half_dir), 0.0), dot(sine, sine), alpha)
            * ggx_visibility(n_dot_v, n_dot_l, alpha) * alpha2 * inverseSqrt(wide.x * wide.y);
        light += lamps.each[i].light * (found.size * n_dot_l * lobe)
            * pbr_fresnel_schlick(max(dot(view_dir, half_dir), 0.0), f0);
    }
    return light * pbr_compensation(f0, pbr_table(n_dot_v, roughness));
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
    var open = 0.0;
    for (var i = 0; i < PBR_WIDE_CONES; i++) {
        let direction = voxel_direction(normal, f32(i), f32(PBR_WIDE_CONES));
        let met = voxel_trace(
            point, normal, direction, PBR_WIDE_FOOTPRINT, 0.5,
            (f32(i) + 0.5) / f32(PBR_WIDE_CONES),
        );
        let left = 1.0 - min(met.a, 1.0);
        light += met.rgb * voxel_grid.intensity + left * voxel_sky(direction);
        open += left;
    }
    light /= f32(PBR_WIDE_CONES);
    pbr_ambient_reach = open / f32(PBR_WIDE_CONES);
    if (PBR_HAS_LAMPS) {
        var given = 0.0;
        var reached = 0.0;
        for (var i = 0u; i < lamps.count; i++) {
            let lamp = lamps.each[i];
            let lit = lamp_share(lamp, point, normal) * lamp.light;
            if (all(lit <= vec3f(0.0))) {
                continue;
            }
            let reaches = voxel_reaches(
                point, normal, lamp_place(lamp, point, normal, vec2f(0.5)), lamp.radius,
                lamp_facing(lamp),
                PBR_LAMP_FOOTPRINT, 0.5, 0.5,
            );
            light += reaches * lit;
            given += dot(lit, LAMP_LUMINANCE);
            reached += reaches * dot(lit, LAMP_LUMINANCE);
        }
        pbr_lamps_reach = select(1.0, reached / max(given, 1e-20), given > 0.0);
    }
    return light;
}

/* pbr_read_screen for frames with PBR_ONLY_SCREEN: the four texels are weighed in the same way, but
then read at once with one blended sample, moved towards those on this surface. It has no loop and
no other way to find a shadow, since a shader that merely could takes twice as long. */
fn pbr_read_blended(uv: vec2f, size: vec2f, place: vec3f, normal: vec3f, view_normal: vec3f, texel_size: f32) {
    let first = floor(uv * size - 0.5);
    // In the order of SCREEN_RIGHT and SCREEN_LOWER
    let u = (clamp(first.x + SCREEN_RIGHT, vec4f(0.0), vec4f(size.x - 1.0)) + 0.5) / size.x;
    let v = (clamp(first.y + SCREEN_LOWER, vec4f(0.0), vec4f(size.y - 1.0)) + 0.5) / size.y;
    let middle = (first + 1.0) / size;
    let facing = normal.x * textureGather(0, screen_normals, brdf_sampler, middle)
        + normal.y * textureGather(1, screen_normals, brdf_sampler, middle)
        + normal.z * textureGather(2, screen_normals, brdf_sampler, middle);
    let shift = screen_blend(
        u, v, textureGather(3, screen_normals, brdf_sampler, middle), facing,
        uv * size - 0.5 - first, place, view_normal, texel_size,
    );
    let at = (first + 0.5 + shift) / size;
    let visibility = textureSampleLevel(screen_visibility, brdf_sampler, at, 0.0).rg;
    pbr_open = mix(1.0, visibility.r, lighting.ao_strength);
    pbr_lamps_reach = visibility.g;
    let bounced = textureSampleLevel(screen_bounced, brdf_sampler, at, 0.0);
    pbr_bounced_light = bounced.rgb;
    pbr_ambient_reach = select(1.0, bounced.a, pbr_has_bounced);
    pbr_known_shadows = textureSampleLevel(screen_shadows, brdf_sampler, at, 0.0).rgb;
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
    if (PBR_ONLY_SCREEN) {
        pbr_read_blended(uv, vec2f(size), place, normal, view_normal, texel_size);
        return;
    }

    // The four nearest texels, and the ones around them if none of these fits, as in a corner
    // between two other surfaces
    for (var ring = 0; ring < 2; ring++) {
        var sum = vec2f(0.0);
        var bounced = vec4f(0.0);
        var weights = 0.0;
        var shadows = vec3f(0.0);
        var darkest = vec3f(1.0);
        var brightest = vec3f(0.0);
        var fitting = 0;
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
                let same = screen_same_surface(place, view_normal, other, texel_size);
                let weight = near.x * near.y * (0.05 + facing * facing * facing * facing) * same;
                sum += weight * textureLoad(screen_visibility, texel, 0).rg;
                if (pbr_has_bounced) {
                    bounced += weight * textureLoad(screen_bounced, texel, 0);
                }
                weights += weight;
                if (ring == 0 && same > 0.5) {
                    let found_shadows = textureLoad(screen_shadows, texel, 0).rgb;
                    shadows += weight * found_shadows;
                    darkest = min(darkest, found_shadows);
                    brightest = max(brightest, found_shadows);
                    fitting += 1;
                }
            }
        }
        if (weights > 1e-3) {
            pbr_is_thin = true;
            if (fitting == 4) {
                pbr_known_shadows = select(
                    vec3f(-1.0), shadows / weights, brightest - darkest <= vec3f(PBR_SHADOW_STEP),
                );
            }
            pbr_open = mix(1.0, sum.r / weights, lighting.ao_strength);
            pbr_lamps_reach = sum.g / weights;
            if (pbr_has_bounced) {
                pbr_bounced_light = bounced.rgb / weights;
                pbr_ambient_reach = bounced.a / weights;
            }
            return;
        }
    }
    // See-through surfaces are not in the prepass. Tiny opaque ones may be missing too, and get
    // the light of the sky as if nothing was in its way.
    pbr_is_thin = pbr_has_bounced && !PBR_TRACES_VOXELS;
    pbr_has_bounced = pbr_has_bounced && PBR_TRACES_VOXELS;
    if (pbr_has_bounced) {
        pbr_bounced_light = pbr_trace_bounced(point, normal);
    }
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

    pbr_read_screen(point, normal);
    let visibility = pbr_shadows(point, normal);
    let highlight_roughness = pbr_highlight_roughness(normal, roughness);
    var color = pbr_light_sum(
        albedo, metallic, highlight_roughness, f0, point, normal, view_dir,
        vec3f(visibility.x), vec3f(visibility.y), vec3f(visibility.z), vec3f(1.0), 0.0, false,
    ) + pbr_ambient(albedo, metallic, roughness, f0, normal, view_dir)
        * ambient_scale;
    if (PBR_HAS_LAMPS && pbr_lamps_reach > 0.0) {
        color += pbr_lamps_reach
            * pbr_lamp_highlights(highlight_roughness, f0, point, normal, view_dir);
    }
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
