/*
Ray-query declarations and ray-traced lighting for the opt-in ray tracing
material variant.

The loader hoists the enable directive to the top of the assembled module,
before any declarations, and replaces `///// INSERT PBR RAY TRACING /////` in
pbr.wgsl with the rest of this file. A second marker in `pbr_lighting_ex`
selects `pbr_rt_lighting_ex` instead of the raster shadow-map path.
*/
enable wgpu_ray_query;

@group(3) @binding(0) var tlas: acceleration_structure;

struct RtVertex {
    position: vec4f,
    normal: vec4f,
}

struct RtInstanceMaterial {
    base_color: vec4f,
    params: vec4f,
    optics: vec4f,
}

struct RtInstanceRange {
    index_offset: u32,
    index_count: u32,
    vertex_offset: u32,
    vertex_count: u32,
}

@group(3) @binding(1) var<storage, read> rt_vertices: array<RtVertex>;
@group(3) @binding(2) var<storage, read> rt_indices: array<u32>;
@group(3) @binding(3) var<storage, read> rt_instances: array<RtInstanceMaterial>;
@group(3) @binding(4) var<storage, read> rt_ranges: array<RtInstanceRange>;

const PBR_RT_EPSILON: f32 = 0.001;
const PBR_RT_TRACE_OFFSET: f32 = 0.004;
const PBR_RT_MAX_DISTANCE: f32 = 1000.0;
const PBR_RT_CULL_MASK: u32 = 0xFFu;
const PBR_RT_MAX_SAMPLES: i32 = 32;
const PBR_RT_MAX_REFLECTION_SAMPLES: i32 = 32;
const PBR_RT_ROUGH_REFLECTION_THRESHOLD: f32 = 0.05;
const PBR_RT_AO_RADIUS: f32 = 1.5;
const PBR_RT_TAU: f32 = 6.28318530718;
// Golden angle spreads the fixed sample sequence evenly over a disk.
const PBR_RT_GOLDEN_ANGLE: f32 = 2.39996323;
// Visible spectrum and the Fraunhofer lines an Abbe number is defined at.
const PBR_RT_LAMBDA_MIN: f32 = 380.0;
const PBR_RT_LAMBDA_MAX: f32 = 780.0;
const PBR_RT_LAMBDA_D: f32 = 587.56;
const PBR_RT_LAMBDA_F: f32 = 486.13;
const PBR_RT_LAMBDA_C: f32 = 656.27;
const PBR_RT_MAX_SPECTRAL_SAMPLES: i32 = 16;

struct PbrRtHit {
    // 1.0 when a triangle was hit, 0.0 otherwise. A float keeps the struct a
    // plain value type.
    hit: f32,
    instance: u32,
    point: vec3f,
    normal: vec3f,
    distance: f32,
}

/* Any opaque hit between origin and t_max blocks the ray. Naga names the
first-hit flag RAY_FLAG_TERMINATE_ON_FIRST_HIT; it is the ray-query
ACCEPT_FIRST_HIT_AND_END_SEARCH behaviour. */
fn trace_occlusion(origin: vec3f, direction: vec3f, t_max: f32) -> bool {
    if (t_max <= PBR_RT_EPSILON) {
        return false;
    }
    var query: ray_query;
    rayQueryInitialize(
        &query,
        tlas,
        RayDesc(
            RAY_FLAG_TERMINATE_ON_FIRST_HIT,
            PBR_RT_CULL_MASK,
            PBR_RT_EPSILON,
            t_max,
            origin,
            direction,
        ),
    );
    while (rayQueryProceed(&query)) {}
    let intersection = rayQueryGetCommittedIntersection(&query);
    return intersection.kind != RAY_QUERY_INTERSECTION_NONE;
}

fn pbr_rt_hash(point: vec3f, seed: f32) -> f32 {
    let p = point * vec3f(91.345, 47.123, 73.456)
        + vec3f(seed * 31.7, seed * 17.3, seed * 53.9);
    return fract(sin(dot(p, vec3f(12.9898, 78.233, 37.719))) * 43758.5453);
}

fn pbr_rt_basis(normal: vec3f) -> mat3x3f {
    let up = select(
        vec3f(0.0, 0.0, 1.0),
        vec3f(1.0, 0.0, 0.0),
        abs(normal.z) > 0.999,
    );
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    return mat3x3f(tangent, bitangent, normal);
}

/* Closest triangle hit through the TLAS. Candidate intersections are
confirmed in the loop so a future skip rule can ignore selected instances;
the committed result is the nearest confirmed triangle. The instance's
range maps the BLAS primitive index to three global vertex indices, and the
barycentrics interpolate both position and the stored shading normal. */
fn pbr_rt_trace(origin: vec3f, direction: vec3f, t_min: f32, t_max: f32) -> PbrRtHit {
    var result = PbrRtHit(0.0, 0u, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 0.0);
    let direction_length2 = dot(direction, direction);
    if (t_max <= t_min || direction_length2 < 1e-12) {
        return result;
    }
    let unit_direction = direction * inverseSqrt(direction_length2);
    var query: ray_query;
    rayQueryInitialize(
        &query,
        tlas,
        RayDesc(0u, PBR_RT_CULL_MASK, t_min, t_max, origin, unit_direction),
    );
    while (rayQueryProceed(&query)) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if (candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
            rayQueryConfirmIntersection(&query);
        }
    }
    let intersection = rayQueryGetCommittedIntersection(&query);
    if (intersection.kind == RAY_QUERY_INTERSECTION_NONE) {
        return result;
    }
    let instance = intersection.instance_custom_data;
    if (instance >= arrayLength(&rt_ranges) || instance >= arrayLength(&rt_instances)) {
        return result;
    }
    let range = rt_ranges[instance];
    if (intersection.primitive_index >= range.index_count / 3u) {
        return result;
    }
    let first = range.index_offset + intersection.primitive_index * 3u;
    if (first + 2u >= arrayLength(&rt_indices)) {
        return result;
    }
    let i0 = rt_indices[first];
    let i1 = rt_indices[first + 1u];
    let i2 = rt_indices[first + 2u];
    let vertex_end = range.vertex_offset + range.vertex_count;
    if (
        i0 < range.vertex_offset || i0 >= vertex_end
        || i1 < range.vertex_offset || i1 >= vertex_end
        || i2 < range.vertex_offset || i2 >= vertex_end
        || i0 >= arrayLength(&rt_vertices)
        || i1 >= arrayLength(&rt_vertices)
        || i2 >= arrayLength(&rt_vertices)
    ) {
        return result;
    }
    let v0 = rt_vertices[i0];
    let v1 = rt_vertices[i1];
    let v2 = rt_vertices[i2];
    let bary = intersection.barycentrics;
    let w0 = 1.0 - bary.x - bary.y;
    let geometric = pbr_safe_normal(
        cross(
            v1.position.xyz - v0.position.xyz,
            v2.position.xyz - v0.position.xyz,
        ),
        vec3f(0.0, 0.0, 1.0),
    );
    var normal = w0 * v0.normal.xyz
        + bary.x * v1.normal.xyz
        + bary.y * v2.normal.xyz;
    normal = pbr_safe_normal(normal, geometric);
    if (!intersection.front_face) {
        normal = -normal;
    }
    result.hit = 1.0;
    result.instance = instance;
    result.point = origin + unit_direction * intersection.t;
    result.normal = normal;
    result.distance = intersection.t;
    return result;
}

/* Trace one secondary ray. Glass is approximated as a thin single interface:
a refracted ray ignores up to two transmissive surfaces it meets, so it can
enter a glass sphere and continue to the scene behind it. Nested media and
multiple internal bounces are not simulated. */
fn pbr_rt_trace_scene(
    origin: vec3f,
    direction: vec3f,
    t_max: f32,
    pass_through_glass: bool,
) -> PbrRtHit {
    var hit = pbr_rt_trace(origin, direction, PBR_RT_EPSILON, t_max);
    if (!pass_through_glass) {
        return hit;
    }
    for (var pass_index: i32 = 0; pass_index < 2; pass_index = pass_index + 1) {
        if (hit.hit < 0.5) {
            return hit;
        }
        let material = rt_instances[hit.instance];
        if (material.params.w <= PBR_RT_EPSILON) {
            return hit;
        }
        let next_origin = hit.point + direction * PBR_RT_TRACE_OFFSET;
        hit = pbr_rt_trace(next_origin, direction, PBR_RT_EPSILON, t_max);
    }
    return hit;
}

/* A simplified opaque shading of one hit: direct light from the three scene
lights plus the same studio ambient fallback, with no extra shadow rays. */
fn pbr_rt_shade_hit(hit: PbrRtHit, view_dir_in: vec3f) -> vec3f {
    let material = rt_instances[hit.instance];
    let albedo = material.base_color.rgb;
    let metallic = clamp(material.params.x, 0.0, 1.0);
    let roughness = clamp(material.params.y, PBR_MIN_ROUGHNESS, 1.0);
    let specular = clamp(material.params.z, 0.0, 1.0);
    let f0 = pbr_f0(albedo, metallic, specular);
    let normal = pbr_safe_normal(hit.normal, vec3f(0.0, 0.0, 1.0));
    let view_dir = pbr_safe_normal(view_dir_in, normal);
    var color = pbr_direct_light(
        albedo, metallic, roughness, f0, hit.point, normal, view_dir,
        frame.light_position, frame.key_color.rgb, frame.key_color.a,
    );
    color += pbr_direct_light(
        albedo, metallic, roughness, f0, hit.point, normal, view_dir,
        frame.fill_position, frame.fill_color.rgb, frame.fill_intensity,
    );
    color += pbr_direct_light(
        albedo, metallic, roughness, f0, hit.point, normal, view_dir,
        frame.rim_position, frame.rim_color.rgb, frame.rim_intensity,
    );
    color += pbr_ambient(albedo, metallic, roughness, f0, normal, view_dir);
    return color;
}

fn pbr_rt_reflection_direction(
    reflection: vec3f,
    normal: vec3f,
    roughness: f32,
    rotation: f32,
    sample_index: i32,
    sample_count: i32,
) -> vec3f {
    let spread = roughness * roughness;
    if (spread <= PBR_RT_EPSILON || sample_count <= 1) {
        return reflection;
    }
    let basis = pbr_rt_basis(reflection);
    let radial = sqrt((f32(sample_index) + 0.5) / f32(sample_count)) * spread;
    let angle = f32(sample_index) * PBR_RT_GOLDEN_ANGLE + rotation;
    var direction = normalize(
        reflection
        + (basis[0] * cos(angle) + basis[1] * sin(angle)) * radial
    );
    if (dot(direction, normal) < 0.01) {
        direction = normalize(direction + normal * (0.02 - dot(direction, normal)));
    }
    return direction;
}

fn pbr_rt_dielectric_f0(ior: f32) -> f32 {
    let ratio = (ior - 1.0) / (ior + 1.0);
    return ratio * ratio;
}

/* Multilobe Gaussian fit of the CIE 1931 color matching functions
(Wyman, Sloan and Shirley, 2013). It is an approximation, but it avoids a
lookup texture and is deterministic across adapters. */
fn pbr_rt_cie_g(x: f32, mu: f32, s1: f32, s2: f32) -> f32 {
    let t = (x - mu) / select(s2, s1, x < mu);
    return exp(-0.5 * t * t);
}

fn pbr_rt_cie_xyz(lambda_nm: f32) -> vec3f {
    let x = 1.056 * pbr_rt_cie_g(lambda_nm, 599.8, 37.9, 31.0)
        + 0.362 * pbr_rt_cie_g(lambda_nm, 442.0, 16.0, 26.7)
        - 0.065 * pbr_rt_cie_g(lambda_nm, 501.1, 20.4, 26.2);
    let y = 0.821 * pbr_rt_cie_g(lambda_nm, 568.8, 46.9, 40.5)
        + 0.286 * pbr_rt_cie_g(lambda_nm, 530.9, 16.3, 31.1);
    let z = 1.217 * pbr_rt_cie_g(lambda_nm, 437.0, 11.8, 36.0)
        + 0.681 * pbr_rt_cie_g(lambda_nm, 459.0, 26.0, 13.8);
    return vec3f(x, y, z);
}

fn pbr_rt_xyz_to_rgb(xyz: vec3f) -> vec3f {
    return vec3f(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    );
}

/* Cauchy IOR from the d-line index and an Abbe number. Abbe 0 keeps the
index constant. Wavelengths are in nanometres. */
fn pbr_rt_cauchy_ior(ior_d: f32, abbe: f32, lambda_nm: f32) -> f32 {
    if (abbe <= 0.0 || lambda_nm <= 0.0) {
        return ior_d;
    }
    let spread = 1.0 / (PBR_RT_LAMBDA_F * PBR_RT_LAMBDA_F)
        - 1.0 / (PBR_RT_LAMBDA_C * PBR_RT_LAMBDA_C);
    let b = ((ior_d - 1.0) / abbe) / spread;
    let a = ior_d - b / (PBR_RT_LAMBDA_D * PBR_RT_LAMBDA_D);
    return a + b / (lambda_nm * lambda_nm);
}

fn pbr_rt_trace_transmitted(
    point: vec3f,
    face_normal: vec3f,
    view_dir: vec3f,
    ior: f32,
    roughness: f32,
    absorption: f32,
) -> vec3f {
    let incident = -view_dir;
    let refracted = refract(incident, face_normal, 1.0 / ior);
    if (dot(refracted, refracted) <= 0.5) {
        return vec3f(0.0);
    }
    let direction = normalize(refracted);
    let origin = point - face_normal * PBR_RT_TRACE_OFFSET;
    let hit = pbr_rt_trace_scene(origin, direction, PBR_RT_MAX_DISTANCE, true);
    if (hit.hit > 0.5) {
        let attenuation = exp(-max(absorption, 0.0) * max(hit.distance, 0.0));
        return pbr_rt_shade_hit(hit, -direction) * attenuation;
    }
    return pbr_environment(direction, roughness);
}

/* Average the transmitted radiance over the visible spectrum, weighted by the
photopic (CIE y) response. Each band already carries a full RGB radiance, so a
weighted average is the only reconstruction that returns the input color when
every band sees the same thing. Integrating the RGB bands as if they were a
spectrum and converting XYZ back to RGB instead amplifies saturated colors
(red by about 2.6x) and tints warm light pink, which clips into neon primaries.
The returned alpha is the average dielectric Fresnel term used to mix in the
achromatic surface reflection. */
fn pbr_rt_spectral_transmitted(
    point: vec3f,
    face_normal: vec3f,
    view_dir: vec3f,
    ior_d: f32,
    abbe: f32,
    band_count: i32,
    roughness: f32,
    absorption: f32,
) -> vec4f {
    // Two or three bands undersample the matching functions, so a spectral
    // ray uses at least four.
    let bands = max(band_count, 4);
    var radiance_total = vec3f(0.0);
    var weight_total = 0.0;
    var fresnel_total = 0.0;
    let n_dot_v = max(dot(face_normal, view_dir), 0.0);
    for (var index: i32 = 0; index < bands; index = index + 1) {
        let fraction = (f32(index) + 0.5) / f32(bands);
        let lambda_nm = mix(PBR_RT_LAMBDA_MIN, PBR_RT_LAMBDA_MAX, fraction);
        let weight = max(pbr_rt_cie_xyz(lambda_nm).y, 0.0);
        let ior = pbr_rt_cauchy_ior(ior_d, abbe, lambda_nm);
        let radiance = pbr_rt_trace_transmitted(
            point, face_normal, view_dir, ior, roughness, absorption,
        );
        radiance_total += radiance * weight;
        weight_total += weight;
        let f0 = pbr_rt_dielectric_f0(ior);
        fresnel_total += clamp(
            pbr_fresnel_schlick(n_dot_v, vec3f(f0)).x, 0.0, 1.0,
        );
    }
    return vec4f(
        radiance_total / max(weight_total, 1e-4),
        fresnel_total / f32(bands),
    );
}

/* Fraction of a disk-shaped light visible from point. A zero radius casts one
hard ray; otherwise fixed stratified disk samples give the penumbra. */
fn pbr_rt_shadow_visibility(
    point: vec3f,
    normal: vec3f,
    light_position: vec3f,
    light_radius: f32,
    rotation: f32,
    n_dot_l: f32,
) -> f32 {
    let to_light = light_position - point;
    let distance = length(to_light);
    if (distance <= PBR_RT_EPSILON) {
        return 1.0;
    }
    let light_dir = to_light / distance;
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let origin = point
        + normal * PBR_SHADOW_NORMAL_OFFSET * (1.0 + 2.0 * slope);
    if (light_radius <= PBR_RT_EPSILON) {
        if (trace_occlusion(origin, light_dir, distance - PBR_RT_EPSILON)) {
            return 0.0;
        }
        return 1.0;
    }
    let basis = pbr_rt_basis(light_dir);
    let tangent = basis[0];
    let bitangent = basis[1];
    let sample_count = i32(clamp(
        mob.pbr_rt_samples.x, 1.0, f32(PBR_RT_MAX_SAMPLES),
    ));
    var visible = 0.0;
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        let radial = sqrt((f32(i) + 0.5) / f32(sample_count)) * light_radius;
        let angle = f32(i) * PBR_RT_GOLDEN_ANGLE + rotation;
        let sample_position = light_position
            + (tangent * cos(angle) + bitangent * sin(angle)) * radial;
        let to_sample = sample_position - origin;
        let sample_distance = length(to_sample);
        if (sample_distance <= PBR_RT_EPSILON) {
            visible += 1.0;
            continue;
        }
        let direction = to_sample / sample_distance;
        if (!trace_occlusion(origin, direction, sample_distance - PBR_RT_EPSILON)) {
            visible += 1.0;
        }
    }
    return visible / f32(sample_count);
}

/* Cosine-weighted hemisphere visibility around the normal. pbr_options.y is
the strength: 0 skips the rays, 1 applies full occlusion. The hash uses the
fragment's world position and pbr_options.w, so renders are reproducible. */
fn pbr_rt_ambient_visibility(point: vec3f, normal: vec3f) -> f32 {
    let strength = clamp(mob.pbr_options.y, 0.0, 1.0);
    if (strength <= 0.0) {
        return 1.0;
    }
    let rotation = pbr_rt_hash(point, mob.pbr_options.w + 19.19) * PBR_RT_TAU;
    let basis = pbr_rt_basis(normal);
    let origin = point + normal * PBR_SHADOW_NORMAL_OFFSET;
    let sample_count = i32(clamp(
        mob.pbr_rt_samples.y, 1.0, f32(PBR_RT_MAX_SAMPLES),
    ));
    var visible = 0.0;
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        let radial = sqrt((f32(i) + 0.5) / f32(sample_count));
        let angle = f32(i) * PBR_RT_GOLDEN_ANGLE + rotation;
        let local = vec3f(
            cos(angle) * radial,
            sin(angle) * radial,
            sqrt(max(1.0 - radial * radial, 0.0)),
        );
        let direction = normalize(basis * local);
        if (!trace_occlusion(origin, direction, PBR_RT_AO_RADIUS)) {
            visible += 1.0;
        }
    }
    return mix(1.0, visible / f32(sample_count), strength);
}

/* The ray-traced replacement for the raster lighting sum. With
pbr_options.x enabled, all three scene lights trace soft shadow rays; with it
disabled the key light falls back to the raster shadow map and fill/rim stay
unshadowed. AO always depends on pbr_options.y and scales ambient only.
pbr_options.z turns on reflection rays for metallic, low-roughness or
transmissive surfaces; smooth surfaces trace one ray, rough surfaces average
rt_reflection_samples golden-angle rays, and a miss falls back to the studio
environment. A transmission > 0 material traces one refracted ray through the
interface and blends it with the surface reflection by Fresnel. */
fn pbr_rt_lighting_ex(
    albedo: vec3f,
    metallic: f32,
    roughness_in: f32,
    specular: f32,
    point: vec3f,
    normal_in: vec3f,
    ambient_scale: f32,
) -> vec3f {
    let normal = pbr_safe_normal(normal_in, vec3f(0.0, 0.0, 1.0));
    let roughness = clamp(roughness_in, PBR_MIN_ROUGHNESS, 1.0);
    let f0 = pbr_f0(albedo, metallic, specular);
    let view_dir = pbr_safe_normal(frame.camera_position - point, normal);
    let use_rt_shadows = mob.pbr_options.x > 0.5;
    let use_rt_reflections = mob.pbr_options.z > 0.5;
    let transmission = clamp(mob.pbr_transmission.x, 0.0, 1.0);
    let ior = clamp(mob.pbr_transmission.y, 1.0, 3.0);
    let rotation = pbr_rt_hash(point, mob.pbr_options.w) * PBR_RT_TAU;

    var key_visibility = 1.0;
    if (frame.key_color.a > 0.0) {
        let key_dir = pbr_safe_normal(frame.light_position - point, normal);
        let key_n_dot_l = max(dot(normal, key_dir), 0.0);
        if (key_n_dot_l > 0.0) {
            if (use_rt_shadows) {
                key_visibility = pbr_rt_shadow_visibility(
                    point, normal, frame.light_position, frame.light_radii.x,
                    rotation, key_n_dot_l,
                );
            } else {
                key_visibility = pbr_shadow(point, normal, key_n_dot_l);
            }
        }
    }
    var fill_visibility = 1.0;
    if (use_rt_shadows && frame.fill_intensity > 0.0) {
        let fill_dir = pbr_safe_normal(frame.fill_position - point, normal);
        let fill_n_dot_l = max(dot(normal, fill_dir), 0.0);
        if (fill_n_dot_l > 0.0) {
            fill_visibility = pbr_rt_shadow_visibility(
                point, normal, frame.fill_position, frame.light_radii.y,
                rotation + 1.3, fill_n_dot_l,
            );
        }
    }
    var rim_visibility = 1.0;
    if (use_rt_shadows && frame.rim_intensity > 0.0) {
        let rim_dir = pbr_safe_normal(frame.rim_position - point, normal);
        let rim_n_dot_l = max(dot(normal, rim_dir), 0.0);
        if (rim_n_dot_l > 0.0) {
            rim_visibility = pbr_rt_shadow_visibility(
                point, normal, frame.rim_position, frame.light_radii.z,
                rotation + 2.6, rim_n_dot_l,
            );
        }
    }

    var color = pbr_direct_light(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.light_position, frame.key_color.rgb, frame.key_color.a,
    ) * key_visibility;
    color += pbr_direct_light(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.fill_position, frame.fill_color.rgb, frame.fill_intensity,
    ) * fill_visibility;
    color += pbr_direct_light(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        frame.rim_position, frame.rim_color.rgb, frame.rim_intensity,
    ) * rim_visibility;

    var ambient_visibility = 1.0;
    if (ambient_scale > 0.0 && frame.ambient_intensity > 0.0) {
        ambient_visibility = pbr_rt_ambient_visibility(point, normal);
    }
    let ambient = frame.ambient_color * clamp(frame.ambient_intensity, 0.0, 1.0);
    let diffuse_ambient = albedo * ambient * (1.0 - clamp(metallic, 0.0, 1.0));
    let reflection_dir = reflect(-view_dir, normal);
    let env_fallback = pbr_environment(reflection_dir, roughness);
    var reflected = env_fallback;
    let should_trace_reflection = use_rt_reflections
        && (metallic > 0.01 || roughness < 0.4 || transmission > 0.01);
    if (should_trace_reflection) {
        let requested_samples = i32(clamp(
            mob.pbr_transmission.z, 1.0, f32(PBR_RT_MAX_REFLECTION_SAMPLES),
        ));
        let sample_count = select(
            1,
            requested_samples,
            roughness > PBR_RT_ROUGH_REFLECTION_THRESHOLD,
        );
        let reflection_rotation = rotation + 1.9;
        let origin = point + normal * PBR_SHADOW_NORMAL_OFFSET;
        var accumulated = vec3f(0.0);
        for (
            var sample_index: i32 = 0;
            sample_index < sample_count;
            sample_index = sample_index + 1
        ) {
            let jittered = pbr_rt_reflection_direction(
                reflection_dir, normal, roughness, reflection_rotation,
                sample_index, sample_count,
            );
            let hit = pbr_rt_trace_scene(
                origin, jittered, PBR_RT_MAX_DISTANCE, false,
            );
            if (hit.hit > 0.5) {
                accumulated += pbr_rt_shade_hit(hit, -jittered);
            } else {
                accumulated += pbr_environment(jittered, roughness);
            }
        }
        reflected = accumulated / f32(sample_count);
    }
    let n_dot_v = max(dot(normal, view_dir), 0.0);
    let fresnel = pbr_fresnel_schlick(n_dot_v, f0);
    color += (diffuse_ambient + fresnel * reflected)
        * ambient_scale * ambient_visibility;

    if (transmission > PBR_RT_EPSILON) {
        // Orient the interface normal toward the viewer, then enter the
        // medium once from air. A flat pane and a sphere both use this same
        // single-interface approximation; glass hits along the refracted ray
        // are stepped through by `pbr_rt_trace_scene`.
        let face_normal = select(-normal, normal, dot(normal, view_dir) >= 0.0);
        let abbe = max(mob.pbr_transmission.w, 0.0);
        let band_setting = select(
            8.0, mob.pbr_rt_samples.z, mob.pbr_rt_samples.z >= 1.0,
        );
        let band_count = i32(clamp(
            band_setting, 1.0, f32(PBR_RT_MAX_SPECTRAL_SAMPLES),
        ));
        let absorption = max(mob.pbr_rt_samples.w, 0.0);
        var transmitted = reflected;
        var glass_fresnel = clamp(
            pbr_fresnel_schlick(
                max(dot(face_normal, view_dir), 0.0),
                vec3f(pbr_rt_dielectric_f0(ior)),
            ).x,
            0.0,
            1.0,
        );
        if (abbe > 0.0 && band_count > 1) {
            // Each band refracts with its own IOR, which is what separates a
            // prism's rainbow, and is weighted by the CIE matching functions.
            let spectral = pbr_rt_spectral_transmitted(
                point, face_normal, view_dir, ior, abbe, band_count,
                roughness, absorption,
            );
            transmitted = spectral.rgb;
            glass_fresnel = clamp(spectral.a, 0.0, 1.0);
        } else {
            let incident = -view_dir;
            let refracted = refract(incident, face_normal, 1.0 / ior);
            if (dot(refracted, refracted) > 0.5) {
                let refracted_dir = normalize(refracted);
                let origin = point - face_normal * PBR_SHADOW_NORMAL_OFFSET;
                let hit = pbr_rt_trace_scene(
                    origin, refracted_dir, PBR_RT_MAX_DISTANCE, true,
                );
                if (hit.hit > 0.5) {
                    transmitted = pbr_rt_shade_hit(hit, -refracted_dir);
                } else {
                    transmitted = pbr_environment(refracted_dir, roughness);
                }
            }
        }
        let glass = mix(transmitted * albedo, reflected, glass_fresnel);
        color = mix(color, glass, transmission);
    }
    return color;
}
