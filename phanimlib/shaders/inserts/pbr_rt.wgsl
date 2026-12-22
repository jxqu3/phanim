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

const PBR_RT_EPSILON: f32 = 0.001;
const PBR_RT_CULL_MASK: u32 = 0xFFu;
const PBR_RT_SHADOW_SAMPLES: i32 = 4;
const PBR_RT_AO_SAMPLES: i32 = 4;
const PBR_RT_AO_RADIUS: f32 = 1.5;
const PBR_RT_TAU: f32 = 6.28318530718;
// Golden angle spreads the fixed sample sequence evenly over a disk.
const PBR_RT_GOLDEN_ANGLE: f32 = 2.39996323;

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
    var visible = 0.0;
    for (var i: i32 = 0; i < PBR_RT_SHADOW_SAMPLES; i = i + 1) {
        let radial = sqrt((f32(i) + 0.5) / f32(PBR_RT_SHADOW_SAMPLES)) * light_radius;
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
    return visible / f32(PBR_RT_SHADOW_SAMPLES);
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
    var visible = 0.0;
    for (var i: i32 = 0; i < PBR_RT_AO_SAMPLES; i = i + 1) {
        let radial = sqrt((f32(i) + 0.5) / f32(PBR_RT_AO_SAMPLES));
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
    return mix(1.0, visible / f32(PBR_RT_AO_SAMPLES), strength);
}

/* The ray-traced replacement for the raster lighting sum. With
pbr_options.x enabled, all three scene lights trace soft shadow rays; with it
disabled the key light falls back to the raster shadow map and fill/rim stay
unshadowed. AO always depends on pbr_options.y and scales ambient only. */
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
    color += pbr_ambient(albedo, metallic, roughness, f0, normal, view_dir)
        * ambient_scale * ambient_visibility;
    return color;
}
