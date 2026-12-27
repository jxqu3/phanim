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

// In the coordinates of its mesh, which the instance places in the world
struct RtVertex {
    position: vec4f,
    normal: vec4f,
    color: vec4f,
    uv: vec4f,
    tangent: vec4f,
}

struct RtTextureSlot {
    rect: vec4f,
    flags: vec4f,
}

struct RtInstanceMaterial {
    base_color: vec4f,
    params: vec4f,
    optics: vec4f,
    emission: vec4f,
    pbr_rt_samples: vec4f,
    pbr_optics: vec4f,
    pbr_optics_extra: vec4f,
    options: vec4f,
    flags: vec4f,
    gltf_options: vec4f,
    textures: array<RtTextureSlot, 5>,
    // The rows of the matrix which places the mesh, as the TLAS has it
    model: array<vec4f, 3>,
}

struct RtInstanceRange {
    index_offset: u32,
    index_count: u32,
    vertex_offset: u32,
    vertex_count: u32,
}

// The emissive surfaces that light the scene and, for each, an alias table that
// picks one of its triangles by area. See emitters.rs, which builds both. A
// record without triangles ends the list.
struct RtEmitter {
    center: vec3f,
    // How far it reaches from the segment center - axis to center + axis
    radius: f32,
    axis: vec3f,
    // The radius if it is a ball, or 0
    ball: f32,
    emission: vec3f,
    area: f32,
    instance: u32,
    first_triangle: u32,
    triangle_count: u32,
    // Which side of the triangles shines: their front (1), back (-1) or both (0)
    side: f32,
}

struct RtEmitterTriangle {
    threshold: f32,
    alias_triangle: u32,
}

@group(3) @binding(1) var<storage, read> rt_vertices: array<RtVertex>;
@group(3) @binding(2) var<storage, read> rt_indices: array<u32>;
@group(3) @binding(3) var<storage, read> rt_instances: array<RtInstanceMaterial>;
@group(3) @binding(4) var<storage, read> rt_ranges: array<RtInstanceRange>;
@group(3) @binding(5) var rt_atlas_sampler: sampler;
@group(3) @binding(6) var rt_atlas: texture_2d_array<f32>;
@group(3) @binding(7) var<storage, read> rt_emitters: array<RtEmitter>;
@group(3) @binding(8) var<storage, read> rt_emitter_triangles: array<RtEmitterTriangle>;

const PBR_RT_EPSILON: f32 = 0.001;
const PBR_RT_TRACE_OFFSET: f32 = 0.004;
// The step off a surface that glass paths take, relative to the size of the coordinates:
// some fifty times their rounding.
const PBR_RT_GLASS_STEP: f32 = 6e-6;
// About a pixel, relative to its distance: how far off its mesh a drawn point can lie.
const PBR_RT_DRAWN_POINT_ERROR: f32 = 2e-3;
// The first step into glass, relative to the distance of the camera. Less than a pixel, and
// faster to trace than a step of the size of PBR_RT_GLASS_STEP.
const PBR_RT_ENTRY_STEP: f32 = 2e-4;
const PBR_RT_MAX_DISTANCE: f32 = 1000.0;
const PBR_RT_CULL_MASK: u32 = 0xFFu;
// Shadow and AO rays test this bit only, which an instance that casts no
// shadows lacks (acceleration.rs sets the masks).
const PBR_RT_SHADOW_MASK: u32 = 1u;
const PBR_RT_MAX_SAMPLES: i32 = 32;
const PBR_RT_MAX_REFLECTION_SAMPLES: i32 = 32;
const PBR_RT_ROUGH_REFLECTION_THRESHOLD: f32 = 0.05;
const PBR_RT_AO_RADIUS: f32 = 1.5;
// The most one sample may count, as a multiple of the emitter's weight and as a
// geometry term, whichever is more. Both are reached only close to a part of an
// emitter, where a sample has no limit. The first alone would take the glow
// next to a long strip away, whose center is far from most of it.
const PBR_RT_EMISSIVE_CLAMP: f32 = 16.0;
// The sharpest highlight emitters leave where no reflection ray shows them. Few
// samples meet a sharper one, so it would be bright specks.
const PBR_RT_EMISSIVE_ROUGHNESS: f32 = 0.3;
// The least roughness of the highlights that rays find on other surfaces. Sharper ones are
// smaller than a pixel there, and nothing smooths them.
const PBR_RT_HIT_ROUGHNESS: f32 = 0.15;
// The squared longest edge of a triangle times the nearness of its emitter from which on
// it is sampled by direction.
const PBR_RT_LARGE_TRIANGLE: f32 = 1.0;
// How much of its area a closed emitter shows from one side, on average.
const PBR_RT_SEEN_SHARE: f32 = 0.25;
const PBR_RT_TAU: f32 = 6.28318530718;
const PBR_RT_GOLDEN_RATIO: f32 = 0.61803399;
// The step of a third sample coordinate, which must not follow the other two.
const PBR_RT_CORNER_STEP: f32 = 0.75487767;
// Shadow rays traced per light before a pixel may stop early, and how far apart
// their results may be to count as agreeing.
const PBR_RT_PROBE_SAMPLES: i32 = 8;
const PBR_RT_PROBE_TOLERANCE: f32 = 0.001;
// Visible spectrum and the Fraunhofer lines an Abbe number is defined at.
const PBR_RT_LAMBDA_MIN: f32 = 380.0;
const PBR_RT_LAMBDA_MAX: f32 = 780.0;
const PBR_RT_LAMBDA_D: f32 = 587.56;
const PBR_RT_LAMBDA_F: f32 = 486.13;
const PBR_RT_LAMBDA_C: f32 = 656.27;
const PBR_RT_MAX_SPECTRAL_SAMPLES: i32 = 16;
// Interactive preview frames cap spectral and grating trace fan-out; recorded
// frames keep the full settings.
const PBR_RT_PREVIEW_MAX_BANDS: i32 = 8;
const PBR_RT_PREVIEW_MAX_ORDERS: i32 = 2;
// Shadow/AO and alpha-transparent traversal hit limit; preview frames use the
// lower cap so a pixel's worst-case cost stays bounded.
const PBR_RT_MAX_ATTENUATION_HITS: i32 = 8;
const PBR_RT_PREVIEW_MAX_ATTENUATION_HITS: i32 = 4;
// Refractive path limits. Interfaces counts medium crossings and thin-pane
// interactions, bounces counts reflection branches taken after the primary
// surface, and segments is the hard per-pixel loop bound. Preview frames use
// the lower caps so interactive cost stays bounded.
const PBR_RT_MAX_INTERFACES: i32 = 8;
const PBR_RT_PREVIEW_MAX_INTERFACES: i32 = 4;
const PBR_RT_MAX_BOUNCES: i32 = 3;
const PBR_RT_PREVIEW_MAX_BOUNCES: i32 = 1;
const PBR_RT_MAX_PATH_SEGMENTS: i32 = 10;
const PBR_RT_PREVIEW_MAX_PATH_SEGMENTS: i32 = 6;
const PBR_RT_MAX_MEDIUM_STACK: u32 = 8u;
// Live preview also caps the per-pixel ray fan-out of shadows, AO and
// reflections, which dominates a 1080p frame. Recorded frames keep the
// configured sample counts.
const PBR_RT_PREVIEW_MAX_SHADOW_SAMPLES: i32 = 4;
const PBR_RT_PREVIEW_MAX_AO_SAMPLES: i32 = 8;
const PBR_RT_PREVIEW_MAX_REFLECTION_SAMPLES: i32 = 8;
// Also where frames are averaged: with lamps of several colors, fewer left ripples of
// color that neither the average nor the denoiser removed.
const PBR_RT_PREVIEW_MAX_EMISSIVE_SAMPLES: i32 = 8;
// The caps where a preview averages frames.
const PBR_RT_AVERAGED_MAX_SHADOW_SAMPLES: i32 = 2;
const PBR_RT_AVERAGED_MAX_AO_SAMPLES: i32 = 4;
// Rec. 709 luminance weights, used to read a band's scalar spectral power
// from its RGB radiance.
const PBR_RT_LUMINANCE: vec3f = vec3f(0.2126, 0.7152, 0.0722);

/* Whether to measure how noisy the sampled light is, for the à-trous denoiser.
The renderer sets this in the variant of a surface shader that also writes
pbr_rt_noise and pbr_rt_unshadowed, see noise_variant in shader.rs. */
const PBR_RT_MEASURES_NOISE: bool = false;
// The variance of the last average over samples, per color channel.
var<private> pbr_rt_spread: vec3f = vec3f(0.0);
// The variance of this pixel's light, per color channel.
var<private> pbr_rt_variance: vec3f = vec3f(0.0);
// The variance of its compared_light, summed over the channels.
var<private> pbr_rt_noise: f32 = 0.0;
// The light with nothing in its way, and the environment for what rough
// reflections meet. It has the texture of the pixel, but no sampling noise.
var<private> pbr_rt_unshadowed: vec3f = vec3f(0.0);
// About the light of the emitters with nothing in its way and without noise.
var<private> pbr_rt_emissive_clean: vec3f = vec3f(0.0);
// The most a visibility between 0 and 1 can vary.
const PBR_RT_MOST_SPREAD: f32 = 0.25;
const PBR_RT_EVENNESS: f32 = 0.75;

/* The variance of an average over samples, from the mean of their squares. They
are spread evenly, so it is less than if they were independent. By how much was
measured over many seeds. One sample says nothing of its error, so that counts as
the most it can be. */
fn pbr_rt_mean_variance(squares: vec3f, mean: vec3f, count: i32, most: vec3f) -> vec3f {
    if (count < 2) {
        return most;
    }
    return max(squares - mean * mean, vec3f(0.0))
        * PBR_RT_EVENNESS / f32(count - 1);
}

/* The same for shadows and AO. Unlike reflections, which can meet anything, they
mostly have one edge across the samples, and those get better with their count. */
fn pbr_rt_visibility_variance(squares: vec3f, mean: vec3f, count: i32) -> vec3f {
    let variance = pbr_rt_mean_variance(squares, mean, count, vec3f(PBR_RT_MOST_SPREAD));
    return variance / sqrt(f32(count));
}

/* The variance of a color's compared_light, from that of the light. The curve is too bent
to use its slope, which is infinite at black. */
fn pbr_rt_compared_noise(color: vec3f) -> f32 {
    let deviation = sqrt(pbr_rt_variance);
    let change = 0.5 * (
        compared_light((color + deviation) * frame.exposure)
        - compared_light((color - deviation) * frame.exposure)
    );
    return dot(change, change);
}

struct PbrRtHit {
    // 1.0 when a triangle was hit, 0.0 otherwise. A float keeps the struct a
    // plain value type.
    hit: f32,
    instance: u32,
    point: vec3f,
    // Flipped to face the incoming ray.
    normal: vec3f,
    distance: f32,
    color: vec4f,
    uv: vec2f,
    tangent: vec4f,
    // 1.0 when the ray met the outward face of the triangle winding. A closed
    // mesh's front face is an entry and its back face an exit. Judged in the
    // coordinates of the mesh, so a mirrored body keeps its inside inside.
    front_face: f32,
}

struct PbrRtTraceResult {
    hit: PbrRtHit,
    transmittance: vec3f,
}

/* Which of the varying sample patterns to use, 0 for the fixed one. Pixels that
are not averaged keep the fixed one, since their noise would only flicker. */
fn pbr_rt_sample_frame() -> f32 {
    return select(0.0, frame.sample_frame, pbr_can_average_frames());
}

/* A sample cap of the live preview. The first frame after a reset has no average
to join, so it gets as many samples as other previews. */
fn pbr_rt_preview_cap(cap: i32, averaged_cap: i32) -> i32 {
    return select(cap, averaged_cap, pbr_rt_sample_frame() > 1.5);
}

fn pbr_rt_gradient_noise(pixel: vec2f) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2f(0.06711056, 0.00583715))));
}

/* Two numbers in 0..1 that shift this pixel's copy of the sample sequence.
Interleaved gradient noise spreads the values evenly over every small block of
pixels, so the error of neighboring pixels cancels in the denoiser. stream
separates the effects traced at one pixel. frame.sample_frame is 0 except in
previews that average frames, so renders are reproducible; pbr_options.w
(sample_seed) picks another pattern. */
fn pbr_rt_jitter(point: vec3f, stream: f32) -> vec2f {
    let scaled = (frame.view * vec4f(point, 1.0)).xyz * frame.frame_rescale_factors;
    let ndc = scaled.xy / max(1.0 - scaled.z, 1e-4);
    // Rounding the frame size puts pixel centers at k + 0.5, where floor is safe.
    let size = round(
        2.0 * frame.frame_scale
            / (frame.pixel_size * frame.frame_rescale_factors.xy),
    );
    let pixel = floor((ndc * 0.5 + 0.5) * size) + 5.588238 * stream;
    let seed = (mob.pbr_options.w + pbr_rt_sample_frame()) * vec2f(0.75487767, 0.56984029);
    return fract(seed + vec2f(
        pbr_rt_gradient_noise(pixel), pbr_rt_gradient_noise(pixel.yx),
    ));
}

/* Point sample_index of sample_count in the unit square: a Fibonacci lattice,
shifted by the pixel's jitter. x is the squared radius on a disk and y the turn. */
fn pbr_rt_sample(sample_index: i32, sample_count: i32, jitter: vec2f) -> vec2f {
    return vec2f(
        (f32(sample_index) + jitter.x) / f32(sample_count),
        fract(f32(sample_index) * PBR_RT_GOLDEN_RATIO + jitter.y),
    );
}

/* The order shadow samples are traced in: the middle of the disk, then its
rim inward. The first PBR_RT_PROBE_SAMPLES are the ones most likely to disagree
when an occluder's edge crosses the disk. */
fn pbr_rt_probe_order(step: i32, sample_count: i32) -> i32 {
    return select(sample_count - step, 0, step == 0);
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
barycentrics interpolate the stored shading normal and tangent, which are then
taken from the coordinates of the mesh to the world. */
fn pbr_rt_trace(
    origin: vec3f,
    direction: vec3f,
    t_min: f32,
    t_max: f32,
    mask: u32,
) -> PbrRtHit {
    var result = PbrRtHit(
        0.0, 0u, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 0.0,
        vec4f(1.0), vec2f(0.0), vec4f(1.0, 0.0, 0.0, 1.0), 0.0,
    );
    let direction_length2 = dot(direction, direction);
    if (t_max <= t_min || direction_length2 < 1e-12) {
        return result;
    }
    let unit_direction = direction * inverseSqrt(direction_length2);
    var query: ray_query;
    rayQueryInitialize(
        &query,
        tlas,
        RayDesc(
            RAY_FLAG_FORCE_OPAQUE, mask,
            t_min, t_max, origin, unit_direction,
        ),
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
    // A normal goes by the inverse transpose, and so stays on its side when mirrored
    let to_mesh = intersection.world_to_object;
    let to_world = intersection.object_to_world;
    normal = pbr_safe_normal(normal, geometric)
        * mat3x3f(to_mesh[0], to_mesh[1], to_mesh[2]);
    normal *= inverseSqrt(max(dot(normal, normal), 1e-36));
    if (!intersection.front_face) {
        normal = -normal;
    }
    result.hit = 1.0;
    result.instance = instance;
    result.point = origin + unit_direction * intersection.t;
    result.normal = normal;
    result.distance = intersection.t;
    result.color = w0 * v0.color + bary.x * v1.color + bary.y * v2.color;
    result.uv = w0 * v0.uv.xy + bary.x * v1.uv.xy + bary.y * v2.uv.xy;
    let tangent = w0 * v0.tangent + bary.x * v1.tangent + bary.y * v2.tangent;
    let linear = mat3x3f(to_world[0], to_world[1], to_world[2]);
    let handed = select(1.0, -1.0, determinant(linear) < 0.0);
    result.tangent = vec4f(
        pbr_safe_normal(linear * tangent.xyz, vec3f(0.0)), tangent.w * handed,
    );
    result.front_face = select(0.0, 1.0, intersection.front_face);
    return result;
}

fn pbr_rt_max_attenuation_hits() -> i32 {
    return select(
        PBR_RT_MAX_ATTENUATION_HITS,
        PBR_RT_PREVIEW_MAX_ATTENUATION_HITS,
        frame.light_radii.w > 0.5,
    );
}

fn pbr_rt_max_interfaces() -> i32 {
    return select(
        PBR_RT_MAX_INTERFACES,
        PBR_RT_PREVIEW_MAX_INTERFACES,
        frame.light_radii.w > 0.5,
    );
}

fn pbr_rt_max_bounces() -> i32 {
    return select(
        PBR_RT_MAX_BOUNCES,
        PBR_RT_PREVIEW_MAX_BOUNCES,
        frame.light_radii.w > 0.5,
    );
}

fn pbr_rt_max_path_segments() -> i32 {
    return select(
        PBR_RT_MAX_PATH_SEGMENTS,
        PBR_RT_PREVIEW_MAX_PATH_SEGMENTS,
        frame.light_radii.w > 0.5,
    );
}

/* Interpolated vertex color times the base-color factor, with the base-color
slot sampled at explicit LOD 0. For generic surfaces the color carries the
per-vertex albedo as written and alpha is opacity; for glTF it carries the
base-color factor and vertex tint, which are linear already, and the texture
alpha multiplies the opacity. */
fn pbr_rt_hit_base_color(hit: PbrRtHit, material: RtInstanceMaterial) -> vec4f {
    var base = hit.color * material.base_color;
    if (material.options.w < 0.5) {
        base = vec4f(written_to_linear(base.rgb), base.a);
    }
    let slot = material.textures[0];
    if (slot.flags.x > 0.5) {
        let texel = pbr_rt_sample_slot(slot, hit.uv);
        base = vec4f(
            base.rgb * srgb_to_linear(texel.rgb),
            base.a * texel.a,
        );
    }
    return base;
}

fn pbr_rt_hit_clipped(material: RtInstanceMaterial, alpha: f32) -> bool {
    let cutoff = material.gltf_options.y;
    return cutoff > 0.0 && alpha < cutoff;
}

/* Shadow model for one hit: a surface with opacity a and transmission t
passes (1 - a) + a * t * tint, and blocks a * (1 - t). Opaque surfaces
(a = 1, t = 0) block fully; transmissive glass tints the light it passes by
its base color. Thickness-based Beer-Lambert absorption needs the exit
distance and is deferred to 8C.4. */
fn pbr_rt_surface_transmittance(base: vec4f, transmission: f32) -> vec3f {
    let alpha = clamp(base.a, 0.0, 1.0);
    let t = clamp(transmission, 0.0, 1.0);
    let tint = select(vec3f(1.0), base.rgb, t > PBR_RT_EPSILON);
    return vec3f(1.0 - alpha) + vec3f(alpha * t) * tint;
}

fn pbr_rt_surface_is_opaque(base: vec4f, transmission: f32) -> bool {
    return clamp(base.a, 0.0, 1.0) >= 1.0 - PBR_RT_EPSILON
        && clamp(transmission, 0.0, 1.0) <= PBR_RT_EPSILON;
}

/* Closest hit, skipping alpha-cutout (MASK) fragments and passing through
alpha-transparent surfaces while accumulating their transmittance. Alpha-1
surfaces (including transmissive glass) are returned so the caller can shade
or refract them. */
fn pbr_rt_trace_alpha(
    origin: vec3f,
    direction: vec3f,
    t_min: f32,
    t_max: f32,
) -> PbrRtTraceResult {
    var empty = PbrRtHit(
        0.0, 0u, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 0.0,
        vec4f(1.0), vec2f(0.0), vec4f(1.0, 0.0, 0.0, 1.0), 0.0,
    );
    var transmittance = vec3f(1.0);
    if (t_max <= t_min) {
        return PbrRtTraceResult(empty, transmittance);
    }
    let unit_direction = pbr_safe_normal(direction, vec3f(0.0, 0.0, 1.0));
    var current_origin = origin;
    var remaining = t_max;
    let max_hits = pbr_rt_max_attenuation_hits();
    for (var index: i32 = 0; index < max_hits; index = index + 1) {
        let hit = pbr_rt_trace(
            current_origin, unit_direction, t_min, remaining, PBR_RT_CULL_MASK,
        );
        if (hit.hit < 0.5) {
            return PbrRtTraceResult(hit, transmittance);
        }
        let material = rt_instances[hit.instance];
        let base = pbr_rt_hit_base_color(hit, material);
        if (pbr_rt_hit_clipped(material, base.a)) {
            current_origin = hit.point + unit_direction * PBR_RT_TRACE_OFFSET;
            remaining -= hit.distance + PBR_RT_TRACE_OFFSET;
            if (remaining <= t_min) {
                return PbrRtTraceResult(empty, transmittance);
            }
            continue;
        }
        if (clamp(base.a, 0.0, 1.0) >= 1.0 - PBR_RT_EPSILON) {
            return PbrRtTraceResult(hit, transmittance);
        }
        // Alpha-transparent surface: pass through by its transmittance.
        transmittance *= pbr_rt_surface_transmittance(base, material.params.w);
        if (max(transmittance.r, max(transmittance.g, transmittance.b)) <= 1e-4) {
            return PbrRtTraceResult(empty, vec3f(0.0));
        }
        current_origin = hit.point + unit_direction * PBR_RT_TRACE_OFFSET;
        remaining -= hit.distance + PBR_RT_TRACE_OFFSET;
        if (remaining <= t_min) {
            return PbrRtTraceResult(empty, transmittance);
        }
    }
    return PbrRtTraceResult(empty, transmittance);
}

/* A point just off a surface, on the side a path goes on. Near the edge of a solid, a
longer step would pass the next face without meeting it, and the path would believe
itself in the glass from then on: dotted lines along the edges. */
fn pbr_rt_leave_surface(
    point: vec3f, normal: vec3f, direction: vec3f, travel: f32,
) -> vec3f {
    let size = max(max(abs(point.x), abs(point.y)), max(abs(point.z), travel));
    let side = select(-1.0, 1.0, dot(direction, normal) >= 0.0);
    return point + normal * side * PBR_RT_GLASS_STEP * max(size, 0.01);
}

/* Bounded iterative path from one ray. It carries throughput, a stack of
entered media (IOR and absorption), an interface count and a reflection-bounce
count, and stops at an opaque hit, a miss, the interface/segment caps or an
exhausted throughput.

A closed instance (flags.y) bounds a volume: a front-face hit enters its
medium and a back-face hit leaves it, so nested glass stacks and total
internal reflection work. An open instance (a flat pane) is a thin interface:
transmission keeps the ray direction and changes no medium. The branch is
chosen stochastically from the dielectric Fresnel term with the existing hash,
weighted so the expected value is the Fresnel mix. */
fn pbr_rt_trace_path(
    origin_in: vec3f,
    direction_in: vec3f,
    roughness: f32,
    medium_ior: f32,
    medium_absorption: f32,
    seed: f32,
) -> vec3f {
    var radiance = vec3f(0.0);
    var throughput = vec3f(1.0);
    var origin = origin_in;
    var direction = pbr_safe_normal(direction_in, vec3f(0.0, 0.0, 1.0));
    var remaining = PBR_RT_MAX_DISTANCE;
    var stack_ior: array<f32, PBR_RT_MAX_MEDIUM_STACK>;
    var stack_absorption: array<f32, PBR_RT_MAX_MEDIUM_STACK>;
    var stack_depth: i32 = 0;
    var current_ior = 1.0;
    var current_absorption = 0.0;
    if (medium_ior > 1.0 + PBR_RT_EPSILON) {
        stack_ior[0] = medium_ior;
        stack_absorption[0] = max(medium_absorption, 0.0);
        stack_depth = 1;
        current_ior = medium_ior;
        current_absorption = max(medium_absorption, 0.0);
    }
    let max_interfaces = pbr_rt_max_interfaces();
    let max_bounces = pbr_rt_max_bounces();
    let max_segments = pbr_rt_max_path_segments();
    var interface_count = 0;
    var bounce_count = 0;
    for (var segment: i32 = 0; segment < max_segments; segment = segment + 1) {
        let throughput_peak = max(
            throughput.r, max(throughput.g, throughput.b),
        );
        if (throughput_peak <= 1e-4 || remaining <= PBR_RT_EPSILON) {
            break;
        }
        let traced = pbr_rt_trace_alpha(
            origin, direction, 0.0, remaining,
        );
        var travel = remaining;
        if (traced.hit.hit > 0.5) {
            travel = distance(origin, traced.hit.point);
        }
        // Beer-Lambert attenuation over this segment inside the current medium.
        throughput *= exp(vec3f(-current_absorption * max(travel, 0.0)));
        throughput *= traced.transmittance;
        if (max(throughput.r, max(throughput.g, throughput.b)) <= 1e-4) {
            break;
        }
        if (traced.hit.hit < 0.5) {
            radiance += pbr_environment(direction, roughness) * throughput;
            break;
        }
        let hit = traced.hit;
        let material = rt_instances[hit.instance];
        let base = pbr_rt_hit_base_color(hit, material);
        let transmission = clamp(material.params.w, 0.0, 1.0);
        if (pbr_rt_hit_clipped(material, base.a) || transmission <= PBR_RT_EPSILON) {
            // Opaque (or cut-out) hit: shade it and end the path.
            radiance += pbr_rt_shade_hit(hit, -direction, roughness) * throughput;
            break;
        }
        if (interface_count >= max_interfaces) {
            // Out of interface budget: shade the last surface instead of
            // leaving the pixel black, so a capped preview still reads.
            radiance += pbr_rt_shade_hit(hit, -direction, roughness) * throughput;
            break;
        }
        interface_count += 1;
        let normal = pbr_safe_normal(hit.normal, -direction);
        let cos_i = clamp(dot(-direction, normal), 0.0, 1.0);
        let surface_ior = clamp(material.optics.x, 1.0, 3.0);
        let closed = material.flags.y > 0.5;
        if (
            segment == 0 && stack_depth > 0 && closed && hit.front_face > 0.5
            && travel < PBR_RT_DRAWN_POINT_ERROR * distance(origin, frame.camera_position)
        ) {
            // At the edge of a triangle, an antialiased pixel is shaded for a point beside
            // it, which can be outside of the solid. The path has entered it already.
            interface_count -= 1;
            origin = pbr_rt_leave_surface(
                hit.point, pbr_safe_normal(hit.normal, -direction), direction, travel,
            );
            remaining -= travel;
            continue;
        }
        var entering = true;
        var eta = current_ior / surface_ior;
        if (closed && hit.front_face < 0.5 && stack_depth > 0) {
            entering = false;
            var below = 1.0;
            if (stack_depth >= 2) {
                below = max(stack_ior[stack_depth - 2], 1.0);
            }
            eta = current_ior / below;
        }
        let refracted = refract(direction, normal, eta);
        var reflectance = pbr_rt_fresnel_dielectric(cos_i, eta);
        let total_internal = dot(refracted, refracted) <= 0.5;
        if (total_internal) {
            reflectance = 1.0;
        }
        if (total_internal) {
            // TIR must reflect. The bounce budget keeps a trapped ray from
            // bouncing forever; past it the environment stands in.
            if (bounce_count >= max_bounces) {
                radiance += pbr_environment(
                    reflect(direction, normal), roughness,
                ) * throughput;
                break;
            }
            direction = normalize(reflect(direction, normal));
            bounce_count += 1;
        } else {
            // Follow one smooth transmitted branch. The Fresnel reflection is
            // added analytically from the studio environment instead of
            // tracing a second, stochastically chosen path: that removes the
            // binary speckle of a one-sample reflect/refract choice and costs
            // no extra ray.
            radiance += throughput * reflectance
                * pbr_environment(reflect(direction, normal), roughness);
            throughput *= vec3f(1.0 - reflectance);
            direction = normalize(refracted);
            if (closed) {
                if (entering) {
                    if (stack_depth < i32(PBR_RT_MAX_MEDIUM_STACK)) {
                        stack_ior[stack_depth] = surface_ior;
                        stack_absorption[stack_depth] = max(
                            material.optics.z, 0.0,
                        );
                        stack_depth += 1;
                    }
                    // The medium tints what it transmits, once on entry.
                    throughput *= max(base.rgb, vec3f(0.0));
                } else {
                    stack_depth = max(stack_depth - 1, 0);
                }
            } else {
                // A thin interface tints the light it transmits but does not
                // change the ray direction or the current medium.
                throughput *= max(base.rgb, vec3f(0.0));
            }
        }
        if (stack_depth > 0) {
            current_ior = stack_ior[stack_depth - 1];
            current_absorption = stack_absorption[stack_depth - 1];
        } else {
            current_ior = 1.0;
            current_absorption = 0.0;
        }
        origin = pbr_rt_leave_surface(hit.point, normal, direction, travel);
        remaining -= travel;
    }
    return max(radiance, vec3f(0.0));
}

/* One reflected direction off a rough surface, from the GGX normals visible to
the viewer, and in w the share of it that is not
masked on the way out. A direction that leaves through the surface has w = 0. */
fn pbr_rt_reflection_sample(
    view_dir: vec3f,
    normal: vec3f,
    roughness: f32,
    square: vec2f,
) -> vec4f {
    let alpha = roughness * roughness;
    let basis = pbr_rt_basis(normal);
    var view = view_dir * basis;
    view.z = max(view.z, 1e-3);
    view = normalize(view);
    let direction = reflect(-view, ggx_visible_normal(view, alpha, square));
    if (direction.z <= 1e-3) {
        return vec4f(0.0);
    }
    return vec4f(basis * direction, ggx_sample_weight(view.z, direction.z, alpha));
}

fn pbr_rt_dielectric_f0(ior: f32) -> f32 {
    let ratio = (ior - 1.0) / (ior + 1.0);
    return ratio * ratio;
}

/* Unpolarized dielectric Fresnel reflectance for an interface where eta is
the incident index over the transmitted one. Beyond the critical angle the
square root would be imaginary, so the result is total internal reflection. */
fn pbr_rt_fresnel_dielectric(cos_i: f32, eta: f32) -> f32 {
    let sin2_t = eta * eta * max(1.0 - cos_i * cos_i, 0.0);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(max(1.0 - sin2_t, 0.0));
    let rs = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-5);
    let rp = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1e-5);
    return clamp(0.5 * (rs * rs + rp * rp), 0.0, 1.0);
}

#INSERT cie.wgsl

/* Airy reflectance of one thin film between air and a substrate, at one
wavelength. Thickness is in nanometres and cos_theta is the incidence cosine
against the film normal. s and p amplitudes are averaged as intensities. */
fn pbr_rt_thin_film_reflectance(
    lambda_nm: f32,
    thickness_nm: f32,
    film_ior: f32,
    substrate_ior: f32,
    cos_theta: f32,
) -> f32 {
    let n0 = 1.0;
    let n1 = max(film_ior, 1.0);
    let n2 = max(substrate_ior, 1.0);
    let c0 = clamp(cos_theta, 1e-3, 1.0);
    let s0 = sqrt(max(1.0 - c0 * c0, 0.0));
    let s1 = clamp(n0 * s0 / n1, 0.0, 1.0);
    let c1 = sqrt(max(1.0 - s1 * s1, 0.0));
    let s2 = clamp(n0 * s0 / n2, 0.0, 1.0);
    let c2 = sqrt(max(1.0 - s2 * s2, 0.0));
    let rs01 = (n0 * c0 - n1 * c1) / max(n0 * c0 + n1 * c1, 1e-5);
    let rs12 = (n1 * c1 - n2 * c2) / max(n1 * c1 + n2 * c2, 1e-5);
    let rp01 = (n1 * c0 - n0 * c1) / max(n1 * c0 + n0 * c1, 1e-5);
    let rp12 = (n2 * c1 - n1 * c2) / max(n2 * c1 + n1 * c2, 1e-5);
    let phase = 4.0 * PBR_PI * n1 * max(thickness_nm, 0.0) * c1
        / max(lambda_nm, 1.0);
    let cos_phase = cos(phase);
    let rs = (
        rs01 * rs01 + rs12 * rs12 + 2.0 * rs01 * rs12 * cos_phase
    ) / max(
        1.0 + rs01 * rs01 * rs12 * rs12 + 2.0 * rs01 * rs12 * cos_phase,
        1e-5,
    );
    let rp = (
        rp01 * rp01 + rp12 * rp12 + 2.0 * rp01 * rp12 * cos_phase
    ) / max(
        1.0 + rp01 * rp01 * rp12 * rp12 + 2.0 * rp01 * rp12 * cos_phase,
        1e-5,
    );
    return clamp(0.5 * (rs + rp), 0.0, 1.0);
}

/* The thin film's reflectance integrated over the visible spectrum. rgb is
the tint, normalized so a flat reflectance stays white; alpha is the average
reflectance. */
fn pbr_rt_thin_film_color(
    cos_theta: f32,
    thickness_nm: f32,
    film_ior: f32,
    substrate_ior: f32,
) -> vec4f {
    let bands = 16;
    var xyz = vec3f(0.0);
    var cmf_total = vec3f(0.0);
    var y_total = 0.0;
    var reflectance_total = 0.0;
    for (var index: i32 = 0; index < bands; index = index + 1) {
        let fraction = (f32(index) + 0.5) / f32(bands);
        let lambda_nm = mix(PBR_RT_LAMBDA_MIN, PBR_RT_LAMBDA_MAX, fraction);
        let cmf = cie_xyz(lambda_nm);
        let reflectance = pbr_rt_thin_film_reflectance(
            lambda_nm, thickness_nm, film_ior, substrate_ior, cos_theta,
        );
        xyz += cmf * reflectance;
        cmf_total += cmf;
        y_total += cmf.y;
        reflectance_total += reflectance * cmf.y;
    }
    let white = max(cie_xyz_to_rgb(cmf_total), vec3f(1e-4));
    var tint = max(cie_xyz_to_rgb(xyz) / white, vec3f(0.0));
    tint /= max(max(tint.r, tint.g), max(tint.b, 1e-4));
    return vec4f(tint, reflectance_total / max(y_total, 1e-4));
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

/* Apply the material's wrap mode (0 clamp, 1 repeat, 2 mirror) to a sample
coordinate, then map it inside the atlas rectangle with a half-texel inset so
bilinear taps stay inside the packed texture. */
fn pbr_rt_wrap_coordinate(coord: f32, mode: i32) -> f32 {
    if (mode == 1) {
        return coord - floor(coord);
    }
    if (mode == 2) {
        let wrapped = fract(coord * 0.5) * 2.0;
        return select(wrapped, 2.0 - wrapped, wrapped > 1.0);
    }
    return clamp(coord, 0.0, 1.0);
}

fn pbr_rt_atlas_uv(slot: RtTextureSlot, uv: vec2f) -> vec2f {
    let wrapped = vec2f(
        pbr_rt_wrap_coordinate(uv.x, i32(round(slot.flags.y))),
        pbr_rt_wrap_coordinate(uv.y, i32(round(slot.flags.z))),
    );
    let atlas_size = vec2f(textureDimensions(rt_atlas));
    let half_texel = vec2f(0.5) / atlas_size;
    let min_uv = slot.rect.xy + half_texel;
    let max_uv = slot.rect.xy + slot.rect.zw - half_texel;
    return mix(min_uv, max_uv, wrapped);
}

fn pbr_rt_sample_slot(slot: RtTextureSlot, uv: vec2f) -> vec4f {
    return textureSampleLevel(
        rt_atlas,
        rt_atlas_sampler,
        pbr_rt_atlas_uv(slot, uv),
        i32(round(slot.flags.w)),
        0.0,
    );
}

/* The light of the emissive surfaces on a point seen in a mirror or through
glass: each is a point light at its center, without shadows, as the scene lights
are there. It has no noise, which mirrors would show. */
fn pbr_rt_emissive_estimate(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
) -> vec3f {
    var color = vec3f(0.0);
    for (var index = 0u; index < arrayLength(&rt_emitters); index = index + 1u) {
        let emitter = rt_emitters[index];
        if (emitter.triangle_count == 0u) {
            break;
        }
        // How large the emitter looks, averaged over all directions: a quarter
        // of the area that shines, and an open one shines on both sides.
        let seen_area = emitter.area * select(0.25, 0.5, emitter.side == 0.0);
        let to_center = emitter.center - point;
        let intensity = seen_area * pbr_rt_emitter_nearness(emitter, to_center).x;
        color += pbr_direct_light_coated(
            albedo, metallic, max(roughness, PBR_RT_EMISSIVE_ROUGHNESS), f0,
            point, normal, view_dir, emitter.center, emitter.emission, intensity,
            film_color, film_reflectance, use_film_reflectance,
        );
    }
    return color;
}

/* Opaque shading of one hit: per-vertex color, the full material record's
texture slots, normal map with stored tangents, direct terms (including film
coating), the studio ambient fallback and emission, with no extra shadow rays
yet. ray_roughness is that of the surface the ray left: it widens the highlights
here, which few of a rough surface's rays would hit, as bright specks. */
fn pbr_rt_shade_hit(hit: PbrRtHit, view_dir_in: vec3f, ray_roughness: f32) -> vec3f {
    let material = rt_instances[hit.instance];
    var albedo = pbr_rt_hit_base_color(hit, material).rgb;
    var metallic = material.params.x;
    var roughness = material.params.y;
    let specular = clamp(material.params.z, 0.0, 1.0);
    let transmission = clamp(material.params.w, 0.0, 1.0);
    let ior = clamp(material.optics.x, 1.0, 3.0);
    let occlusion_strength = clamp(material.gltf_options.w, 0.0, 1.0);
    let normal_scale = material.gltf_options.z;
    let metal_rough_slot = material.textures[1];
    if (metal_rough_slot.flags.x > 0.5) {
        let texel = pbr_rt_sample_slot(metal_rough_slot, hit.uv);
        roughness *= texel.g;
        metallic *= texel.b;
    }
    metallic = clamp(metallic, 0.0, 1.0);
    roughness = clamp(roughness, PBR_MIN_ROUGHNESS, 1.0);

    let normal_in = pbr_safe_normal(hit.normal, vec3f(0.0, 0.0, 1.0));
    var normal = normal_in;
    let normal_slot = material.textures[2];
    if (normal_slot.flags.x > 0.5) {
        let texel = pbr_rt_sample_slot(normal_slot, hit.uv);
        let mapped = texel.rgb * 2.0 - vec3f(1.0);
        var tangent = hit.tangent.xyz
            - normal_in * dot(normal_in, hit.tangent.xyz);
        let tangent_length = length(tangent);
        if (tangent_length < 1e-6) {
            tangent = pbr_rt_basis(normal_in)[0];
        } else {
            tangent /= tangent_length;
        }
        let bitangent = cross(normal_in, tangent)
            * select(-1.0, 1.0, hit.tangent.w >= 0.0);
        normal = normalize(
            tangent * (mapped.x * normal_scale)
            + bitangent * (mapped.y * normal_scale)
            + normal_in * mapped.z
        );
    }

    let f0 = pbr_f0(albedo, metallic, specular);
    let view_dir = pbr_safe_normal(view_dir_in, normal);
    let n_dot_v = max(dot(normal, view_dir), 0.0);
    var film_reflectance = -1.0;
    var film_color = vec3f(1.0);
    let film_thickness = max(material.pbr_optics.w, 0.0);
    if (film_thickness > 0.0) {
        let film = pbr_rt_thin_film_color(
            n_dot_v, film_thickness, max(material.pbr_optics_extra.x, 1.0), ior,
        );
        film_color = film.rgb;
        film_reflectance = clamp(film.a, 0.0, 1.0);
    }
    let coated_reflectance = transmission > PBR_RT_EPSILON;
    let highlight_roughness = sqrt(sqrt(min(
        pow(max(roughness, PBR_RT_HIT_ROUGHNESS), 4.0) + pow(ray_roughness, 4.0), 1.0,
    )));
    var color = pbr_light_sum(
        albedo, metallic, highlight_roughness, f0, hit.point, normal, view_dir,
        vec3f(1.0), vec3f(1.0), vec3f(1.0),
        film_color, film_reflectance, coated_reflectance,
    );
    if (material.pbr_rt_samples.w >= 0.5) {
        color += pbr_rt_emissive_estimate(
            albedo, metallic, roughness, f0, hit.point, normal, view_dir,
            film_color, film_reflectance, coated_reflectance,
        );
    }
    var occlusion = 1.0;
    let occlusion_slot = material.textures[4];
    if (occlusion_slot.flags.x > 0.5) {
        let texel = pbr_rt_sample_slot(occlusion_slot, hit.uv);
        occlusion = mix(1.0, clamp(texel.r, 0.0, 1.0), occlusion_strength);
    }
    let ambient = pbr_indirect_light(normal);
    let reflectance = pbr_reflectance(f0, n_dot_v, roughness);
    let diffuse_ambient = albedo * ambient * (1.0 - metallic) * (vec3f(1.0) - reflectance);
    let reflection_dir = reflect(-view_dir, normal);
    var env = pbr_environment(reflection_dir, roughness);
    if (film_reflectance >= 0.0) {
        env *= film_color;
    }
    color += (diffuse_ambient + reflectance * env) * occlusion;
    var emission_rgb = material.emission.rgb;
    let emissive_slot = material.textures[3];
    if (emissive_slot.flags.x > 0.5) {
        let texel = pbr_rt_sample_slot(emissive_slot, hit.uv);
        emission_rgb *= srgb_to_linear(texel.rgb);
    } else if (emissive_slot.flags.w < -0.5) {
        // The material supplied an emissive texture which did not fit the RT
        // atlas. Do not use the raw factor as full white emission.
        emission_rgb = vec3f(0.0);
    }
    color += emission_rgb * max(material.emission.a, 0.0);
    return color;
}

fn pbr_rt_trace_outgoing(
    point: vec3f,
    face_normal: vec3f,
    direction: vec3f,
    roughness: f32,
    absorption: f32,
    medium_ior: f32,
    seed: f32,
) -> vec3f {
    let origin = point
        - face_normal * PBR_RT_ENTRY_STEP * distance(point, frame.camera_position);
    return pbr_rt_trace_path(
        origin, direction, roughness, medium_ior, absorption, seed,
    );
}

fn pbr_rt_trace_transmitted(
    point: vec3f,
    face_normal: vec3f,
    view_dir: vec3f,
    ior: f32,
    roughness: f32,
    absorption: f32,
    seed: f32,
) -> vec3f {
    let incident = -view_dir;
    let refracted = refract(incident, face_normal, 1.0 / ior);
    if (dot(refracted, refracted) <= 0.5) {
        return vec3f(0.0);
    }
    return pbr_rt_trace_outgoing(
        point, face_normal, normalize(refracted), roughness, absorption, ior,
        seed,
    );
}

/* Diffracted transmission of a grating: one ray per (band, order). Order 0
keeps the ordinary refracted direction and the other orders follow
m * lambda = d * (sin(theta_i) - sin(theta_m)) across the grooves, which run
perpendicular to `direction` projected onto the surface; the direction along the
grooves is unchanged. Each band carries its wavelength's color, white balanced so
that a uniform white view stays white. Efficiency moves light from order 0 to the
diffracted orders evenly; orders which cannot propagate are dropped. Spacing and
wavelengths are nanometres. */
fn pbr_rt_grating_transmitted(
    point: vec3f,
    face_normal: vec3f,
    view_dir: vec3f,
    ior: f32,
    roughness: f32,
    absorption: f32,
    spacing_nm: f32,
    orders: i32,
    efficiency: f32,
    direction_hint: vec3f,
    band_count: i32,
    seed: f32,
) -> vec3f {
    let incident = -view_dir;
    let refracted = refract(incident, face_normal, 1.0 / ior);
    if (dot(refracted, refracted) <= 0.5) {
        return vec3f(0.0);
    }
    let zero_order = normalize(refracted);
    let out_normal = -face_normal;
    // Fixed by the material and the surface, never by where it is seen from
    var tangent_raw = direction_hint - face_normal * dot(direction_hint, face_normal);
    if (dot(tangent_raw, tangent_raw) < 1e-8) {
        tangent_raw = pbr_rt_basis(face_normal)[0];
    }
    let tangent = normalize(tangent_raw);
    let along_grooves = cross(out_normal, tangent);
    let sin_zero = dot(zero_order, tangent);
    let sin_along = dot(zero_order, along_grooves);
    let bands = max(band_count, 4);
    let clamped_efficiency = clamp(efficiency, 0.0, 1.0);
    let zero_weight = 1.0 - clamped_efficiency;
    let order_weight = clamped_efficiency / f32(max(2 * orders, 1));
    var color_total = vec3f(0.0);
    var weight_total = vec3f(0.0);
    for (var index: i32 = 0; index < bands; index = index + 1) {
        let fraction = (f32(index) + 0.5) / f32(bands);
        let lambda_nm = mix(PBR_RT_LAMBDA_MIN, PBR_RT_LAMBDA_MAX, fraction);
        let band_color = max(cie_xyz_to_rgb(cie_xyz(lambda_nm)), vec3f(0.0));
        for (var order: i32 = -orders; order <= orders; order = order + 1) {
            let weight = select(order_weight, zero_weight, order == 0);
            if (weight <= 1e-4) {
                continue;
            }
            let sin_m = sin_zero + f32(order) * lambda_nm
                / max(spacing_nm, 1e-3);
            let cos_squared = 1.0 - sin_m * sin_m - sin_along * sin_along;
            if (cos_squared <= 0.002) {
                continue;
            }
            let direction = normalize(
                tangent * sin_m + along_grooves * sin_along
                    + out_normal * sqrt(cos_squared),
            );
            color_total += pbr_rt_trace_outgoing(
                point, face_normal, direction, roughness, absorption, ior,
                seed + f32(index * (2 * orders + 1) + order + orders) * 1.37,
            ) * band_color * weight;
            weight_total += band_color * weight;
        }
    }
    if (max(weight_total.r, max(weight_total.g, weight_total.b)) <= 1e-4) {
        return pbr_rt_trace_transmitted(
            point, face_normal, view_dir, ior, roughness, absorption, seed,
        );
    }
    return color_total / max(weight_total, vec3f(1e-4));
}

/* Average the transmitted radiance over the visible spectrum, weighted by the
photopic (CIE y) response, and tint it by the spectrum of the band luminances.
The radiance average is the only reconstruction that returns the input color
when every band sees the same thing. The tint is what shows dispersion: the
CMF-weighted luminance spectrum, white-balanced and normalized to the average
luminance, is white for a constant hit color and a saturated spectral color
when the bands differ (an edge seen through a prism). It is gamut mapped by
lifting negative channels and scaling the peak, so it stays in [0, 1].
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
    seed: f32,
) -> vec4f {
    // Two or three bands undersample the matching functions, so a spectral
    // ray uses at least four.
    let bands = max(band_count, 4);
    var radiance_total = vec3f(0.0);
    var cmf_total = vec3f(0.0);
    var xyz_total = vec3f(0.0);
    var weight_total = 0.0;
    var luminance_total = 0.0;
    var fresnel_total = 0.0;
    let n_dot_v = max(dot(face_normal, view_dir), 0.0);
    for (var index: i32 = 0; index < bands; index = index + 1) {
        let fraction = (f32(index) + 0.5) / f32(bands);
        let lambda_nm = mix(PBR_RT_LAMBDA_MIN, PBR_RT_LAMBDA_MAX, fraction);
        let cmf = cie_xyz(lambda_nm);
        let weight = max(cmf.y, 0.0);
        let ior = pbr_rt_cauchy_ior(ior_d, abbe, lambda_nm);
        let radiance = pbr_rt_trace_transmitted(
            point, face_normal, view_dir, ior, roughness, absorption,
            seed + f32(index) * 2.31,
        );
        let luminance = dot(radiance, PBR_RT_LUMINANCE);
        radiance_total += radiance * weight;
        cmf_total += cmf;
        xyz_total += cmf * luminance;
        luminance_total += luminance * weight;
        weight_total += weight;
        let f0 = pbr_rt_dielectric_f0(ior);
        fresnel_total += clamp(
            pbr_fresnel_schlick(n_dot_v, vec3f(f0)).x, 0.0, 1.0,
        );
    }
    let inverse_weight = 1.0 / max(weight_total, 1e-4);
    let average = radiance_total * inverse_weight;
    let average_luminance = max(luminance_total * inverse_weight, 1e-4);
    var tint = cie_xyz_to_rgb(xyz_total) / max(
        cie_xyz_to_rgb(cmf_total) * average_luminance,
        vec3f(1e-4),
    );
    let lowest = min(tint.r, min(tint.g, tint.b));
    if (lowest < 0.0) {
        tint -= vec3f(lowest);
    }
    let peak = max(tint.r, max(tint.g, tint.b));
    if (peak > 1.0) {
        tint /= peak;
    }
    return vec4f(
        max(average * tint, vec3f(0.0)),
        fresnel_total / f32(bands),
    );
}

// What a shadow or AO ray meets, see pbr_rt_occlusion.
const PBR_RT_CLEAR: u32 = 0u;
const PBR_RT_SEE_THROUGH: u32 = 1u;
const PBR_RT_BLOCKED: u32 = 2u;

/* Whether a ray is clear, blocked, or has to be walked. An opaque instance
blocks it at any hit, so the traversal stops there and reads no geometry.
See-through instances are not opaque to the ray query (acceleration.rs decides),
so they come up as candidates; the first one ends this and leaves the ray to the
walk, which keeps scenes full of them from paying for two traversals. */
fn pbr_rt_occlusion(origin: vec3f, unit_direction: vec3f, t_max: f32) -> u32 {
    var query: ray_query;
    rayQueryInitialize(
        &query,
        tlas,
        RayDesc(
            RAY_FLAG_TERMINATE_ON_FIRST_HIT, PBR_RT_SHADOW_MASK,
            PBR_RT_EPSILON, t_max, origin, unit_direction,
        ),
    );
    if (rayQueryProceed(&query)) {
        return PBR_RT_SEE_THROUGH;
    }
    if (
        rayQueryGetCommittedIntersection(&query).kind
        != RAY_QUERY_INTERSECTION_NONE
    ) {
        return PBR_RT_BLOCKED;
    }
    return PBR_RT_CLEAR;
}

/* Transmittance of a shadow/AO ray. Rays that meet something see-through are
walked: closest hit, attenuated by its opacity and transmission, then continued
from just past the hit. Opaque hits stop the ray; MASK-clipped hits are skipped;
the loop stops at the hit limit or t_max.
*/
fn pbr_rt_shadow_transmittance(
    origin: vec3f,
    direction: vec3f,
    t_max: f32,
) -> vec3f {
    var transmittance = vec3f(1.0);
    if (t_max <= PBR_RT_EPSILON) {
        return transmittance;
    }
    let unit_direction = pbr_safe_normal(direction, vec3f(0.0, 0.0, 1.0));
    let met = pbr_rt_occlusion(origin, unit_direction, t_max);
    if (met != PBR_RT_SEE_THROUGH) {
        return vec3f(select(1.0, 0.0, met == PBR_RT_BLOCKED));
    }
    var current_origin = origin;
    var remaining = t_max;
    let max_hits = pbr_rt_max_attenuation_hits();
    for (var index: i32 = 0; index < max_hits; index = index + 1) {
        let hit = pbr_rt_trace(
            current_origin, unit_direction, PBR_RT_EPSILON, remaining,
            PBR_RT_SHADOW_MASK,
        );
        if (hit.hit < 0.5) {
            break;
        }
        let material = rt_instances[hit.instance];
        let base = pbr_rt_hit_base_color(hit, material);
        if (pbr_rt_hit_clipped(material, base.a)) {
            current_origin = hit.point + unit_direction * PBR_RT_TRACE_OFFSET;
            remaining -= hit.distance + PBR_RT_TRACE_OFFSET;
            if (remaining <= PBR_RT_EPSILON) {
                break;
            }
            continue;
        }
        let transmission = clamp(material.params.w, 0.0, 1.0);
        if (pbr_rt_surface_is_opaque(base, transmission)) {
            return vec3f(0.0);
        }
        transmittance *= pbr_rt_surface_transmittance(base, transmission);
        if (max(transmittance.r, max(transmittance.g, transmittance.b)) <= 1e-4) {
            return vec3f(0.0);
        }
        current_origin = hit.point + unit_direction * PBR_RT_TRACE_OFFSET;
        remaining -= hit.distance + PBR_RT_TRACE_OFFSET;
        if (remaining <= PBR_RT_EPSILON) {
            break;
        }
    }
    return transmittance;
}

/* Fraction of a disk-shaped light visible from point, as a transmittance
color. A zero radius casts one hard ray; otherwise samples over the disk
give the penumbra, stopping after the first few when they all agree. An
occluder that covers only a small part of the disk can be missed. */
fn pbr_rt_shadow_visibility(
    point: vec3f,
    normal: vec3f,
    light_position: vec3f,
    light_radius: f32,
    jitter: vec2f,
    n_dot_l: f32,
) -> vec3f {
    pbr_rt_spread = vec3f(0.0);
    let to_light = light_position - point;
    let distance = length(to_light);
    if (distance <= PBR_RT_EPSILON) {
        return vec3f(1.0);
    }
    let light_dir = to_light / distance;
    let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
    let origin = point
        + normal * PBR_SHADOW_NORMAL_OFFSET * (1.0 + 2.0 * slope);
    if (light_radius <= PBR_RT_EPSILON) {
        return pbr_rt_shadow_transmittance(
            origin, light_dir, distance - PBR_RT_EPSILON,
        );
    }
    let basis = pbr_rt_basis(light_dir);
    let tangent = basis[0];
    let bitangent = basis[1];
    var sample_count = i32(clamp(
        mob.pbr_rt_samples.x, 1.0, f32(PBR_RT_MAX_SAMPLES),
    ));
    if (frame.light_radii.w > 0.5) {
        sample_count = min(sample_count, pbr_rt_preview_cap(
            PBR_RT_PREVIEW_MAX_SHADOW_SAMPLES, PBR_RT_AVERAGED_MAX_SHADOW_SAMPLES,
        ));
    }
    var visible = vec3f(0.0);
    var squares = vec3f(0.0);
    var lowest = vec3f(1.0);
    var highest = vec3f(0.0);
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        let square = pbr_rt_sample(
            pbr_rt_probe_order(i, sample_count), sample_count, jitter,
        );
        let radial = sqrt(square.x) * light_radius;
        let angle = square.y * PBR_RT_TAU;
        let sample_position = light_position
            + (tangent * cos(angle) + bitangent * sin(angle)) * radial;
        let to_sample = sample_position - origin;
        let sample_distance = length(to_sample);
        var light = vec3f(1.0);
        if (sample_distance > PBR_RT_EPSILON) {
            light = pbr_rt_shadow_transmittance(
                origin, to_sample / sample_distance,
                sample_distance - PBR_RT_EPSILON,
            );
        }
        visible += light;
        if (PBR_RT_MEASURES_NOISE) {
            squares += light * light;
        }
        lowest = min(lowest, light);
        highest = max(highest, light);
        if (
            i + 1 == PBR_RT_PROBE_SAMPLES
            && all(highest - lowest < vec3f(PBR_RT_PROBE_TOLERANCE))
        ) {
            return visible / f32(PBR_RT_PROBE_SAMPLES);
        }
    }
    let average = visible / f32(sample_count);
    if (PBR_RT_MEASURES_NOISE) {
        pbr_rt_spread = pbr_rt_visibility_variance(
            squares / f32(sample_count), average, sample_count,
        );
    }
    return average;
}

/* Cosine-weighted hemisphere visibility around the normal, as a transmittance
color through the same traversal as shadows. pbr_options.y is the strength:
0 skips the rays, 1 applies full occlusion. It does not stop early like the
shadows: that saved little time and missed nearby occluders. */
fn pbr_rt_ambient_visibility(point: vec3f, normal: vec3f) -> vec3f {
    pbr_rt_spread = vec3f(0.0);
    let strength = clamp(mob.pbr_options.y, 0.0, 1.0);
    if (strength <= 0.0) {
        return vec3f(1.0);
    }
    let jitter = pbr_rt_jitter(point, 4.0);
    let basis = pbr_rt_basis(normal);
    let origin = point + normal * PBR_SHADOW_NORMAL_OFFSET;
    var sample_count = i32(clamp(
        mob.pbr_rt_samples.y, 1.0, f32(PBR_RT_MAX_SAMPLES),
    ));
    if (frame.light_radii.w > 0.5) {
        sample_count = min(sample_count, pbr_rt_preview_cap(
            PBR_RT_PREVIEW_MAX_AO_SAMPLES, PBR_RT_AVERAGED_MAX_AO_SAMPLES,
        ));
    }
    var visible = vec3f(0.0);
    var squares = vec3f(0.0);
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        let square = pbr_rt_sample(i, sample_count, jitter);
        let radial = sqrt(square.x);
        let angle = square.y * PBR_RT_TAU;
        let local = vec3f(
            cos(angle) * radial,
            sin(angle) * radial,
            sqrt(max(1.0 - radial * radial, 0.0)),
        );
        let direction = normalize(basis * local);
        let light = pbr_rt_shadow_transmittance(
            origin, direction, PBR_RT_AO_RADIUS,
        );
        visible += light;
        if (PBR_RT_MEASURES_NOISE) {
            squares += light * light;
        }
    }
    let average = visible / f32(sample_count);
    if (PBR_RT_MEASURES_NOISE) {
        pbr_rt_spread = strength * strength * pbr_rt_visibility_variance(
            squares / f32(sample_count), average, sample_count,
        );
    }
    return mix(vec3f(1.0), average, strength);
}

/* How near an emitter is to a point. x is the mean of one over the squared distance
along its axis: a long strip counts by the part next to the point, and not by its
center. y is one over the distance to its nearest part. */
fn pbr_rt_emitter_nearness(emitter: RtEmitter, to_center: vec3f) -> vec2f {
    let radius2 = emitter.radius * emitter.radius;
    let half_length2 = dot(emitter.axis, emitter.axis);
    if (half_length2 <= radius2) {
        let nearness = 1.0 / max(dot(to_center, to_center), radius2);
        return vec2f(nearness, sqrt(nearness));
    }
    let half_length = sqrt(half_length2);
    let along = dot(to_center, emitter.axis) / half_length;
    let distance = sqrt(max(dot(to_center, to_center) - along * along, radius2));
    let mean = (atan((along + half_length) / distance) - atan((along - half_length) / distance))
        / (2.0 * half_length * distance);
    // Far off its end the difference of the angles is lost to rounding
    let farthest = abs(along) + half_length;
    let beyond = max(abs(along) - half_length, 0.0);
    return vec2f(
        max(mean, 1.0 / (farthest * farthest + distance * distance)),
        inverseSqrt(beyond * beyond + distance * distance),
    );
}

/* How much light an emitter could send to a point, for sharing out the samples:
its power by how near it is, and the largest cosine any part of it can have. Zero
when all of it is below the surface. */
fn pbr_rt_emitter_weight(emitter: RtEmitter, point: vec3f, normal: vec3f) -> f32 {
    let to_center = emitter.center - point;
    let reach = abs(dot(emitter.axis, normal)) + emitter.radius;
    let height = dot(to_center, normal) + reach;
    if (height <= 1e-3 * reach) {
        return 0.0;
    }
    let nearness = pbr_rt_emitter_nearness(emitter, to_center);
    return dot(emitter.emission, PBR_RT_LUMINANCE) * emitter.area * nearness.x
        * min(height * nearness.y, 1.0);
}

struct PbrRtEmitterPoint {
    position: vec3f,
    // Of the side that shines, or zero length where the emitter has no such
    // triangle. An open emitter shines on both sides, so its sign means nothing.
    normal: vec3f,
    // One over the density of such points over the directions from the shaded point,
    // or 0 if they are spread over the area of the emitter
    solid_angle: f32,
}

/* The direction to a place on a triangle, spread evenly over the directions that meet
it (Arvo 1995). a, b and c are the directions to its corners. */
fn pbr_rt_triangle_direction(a: vec3f, b: vec3f, c: vec3f, place: vec2f) -> vec3f {
    let normal_ab = pbr_safe_normal(cross(a, b), a);
    let normal_bc = pbr_safe_normal(cross(b, c), b);
    let normal_ca = pbr_safe_normal(cross(c, a), c);
    let cos_a = clamp(-dot(normal_ab, normal_ca), -1.0, 1.0);
    let sin_a = max(length(cross(normal_ab, normal_ca)), 1e-7);
    let angles = atan2(sin_a, cos_a)
        + atan2(length(cross(normal_bc, normal_ab)), -dot(normal_bc, normal_ab))
        + atan2(length(cross(normal_ca, normal_bc)), -dot(normal_ca, normal_bc));
    let part = place.x * (angles - PBR_PI);
    // The sine and cosine of the partial area plus pi, less the angle at a
    let sin_phi = -sin(part) * cos_a + cos(part) * sin_a;
    let cos_phi = -cos(part) * cos_a - sin(part) * sin_a;
    let k1 = cos_phi + cos_a;
    let k2 = sin_phi - sin_a * dot(a, b);
    let divisor = (k2 * sin_phi + k1 * cos_phi) * sin_a;
    var cos_side = 1.0;
    if (abs(divisor) > 1e-12) {
        cos_side = clamp((k2 + (k2 * cos_phi - k1 * sin_phi) * cos_a) / divisor, -1.0, 1.0);
    }
    let on_side = cos_side * a + sqrt(1.0 - cos_side * cos_side)
        * pbr_safe_normal(c - dot(c, a) * a, vec3f(0.0));
    let cos_down = 1.0 - place.y * (1.0 - dot(on_side, b));
    return cos_down * b + sqrt(max(1.0 - cos_down * cos_down, 0.0))
        * pbr_safe_normal(on_side - dot(on_side, b) * b, vec3f(0.0));
}

/* Where a corner of an instance's mesh is in the world. */
fn pbr_rt_world_corner(instance: u32, index: u32) -> vec3f {
    let vertex = rt_indices[index];
    let point = vec4f(rt_vertices[min(vertex, arrayLength(&rt_vertices) - 1u)].position.xyz, 1.0);
    return vec3f(
        dot(rt_instances[instance].model[0], point),
        dot(rt_instances[instance].model[1], point),
        dot(rt_instances[instance].model[2], point),
    );
}

/* A point on an emitter: pick chooses the triangle by its area and corner the place on
it, all in 0..1. A ball needs no triangle, and only its near side is picked. Places are spread evenly over the triangle, or over the directions to it
if it is large for its distance, since then most of its light comes from a small part.
nearness is that of the emitter. */
fn pbr_rt_emitter_point(
    emitter: RtEmitter,
    point: vec3f,
    nearness: f32,
    pick: f32,
    corner: vec2f,
) -> PbrRtEmitterPoint {
    var result = PbrRtEmitterPoint(vec3f(0.0), vec3f(0.0), 0.0);
    let to_center = emitter.center - point;
    let distance2 = dot(to_center, to_center);
    if (emitter.ball > 0.0 && distance2 > emitter.radius * emitter.radius) {
        // Even over the cone of directions that meet the ball
        let sine2 = emitter.ball * emitter.ball / distance2;
        let height = sine2 / (1.0 + sqrt(1.0 - sine2));
        let down = corner.x * height;
        let sine = sqrt(down * (2.0 - down));
        let angle = corner.y * PBR_RT_TAU;
        let direction = pbr_rt_basis(to_center * inverseSqrt(distance2))
            * vec3f(sine * cos(angle), sine * sin(angle), 1.0 - down);
        // Where it enters the ball around the vertices, which holds the whole mesh
        let along = dot(direction, to_center);
        let depth2 = emitter.radius * emitter.radius - (distance2 - along * along);
        result.position = point + direction * (along - sqrt(max(depth2, 0.0)));
        result.normal = -direction;
        result.solid_angle = PBR_RT_TAU * height;
        return result;
    }
    let scaled = pick * f32(emitter.triangle_count);
    var triangle = min(u32(scaled), emitter.triangle_count - 1u);
    let at = emitter.first_triangle + triangle;
    if (
        at >= arrayLength(&rt_emitter_triangles)
        || emitter.instance >= arrayLength(&rt_ranges)
        || emitter.instance >= arrayLength(&rt_instances)
    ) {
        return result;
    }
    let entry = rt_emitter_triangles[at];
    if (scaled - f32(triangle) >= entry.threshold) {
        triangle = entry.alias_triangle;
    }
    let first = rt_ranges[emitter.instance].index_offset + triangle * 3u;
    if (first + 2u >= arrayLength(&rt_indices)) {
        return result;
    }
    let a = pbr_rt_world_corner(emitter.instance, first);
    let b = pbr_rt_world_corner(emitter.instance, first + 1u);
    let c = pbr_rt_world_corner(emitter.instance, first + 2u);
    let from_a = sqrt(corner.x);
    result.position = mix(a, mix(b, c, corner.y), from_a);
    let doubled = cross(b - a, c - a);
    result.normal = pbr_safe_normal(doubled, vec3f(0.0));
    if (emitter.side < 0.0) {
        result.normal = -result.normal;
    }
    let longest = max(dot(b - a, b - a), max(dot(c - a, c - a), dot(c - b, c - b)));
    if (longest * nearness > PBR_RT_LARGE_TRIANGLE) {
        let to_a = pbr_safe_normal(a - point, vec3f(0.0));
        let to_b = pbr_safe_normal(b - point, vec3f(0.0));
        let to_c = pbr_safe_normal(c - point, vec3f(0.0));
        let solid_angle = 2.0 * atan2(
            abs(dot(a - point, doubled))
                / max(length(a - point) * length(b - point) * length(c - point), 1e-20),
            1.0 + dot(to_a, to_b) + dot(to_b, to_c) + dot(to_c, to_a),
        );
        // Smaller ones are lost to rounding
        if (solid_angle > 1e-3) {
            let direction = pbr_rt_triangle_direction(to_a, to_b, to_c, corner);
            let facing = dot(direction, result.normal);
            let along = dot(a - point, result.normal) / select(facing, 1e-9, abs(facing) < 1e-9);
            result.position = point + direction * max(along, 0.0);
            result.solid_angle = solid_angle * emitter.area / (0.5 * length(doubled));
        }
    }
    return result;
}

/* The light of the emissive surfaces on a point, from rays aimed at points on
them. All emitters share the samples by weight, so more of them cost noise and
not time. With with_specular off only diffuse light is added, for pixels whose
reflection rays meet the emitters already. Without ray-traced shadows nothing
blocks the light, as with the fill and rim lights. The noise goes to pbr_rt_spread. */
fn pbr_rt_emissive_light(
    albedo: vec3f,
    metallic: f32,
    roughness: f32,
    f0: vec3f,
    point: vec3f,
    normal: vec3f,
    view_dir: vec3f,
    film_color: vec3f,
    film_reflectance: f32,
    use_film_reflectance: bool,
    with_specular: bool,
) -> vec3f {
    pbr_rt_spread = vec3f(0.0);
    pbr_rt_emissive_clean = vec3f(0.0);
    var sample_count = i32(clamp(
        round(mob.pbr_light_options.z), 0.0, f32(PBR_RT_MAX_SAMPLES),
    ));
    if (frame.light_radii.w > 0.5) {
        sample_count = min(sample_count, PBR_RT_PREVIEW_MAX_EMISSIVE_SAMPLES);
    }
    if (sample_count == 0 || (!with_specular && metallic >= 1.0)) {
        return vec3f(0.0);
    }
    var emitter_count = 0u;
    var total = 0.0;
    var clean = vec3f(0.0);
    for (; emitter_count < arrayLength(&rt_emitters); emitter_count = emitter_count + 1u) {
        let emitter = rt_emitters[emitter_count];
        if (emitter.triangle_count == 0u) {
            break;
        }
        let weight = pbr_rt_emitter_weight(emitter, point, normal);
        total += weight;
        if (PBR_RT_MEASURES_NOISE) {
            clean += weight * emitter.emission
                / max(dot(emitter.emission, PBR_RT_LUMINANCE), 1e-12);
        }
    }
    if (total <= 0.0) {
        return vec3f(0.0);
    }
    if (PBR_RT_MEASURES_NOISE) {
        // The weights rather than pbr_rt_emissive_estimate, which is almost black on a
        // wall right behind a strip and has a peak at its center
        let reflectance = pbr_reflectance(f0, max(dot(normal, view_dir), 0.0), roughness);
        let surface = albedo * (1.0 - clamp(metallic, 0.0, 1.0)) * (vec3f(1.0) - reflectance);
        pbr_rt_emissive_clean = clean * PBR_RT_SEEN_SHARE
            * (surface + select(vec3f(0.0), reflectance, with_specular));
    }

    let jitter = pbr_rt_jitter(point, 5.0);
    let corner_jitter = pbr_rt_jitter(point, 6.0).x;
    let use_rt_shadows = mob.pbr_options.x > 0.5;
    let shiny = max(roughness, PBR_RT_EMISSIVE_ROUGHNESS);
    var light = vec3f(0.0);
    var squares = vec3f(0.0);
    // The samples come in rising order, so one walk along the emitters serves all
    var index = 0u;
    var emitter = rt_emitters[0];
    var weight = pbr_rt_emitter_weight(emitter, point, normal);
    var below = 0.0;
    for (var i: i32 = 0; i < sample_count; i = i + 1) {
        let square = pbr_rt_sample(i, sample_count, jitter);
        let target_weight = square.x * total;
        while (target_weight >= below + weight && index + 1u < emitter_count) {
            below += weight;
            index = index + 1u;
            emitter = rt_emitters[index];
            weight = pbr_rt_emitter_weight(emitter, point, normal);
        }
        if (weight <= 0.0) {
            continue;
        }
        let place = pbr_rt_emitter_point(
            emitter,
            point,
            pbr_rt_emitter_nearness(emitter, emitter.center - point).x,
            clamp((target_weight - below) / weight, 0.0, 1.0),
            vec2f(fract(f32(i) * PBR_RT_CORNER_STEP + corner_jitter), square.y),
        );
        let to_place = place.position - point;
        let distance2 = max(dot(to_place, to_place), 1e-8);
        let light_dir = to_place * inverseSqrt(distance2);
        let n_dot_l = dot(normal, light_dir);
        var emitter_cosine = -dot(place.normal, light_dir);
        if (emitter.side == 0.0) {
            emitter_cosine = abs(emitter_cosine);
        }
        if (n_dot_l <= 0.0 || emitter_cosine <= 0.0) {
            continue;
        }
        let luminance = max(dot(emitter.emission, PBR_RT_LUMINANCE), 1e-12);
        // The geometry term over the chance of this point, relative to total
        let geometry = emitter.area * n_dot_l * emitter_cosine / distance2;
        let scale = luminance / weight;
        var share = min(
            geometry * scale, PBR_RT_EMISSIVE_CLAMP * max(1.0, scale),
        );
        if (place.solid_angle > 0.0) {
            share = place.solid_angle * n_dot_l * scale;
        }
        var visibility = vec3f(1.0);
        if (use_rt_shadows) {
            let slope = clamp(1.0 - n_dot_l, 0.0, 1.0);
            let origin = point
                + normal * PBR_SHADOW_NORMAL_OFFSET * (1.0 + 2.0 * slope);
            let ray = place.position - origin;
            // Ends just before the emitter, which would block it
            visibility = pbr_rt_shadow_transmittance(
                origin, ray, length(ray) - PBR_RT_TRACE_OFFSET,
            );
        }
        var brdf = pbr_brdf_terms(
            albedo, metallic, roughness, f0, normal, view_dir, light_dir, n_dot_l,
        ).diffuse;
        if (with_specular) {
            let terms = pbr_brdf_terms(
                albedo, metallic, shiny, f0, normal, view_dir, light_dir, n_dot_l,
            );
            brdf += pbr_coated_specular(
                terms, film_color, film_reflectance, use_film_reflectance,
            );
        }
        let sample = brdf * emitter.emission / luminance * share * visibility;
        light += sample;
        if (PBR_RT_MEASURES_NOISE) {
            squares += sample * sample;
        }
    }
    let average = light * total / f32(sample_count);
    if (PBR_RT_MEASURES_NOISE) {
        pbr_rt_spread = pbr_rt_mean_variance(
            squares * total * total / f32(sample_count), average, sample_count,
            average * average,
        );
    }
    return average;
}

/* The ray-traced replacement for the raster lighting sum. With
pbr_options.x enabled, all three scene lights trace soft shadow rays; with it
disabled the key light falls back to the raster shadow map and fill/rim stay
unshadowed. AO always depends on pbr_options.y and scales ambient light and the
environment that stands in for a reflection. A traced reflection has met what is
nearby already.
pbr_options.z turns on reflection rays for metallic, low-roughness or
transmissive surfaces; smooth surfaces trace one ray, rough surfaces average
rt_reflection_samples rays over the GGX lobe, and a miss falls back to the studio
environment. Emissive surfaces light the pixel by pbr_rt_emissive_light, and
reflection rays show them, so those pixels leave their highlights to the rays. A
transmission > 0 material traces one refracted ray through the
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
    let reflection_dir = reflect(-view_dir, normal);
    pbr_measure_reflection(reflection_dir);
    let use_rt_shadows = mob.pbr_options.x > 0.5;
    let use_rt_reflections = mob.pbr_options.z > 0.5;
    // The frame uniform's otherwise unused light_radii.w flags a live preview
    // frame, where the per-pixel spectral/grating trace fan-out is capped.
    let preview_quality = frame.light_radii.w > 0.5;
    let transmission = clamp(mob.pbr_transmission.x, 0.0, 1.0);
    let ior = clamp(mob.pbr_transmission.y, 1.0, 3.0);
    let rotation = pbr_rt_jitter(point, 0.0).y * PBR_RT_TAU;

    var key_spread = vec3f(0.0);
    var fill_spread = vec3f(0.0);
    var rim_spread = vec3f(0.0);
    var raster_visibility = vec3f(1.0);
    if (!use_rt_shadows) {
        raster_visibility = pbr_shadows(point, normal);
    }
    var key_visibility = vec3f(raster_visibility.x);
    if (use_rt_shadows && frame.key_color.a > 0.0) {
        let key_dir = pbr_safe_normal(frame.light_position - point, normal);
        let key_n_dot_l = max(dot(normal, key_dir), 0.0);
        if (key_n_dot_l > 0.0) {
            key_visibility = pbr_rt_shadow_visibility(
                point, normal, frame.light_position, frame.light_radii.x,
                pbr_rt_jitter(point, 0.0), key_n_dot_l,
            );
            key_spread = pbr_rt_spread;
        }
    }
    var fill_visibility = vec3f(raster_visibility.y);
    if (use_rt_shadows && frame.fill_intensity > 0.0) {
        let fill_dir = pbr_safe_normal(frame.fill_position - point, normal);
        let fill_n_dot_l = max(dot(normal, fill_dir), 0.0);
        if (fill_n_dot_l > 0.0) {
            fill_visibility = pbr_rt_shadow_visibility(
                point, normal, frame.fill_position, frame.light_radii.y,
                pbr_rt_jitter(point, 1.0), fill_n_dot_l,
            );
            fill_spread = pbr_rt_spread;
        }
    }
    var rim_visibility = vec3f(raster_visibility.z);
    if (use_rt_shadows && frame.rim_intensity > 0.0) {
        let rim_dir = pbr_safe_normal(frame.rim_position - point, normal);
        let rim_n_dot_l = max(dot(normal, rim_dir), 0.0);
        if (rim_n_dot_l > 0.0) {
            rim_visibility = pbr_rt_shadow_visibility(
                point, normal, frame.rim_position, frame.light_radii.z,
                pbr_rt_jitter(point, 2.0), rim_n_dot_l,
            );
            rim_spread = pbr_rt_spread;
        }
    }

    let n_dot_v = max(dot(normal, view_dir), 0.0);
    let reflectance = pbr_reflectance(f0, n_dot_v, roughness);
    let highlight_roughness = pbr_highlight_roughness(normal, roughness);
    // A thin film tints the reflected light by its interference color and, on
    // transmissive dielectrics, replaces the plain Fresnel reflectance with
    // its Airy average. Direct highlights take the same coating.
    var film_reflectance = -1.0;
    var film_color = vec3f(1.0);
    let film_thickness = max(mob.pbr_optics.w, 0.0);
    if (film_thickness > 0.0) {
        let film = pbr_rt_thin_film_color(
            n_dot_v, film_thickness, max(mob.pbr_optics_extra.x, 1.0), ior,
        );
        film_color = film.rgb;
        film_reflectance = clamp(film.a, 0.0, 1.0);
    }
    let coated_reflectance = transmission > PBR_RT_EPSILON;

    var color: vec3f;
    var variance = vec3f(0.0);
    var unshadowed = vec3f(0.0);
    if (PBR_RT_MEASURES_NOISE) {
        // As pbr_light_sum, which cannot tell what each light's shadow scales
        let key = pbr_direct_light_coated(
            albedo, metallic, highlight_roughness, f0, point, normal, view_dir,
            frame.light_position, written_to_linear(frame.key_color.rgb), frame.key_color.a,
            film_color, film_reflectance, coated_reflectance,
        );
        let fill = pbr_direct_light_coated(
            albedo, metallic, highlight_roughness, f0, point, normal, view_dir,
            frame.fill_position, written_to_linear(frame.fill_color.rgb), frame.fill_intensity,
            film_color, film_reflectance, coated_reflectance,
        );
        let rim = pbr_direct_light_coated(
            albedo, metallic, highlight_roughness, f0, point, normal, view_dir,
            frame.rim_position, written_to_linear(frame.rim_color.rgb), frame.rim_intensity,
            film_color, film_reflectance, coated_reflectance,
        );
        color = key * key_visibility + fill * fill_visibility + rim * rim_visibility;
        variance = key * key * key_spread + fill * fill * fill_spread
            + rim * rim * rim_spread;
        unshadowed = key + fill + rim;
    } else {
        color = pbr_light_sum(
            albedo, metallic, highlight_roughness, f0, point, normal, view_dir,
            key_visibility, fill_visibility, rim_visibility,
            film_color, film_reflectance, coated_reflectance,
        );
    }

    var ambient_spread = vec3f(0.0);
    var reflected_spread = vec3f(0.0);
    var ambient_visibility = vec3f(1.0);
    if (ambient_scale > 0.0 && (frame.ambient_intensity > 0.0 || lighting.sky_light > 0.0)) {
        ambient_visibility = pbr_rt_ambient_visibility(point, normal);
        ambient_spread = pbr_rt_spread;
    }
    let ambient = pbr_indirect_light(normal);
    let diffuse_ambient = albedo * ambient * (1.0 - clamp(metallic, 0.0, 1.0))
        * (vec3f(1.0) - reflectance);
    let env_fallback = pbr_environment(reflection_dir, roughness) * pbr_horizon(reflection_dir);
    var reflected = env_fallback;
    var clean_reflected = env_fallback;
    let should_trace_reflection = use_rt_reflections
        && (metallic > 0.01 || roughness < 0.4 || transmission > 0.01);
    color += pbr_rt_emissive_light(
        albedo, metallic, roughness, f0, point, normal, view_dir,
        film_color, film_reflectance, coated_reflectance, !should_trace_reflection,
    );
    if (PBR_RT_MEASURES_NOISE) {
        variance += pbr_rt_spread;
        unshadowed += pbr_rt_emissive_clean;
    }
    if (should_trace_reflection) {
        var requested_samples = i32(clamp(
            mob.pbr_transmission.z, 1.0, f32(PBR_RT_MAX_REFLECTION_SAMPLES),
        ));
        if (preview_quality) {
            requested_samples = min(
                requested_samples, PBR_RT_PREVIEW_MAX_REFLECTION_SAMPLES,
            );
        }
        let sample_count = select(
            1,
            requested_samples,
            roughness > PBR_RT_ROUGH_REFLECTION_THRESHOLD,
        );
        let reflection_jitter = pbr_rt_jitter(point, 3.0);
        let reflection_rotation = reflection_jitter.y * PBR_RT_TAU;
        let origin = point + normal * PBR_SHADOW_NORMAL_OFFSET;
        var accumulated = vec3f(0.0);
        var squares = vec3f(0.0);
        var weight_total = 0.0;
        for (
            var sample_index: i32 = 0;
            sample_index < sample_count;
            sample_index = sample_index + 1
        ) {
            var direction = vec4f(reflection_dir, 1.0);
            if (sample_count > 1) {
                direction = pbr_rt_reflection_sample(
                    view_dir, normal, roughness,
                    pbr_rt_sample(sample_index, sample_count, reflection_jitter),
                );
                if (direction.w <= 0.0) {
                    continue;
                }
            }
            weight_total += direction.w;
            let light = pbr_rt_trace_path(
                origin,
                direction.xyz,
                roughness,
                1.0,
                0.0,
                reflection_rotation + f32(sample_index) * 3.17,
            );
            accumulated += direction.w * light;
            if (PBR_RT_MEASURES_NOISE) {
                squares += direction.w * light * light;
            }
        }
        // Dividing by the weights keeps the lobe's average brightness, as the
        // raster path does; the reflectance scales it below.
        if (weight_total > 0.0) {
            reflected = accumulated / weight_total;
            if (PBR_RT_MEASURES_NOISE) {
                if (roughness > PBR_RT_ROUGH_REFLECTION_THRESHOLD) {
                    reflected_spread = pbr_rt_mean_variance(
                        squares / weight_total, reflected, sample_count,
                        reflected * reflected,
                    );
                } else {
                    // Only one direction to trace, without noise
                    clean_reflected = reflected;
                }
            }
        }
    }
    if (film_reflectance >= 0.0) {
        reflected *= film_color;
        reflected_spread *= film_color * film_color;
        clean_reflected *= film_color;
    }
    var occluded = diffuse_ambient;
    var traced = reflectance * reflected;
    if (!should_trace_reflection) {
        occluded += traced;
        traced = vec3f(0.0);
    }
    if (PBR_RT_MEASURES_NOISE) {
        let indirect = occluded * ambient_scale;
        let mirrored = reflectance * ambient_scale;
        variance += indirect * indirect * ambient_spread
            + mirrored * mirrored * reflected_spread;
        unshadowed += (diffuse_ambient + reflectance * clean_reflected) * ambient_scale;
    }
    color += (occluded * ambient_visibility + traced) * ambient_scale;

    if (transmission > PBR_RT_EPSILON) {
        // Orient the interface normal toward the viewer, then enter the
        // medium once from air. The path behind this first interface keeps a
        // medium stack, so it can leave through the back face, enter nested
        // glass, reflect internally and absorb along each medium.
        // An open mesh is a thin pane instead, as in pbr_rt_trace_path: with
        // the index and absorption of air, light goes straight on through it.
        let thin = mob.pbr_light_options.w > 0.5;
        let path_ior = select(ior, 1.0, thin);
        let face_normal = select(-normal, normal, dot(normal, view_dir) >= 0.0);
        let abbe = max(mob.pbr_transmission.w, 0.0);
        let band_setting = select(
            8.0, mob.pbr_rt_samples.z, mob.pbr_rt_samples.z >= 1.0,
        );
        let band_limit = select(
            f32(PBR_RT_MAX_SPECTRAL_SAMPLES),
            f32(PBR_RT_PREVIEW_MAX_BANDS),
            preview_quality,
        );
        let band_count = i32(clamp(band_setting, 1.0, band_limit));
        let absorption = select(max(mob.pbr_rt_samples.w, 0.0), 0.0, thin);
        let grating_spacing = max(mob.pbr_optics.x, 0.0);
        var transmitted = reflected;
        var glass_fresnel = clamp(
            pbr_fresnel_schlick(
                max(dot(face_normal, view_dir), 0.0),
                vec3f(pbr_rt_dielectric_f0(ior)),
            ).x,
            0.0,
            1.0,
        );
        if (grating_spacing > PBR_RT_EPSILON) {
            // A grating replaces the single refracted ray with one per
            // (band, order); it takes priority over Abbe dispersion.
            let max_orders = select(
                3.0, f32(PBR_RT_PREVIEW_MAX_ORDERS), preview_quality,
            );
            transmitted = pbr_rt_grating_transmitted(
                point, face_normal, view_dir, path_ior, roughness, absorption,
                grating_spacing,
                i32(clamp(mob.pbr_optics.y, 0.0, max_orders)),
                clamp(mob.pbr_optics.z, 0.0, 1.0),
                mob.pbr_optics_extra.yzw,
                band_count,
                rotation,
            );
        } else if (abbe > 0.0 && band_count > 1 && !thin) {
            // Each band refracts with its own IOR, which is what separates a
            // prism's rainbow, and is weighted by the CIE matching functions.
            let spectral = pbr_rt_spectral_transmitted(
                point, face_normal, view_dir, ior, abbe, band_count,
                roughness, absorption, rotation,
            );
            transmitted = spectral.rgb;
            glass_fresnel = clamp(spectral.a, 0.0, 1.0);
        } else {
            transmitted = pbr_rt_trace_transmitted(
                point, face_normal, view_dir, path_ior, roughness, absorption,
                rotation,
            );
        }
        if (film_reflectance >= 0.0) {
            glass_fresnel = film_reflectance;
        }
        let glass = mix(transmitted * albedo, reflected, glass_fresnel);
        color = mix(color, glass, transmission);
        // What is seen through the surface has no noise of its own
        let shared_part = transmission * glass_fresnel;
        variance = variance * (1.0 - transmission) * (1.0 - transmission)
            + shared_part * shared_part * reflected_spread;
        let clean_glass = mix(transmitted * albedo, clean_reflected, glass_fresnel);
        unshadowed = mix(unshadowed, clean_glass, transmission);
    }
    if (PBR_RT_MEASURES_NOISE) {
        pbr_rt_variance += variance;
        pbr_rt_unshadowed += unshadowed;
    }
    return color;
}
