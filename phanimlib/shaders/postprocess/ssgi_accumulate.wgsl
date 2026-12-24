struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)
    );
    let corner = corners[index];
    var out: VertexOutput;
    out.position = vec4f(corner, 0.0, 1.0);
    out.uv = vec2f(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    return out;
}

struct GiParams {
    a: vec4f,
    b: vec4f,
}

struct FramePrefix {
    view: mat4x4f,
    frame_rescale_factors: vec3f,
    frame_scale: f32,
    camera_position: vec3f,
    pixel_size: f32,
    light_position: vec3f,
    fovy: f32,
    time: f32,
    exposure: f32,
}

@group(0) @binding(0) var scene_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var depth_texture: texture_depth_2d;
@group(0) @binding(3) var<uniform> params: GiParams;
@group(0) @binding(4) var<uniform> frame: FramePrefix;

///// INSERT GI COMMON /////

fn hash_u32(value: u32) -> u32 {
    var x = value;
    x ^= x >> 16u;
    x *= 747796405u;
    x ^= x >> 15u;
    x *= 2891336453u;
    x ^= x >> 16u;
    return x;
}

fn random_pair(seed: u32) -> vec2f {
    // Two decorrelated streams; the halves of one hash are not independent.
    let first = hash_u32(seed);
    let second = hash_u32(first ^ 0x9e3779b9u);
    return vec2f(
        f32(first & 0xffffu) / 65536.0,
        f32(second & 0xffffu) / 65536.0,
    );
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let radius = max(params.a.x, 0.0);
    let mode = params.a.w;
    let samples = clamp(i32(round(params.b.x)), 1, 64);
    let full_dims = vec2f(textureDimensions(depth_texture));
    let full_pixel = clamp(
        vec2i(floor(in.uv * full_dims)),
        vec2i(0),
        vec2i(full_dims) - vec2i(1),
    );
    let uv = (vec2f(full_pixel) + vec2f(0.5)) / full_dims;
    let center_depth = textureLoad(depth_texture, full_pixel, 0);
    if (is_background(center_depth) || radius <= 0.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    let center = view_point(uv, center_depth);
    let normal = gi_normal(uv, center, center_depth);
    let up = select(
        vec3f(1.0, 0.0, 0.0),
        vec3f(0.0, 1.0, 0.0),
        abs(normal.y) < 0.999,
    );
    let tangent = normalize(cross(up, normal));
    let bitangent = cross(normal, tangent);
    let frame_seed = bitcast<u32>(frame.time);
    let origin = center + normal * max(radius * 0.03, 0.001);
    let step_count: i32 = 12;
    // The depth shell that counts as an occluder. The depth buffer only holds
    // the nearest surface, so a ray passing through a volume can be far behind
    // it; the shell has to be generous enough to still count the hit.
    let thickness = max(radius * frame.frame_rescale_factors.z * 0.35, 0.006);
    // One rotated low-discrepancy pattern per pixel: neighbouring pixels get
    // different directions without the variance of independent random samples.
    let pixel_seed = (u32(full_pixel.x) * 1973u)
        ^ (u32(full_pixel.y) * 9277u)
        ^ frame_seed;
    let rotation = random_pair(pixel_seed ^ 0x68e31da4u).x * 2.0 * PI;

    var indirect = vec3f(0.0);
    var occlusion = 0.0;
    var color_weights = 0.0;
    for (var sample = 0; sample < samples; sample++) {
        // Stratified cosine-weighted direction on a golden-angle spiral.
        let u = (f32(sample) + 0.5) / f32(samples);
        let cos_theta = sqrt(max(1.0 - u, 0.0));
        let sin_theta = sqrt(u);
        let phi = rotation + f32(sample) * 2.39996323;
        let dir = normalize(
            tangent * (cos(phi) * sin_theta)
            + bitangent * (sin(phi) * sin_theta)
            + normal * cos_theta
        );
        let end = origin + dir * radius;
        // Stagger the steps per sample so the discrete hit test averages out.
        let jitter = random_pair(pixel_seed ^ (u32(sample) * 0x27d4eb2fu)).x;
        var color_weight = 1.0;
        for (var step = 0; step < step_count; step++) {
            let t = (f32(step) + jitter) / f32(step_count);
            let point = mix(origin, end, t);
            let projected = project_view(point);
            if (
                projected.x < 0.0 || projected.x > 1.0
                || projected.y < 0.0 || projected.y > 1.0
            ) {
                continue;
            }
            let sample_pixel = clamp(
                vec2i(floor(projected.xy * full_dims)),
                vec2i(0),
                vec2i(full_dims) - vec2i(1),
            );
            let scene_depth = textureLoad(depth_texture, sample_pixel, 0);
            if (is_background(scene_depth)) {
                continue;
            }
            let delta = projected.z - depth_to_w(scene_depth);
            if (delta > 0.0 && delta < thickness) {
                // Smooth weight: how far into the shell the hit is, and how far
                // along the ray. Binary hits are what make the rings.
                let reach = 1.0 - 0.5 * t;
                let weight = reach;
                occlusion += weight;
                if (mode < 0.5) {
                    let hit_uv = (vec2f(sample_pixel) + vec2f(0.5)) / full_dims;
                    let hit_color = textureSampleLevel(
                        scene_texture, source_sampler, hit_uv, 0.0
                    ).rgb;
                    // What is brighter than white counts less, or the few rays that
                    // meet a small lamp would leave specks around it. Where most of
                    // them meet it, it still gives nearly all of its light.
                    let brightest = max(hit_color.r, max(hit_color.g, hit_color.b));
                    color_weight = 1.0 / max(brightest * frame.exposure, 1.0);
                    indirect += hit_color * weight * color_weight;
                }
                break;
            }
        }
        color_weights += color_weight;
    }
    let inv_samples = 1.0 / f32(samples);
    indirect /= color_weights;
    let visibility = clamp(1.0 - occlusion * inv_samples, 0.0, 1.0);
    if (any(indirect != indirect) || visibility != visibility) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }
    return vec4f(max(indirect, vec3f(0.0)), visibility);
}
