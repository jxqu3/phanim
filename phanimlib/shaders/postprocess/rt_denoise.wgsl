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
}

@group(0) @binding(0) var scene_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var depth_texture: texture_depth_2d;
@group(0) @binding(3) var<uniform> params: GiParams;
@group(0) @binding(4) var<uniform> frame: FramePrefix;

///// INSERT GI COMMON /////

// One iteration of a deterministic edge-aware bilateral filter over the
// ray-traced PBR pixels. The renderer chains several iterations into ping-pong
// targets: each iteration sees the denoised result of the previous one, so the
// color edge stop rejects isolated noise less often and coherent texture and
// shadow edges stay sharp without a wide blur kernel.
//
// params.a = (strength, color_sigma, spatial_sigma, color_floor)
// params.b = (radius in texels, 0, 0, 0)
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dims = vec2i(textureDimensions(depth_texture));
    let last = dims - vec2i(1);
    let center_px = clamp(vec2i(floor(in.uv * vec2f(dims))), vec2i(0), last);
    let uv = (vec2f(center_px) + vec2f(0.5)) / vec2f(dims);
    let center_color = textureLoad(scene_texture, center_px, 0);
    let strength = clamp(params.a.x, 0.0, 1.0);
    let center_depth = textureLoad(depth_texture, center_px, 0);
    if (strength <= 0.0 || is_background(center_depth)) {
        return center_color;
    }

    let color_sigma = max(params.a.y, 1e-3);
    let spatial_sigma = max(params.a.z, 0.1);
    let color_floor = clamp(params.a.w, 0.0, 1.0);
    let radius = i32(clamp(params.b.x, 1.0, 4.0));
    let center = view_point(uv, center_depth);
    let center_normal = gi_normal(uv, center, center_depth);
    let center_w = depth_to_w(center_depth);
    // Tolerances follow the pixel footprint so the filter keeps the same
    // behaviour at every resolution and distance.
    let footprint = max(frame.pixel_size * center_w, 1e-4);
    let inv_plane = 1.0 / max(footprint, center_w * 0.01);
    let inv_depth = 1.0 / max(footprint * 2.0, center_w * 0.04);
    let inv_spatial = 0.5 / (spatial_sigma * spatial_sigma);
    let inv_color = 0.5 / (color_sigma * color_sigma);

    var sum = center_color.rgb;
    var total = 1.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            if (x == 0 && y == 0) {
                continue;
            }
            let offset = vec2i(x, y);
            let sample_px = clamp(center_px + offset, vec2i(0), last);
            let sample_depth = textureLoad(depth_texture, sample_px, 0);
            if (is_background(sample_depth)) {
                continue;
            }
            let sample_uv = (vec2f(sample_px) + vec2f(0.5)) / vec2f(dims);
            let sample_point = view_point(sample_uv, sample_depth);
            let plane = abs(dot(center_normal, sample_point - center));
            let sample_w = depth_to_w(sample_depth);
            let guide = exp(
                -f32(x * x + y * y) * inv_spatial
                - plane * inv_plane
                - abs(sample_w - center_w) * inv_depth
            );
            let sample_color = textureLoad(scene_texture, sample_px, 0);
            let delta = sample_color.rgb - center_color.rgb;
            let color_weight = color_floor
                + (1.0 - color_floor) * exp(-dot(delta, delta) * inv_color);
            let weight = guide * color_weight;
            sum += sample_color.rgb * weight;
            total += weight;
        }
    }
    // Bound only for safety: in LDR the values are already in [0, 1], but in
    // HDR they are linear radiance and clamping to 1 would crush every
    // highlight, so use a ceiling far above any display value instead.
    let filtered = clamp(sum / max(total, 1e-5), vec3f(0.0), vec3f(60000.0));
    return vec4f(mix(center_color.rgb, filtered, strength), center_color.a);
}
