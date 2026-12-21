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

@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var depth_texture: texture_depth_2d;
@group(0) @binding(3) var<uniform> params: GiParams;
@group(0) @binding(4) var<uniform> frame: FramePrefix;

///// INSERT GI COMMON /////

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dimensions = vec2f(textureDimensions(source_texture));
    let texel = 1.0 / dimensions;
    let center_raw = depth_at(in.uv);
    if (is_background(center_raw)) {
        return textureSampleLevel(source_texture, source_sampler, in.uv, 0.0);
    }
    let center = view_point(in.uv, center_raw);
    let center_normal = gi_normal(in.uv, center, center_raw);
    let center_w = depth_to_w(center_raw);
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let offset = vec2f(f32(x), f32(y));
            let uv = clamp(
                in.uv + offset * texel, vec2f(0.0), vec2f(1.0)
            );
            let raw = depth_at(uv);
            if (is_background(raw)) {
                continue;
            }
            let point = view_point(uv, raw);
            // Weight by distance off the centre's tangent plane instead of raw
            // depth: on a curved lit surface the depth changes quickly, and a
            // depth test would reject every neighbour and leave the grain.
            let plane = abs(dot(center_normal, point - center));
            let plane_weight = exp(-plane / max(center_w * 0.01, 1e-4));
            let spatial = exp(-0.5 * dot(offset, offset));
            let weight = spatial * plane_weight;
            sum += textureSampleLevel(source_texture, source_sampler, uv, 0.0) * weight;
            total += weight;
        }
    }
    return sum / max(total, 1e-5);
}
