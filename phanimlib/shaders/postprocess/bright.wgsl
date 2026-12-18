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

struct Params { values: vec4f, }
@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let texel = 1.0 / vec2f(textureDimensions(source_texture));
    let color = (
        textureSample(source_texture, source_sampler, in.uv + texel * vec2f(-1.0, -1.0))
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(0.0, -1.0)) * 2.0
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(1.0, -1.0))
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(-1.0, 0.0)) * 2.0
        + textureSample(source_texture, source_sampler, in.uv) * 4.0
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(1.0, 0.0)) * 2.0
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(-1.0, 1.0))
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(0.0, 1.0)) * 2.0
        + textureSample(source_texture, source_sampler, in.uv + texel * vec2f(1.0, 1.0))
    ) / 16.0;
    let luminance = dot(color.rgb, vec3f(0.2126, 0.7152, 0.0722));
    let threshold = params.values.x;
    let knee = max(threshold * 0.25, 0.02);
    let soft_clamped = clamp(luminance - threshold + knee, 0.0, 2.0 * knee);
    let soft_bloom = soft_clamped * soft_clamped / (4.0 * knee + 0.00001);
    let contribution = max(luminance - threshold, soft_bloom);
    let amount = contribution / max(luminance, 0.00001);
    return vec4f(color.rgb * amount, 1.0);
}
