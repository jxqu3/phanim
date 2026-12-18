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
@group(0) @binding(0) var scene_texture: texture_2d<f32>;
@group(0) @binding(1) var bloom_texture: texture_2d<f32>;
@group(0) @binding(2) var source_sampler: sampler;
@group(0) @binding(3) var<uniform> params: Params;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dimensions = vec2f(textureDimensions(bloom_texture));
    let delta = params.values.y * 0.25 / dimensions.y;
    var glow = textureSample(bloom_texture, source_sampler, in.uv) * 0.26601;
    glow += textureSample(bloom_texture, source_sampler, in.uv + vec2f(0.0, delta)) * 0.21301;
    glow += textureSample(bloom_texture, source_sampler, in.uv - vec2f(0.0, delta)) * 0.21301;
    glow += textureSample(bloom_texture, source_sampler, in.uv + vec2f(0.0, 2.0 * delta)) * 0.10936;
    glow += textureSample(bloom_texture, source_sampler, in.uv - vec2f(0.0, 2.0 * delta)) * 0.10936;
    glow += textureSample(bloom_texture, source_sampler, in.uv + vec2f(0.0, 3.0 * delta)) * 0.03600;
    glow += textureSample(bloom_texture, source_sampler, in.uv - vec2f(0.0, 3.0 * delta)) * 0.03600;
    glow += textureSample(bloom_texture, source_sampler, in.uv + vec2f(0.0, 4.0 * delta)) * 0.00888;
    glow += textureSample(bloom_texture, source_sampler, in.uv - vec2f(0.0, 4.0 * delta)) * 0.00888;
    let base = textureSample(scene_texture, source_sampler, in.uv);
    let bloom = glow.rgb * params.values.x * (vec3f(1.0) - base.rgb);
    return vec4f(base.rgb + bloom, base.a);
}
