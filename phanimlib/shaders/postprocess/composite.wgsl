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

// See blur.wgsl: one texel apart, so the glow has no comb of skipped texels.
const BLOOM_TAPS: i32 = 8;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    // The bloom texture is the half-size one, so one step is one of its texels.
    let dimensions = vec2f(textureDimensions(bloom_texture));
    let sigma = max(params.values.y * 0.375, 0.0001);
    let inv_two_sigma_sq = 0.5 / (sigma * sigma);
    var glow = vec3f(0.0);
    var total = 0.0;
    for (var i = -BLOOM_TAPS; i <= BLOOM_TAPS; i++) {
        let offset = f32(i);
        let weight = exp(-offset * offset * inv_two_sigma_sq);
        let uv = in.uv + vec2f(0.0, offset / dimensions.y);
        glow += textureSampleLevel(bloom_texture, source_sampler, uv, 0.0).rgb * weight;
        total += weight;
    }
    glow /= total;
    let base = textureSample(scene_texture, source_sampler, in.uv);
    // Bloom only fills in headroom below white. In HDR mode base is linear
    // radiance and can exceed 1, where (1 - base) would go negative and pull
    // light out of the brightest highlights (showing as black/blue dots).
    let headroom = max(vec3f(1.0) - base.rgb, vec3f(0.0));
    let bloom = glow * params.values.x * headroom;
    return vec4f(base.rgb + bloom, base.a);
}
