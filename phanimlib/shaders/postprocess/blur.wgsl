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

// Taps on either side of the center. They are one texel apart, so every texel
// under the kernel gets weight: spacing them further leaves a comb of skipped
// texels, which shows up as a weave of bright and dark bands in the glow.
const BLOOM_TAPS: i32 = 8;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let dimensions = vec2f(textureDimensions(source_texture));
    let direction = normalize(params.values.xy);
    // The radius sets the Gaussian's width, not the distance between taps:
    // sigma = 0.375 * radius in texels keeps the glow as wide as it was when
    // the taps were sparse, but now every texel under the kernel is sampled.
    let sigma = max(params.values.z * 0.375, 0.0001);
    let inv_two_sigma_sq = 0.5 / (sigma * sigma);
    var color = vec4f(0.0);
    var total = 0.0;
    for (var i = -BLOOM_TAPS; i <= BLOOM_TAPS; i++) {
        let offset = f32(i);
        let weight = exp(-offset * offset * inv_two_sigma_sq);
        let uv = in.uv + direction * offset / dimensions;
        color += textureSampleLevel(source_texture, source_sampler, uv, 0.0) * weight;
        total += weight;
    }
    return color / total;
}
