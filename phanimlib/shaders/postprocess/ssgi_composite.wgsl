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

@group(0) @binding(0) var scene_texture: texture_2d<f32>;
@group(0) @binding(1) var gi_texture: texture_2d<f32>;
@group(0) @binding(2) var source_sampler: sampler;
@group(0) @binding(3) var<uniform> params: GiParams;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let base = textureSampleLevel(scene_texture, source_sampler, in.uv, 0.0);
    let gi = textureSampleLevel(gi_texture, source_sampler, in.uv, 0.0);
    let intensity = max(params.a.y, 0.0);
    let mode = params.a.w;
    let visibility = clamp(gi.a, 0.0, 1.0);
    var color = base.rgb;
    if (mode < 0.5) {
        let ao_intensity = clamp(params.a.z, 0.0, 1.0);
        let brightest = max(base.r, max(base.g, base.b));
        let albedo = base.rgb / max(brightest, 1e-3);
        let darkened = base.rgb * mix(1.0, visibility, ao_intensity);
        color = darkened + albedo * max(gi.rgb, vec3f(0.0)) * intensity;
    } else {
        color = base.rgb * mix(1.0, visibility, clamp(intensity, 0.0, 1.0));
    }
    if (any(color != color)) {
        color = base.rgb;
    }
    return vec4f(max(color, vec3f(0.0)), base.a);
}
