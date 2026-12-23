/* Final HDR display pass.

PBR pixels carry linear radiance (the HDR material variant skips the tone map in
pbr_finish), so they are exposed, ACES tone mapped and gamma encoded here. Every
other pixel is already in display space and is copied unchanged. The two entry
points are drawn with stencil states that split the frame on the PBR mask bit.
*/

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

fn display_aces_tonemap(color_in: vec3f) -> vec3f {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    let mapped = (color_in * (a * color_in + b))
        / (color_in * (c * color_in + d) + e);
    return clamp(mapped, vec3f(0.0), vec3f(1.0));
}

@fragment
fn fs_tone(in: VertexOutput) -> @location(0) vec4f {
    let source = textureSample(source_texture, source_sampler, in.uv);
    // The HDR source can carry Inf (an overflow) or NaN (an undefined earlier
    // pass). Both would make the tone map produce NaN, whose clamp result is
    // implementation defined, so sanitize before mapping: NaN becomes black,
    // Inf is bounded to a value the fitted curve handles.
    var rgb = source.rgb;
    if (any(rgb != rgb)) {
        rgb = vec3f(0.0);
    }
    var exposed = max(rgb, vec3f(0.0)) * params.values.x;
    exposed = min(exposed, vec3f(60000.0));
    let mapped = display_aces_tonemap(exposed);
    let encoded = pow(mapped, vec3f(1.0 / 2.2));
    return vec4f(encoded, source.a);
}

@fragment
fn fs_passthrough(in: VertexOutput) -> @location(0) vec4f {
    return textureSample(source_texture, source_sampler, in.uv);
}
