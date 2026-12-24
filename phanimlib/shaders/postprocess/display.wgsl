/* From light to what a display shows, for the whole frame at once: 2D, text and PBR
surfaces blend as light, fixed in frame or not, and a pixel that holds several of them
gets one curve.

fs_curve returns linear display color, and the sRGB view it is drawn through encodes it.
*/
#INSERT color_space.wgsl
#INSERT tonemap.wgsl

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

struct Params {
    exposure: f32,
    tone_mapping: f32,
    // 1 if the background lets something through
    transparent: f32,
    unused: f32,
}
@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;

// Blending leaves colors multiplied by alpha. This undoes it.
fn straight(color: vec4f) -> vec3f {
    return color.rgb / max(color.a, 1e-5);
}

@fragment
fn fs_curve(in: VertexOutput) -> @location(0) vec4f {
    // An effect before this one may have left anything here
    let source = bounded_light(textureLoad(source_texture, vec2i(in.position.xy), 0));
    let transparent = params.transparent > 0.5;
    var light = source.rgb;
    if (transparent) {
        light = straight(source);
    }
    light = min(light * params.exposure, vec3f(MAX_LIGHT));
    var mapped = pbr_tonemap(light, i32(params.tone_mapping));
    if (transparent) {
        mapped *= source.a;
    }
    return vec4f(mapped, source.a);
}

/* A transparent picture stays half-float and multiplied by alpha until here, since dividing
8-bit colors by a small alpha would show steps. */
@fragment
fn fs_straight(in: VertexOutput) -> @location(0) vec4f {
    let color = textureLoad(source_texture, vec2i(in.position.xy), 0);
    return vec4f(linear_to_srgb(clamp(straight(color), vec3f(0.0), vec3f(1.0))), color.a);
}
