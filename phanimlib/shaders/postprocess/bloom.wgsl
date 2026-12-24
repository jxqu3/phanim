/* The glow around bright light, on linear light before the tone curve.

    fs_bright     what is brighter than the threshold, at the size of the first level
    fs_down       one level to the next, half as large
    fs_up         one level blended into the one above it, which is weighted
    fs_composite  the first level added to the scene

Every level is blurred a little on the way down and up, so the smallest ones give the
widest glow. How much each counts comes from the radius, see BloomLevels in postprocess.rs.
*/
#INSERT color_space.wgsl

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
    threshold: f32,
    intensity: f32,
    // How many pixels wide a texel of the first level is
    scale: f32,
    unused: f32,
}
// The scene for fs_bright, a level for the others
@group(0) @binding(0) var source_texture: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var scene_texture: texture_2d<f32>;

// The glow at an intensity of 1, as a share of the light. Chosen so that the intensities
// from when bloom worked on display colors still look about the same.
const GLOW_STRENGTH: f32 = 0.15;
// Light above the threshold from which a pixel counts less against darker ones next to it, for
// glints that MSAA does not smooth and that would flash. A lower limit makes small lamps
// flicker instead: their light is spread over a changing number of pixels as they move.
const LONE_PIXEL_LIGHT: f32 = 16.0;

/* The part of a color above the threshold. The brightest channel decides rather than
luminance: a saturated red or blue is as bright as white to the eye of the glow, but
carries little luminance, and would otherwise not bloom at all. */
fn above_threshold(color: vec3f) -> vec3f {
    let threshold = params.threshold;
    let knee = max(threshold * 0.25, 0.02);
    let brightness = max(color.r, max(color.g, color.b));
    let soft_clamped = clamp(brightness - threshold + knee, 0.0, 2.0 * knee);
    let soft = soft_clamped * soft_clamped / (4.0 * knee);
    return color * max(brightness - threshold, soft) / max(brightness, 0.00001);
}

/* A tent over every pixel within one texel of the target, so nothing is skipped at any
scale and light keeps its amount wherever it is. */
@fragment
fn fs_bright(in: VertexOutput) -> @location(0) vec4f {
    let last = vec2i(textureDimensions(source_texture)) - 1;
    let center = in.uv * vec2f(last + 1);
    let scale = params.scale;
    let first = vec2i(floor(center - scale + 0.5));
    let count = 2 * i32(scale);
    var sum = vec3f(0.0);
    var total = 0.0;
    for (var y = 0; y < count; y++) {
        for (var x = 0; x < count; x++) {
            let pixel = first + vec2i(x, y);
            let tent = max(scale - abs(vec2f(pixel) + 0.5 - center), vec2f(0.0));
            let texel = textureLoad(source_texture, clamp(pixel, vec2i(0), last), 0);
            // An effect before this one may have left anything here
            let light = above_threshold(bounded_light(texel).rgb);
            let brightness = max(light.r, max(light.g, light.b));
            let weight = tent.x * tent.y / (1.0 + brightness / LONE_PIXEL_LIGHT);
            sum += light * weight;
            total += weight;
        }
    }
    return vec4f(sum / max(total, 1e-6), 1.0);
}

/* Four samples of the texture, moved diagonally by so many of its texels. */
fn four_samples(uv: vec2f, offset: f32) -> vec3f {
    let step = offset / vec2f(textureDimensions(source_texture));
    return 0.25 * (
        textureSampleLevel(source_texture, source_sampler, uv - step, 0.0).rgb
        + textureSampleLevel(source_texture, source_sampler, uv + step, 0.0).rgb
        + textureSampleLevel(source_texture, source_sampler, uv + vec2f(step.x, -step.y), 0.0).rgb
        + textureSampleLevel(source_texture, source_sampler, uv + vec2f(-step.x, step.y), 0.0).rgb
    );
}

// Weights of 1, 3, 3, 1 along each axis: a texel gives as much light at every position.
@fragment
fn fs_down(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(four_samples(in.uv, 0.75), 1.0);
}

// Smoother than a single sample, whose texels would show as squares.
@fragment
fn fs_up(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(four_samples(in.uv, 0.5), 1.0);
}

@fragment
fn fs_composite(in: VertexOutput) -> @location(0) vec4f {
    let scene = textureLoad(scene_texture, vec2i(in.position.xy), 0);
    let glow = max(four_samples(in.uv, 0.5) * params.intensity * GLOW_STRENGTH, vec3f(0.0));
    // On a transparent background the glow needs alpha, or it would vanish on export. What
    // shows the export blends display colors, so its alpha is the glow as a display shows it,
    // and over black it looks as in an opaque frame, which this leaves alone.
    let brightness = min(max(glow.r, max(glow.g, glow.b)), 1.0);
    let cover = linear_to_srgb(vec3f(brightness)).x;
    let uncovered = glow * cover / max(brightness, 1e-6);
    return bounded_light(vec4f(
        scene.rgb + mix(uncovered, glow, scene.a),
        mix(cover, 1.0, scene.a),
    ));
}
