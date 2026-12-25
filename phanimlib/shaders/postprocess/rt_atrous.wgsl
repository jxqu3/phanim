struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    // The à-trous level, passed as the instance index of the draw. For
    // fs_variance, 1 if source_texture is an average of frames.
    @location(1) @interpolate(flat) level: u32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) index: u32,
    @builtin(instance_index) level: u32,
) -> VertexOutput {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)
    );
    let corner = corners[index];
    var out: VertexOutput;
    out.position = vec4f(corner, 0.0, 1.0);
    out.uv = vec2f(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    out.level = level;
    return out;
}

struct AtrousParams {
    strength: f32,
    // Differences up to about this many noise deviations are averaged.
    noise_sigma: f32,
    firefly_clamp: f32,
    unused: f32,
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
    exposure: f32,
}

// The input of this step: the PBR mask, the source, or the previous step.
@group(0) @binding(0) var input_texture: texture_2d<f32>;
@group(0) @binding(1) var source_texture: texture_2d<f32>;
// xyz = view-space normal, w = PBR coverage of the pixel.
@group(0) @binding(2) var guide_texture: texture_2d<f32>;
@group(0) @binding(3) var depth_texture: texture_depth_2d;
@group(0) @binding(4) var<uniform> params: AtrousParams;
@group(0) @binding(5) var<uniform> frame: FramePrefix;
// The variance of this frame's colors as the ray tracing shader measured it.
@group(0) @binding(6) var noise_texture: texture_2d<f32>;
// This frame's colors with nothing in the way of the lights.
@group(0) @binding(7) var unshadowed_texture: texture_2d<f32>;

///// INSERT GI COMMON /////
#INSERT color_space.wgsl

/*
Variance-guided à-trous denoiser for ray-traced PBR pixels. It filters the light of
a pixel divided by its unshadowed color, so that texture stays sharp where light and
shadow are noisy. What counts as noise is decided on compared_light, and pbr_rt.wgsl
measures the noise on the same scale. The steps are

    fs_mask      1 where the stencil marks a PBR pixel
    fs_guide     view-space normals and the mask
    fs_firefly   limit bright outliers to the range of their neighbors; divides
                 the light by the unshadowed color
    fs_detail    squared high-frequency response, a raw estimate of the noise
    fs_variance  that estimate averaged over the surface, and the measured noise
                 if it is smaller
    fs_atrous    one 5x5 level, repeated with steps of 1, 2, 4, ... pixels
    fs_composite undo that division, blend into the source by mask and strength

In a live preview rt_accumulate.wgsl averages frames after fs_firefly.

Between fs_detail and fs_composite, alpha holds the noise variance of compared_light
summed over the color channels. It is negative for pixels next to another surface.
*/

const NORMAL_POWER: f32 = 32.0;
// Keeps noise-free gradients filterable: about half a display step of compared_light.
const COLOR_EPSILON: f32 = 0.002;
const FIREFLY_DEVIATIONS: f32 = 4.0;
const LUMINANCE: vec3f = vec3f(0.2126, 0.7152, 0.0722);
const COLOR_LIMIT: f32 = 60000.0;
// Added to what light is divided by. About three steps above black on a display:
// more leaves texture in what is filtered, less only magnifies rounding.
const DARKEST: f32 = 0.0003;

struct Surface {
    point: vec3f,
    normal: vec3f,
    inv_plane: f32,
    valid: bool,
}

fn pixel_of(uv: vec2f) -> vec2i {
    let dims = vec2i(textureDimensions(depth_texture));
    return clamp(vec2i(floor(uv * vec2f(dims))), vec2i(0), dims - vec2i(1));
}

fn pixel_uv(pixel: vec2i) -> vec2f {
    return (vec2f(pixel) + vec2f(0.5)) / vec2f(textureDimensions(depth_texture));
}

fn inside(pixel: vec2i) -> bool {
    let dims = vec2i(textureDimensions(depth_texture));
    return all(pixel >= vec2i(0)) && all(pixel < dims);
}

fn surface_at(pixel: vec2i) -> Surface {
    var surface: Surface;
    let depth = textureLoad(depth_texture, pixel, 0);
    let guide = textureLoad(guide_texture, pixel, 0);
    surface.valid = guide.w > 0.0 && !is_background(depth);
    if (surface.valid) {
        let w = depth_to_w(depth);
        surface.point = view_point(pixel_uv(pixel), depth);
        surface.normal = guide.xyz;
        // Follow the pixel footprint, so resolution and distance do not matter.
        let footprint = max(frame.pixel_size * w, 1e-4);
        surface.inv_plane = 1.0 / max(footprint, w * 0.005);
    }
    return surface;
}

// How far `pixel` belongs to the surface around the center, 0 to 1.
fn surface_weight(center: Surface, pixel: vec2i, spread: f32) -> f32 {
    if (!inside(pixel)) {
        return 0.0;
    }
    let guide = textureLoad(guide_texture, pixel, 0);
    let depth = textureLoad(depth_texture, pixel, 0);
    if (guide.w <= 0.0 || is_background(depth)) {
        return 0.0;
    }
    let point = view_point(pixel_uv(pixel), depth);
    let plane = abs(dot(center.normal, point - center.point));
    let facing = max(dot(center.normal, guide.xyz), 0.0);
    return guide.w
        * pow(facing, NORMAL_POWER)
        * exp(-plane * center.inv_plane / spread);
}

/* Light on the scale that differences are judged on. */
fn compared(light: vec3f) -> vec3f {
    return compared_light(light * frame.exposure);
}

/* What the light of a pixel is divided by while it is filtered, which leaves its
shadows and takes out its texture. */
fn texture_at(pixel: vec2i) -> vec3f {
    return textureLoad(unshadowed_texture, pixel, 0).rgb + DARKEST;
}

@fragment
fn fs_mask() -> @location(0) vec4f {
    return vec4f(1.0);
}

@fragment
fn fs_guide(in: VertexOutput) -> @location(0) vec4f {
    let center = pixel_of(in.uv);
    let mask = textureLoad(input_texture, center, 0).r;
    let depth = textureLoad(depth_texture, center, 0);
    if (mask <= 0.0 || is_background(depth)) {
        return vec4f(0.0);
    }
    // Smoothing these normals was slower and no closer to a reference.
    let uv = pixel_uv(center);
    return vec4f(gi_normal(uv, view_point(uv, depth), depth), mask);
}

fn shade_of(light: vec3f, pixel: vec2i) -> vec4f {
    return vec4f(min(light / texture_at(pixel), vec3f(COLOR_LIMIT)), 0.0);
}

fn unshadowed_luminance(pixel: vec2i) -> f32 {
    return dot(texture_at(pixel), LUMINANCE);
}

@fragment
fn fs_firefly(in: VertexOutput) -> @location(0) vec4f {
    let center = pixel_of(in.uv);
    let color = textureLoad(input_texture, center, 0).rgb;
    let surface = surface_at(center);
    if (!surface.valid || params.firefly_clamp <= 0.0) {
        return shade_of(color, center);
    }
    let unshadowed = unshadowed_luminance(center);
    // Limit outliers only: cutting every local maximum would darken the image.
    // The second brightest neighbor keeps lines one pixel wide.
    // x = light, y = the same as compared_light, which tells what stands out
    var first = vec2f(0.0);
    var second = vec2f(0.0);
    var sum = vec2f(0.0);
    var squares = vec2f(0.0);
    var count = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let pixel = center + vec2i(x, y);
            if ((x == 0 && y == 0) || surface_weight(surface, pixel, 1.0) < 0.1) {
                continue;
            }
            // As bright as it would be with the texture of the center
            let light = dot(textureLoad(input_texture, pixel, 0).rgb, LUMINANCE)
                * unshadowed / unshadowed_luminance(pixel);
            let value = vec2f(light, compared(vec3f(light)).x);
            second = max(second, min(first, value));
            first = max(first, value);
            sum += value;
            squares += value * value;
            count += 1.0;
        }
    }
    if (count < 3.0) {
        return shade_of(color, center);
    }
    let mean = sum / count;
    let deviation = sqrt(max(squares / count - mean * mean, vec2f(0.0)));
    let limit = max(second, mean + FIREFLY_DEVIATIONS * deviation);
    let luminance = dot(color, LUMINANCE);
    let excess = compared(vec3f(luminance)).x - limit.y - COLOR_EPSILON;
    if (excess <= 0.0 || luminance <= limit.x) {
        return shade_of(color, center);
    }
    // What the pixel's own noise cannot explain is a highlight or texture
    let noise = sqrt(textureLoad(noise_texture, center, 0).r);
    let explained = min(FIREFLY_DEVIATIONS * noise / excess, 1.0);
    return shade_of(color * mix(1.0, limit.x / luminance, explained), center);
}

// The kernel is a second difference along both axes: it ignores gradients and
// edges along an axis, and white noise of variance v gives v on average.
@fragment
fn fs_detail(in: VertexOutput) -> @location(0) vec4f {
    let center = pixel_of(in.uv);
    let shade = textureLoad(input_texture, center, 0).rgb;
    let surface = surface_at(center);
    if (!surface.valid) {
        return vec4f(shade, -1.0);
    }
    var response = vec3f(0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let pixel = center + vec2i(x, y);
            if (surface_weight(surface, pixel, 1.0) < 0.1) {
                return vec4f(shade, -1.0);
            }
            let weight = f32((2 - 3 * abs(x)) * (2 - 3 * abs(y)));
            let light = textureLoad(input_texture, pixel, 0).rgb * texture_at(pixel);
            response += weight * compared(light);
        }
    }
    response /= 6.0;
    return vec4f(shade, dot(response, response));
}

@fragment
fn fs_variance(in: VertexOutput) -> @location(0) vec4f {
    let center = pixel_of(in.uv);
    let shade = textureLoad(input_texture, center, 0).rgb;
    let surface = surface_at(center);
    if (!surface.valid) {
        return vec4f(shade, 0.0);
    }
    // The estimate takes fine texture for noise, so it only serves as a limit where
    // too few samples were traced to measure any.
    var sum = 0.0;
    var total = 0.0;
    var measured = 0.0;
    var weights = 0.0;
    for (var y = -2; y <= 2; y += 2) {
        for (var x = -2; x <= 2; x += 2) {
            let pixel = center + vec2i(x, y);
            let weight = surface_weight(surface, pixel, 2.0);
            if (weight <= 0.0) {
                continue;
            }
            let variance = textureLoad(input_texture, pixel, 0).a;
            if (variance >= 0.0) {
                sum += weight * variance;
                total += weight;
            }
            var frames = 1.0;
            if (in.level == 1u) {
                frames = max(textureLoad(source_texture, pixel, 0).a, 1.0);
            }
            measured += weight * textureLoad(noise_texture, pixel, 0).r / frames;
            weights += weight;
        }
    }
    let noise = measured / max(weights, 1e-4);
    let variance = select(noise, min(noise, sum / max(total, 1e-4)), total > 0.0);
    // Keep the mark that fs_detail leaves next to another surface
    let beside_edge = textureLoad(input_texture, center, 0).a < 0.0;
    return vec4f(shade, select(variance, -variance, beside_edge));
}

@fragment
fn fs_atrous(in: VertexOutput) -> @location(0) vec4f {
    let center = pixel_of(in.uv);
    let value = textureLoad(input_texture, center, 0);
    let surface = surface_at(center);
    if (!surface.valid) {
        return value;
    }
    let unshadowed = texture_at(center);
    let light = value.rgb * unshadowed;
    let color = compared(light);
    // An antialiased edge has some of the other surface in its unshadowed color,
    // which may be in shadow, so there neighbors keep their own texture.
    let beside_edge = value.a < 0.0;
    let step = 1i << in.level;
    let sigma = params.noise_sigma;
    let center_variance = abs(value.a);
    let inv_color = 0.5 / (sigma * sigma * center_variance + COLOR_EPSILON * COLOR_EPSILON);
    var taps = array<f32, 3>(0.375, 0.25, 0.0625);

    let center_weight = taps[0] * taps[0];
    var sum = light * center_weight;
    var variance = center_variance * center_weight * center_weight;
    var total = center_weight;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            if (x == 0 && y == 0) {
                continue;
            }
            let pixel = center + vec2i(x, y) * step;
            let guide = surface_weight(surface, pixel, f32(step));
            if (guide <= 0.0) {
                continue;
            }
            let near = textureLoad(input_texture, pixel, 0);
            var near_light = near.rgb * unshadowed;
            if (beside_edge) {
                near_light = near.rgb * texture_at(pixel);
            }
            let delta = compared(near_light) - color;
            let weight = taps[abs(x)] * taps[abs(y)] * guide
                * exp(-dot(delta, delta) * inv_color);
            sum += near_light * weight;
            variance += abs(near.a) * weight * weight;
            total += weight;
        }
    }
    variance /= total * total;
    return vec4f(
        clamp(sum / (total * unshadowed), vec3f(0.0), vec3f(COLOR_LIMIT)),
        select(variance, -variance, beside_edge),
    );
}

@fragment
fn fs_composite(in: VertexOutput) -> @location(0) vec4f {
    let pixel = pixel_of(in.uv);
    let source = textureLoad(source_texture, pixel, 0);
    let mask = textureLoad(guide_texture, pixel, 0).w;
    let shade = textureLoad(input_texture, pixel, 0).rgb;
    let filtered = shade * texture_at(pixel);
    return vec4f(mix(source.rgb, filtered, mask * params.strength), source.a);
}
