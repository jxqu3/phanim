/*
Averages ray-traced preview frames: it finds where each pixel's surface was in the
frame before, and blends this frame into the average kept there. It runs inside the
à-trous denoiser, after its firefly clamp, see crates/phanim-render/src/rt_atrous.rs.

A pixel starts over where its surface was hidden, off the screen or has no known
velocity. Elsewhere the average is first corrected by what changed around the pixel,
so a shadow or a light that moves does not leave a trail.
*/

// The frame before left an average to use. temporal.rs reads both values.
const HAS_AVERAGE: u32 = 1u;
// Colors are tone mapped and gamma encoded, rather than linear light.
const DISPLAY_COLORS: u32 = 2u;

struct VertexOutput {
    @builtin(position) position: vec4f,
    // A sum of the values above, passed as the instance index
    @location(0) @interpolate(flat) flags: u32,
}

@vertex
fn vs_main(
    @builtin(vertex_index) index: u32,
    @builtin(instance_index) flags: u32,
) -> VertexOutput {
    var corners = array<vec2f, 3>(
        vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0)
    );
    var out: VertexOutput;
    out.position = vec4f(corners[index], 0.0, 1.0);
    out.flags = flags;
    return out;
}

@group(0) @binding(0) var current_texture: texture_2d<f32>;
// w = PBR coverage of the pixel, see rt_atrous.wgsl
@group(0) @binding(1) var guide_texture: texture_2d<f32>;
// These three are described in temporal_surface.wgsl
@group(0) @binding(2) var velocity_texture: texture_2d<f32>;
@group(0) @binding(3) var surface_texture: texture_2d<f32>;
@group(0) @binding(4) var previous_surface_texture: texture_2d<f32>;
// rgb = the average, a = how many frames are in it, 0 for none
@group(0) @binding(5) var previous_texture: texture_2d<f32>;

// Older frames fade out beyond this many, so the average keeps up with changes. A
// surface that moves on the screen changes more: highlights slide over it.
const MAX_FRAMES: f32 = 16.0;
const MAX_MOVING_FRAMES: f32 = 8.0;
// Movement in uv below this is rounding.
const STILL: f32 = 1e-5;
// The area around a pixel that is searched for changes.
const AREA_RADIUS: i32 = 2;
// How far apart the area's old and new means may be, in deviations of a mean.
const LAG_DEVIATIONS: f32 = 0.7;
// How far from the area's mean the average may be, in deviations of a pixel.
const CLIP_DEVIATIONS: f32 = 2.0;
// About half a display step, so flat colors do not clip the average to one frame.
const MARGIN: f32 = 0.002;
// Pixels with less PBR coverage than this hold something else too, like text.
const FULL_COVERAGE: f32 = 0.99;

// Above VELOCITY_REFLECTS in temporal_surface.wgsl, and below VELOCITY_KNOWN.
const VELOCITY_AVERAGES: f32 = 0.75;

fn inside(pixel: vec2i) -> bool {
    return all(pixel >= vec2i(0)) && all(pixel < vec2i(textureDimensions(current_texture)));
}

/* Noise has to be averaged as light: the mean of two display colors is darker than
what the mean of their light looks like. This is close to the inverse of the tone
map, which is all it takes, since from_light undoes it exactly. */
fn to_light(color: vec3f, flags: u32) -> vec3f {
    if ((flags & DISPLAY_COLORS) == 0u) {
        return color;
    }
    let mapped = pow(clamp(color, vec3f(0.0), vec3f(1.0)), vec3f(2.2));
    return mapped / (1.25 - mapped);
}

fn from_light(light: vec3f, flags: u32) -> vec3f {
    if ((flags & DISPLAY_COLORS) == 0u) {
        return light;
    }
    return pow(1.25 * light / (1.0 + light), vec3f(1.0 / 2.2));
}

fn covered(pixel: vec2i) -> bool {
    return textureLoad(guide_texture, pixel, 0).w > FULL_COVERAGE;
}

// How much clip w changes from one pixel to the next on this surface.
fn depth_slope(pixel: vec2i, w: f32) -> f32 {
    var slope = vec2f(0.0);
    for (var axis = 0; axis < 2; axis++) {
        let step = select(vec2i(0, 1), vec2i(1, 0), axis == 0);
        var least = 1e9;
        for (var side = -1; side <= 1; side += 2) {
            let near = pixel + side * step;
            if (inside(near)) {
                let near_w = textureLoad(surface_texture, near, 0).w;
                if (near_w > 0.0) {
                    least = min(least, abs(near_w - w));
                }
            }
        }
        slope[axis] = select(least, 0.0, least > 1e8);
    }
    return slope.x + slope.y;
}

fn depth_tolerance(pixel: vec2i, w: f32) -> f32 {
    return 0.01 * w + 2.0 * depth_slope(pixel, w);
}

// Whether another surface starts next to `pixel`, whose color then holds both.
fn at_edge(pixel: vec2i) -> bool {
    let surface = textureLoad(surface_texture, pixel, 0);
    let tolerance = depth_tolerance(pixel, surface.w);
    var steps = array<vec2i, 4>(
        vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
    );
    for (var i = 0; i < 4; i++) {
        let near = pixel + steps[i];
        if (inside(near)) {
            let other = textureLoad(surface_texture, near, 0);
            if (other.w <= 0.0 || abs(other.w - surface.w) > tolerance
                || dot(other.xyz, surface.xyz) < 0.9) {
                return true;
            }
        }
    }
    return false;
}

// The average at `pixel` of the frame before, with 0 frames if it is of another surface.
fn previous_at(pixel: vec2i, normal: vec3f, w: f32, tolerance: f32) -> vec4f {
    if (!inside(pixel)) {
        return vec4f(0.0);
    }
    let surface = textureLoad(previous_surface_texture, pixel, 0);
    if (surface.w <= 0.0 || abs(surface.w - w) > tolerance
        || dot(surface.xyz, normal) < 0.9) {
        return vec4f(0.0);
    }
    return textureLoad(previous_texture, pixel, 0);
}

// Catmull-Rom weights of the four pixels around a position.
fn cubic_weights(t: f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return 0.5 * vec4f(
        -t3 + 2.0 * t2 - t,
        3.0 * t3 - 5.0 * t2 + 2.0,
        -3.0 * t3 + 4.0 * t2 + t,
        t3 - t2,
    );
}

// The average the surface at `pixel` had in the frame before.
fn reproject(pixel: vec2i, velocity: vec4f) -> vec4f {
    if (velocity.w < VELOCITY_AVERAGES) {
        return vec4f(0.0);
    }
    let surface = textureLoad(surface_texture, pixel, 0);
    let tolerance = depth_tolerance(pixel, surface.w);
    if (all(abs(velocity.xy) < vec2f(STILL))) {
        return previous_at(pixel, surface.xyz, velocity.z, tolerance);
    }
    // How much of an edge pixel each surface covers changes as they move
    if (at_edge(pixel)) {
        return vec4f(0.0);
    }
    let moved = velocity.xy * vec2f(textureDimensions(current_texture));
    let position = vec2f(pixel) - moved;
    let base = vec2i(floor(position));
    let offset = fract(position);

    // Bilinear blurs a little every frame, which adds up. Use it only where some
    // of the 16 pixels a sharper filter needs belong to something else.
    let x_weights = cubic_weights(offset.x);
    let y_weights = cubic_weights(offset.y);
    var sharp = vec3f(0.0);
    var all_known = true;
    var sum = vec4f(0.0);
    var total = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let value = previous_at(
                base + vec2i(x - 1, y - 1), surface.xyz, velocity.z, tolerance,
            );
            if (value.a <= 0.0) {
                all_known = false;
                continue;
            }
            sharp += value.rgb * x_weights[x] * y_weights[y];
            if ((x == 1 || x == 2) && (y == 1 || y == 2)) {
                let weight = abs(f32(2 - x) - offset.x) * abs(f32(2 - y) - offset.y);
                sum += value * weight;
                total += weight;
            }
        }
    }
    if (total < 0.05) {
        return vec4f(0.0);
    }
    let average = sum / total;
    return vec4f(select(average.rgb, max(sharp, vec3f(0.0)), all_known), average.a);
}

fn largest(value: vec3f) -> f32 {
    return max(value.r, max(value.g, value.b));
}

@fragment
fn fs_accumulate(in: VertexOutput) -> @location(0) vec4f {
    let pixel = vec2i(in.position.xy);
    let color = textureLoad(current_texture, pixel, 0).rgb;
    if (!covered(pixel)) {
        return vec4f(color, 0.0);
    }
    var previous = vec4f(0.0);
    let velocity = textureLoad(velocity_texture, pixel, 0);
    if ((in.flags & HAS_AVERAGE) != 0u) {
        previous = reproject(pixel, velocity);
    }
    if (previous.a <= 0.0) {
        return vec4f(color, 1.0);
    }

    let moved = vec2i(round(velocity.xy * vec2f(textureDimensions(current_texture))));
    var sum = vec3f(0.0);
    var squares = vec3f(0.0);
    var count = 0.0;
    var change = vec3f(0.0);
    var compared = 0.0;
    for (var y = -AREA_RADIUS; y <= AREA_RADIUS; y++) {
        for (var x = -AREA_RADIUS; x <= AREA_RADIUS; x++) {
            let near = pixel + vec2i(x, y);
            if (!inside(near) || !covered(near)) {
                continue;
            }
            let value = textureLoad(current_texture, near, 0).rgb;
            sum += value;
            squares += value * value;
            count += 1.0;
            let old = near - moved;
            if (inside(old)) {
                let before = textureLoad(previous_texture, old, 0);
                if (before.a > 0.0) {
                    change += value - before.rgb;
                    compared += 1.0;
                }
            }
        }
    }
    let mean = sum / count;
    let deviation = sqrt(max(squares / count - mean * mean, vec3f(0.0)));
    // Noise and texture mostly cancel in a mean, so a change of light shows there long
    // before it stands out in one pixel. Move the average along with it, and trust
    // it less.
    change /= max(compared, 1.0);
    let noise = LAG_DEVIATIONS * deviation / sqrt(max(compared, 1.0)) + MARGIN;
    let lag = change - clamp(change, -noise, noise);
    let reach = CLIP_DEVIATIONS * deviation + MARGIN;
    let limited = clamp(previous.rgb + lag, mean - reach, mean + reach);
    let most = select(
        MAX_MOVING_FRAMES, MAX_FRAMES, all(abs(velocity.xy) < vec2f(STILL)),
    );
    let doubt = 2.0 * largest(abs(lag)) / largest(noise);
    let frames = max(min(previous.a, most - 1.0) / (1.0 + doubt) + 1.0, 2.0);
    let light = mix(
        to_light(limited, in.flags), to_light(color, in.flags), 1.0 / frames,
    );
    return vec4f(from_light(light, in.flags), frames);
}
