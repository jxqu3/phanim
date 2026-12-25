/*
Written colors and the light they stand for.

A color from Python, a vertex or a texture is sRGB. Every shader returns linear light, which is
what gets blended; postprocess/display.wgsl turns it into display colors once, at the end.
*/

// The most light a shader returns. A half-float target ends at 65504, and what overflows it
// becomes infinite, then NaN, which bloom would spread over the picture.
const MAX_LIGHT: f32 = 60000.0;

// About the exponent of sRGB, for what was tuned by eye when colors were blended as written:
// antialiased edges, fades and glow. Python reads it for the fades, see animation/fading.py.
const DISPLAY_EXPONENT: f32 = 2.2;

fn srgb_to_linear(color: vec3f) -> vec3f {
    let high = pow((max(color, vec3f(0.0)) + 0.055) / 1.055, vec3f(2.4));
    return select(high, color / 12.92, color <= vec3f(0.04045));
}

fn linear_to_srgb(light: vec3f) -> vec3f {
    let high = 1.055 * pow(max(light, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
    return select(high, 12.92 * light, light <= vec3f(0.0031308));
}

/* A color with a channel above 1 is one whose strongest channel is 1, times a brightness, as
_BrightColor in Python has it. Only the color is converted, so twice white is twice the light. */
fn written_to_linear(color: vec3f) -> vec3f {
    let brightness = max(1.0, max(color.r, max(color.g, color.b)));
    return srgb_to_linear(color / brightness) * brightness;
}

fn linear_to_written(light: vec3f) -> vec3f {
    let brightness = max(1.0, max(light.r, max(light.g, light.b)));
    return linear_to_srgb(light / brightness) * brightness;
}

/* What every shader returns its color through. NaN never equals itself, and becomes black. */
fn bounded_light(color: vec4f) -> vec4f {
    let light = select(color.rgb, vec3f(0.0), any(color.rgb != color.rgb));
    // A float target does not limit alpha before blending with it, as an 8-bit one does. An
    // interpolated alpha can also end just below 1, and the GPU may round that down further:
    // enough for a highlight on the far side of a ball to show through the near one.
    let alpha = select(clamp(color.a, 0.0, 1.0), 1.0, color.a > 0.9999);
    return vec4f(clamp(light, vec3f(0.0), vec3f(MAX_LIGHT)), alpha);
}

// The same for a color as it was written.
fn written_to_light(color: vec4f) -> vec4f {
    return bounded_light(vec4f(written_to_linear(color.rgb), color.a));
}

/* Light on a scale where equal steps look about equally large, from 0 to 1, for telling noise
from detail. It takes light with the exposure applied, is the same for every tone mapping, and
is only for comparing: nothing turns it back into light. */
fn compared_light(light: vec3f) -> vec3f {
    let positive = max(light, vec3f(0.0));
    return sqrt(positive / (1.0 + positive));
}

/* The alpha which makes blending light look about as blending written colors did, for the
coverage of an edge from 0 to 1. Light objects are taken to be on a dark background and dark
ones on a light background, since the real one is not known here. Fades use the same curve. */
fn display_coverage(coverage: f32, light: vec3f) -> f32 {
    let luminance = max(dot(light, vec3f(0.2126, 0.7152, 0.0722)), 0.0);
    let brightness = min(pow(luminance, 1.0 / DISPLAY_EXPONENT), 1.0);
    return mix(
        1.0 - pow(1.0 - coverage, DISPLAY_EXPONENT),
        pow(coverage, DISPLAY_EXPONENT),
        brightness,
    );
}
