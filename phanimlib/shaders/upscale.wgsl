/*
FSR 1 spatial upscaling of a finished frame, for a window larger than the frame.

Two passes. fs_easu (Edge Adaptive Spatial Upsampling) stretches the frame with a kernel
turned along the local edge, then fs_rcas (Robust Contrast Adaptive Sharpening) sharpens the
result at the window's size. Both expect an anti-aliased, display-referred image.

This is a WGSL port of the algorithm in AMD's ffx_fsr1.h, which has this license:

Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
*/
@group(0) @binding(0) var frame_texture: texture_2d<f32>;

// How much of the full RCAS sharpening to apply, from 0 to 1. Set by the presenter.
override SHARPNESS: f32 = 1.0;

// The strongest sharpening lobe which does not produce artifacts.
const RCAS_LIMIT: f32 = 0.1875;
const SMALLEST: f32 = 1e-5;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) im_coords: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let corner = corners[index];

    var out: VertexOutput;
    out.position = vec4f(corner, 0.0, 1.0);
    // Clip space has y upwards and a texture has it downwards
    out.im_coords = vec2f(0.5 + 0.5 * corner.x, 0.5 - 0.5 * corner.y);
    return out;
}

fn load(at: vec2i) -> vec3f {
    let last = vec2i(textureDimensions(frame_texture)) - vec2i(1);
    let color = textureLoad(frame_texture, clamp(at, vec2i(0), last), 0);
    // As in present.wgsl. The first pass gives the second an alpha of 1.
    return color.rgb * color.a;
}

// Twice the approximate luma, which is all that comparing needs.
fn luma2(color: vec3f) -> f32 {
    return 0.5 * color.b + (0.5 * color.r + color.g);
}

/* Edge direction (xy) and strength (z) at one of the four nearest texels, times its bilinear
weight. The texels around the center c are

      a
    b c d
      e
*/
fn easu_edge(weight: f32, a: f32, b: f32, c: f32, d: f32, e: f32) -> vec3f {
    let direction = vec2f(d - b, e - a);
    // Close to 1 on a gradient across the texel, close to 0 on a thin line
    let steepest = max(max(abs(vec2f(d - c, e - c)), abs(vec2f(c - b, c - a))), vec2f(SMALLEST));
    let monotone = saturate(abs(direction) / steepest);
    return weight * vec3f(direction, dot(monotone, monotone));
}

struct EasuKernel {
    direction: vec2f,
    stretch: vec2f,
    lobe: f32,
    clip: f32,
}

// Color times weight, and the weight, of the texel `offset` away from the sample point. The
// kernel approximates a Lanczos window, stretched along the edge.
fn easu_tap(kernel: EasuKernel, offset: vec2f, color: vec3f) -> vec4f {
    let turned = kernel.stretch * vec2f(
        dot(offset, kernel.direction),
        dot(offset, vec2f(-kernel.direction.y, kernel.direction.x)),
    );
    let distance2 = min(dot(turned, turned), kernel.clip);
    let base = 0.4 * distance2 - 1.0;
    let window = kernel.lobe * distance2 - 1.0;
    let weight = (1.5625 * base * base - 0.5625) * window * window;
    return vec4f(color * weight, weight);
}

@fragment
fn fs_easu(in: VertexOutput) -> @location(0) vec4f {
    let position = in.im_coords * vec2f(textureDimensions(frame_texture)) - 0.5;
    let corner = vec2i(floor(position));
    let p = fract(position);

    //     b c
    //   e f g h
    //   i j k l
    //     n o
    let b = load(corner + vec2i(0, -1));
    let c = load(corner + vec2i(1, -1));
    let e = load(corner + vec2i(-1, 0));
    let f = load(corner);
    let g = load(corner + vec2i(1, 0));
    let h = load(corner + vec2i(2, 0));
    let i = load(corner + vec2i(-1, 1));
    let j = load(corner + vec2i(0, 1));
    let k = load(corner + vec2i(1, 1));
    let l = load(corner + vec2i(2, 1));
    let n = load(corner + vec2i(0, 2));
    let o = load(corner + vec2i(1, 2));

    let fl = luma2(f);
    let gl = luma2(g);
    let jl = luma2(j);
    let kl = luma2(k);
    let edge = easu_edge((1.0 - p.x) * (1.0 - p.y), luma2(b), luma2(e), fl, gl, jl)
        + easu_edge(p.x * (1.0 - p.y), luma2(c), fl, gl, luma2(h), kl)
        + easu_edge((1.0 - p.x) * p.y, fl, luma2(i), jl, kl, luma2(n))
        + easu_edge(p.x * p.y, gl, jl, kl, luma2(l), luma2(o));

    var kernel: EasuKernel;
    let steepness2 = dot(edge.xy, edge.xy);
    kernel.direction = vec2f(1.0, 0.0);
    if (steepness2 >= 1.0 / 32768.0) {
        kernel.direction = edge.xy * inverseSqrt(steepness2);
    }
    let strength = 0.25 * edge.z * edge.z;
    // From 1 along an axis to sqrt(2) on a diagonal
    let diagonal = 1.0 / max(abs(kernel.direction.x), abs(kernel.direction.y));
    kernel.stretch = vec2f(1.0 + (diagonal - 1.0) * strength, 1.0 - 0.5 * strength);
    kernel.lobe = 0.5 - 0.29 * strength;
    kernel.clip = 1.0 / kernel.lobe;

    let total = easu_tap(kernel, vec2f(0.0, -1.0) - p, b)
        + easu_tap(kernel, vec2f(1.0, -1.0) - p, c)
        + easu_tap(kernel, vec2f(-1.0, 0.0) - p, e)
        + easu_tap(kernel, vec2f(0.0, 0.0) - p, f)
        + easu_tap(kernel, vec2f(1.0, 0.0) - p, g)
        + easu_tap(kernel, vec2f(2.0, 0.0) - p, h)
        + easu_tap(kernel, vec2f(-1.0, 1.0) - p, i)
        + easu_tap(kernel, vec2f(0.0, 1.0) - p, j)
        + easu_tap(kernel, vec2f(1.0, 1.0) - p, k)
        + easu_tap(kernel, vec2f(2.0, 1.0) - p, l)
        + easu_tap(kernel, vec2f(0.0, 2.0) - p, n)
        + easu_tap(kernel, vec2f(1.0, 2.0) - p, o);
    // The kernel's negative lobes would ring around an edge
    let low = min(min(f, g), min(j, k));
    let high = max(max(f, g), max(j, k));
    return vec4f(clamp(total.rgb / total.a, low, high), 1.0);
}

@fragment
fn fs_rcas(in: VertexOutput) -> @location(0) vec4f {
    //     b
    //   d e f
    //     h
    let at = vec2i(in.position.xy);
    let b = load(at + vec2i(0, -1));
    let d = load(at + vec2i(-1, 0));
    let e = load(at);
    let f = load(at + vec2i(1, 0));
    let h = load(at + vec2i(0, 1));

    // The strongest negative lobe which keeps every channel between 0 and 1
    let low = min(min(b, d), min(f, h));
    let high = max(max(b, d), max(f, h));
    let to_black = min(low, e) / max(4.0 * high, vec3f(SMALLEST));
    let to_white = (1.0 - max(high, e)) / min(4.0 * low - 4.0, vec3f(-SMALLEST));
    let room = max(-to_black, to_white);
    var lobe = SHARPNESS * clamp(max(room.r, max(room.g, room.b)), -RCAS_LIMIT, 0.0);

    // A texel unlike all four neighbors is more likely noise than detail: sharpen it less
    let lumas = vec4f(luma2(b), luma2(d), luma2(f), luma2(h));
    let el = luma2(e);
    let darkest = min(el, min(min(lumas.x, lumas.y), min(lumas.z, lumas.w)));
    let brightest = max(el, max(max(lumas.x, lumas.y), max(lumas.z, lumas.w)));
    let noise = saturate(
        abs(dot(lumas, vec4f(0.25)) - el) / max(brightest - darkest, SMALLEST),
    );
    lobe *= 1.0 - 0.5 * noise;

    return vec4f((lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0), 1.0);
}
