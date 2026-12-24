// SPDX-License-Identifier: Apache-2.0
// Copyright 2024 The Khronos Group Inc.
// Khronos PBR Neutral tone mapper, from pbrNeutral.glsl and lut-writer.mjs in
// https://github.com/KhronosGroup/ToneMapping
// Changed for phanim: ported to WGSL, renamed, and the inverse limited below white.
// License text: LICENSES/Apache-2.0.txt, see also THIRD_PARTY_NOTICES.md.

const KHRONOS_START_COMPRESSION: f32 = 0.8 - 0.04;
const KHRONOS_DESATURATION: f32 = 0.15;
// White is infinitely bright light. This is about half an 8-bit step below it.
const KHRONOS_MOST_INVERTIBLE: f32 = 0.996;

/* Takes and gives linear Rec. 709 colors, the result from 0 to 1. */
fn khronos_tonemap(color_in: vec3f) -> vec3f {
    let x = min(color_in.r, min(color_in.g, color_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    let color = color_in - offset;
    let peak = max(color.r, max(color.g, color.b));
    if (peak < KHRONOS_START_COMPRESSION) {
        return color;
    }
    let d = 1.0 - KHRONOS_START_COMPRESSION;
    let new_peak = 1.0 - d * d / (peak + d - KHRONOS_START_COMPRESSION);
    let g = 1.0 - 1.0 / (KHRONOS_DESATURATION * (peak - new_peak) + 1.0);
    return mix(color * new_peak / peak, vec3f(new_peak), g);
}

/* The light that khronos_tonemap maps to this. */
fn khronos_inverse(mapped: vec3f) -> vec3f {
    var color = min(mapped, vec3f(KHRONOS_MOST_INVERTIBLE));
    let peak = max(color.r, max(color.g, color.b));
    if (peak > KHRONOS_START_COMPRESSION) {
        let d = 1.0 - KHRONOS_START_COMPRESSION;
        let old_peak = d * d / (1.0 - peak) - d + KHRONOS_START_COMPRESSION;
        let spread = KHRONOS_DESATURATION * (old_peak - peak) + 1.0;
        // A color this near white can have had no less in its darkest channel
        color = max(peak + (color - peak) * spread, vec3f(0.0)) * old_peak / peak;
    }
    let y = min(color.r, min(color.g, color.b));
    let x = sqrt(max(y, 0.0) / 6.25);
    return color + select(0.04, x - 6.25 * x * x, y < 0.04);
}
