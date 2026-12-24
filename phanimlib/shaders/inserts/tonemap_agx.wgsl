// SPDX-License-Identifier: MIT AND Apache-2.0
/*
AgX tone mapping, the variant with Rec. 2020 primaries that Blender uses.

agx_contrast and agx_tonemap are from three.js, tonemapping_pars_fragment.glsl.js in
https://github.com/mrdoob/three.js, which follows Google Filament. agx_look is from
Filament, ToneMapper.cpp in https://github.com/google/filament. Both adapted the
contrast curve and the looks from Benjamin Wrensch's
https://iolite-engine.com/blog_posts/minimal_agx_implementation
Changed for phanim: ported to WGSL, renamed, negative values limited before the
looks, and the inverses added. See also THIRD_PARTY_NOTICES.md.

agx_look: Copyright (C) 2021 The Android Open Source Project, licensed under the
Apache License, Version 2.0. License text: LICENSES/Apache-2.0.txt

The rest is licensed under the MIT License:
Copyright (c) 2010-2026 three.js authors
Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

const AGX_LOOK_BASE: i32 = 0;
const AGX_LOOK_PUNCHY: i32 = 1;
const AGX_LOOK_GOLDEN: i32 = 2;

const AGX_FROM_REC709: mat3x3f = mat3x3f(
    vec3f(0.6274, 0.0691, 0.0164),
    vec3f(0.3293, 0.9195, 0.0880),
    vec3f(0.0433, 0.0113, 0.8956),
);
const AGX_TO_REC709: mat3x3f = mat3x3f(
    vec3f(1.6605, -0.1246, -0.0182),
    vec3f(-0.5876, 1.1329, -0.1006),
    vec3f(-0.0728, -0.0083, 1.1187),
);
const AGX_INSET: mat3x3f = mat3x3f(
    vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
    vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
    vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859),
);
const AGX_INSET_INVERSE: mat3x3f = mat3x3f(
    vec3f(1.1974410768877044, -0.19647462632134563, -0.14655741710660064),
    vec3f(-0.14426151269800058, 1.3540951314697303, -0.1082840587884694),
    vec3f(-0.05317956418970419, -0.15762050514838477, 1.2548414758950708),
);
const AGX_OUTSET: mat3x3f = mat3x3f(
    vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
    vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
    vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405),
);
const AGX_OUTSET_INVERSE: mat3x3f = mat3x3f(
    vec3f(0.899796955911611, 0.11142098895748, 0.11142098895748),
    vec3f(0.0871996192028351, 0.875575586156966, 0.0871996192028349),
    vec3f(0.013003424885555, 0.0130034248855548, 0.801379391839686),
);

// Stops of light from black to white: -10 and +6.5 around a middle gray of 0.18.
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const AGX_LUMINANCE: vec3f = vec3f(0.2126, 0.7152, 0.0722);

fn agx_contrast(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

/* A fitted curve, then two Newton steps. That is within 0.002 of an 8-bit step. */
fn agx_contrast_inverse(contrast: vec3f) -> vec3f {
    let y = clamp(contrast, vec3f(0.0), vec3f(1.0));
    let low = sqrt(y);
    let high = sqrt(1.0 - y);
    let part = low * (2.928 - 0.703 * low);
    var x = part / (part + high * (1.0 + 0.777 * high));
    for (var i = 0; i < 2; i++) {
        let x2 = x * x;
        let x4 = x2 * x2;
        // The slope is at least 0.1 from 0 to 1
        let slope = 93.0 * x4 * x - 200.7 * x4 + 127.84 * x2 * x
            - 20.604 * x2 + 0.8596 * x + 0.1191;
        x = clamp(x - (agx_contrast(x) - y) / slope, vec3f(0.0), vec3f(1.0));
    }
    return x;
}

struct AgxLook {
    slope: vec3f,
    power: f32,
    saturation: f32,
}

fn agx_look_values(look: i32) -> AgxLook {
    if (look == AGX_LOOK_GOLDEN) {
        return AgxLook(vec3f(1.0, 0.9, 0.5), 0.8, 1.3);
    }
    return AgxLook(vec3f(1.0), 1.35, 1.4);
}

fn agx_look(color: vec3f, look: i32) -> vec3f {
    if (look == AGX_LOOK_BASE) {
        return color;
    }
    let values = agx_look_values(look);
    // The contrast curve starts just below 0, which has no power
    let graded = pow(max(color, vec3f(0.0)) * values.slope, vec3f(values.power));
    let luminance = dot(graded, AGX_LUMINANCE);
    return luminance + values.saturation * (graded - luminance);
}

fn agx_look_inverse(color: vec3f, look: i32) -> vec3f {
    if (look == AGX_LOOK_BASE) {
        return color;
    }
    let values = agx_look_values(look);
    let luminance = dot(color, AGX_LUMINANCE);
    let graded = luminance + (color - luminance) / values.saturation;
    return pow(max(graded, vec3f(0.0)), vec3f(1.0 / values.power)) / values.slope;
}

/* Takes and gives linear Rec. 709 colors, the result from 0 to 1. */
fn agx_tonemap(color_in: vec3f, look: i32) -> vec3f {
    var color = AGX_INSET * (AGX_FROM_REC709 * color_in);
    color = log2(max(color, vec3f(1e-10)));
    color = (color - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV);
    color = agx_contrast(clamp(color, vec3f(0.0), vec3f(1.0)));
    color = AGX_OUTSET * agx_look(color, look);
    color = pow(max(color, vec3f(0.0)), vec3f(2.2));
    return clamp(AGX_TO_REC709 * color, vec3f(0.0), vec3f(1.0));
}

/* The light that agx_tonemap maps to this. Colors it clipped come back less
saturated than they were. */
fn agx_inverse(mapped: vec3f, look: i32) -> vec3f {
    var color = pow(max(AGX_FROM_REC709 * mapped, vec3f(0.0)), vec3f(1.0 / 2.2));
    color = agx_look_inverse(AGX_OUTSET_INVERSE * color, look);
    color = agx_contrast_inverse(color);
    color = exp2(color * (AGX_MAX_EV - AGX_MIN_EV) + AGX_MIN_EV);
    // The inverse of AGX_FROM_REC709 is AGX_TO_REC709, both as rounded upstream
    return max(AGX_TO_REC709 * (AGX_INSET_INVERSE * color), vec3f(0.0));
}
