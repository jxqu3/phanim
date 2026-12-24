#INSERT tonemap_khronos.wgsl
#INSERT tonemap_agx.wgsl

// The tone mapping operators. Python reads these, see renderer/shader_source.py.
const TONE_MAPPING_STANDARD: i32 = 0;
const TONE_MAPPING_KHRONOS: i32 = 1;
const TONE_MAPPING_AGX: i32 = 2;
const TONE_MAPPING_AGX_PUNCHY: i32 = 3;
const TONE_MAPPING_AGX_GOLDEN: i32 = 4;
const TONE_MAPPING_ACES: i32 = 5;

// Krzysztof Narkowicz's fit of the ACES curve (CC0).
const PBR_ACES_A: f32 = 2.51;
const PBR_ACES_B: f32 = 0.03;
const PBR_ACES_C: f32 = 2.43;
const PBR_ACES_D: f32 = 0.59;
const PBR_ACES_E: f32 = 0.14;

fn pbr_aces_tonemap(color_in: vec3f) -> vec3f {
    let mapped = (color_in * (PBR_ACES_A * color_in + PBR_ACES_B))
        / (color_in * (PBR_ACES_C * color_in + PBR_ACES_D) + PBR_ACES_E);
    return clamp(mapped, vec3f(0.0), vec3f(1.0));
}

/* The light that pbr_aces_tonemap maps to this, from 0 to 1. */
fn pbr_aces_inverse(mapped: vec3f) -> vec3f {
    let square = PBR_ACES_A - PBR_ACES_C * mapped;
    let linear = PBR_ACES_B - PBR_ACES_D * mapped;
    return (sqrt(linear * linear + 4.0 * square * PBR_ACES_E * mapped) - linear)
        / (2.0 * square);
}

/* The AgX look of an operator. */
fn pbr_agx_look(tone_mapping: i32) -> i32 {
    switch tone_mapping {
        case TONE_MAPPING_AGX_PUNCHY: { return AGX_LOOK_PUNCHY; }
        case TONE_MAPPING_AGX_GOLDEN: { return AGX_LOOK_GOLDEN; }
        default: { return AGX_LOOK_BASE; }
    }
}

/* Linear light to linear display color, from 0 to 1. */
fn pbr_tonemap(light: vec3f, tone_mapping: i32) -> vec3f {
    switch tone_mapping {
        // Shows light up to white as it is, for 2D scenes
        case TONE_MAPPING_STANDARD: { return clamp(light, vec3f(0.0), vec3f(1.0)); }
        case TONE_MAPPING_ACES: { return pbr_aces_tonemap(light); }
        case TONE_MAPPING_KHRONOS: { return khronos_tonemap(light); }
        default: { return agx_tonemap(light, pbr_agx_look(tone_mapping)); }
    }
}

/* The light that pbr_tonemap maps to this. */
fn pbr_tonemap_inverse(mapped: vec3f, tone_mapping: i32) -> vec3f {
    switch tone_mapping {
        case TONE_MAPPING_STANDARD: { return mapped; }
        case TONE_MAPPING_ACES: { return pbr_aces_inverse(mapped); }
        case TONE_MAPPING_KHRONOS: { return khronos_inverse(mapped); }
        default: { return agx_inverse(mapped, pbr_agx_look(tone_mapping)); }
    }
}
