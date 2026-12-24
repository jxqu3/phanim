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
