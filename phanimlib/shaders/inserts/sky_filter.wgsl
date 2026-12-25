/*
Which level of the filtered sky belongs to which roughness. environment.wgsl fills the levels
and pbr.wgsl reads them.
*/
#INSERT ggx.wgsl

// Below this, a mirror's highlight would turn into a firefly. The sharpest level is for it.
const PBR_MIN_ROUGHNESS: f32 = 0.035;

fn sky_level(roughness: f32, level_count: u32) -> f32 {
    let place = (roughness - PBR_MIN_ROUGHNESS) / (1.0 - PBR_MIN_ROUGHNESS);
    return clamp(place, 0.0, 1.0) * f32(level_count - 1u);
}

fn sky_level_roughness(level: u32, level_count: u32) -> f32 {
    return mix(PBR_MIN_ROUGHNESS, 1.0, f32(level) / f32(level_count - 1u));
}
