/*
The end of a prepass shader: what screen-space light needs to know of the nearest opaque surface
of each pixel before the scene is drawn, see crates/phanim-render/src/screen_gi.rs.
*/
// Whether this draws the far side of glass instead, see crates/phanim-render/src/glass.rs. Then there
// is only the first target, which has the packed normal and depth of packing.wgsl.
override PREPASS_FINDS_FAR: bool = false;

struct PrepassOutput {
    // World normal towards the viewer, and clip w, which grows with distance
    @location(0) normal_depth: vec4f,
    // Clip w again, since 16 bits are too few to look for what is around a place.
    // 0 where there is nothing.
    @location(1) depth: f32,
}

fn prepass_output(normal: vec3f, w: f32) -> PrepassOutput {
    if (PREPASS_FINDS_FAR) {
        return PrepassOutput(vec4f(pbr_packed_normal(normal), screen_packed_depth(w)), w);
    }
    return PrepassOutput(vec4f(normal, w), w);
}
