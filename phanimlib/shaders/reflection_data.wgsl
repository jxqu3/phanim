/*
What reflections.wgsl needs of each pixel, from the samples of the scene pass. Samples of
different surfaces cannot be averaged, so one of them stands for all. For a scene without
antialiasing, reflections.rs replaces the types of the two textures.
*/
@group(0) @binding(0) var depths: texture_depth_multisampled_2d;
// See PBR_REFLECTS_LATER in pbr.wgsl
@group(0) @binding(1) var reflecting: texture_multisampled_2d<f32>;

// Far more than any place has. Where nothing was drawn, all rays pass in front.
const NOTHING_THERE: f32 = 1e30;

struct ReflectionData {
    // The normal and roughness of the surface that reflects, and 1 if there is one
    @location(0) surface: vec4f,
    // Its clip w
    @location(1) place: f32,
    // The clip w of what rays meet: the nearest opaque surface. Where there is none, whatever is
    // drawn, such as text in front of the sky.
    @location(2) nearest: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

/* The inverse of project_point.wgsl's mapping. The depth of an empty place is 1. */
fn clip_w(depth: f32) -> f32 {
    if (depth >= 0.9) {
        return NOTHING_THERE;
    }
    return 0.1 / max(1.1 - 2.0 * depth, 1e-6);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> ReflectionData {
    let pixel = vec2i(position.xy);
    var data: ReflectionData;
    data.place = NOTHING_THERE;
    data.nearest = NOTHING_THERE;
    for (var i = 0; i < i32(sample_count()); i++) {
        let w = clip_w(textureLoad(depths, pixel, i));
        let found = textureLoad(reflecting, pixel, i);
        // The depth buffer is more exact, unless something else was drawn in front
        let away = abs(found.w);
        let place = select(away, w, away == 0.0 || abs(w - away) < 0.002 * away);
        data.nearest = min(data.nearest, place);
        // Negative if the surface reflects nothing
        if (found.w > 0.0 && place < data.place) {
            data.place = place;
            data.surface = vec4f(found.xyz, 1.0);
        }
    }
    return data;
}

fn sample_count() -> u32 {
    return textureNumSamples(depths);
}
