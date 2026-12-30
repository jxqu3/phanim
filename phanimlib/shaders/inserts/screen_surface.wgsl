/*
Places on what the prepass has drawn, see prepass_surface.wgsl, measured from the camera in the
units of frame.view. The mapping is the inverse of project_point.wgsl's.
*/
#INSERT packing.wgsl

/* The place seen at a uv of the screen, at a clip w. */
fn screen_place(uv: vec2f, w: f32) -> vec3f {
    let ndc = vec2f(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    return vec3f(ndc * w, -w) / frame.frame_rescale_factors;
}

/* The same place in the scene. */
fn screen_point(uv: vec2f, w: f32) -> vec3f {
    // frame.view turns and scales evenly, so its transpose undoes it but for the scale
    let turn = mat3x3f(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
    return frame.camera_position + (screen_place(uv, w) * turn) / dot(turn[0], turn[0]);
}

/* How large a texel of a target with this many rows is at a clip w. */
fn screen_texel_size(w: f32, rows: f32) -> f32 {
    return 2.0 * w / (frame.frame_rescale_factors.y * rows);
}

/* Whether two places are on the same surface, from 0 to 1: how near the second one is to the
plane of the first. The prepass keeps the depth beside the normal in 16 bits. */
fn screen_same_surface(place: vec3f, normal: vec3f, other: vec3f, texel_size: f32) -> f32 {
    let tolerance = texel_size + 0.002 * abs(place.z);
    return clamp(2.0 - abs(dot(normal, other - place)) / tolerance, 0.0, 1.0);
}

// Which of four texels in the order of textureGather lie to the right, and which in the lower row
const SCREEN_RIGHT: vec4f = vec4f(0.0, 1.0, 1.0, 0.0);
const SCREEN_LOWER: vec4f = vec4f(1.0, 1.0, 0.0, 0.0);
// The most that texels of other surfaces may count in screen_blend
const SCREEN_MOST_OTHERS: f32 = 0.05;

/* What a blended sample between texels at these places reads, by its share of the right ones and
of the lower ones. */
fn screen_shares(at: vec2f) -> vec4f {
    return mix(vec4f(1.0 - at.x), vec4f(at.x), SCREEN_RIGHT)
        * mix(vec4f(1.0 - at.y), vec4f(at.y), SCREEN_LOWER);
}

/* Where between four texels a blended sample reads only those on the surface of a place, as its
shares of the right and the lower ones. along is where the place itself lies between them.

u, v and w are where the texels are, and facing the cosines between the normals. This has no loop
and no other way out, since a shader that has them takes far longer everywhere, not only where it
uses them. */
fn screen_blend(
    u: vec4f, v: vec4f, w: vec4f, facing_in: vec4f, along: vec2f, place: vec3f, normal: vec3f,
    texel_size: f32,
) -> vec2f {
    // screen_same_surface for all four
    let scale = normal / frame.frame_rescale_factors;
    let distance = abs(
        w * (scale.x * (2.0 * u - 1.0) + scale.y * (1.0 - 2.0 * v) - scale.z)
            - dot(normal, place)
    );
    let is_there = step(vec4f(1e-6), w);
    let same = is_there * clamp(
        2.0 - distance / (texel_size + 0.002 * abs(place.z)), vec4f(0.0), vec4f(1.0),
    );
    let facing = max(facing_in, vec4f(0.0));
    let weights = screen_shares(along) * (0.05 + facing * facing * facing * facing) * same;
    let sum = dot(weights, vec4f(1.0));
    let shift = vec2f(dot(weights, SCREEN_RIGHT), dot(weights, SCREEN_LOWER)) / max(sum, 1e-6);
    if (sum >= 1e-3
        && dot(screen_shares(shift), step(same, vec4f(0.0))) <= SCREEN_MOST_OTHERS) {
        return shift;
    }
    // Where a blend cannot leave out the others, the best one stands for all, or the nearest one if
    // none fits
    let fit = select(weights, is_there / (1e-6 + distance), sum < 1e-3);
    let best = step(vec4f(max(max(fit.x, fit.y), max(fit.z, fit.w))), fit);
    return vec2f(dot(best, SCREEN_RIGHT), dot(best, SCREEN_LOWER)) / dot(best, vec4f(1.0));
}
