/*
Shared screen-space GI helpers, inserted into the GI shaders by
PostProcessCache. The depth mapping is the inverse of project_point.wgsl's
projection: clip w = 1 - scaled.z and depth = 0.5 * (1 - 1.1 * scaled.z) / w,
so w = 0.1 / (1.1 - 2 * depth). Keep this in step with project_point.wgsl.
*/

const PI: f32 = 3.14159265359;

// The depth buffer is cleared to 1.0; geometry saturates at 0.55 (the horizon),
// so anything this deep is background.
fn is_background(depth: f32) -> bool {
    return depth >= 0.9;
}

// Background clear depth is given a huge value so it never looks near.
fn depth_to_w(depth: f32) -> f32 {
    if (is_background(depth)) {
        return 1000.0;
    }
    return 0.1 / max(1.1 - 2.0 * depth, 1e-4);
}

fn view_point(uv: vec2f, depth: f32) -> vec3f {
    let w = depth_to_w(depth);
    let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let scaled = vec3f(ndc.x * w, ndc.y * w, 1.0 - w);
    return scaled / frame.frame_rescale_factors;
}

fn depth_at(uv: vec2f) -> f32 {
    let dims = vec2f(textureDimensions(depth_texture));
    let coord = clamp(
        vec2i(floor(uv * dims)), vec2i(0), vec2i(dims) - vec2i(1)
    );
    return textureLoad(depth_texture, coord, 0);
}

// Forward projection, the same mapping project_point.wgsl applies.
fn project_view(point: vec3f) -> vec3f {
    let scaled = point * frame.frame_rescale_factors;
    let w = 1.0 - scaled.z;
    if (w <= 0.02) {
        return vec3f(-1.0, -1.0, w);
    }
    return vec3f(
        0.5 + 0.5 * scaled.x / w,
        0.5 - 0.5 * scaled.y / w,
        w,
    );
}

// View-space normal from depth derivatives. The depth mapping is nonlinear,
// so a neighbour is only used when its distance matches the centre's.
fn gi_normal(uv: vec2f, center: vec3f, center_depth: f32) -> vec3f {
    let dims = vec2f(textureDimensions(depth_texture));
    let texel = 1.0 / dims;
    let limit = vec2f(0.0);
    let top = vec2f(1.0);
    let uv_l = clamp(uv - vec2f(texel.x, 0.0), limit, top);
    let uv_r = clamp(uv + vec2f(texel.x, 0.0), limit, top);
    let uv_u = clamp(uv - vec2f(0.0, texel.y), limit, top);
    let uv_d = clamp(uv + vec2f(0.0, texel.y), limit, top);
    let dl = depth_at(uv_l);
    let dr = depth_at(uv_r);
    let du = depth_at(uv_u);
    let dd = depth_at(uv_d);
    let center_w = depth_to_w(center_depth);
    let tolerance = max(center_w * 0.05, 0.01);
    var pl = center;
    var pr = center;
    var pu = center;
    var pd = center;
    if (!is_background(dl) && abs(depth_to_w(dl) - center_w) < tolerance) {
        pl = view_point(uv_l, dl);
    }
    if (!is_background(dr) && abs(depth_to_w(dr) - center_w) < tolerance) {
        pr = view_point(uv_r, dr);
    }
    if (!is_background(du) && abs(depth_to_w(du) - center_w) < tolerance) {
        pu = view_point(uv_u, du);
    }
    if (!is_background(dd) && abs(depth_to_w(dd) - center_w) < tolerance) {
        pd = view_point(uv_d, dd);
    }
    let across = pr - pl;
    let down = pd - pu;
    var normal = cross(across, down);
    let camera_view = (frame.view * vec4f(frame.camera_position, 1.0)).xyz;
    if (dot(normal, normal) < 1e-12) {
        let to_camera = camera_view - center;
        let len2 = dot(to_camera, to_camera);
        normal = select(vec3f(0.0, 0.0, 1.0), to_camera, len2 > 1e-12);
    } else {
        normal = normalize(normal);
        if (dot(normal, camera_view - center) < 0.0) {
            normal = -normal;
        }
    }
    return normalize(normal);
}
