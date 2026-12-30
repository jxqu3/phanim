/*
Following a ray across the screen, for reflections.wgsl and glass.wgsl. Whoever inserts this has
the frame uniforms, and the nearest clip w of each pixel with its smaller levels, which hold that of
all texels below them: screen_nearest reads one, screen_nearest_size is the size of a level, and
screen_nearest_levels how many there are.
*/

// The most steps of a ray, each to the edge of a texel of some level
const SCREEN_MOST_STEPS: i32 = 80;
// How thick things on the screen are taken to be, as a share of their distance to the camera
const SCREEN_THICKNESS: f32 = 0.06;
// A ray may meet a surface where something nearer hides it. It then comes out behind that surface,
// which stands for what it met if the ray is less than this share of the distance behind it.
const SCREEN_MOST_GUESSED: f32 = 1.0;

/* A ray across the screen. Along its way there, places and the inverse of clip w change evenly. */
struct ScreenRay {
    // In pixels, with 1 / w
    start: vec3f,
    way: vec3f,
}

/* A place in the scene in pixels, with 1 / w. */
fn pixel_of(point: vec3f, size: vec2f) -> vec3f {
    let scaled = (frame.view * vec4f(point, 1.0)).xyz * frame.frame_rescale_factors;
    let inverse_w = 1.0 / (1.0 - scaled.z);
    let uv = vec2f(0.5 + 0.5 * scaled.x * inverse_w, 0.5 - 0.5 * scaled.y * inverse_w);
    return vec3f(uv * size, inverse_w);
}

/* Where a ray meets something on the screen. */
struct ScreenHit {
    // How far along the ray, from 0 to 1
    along: f32,
    // How sure that is, 0 if it meets nothing
    certain: f32,
    // Whether what is there only stands for a surface which is hidden
    beside: bool,
}

/* Follow a ray until it meets something on the screen. This walks through the
levels of the nearest depths: over a texel of a large level where the ray stays in front of
all that is in it, and into smaller ones otherwise. What starts on a surface that these depths have
skips its own pixel. */
fn trace_screen(ray: ScreenRay, size: vec2f, skips_own: bool) -> ScreenHit {
    let last_level = screen_nearest_levels() - 1;
    let faster = 1.0 / select(ray.way.xy, vec2f(1e-9), abs(ray.way.xy) < vec2f(1e-9));
    let ahead = step(vec2f(0.0), ray.way.xy);
    // Where it leaves the screen
    let ends = (ahead * size - ray.start.xy) * faster;
    let end = min(min(ends.x, ends.y), 1.0);
    let nudge = 0.01 * min(abs(faster.x), abs(faster.y));
    var level = 0;
    // Out of the pixel of the surface it leaves first
    let own = (floor(ray.start.xy) + ahead - ray.start.xy) * faster;
    var along = select(0.0, min(own.x, own.y) + nudge, skips_own);
    var guess = ScreenHit(0.0, 0.0, false);
    // How far away what hides the ray is, or 0
    var hidden_by = 0.0;
    // The surface that the ray was last in front of, and where
    var open_w = 0.0;
    var open_along = 0.0;
    for (var i = 0; i < SCREEN_MOST_STEPS && along < end; i++) {
        let at = ray.start + along * ray.way;
        let width = f32(1 << u32(level));
        let cell = floor(at.xy / width);
        let edges = ((cell + ahead) * width - ray.start.xy) * faster;
        let next = min(min(edges.x, edges.y) + nudge, end);
        let last = screen_nearest_size(level) - 1;
        let nearest = screen_nearest(min(vec2i(cell), last), level);
        let first_w = 1.0 / at.z;
        let next_w = 1.0 / (ray.start.z + next * ray.way.z);
        if (max(first_w, next_w) < nearest) {
            open_w = nearest;
            open_along = max(next - 2.0 * nudge, along);
            along = next;
            level = min(level + 1, last_level);
            hidden_by = 0.0;
        } else if (level > 0) {
            level--;
        } else {
            // Where it is as deep as the surface, within this pixel
            let depth = (1.0 / nearest - ray.start.z)
                / select(ray.way.z, 1e-12, abs(ray.way.z) < 1e-12);
            let passed = min(first_w, next_w) / nearest - 1.0;
            // Depths change in steps from pixel to pixel, so it may have met it just before
            if (passed <= 0.5 * SCREEN_THICKNESS) {
                return ScreenHit(clamp(depth, along, next), 1.0, false);
            }
            // It is behind this surface. Either it came from beside it, or the two met where
            // something nearer hid them.
            let came_out = hidden_by > 0.0 && nearest > hidden_by * (1.0 + SCREEN_THICKNESS);
            let trusted = 1.0 - passed / select(SCREEN_THICKNESS, SCREEN_MOST_GUESSED, came_out);
            if (trusted > guess.certain) {
                guess = ScreenHit(clamp(depth, along, next), trusted, false);
            }
            // The surface next to what hides the ray most likely continues behind it
            if (open_w > 0.0 && max(first_w, next_w) > open_w) {
                guess = ScreenHit(open_along, 1.0, true);
                open_w = 0.0;
            }
            hidden_by = nearest;
            along = next;
        }
    }
    return guess;
}
