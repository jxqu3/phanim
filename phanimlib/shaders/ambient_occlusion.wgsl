/*
How much of the light from all around reaches each place of the prepass, as far as something
near it on the screen is in the way: ground truth ambient occlusion (Jimenez and others, 2016).

A slice of the hemisphere is a line on the screen through the pixel. Along each half of it the
highest thing in sight is looked up, and what is above the two is open. fs_visibility does this
for a few slices, turned by a pattern that repeats every PATTERN texels, and fs_blur averages
over exactly one period of it, so no noise is left and no frame depends on another.
*/
#INSERT frame_uniforms.wgsl
#INSERT screen_surface.wgsl

struct OcclusionSettings {
    // How far away something still blocks light, in the units of frame.view
    radius: f32,
    // How many slices, and how many texels are read along each half of one
    slices: f32,
    steps: f32,
    unused: f32,
}

@group(0) @binding(1) var<uniform> settings: OcclusionSettings;
// See inserts/prepass.wgsl
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var depths: texture_2d<f32>;
// What fs_visibility has drawn, for fs_blur
@group(0) @binding(4) var visibilities: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const PATTERN: i32 = 4;
// The most of the picture's height to look across, for places close to the camera
const FARTHEST: f32 = 0.25;
// The share of the radius from which on things block less and less
const FULL_SHARE: f32 = 0.8;
// The sine above the surface from which on things block fully. Texels are never quite within
// their slice, so without this a tilted plane would hide itself.
const CLEARANCE: f32 = 0.05;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

fn view_normal(pixel: vec2i) -> vec3f {
    let normal = textureLoad(normals, pixel, 0).xyz;
    return normalize((frame.view * vec4f(normal, 0.0)).xyz);
}

fn place_at(pixel: vec2i, w: f32) -> vec3f {
    return screen_place((vec2f(pixel) + 0.5) / vec2f(textureDimensions(depths)), w);
}

/* The cosine between the viewer and the highest thing in sight so far, with what a texel holds. */
fn raise_horizon(
    highest: f32, lowest: f32, pixel: vec2i, place: vec3f, normal: vec3f, to_viewer: vec3f,
    radius: f32,
) -> f32 {
    if (any(pixel < vec2i(0)) || any(pixel >= vec2i(textureDimensions(depths)))) {
        return highest;
    }
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return highest;
    }
    let offset = place_at(pixel, w) - place;
    let distance = length(offset);
    if (distance <= 0.0) {
        return highest;
    }
    let toward = offset / distance;
    let weight = clamp((1.0 - distance / radius) / (1.0 - FULL_SHARE), 0.0, 1.0)
        * clamp(dot(toward, normal) / CLEARANCE, 0.0, 1.0);
    return max(highest, mix(lowest, dot(toward, to_viewer), weight));
}

/* The open share of one half of a slice, weighed by the cosine to the normal. Both angles are
measured from the viewer. */
fn open_arc(horizon: f32, normal_angle: f32) -> f32 {
    return 0.25 * (cos(normal_angle) + 2.0 * horizon * sin(normal_angle)
        - cos(2.0 * horizon - normal_angle));
}

@fragment
fn fs_visibility(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(1.0);
    }
    let rows = f32(textureDimensions(depths).y);
    let place = place_at(pixel, w);
    let to_viewer = normalize(-place);
    let normal = view_normal(pixel);
    let texel_size = screen_texel_size(w, rows);
    let reach = min(settings.radius / texel_size, FARTHEST * rows);
    if (reach < 1.0) {
        return vec4f(1.0);
    }
    let radius = reach * texel_size;

    let cell = vec2i(pixel.x % PATTERN, pixel.y % PATTERN);
    let turn = (f32(((cell.x + cell.y) % PATTERN) * PATTERN + cell.x) + 0.5) / 16.0;
    let shift = (f32((cell.y - cell.x + PATTERN) % PATTERN) + 0.5) / f32(PATTERN);

    var hidden = 0.0;
    for (var slice = 0.0; slice < settings.slices; slice += 1.0) {
        let angle = (slice + turn) * PI / settings.slices;
        let direction = vec3f(cos(angle), sin(angle), 0.0);
        // The part of the normal within the slice, and its angle to the viewer
        let across = direction - to_viewer * dot(direction, to_viewer);
        let axis = normalize(cross(across, to_viewer));
        let projected = normal - axis * dot(normal, axis);
        let share = length(projected);
        let cosine = clamp(dot(projected, to_viewer) / max(share, 1e-6), -1.0, 1.0);
        let normal_angle = sign(dot(across, projected)) * acos(cosine);

        // Without anything in the way, the surface itself is the horizon
        let lowest = cos(normal_angle + vec2f(0.5, -0.5) * PI);
        var highest = lowest;
        for (var step = 0.0; step < settings.steps; step += 1.0) {
            // Denser near the pixel, where things hide more
            let along = (step + shift) / settings.steps;
            let texels = 1.0 + along * along * (reach - 1.0);
            let offset = vec2i(round(vec2f(direction.x, -direction.y) * texels));
            highest.x = raise_horizon(
                highest.x, lowest.x, pixel + offset, place, normal, to_viewer, radius,
            );
            highest.y = raise_horizon(
                highest.y, lowest.y, pixel - offset, place, normal, to_viewer, radius,
            );
        }
        let horizons = acos(clamp(highest, vec2f(-1.0), vec2f(1.0)));
        let open = acos(clamp(lowest, vec2f(-1.0), vec2f(1.0)));
        hidden += share
            * (open_arc(open.x, normal_angle) + open_arc(-open.y, normal_angle)
            - open_arc(horizons.x, normal_angle) - open_arc(-horizons.y, normal_angle));
    }
    // Slices of a tilted surface are open by different amounts, and only their average is 1.
    // Taking off what is hidden keeps this out of the noise. One slice may hide more than 1.
    return vec4f(1.0 - hidden / settings.slices);
}

@fragment
fn fs_blur(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let w = textureLoad(depths, pixel, 0).r;
    if (w <= 0.0) {
        return vec4f(1.0);
    }
    let size = vec2i(textureDimensions(depths));
    let place = place_at(pixel, w);
    let normal = view_normal(pixel);
    let texel_size = screen_texel_size(w, f32(size.y));
    var sum = 0.0;
    var weights = 0.0;
    // One period, centered on the pixel by halving the texels at both ends
    let half = PATTERN / 2;
    for (var y = -half; y <= half; y++) {
        for (var x = -half; x <= half; x++) {
            let other = pixel + vec2i(x, y);
            if (any(other < vec2i(0)) || any(other >= size)) {
                continue;
            }
            let other_w = textureLoad(depths, other, 0).r;
            if (other_w <= 0.0) {
                continue;
            }
            let ends = select(vec2f(1.0), vec2f(0.5), abs(vec2i(x, y)) == vec2i(half));
            let weight = ends.x * ends.y
                * screen_same_surface(place, normal, place_at(other, other_w), texel_size);
            sum += weight * textureLoad(visibilities, other, 0).r;
            weights += weight;
        }
    }
    // voxel_cones.wgsl puts how much light of lamps gets there into the second channel
    return vec4f(clamp(sum / max(weights, 1e-6), 0.0, 1.0), 1.0, 1.0, 1.0);
}
