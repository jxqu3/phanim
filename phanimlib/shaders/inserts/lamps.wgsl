/*
The strongest lamps of a frame, which light surfaces by a formula, see
crates/phanim-render/src/lamps.rs. The voxels have the light of all others.
*/
const LAMP_MOST: u32 = 16u;
const LAMP_SPHERE: u32 = 1u;
const LAMP_TUBE: u32 = 2u;
const LAMP_RECTANGLE: u32 = 3u;

struct Lamp {
    center: vec3f,
    kind: u32,
    // What each place of it sends to every side
    light: vec3f,
    // Of a sphere or a tube
    radius: f32,
    // From the center to the end of a tube, or to the middle of two sides of a rectangle, which
    // glows on both faces
    along: vec3f,
    across: vec3f,
}

struct Lamps {
    count: u32,
    // How many of them each texel of the screen looks for
    cones: u32,
    each: array<Lamp, LAMP_MOST>,
}

const LAMP_PI: f32 = 3.14159265359;
const LAMP_LUMINANCE: vec3f = vec3f(0.2126, 0.7152, 0.0722);

/* The light that a surface gets from a sphere, as a share of being surrounded by its light. size
is the squared sine of the sphere's radius as seen from there, cosine that between its center and
the normal. Exact, also where the surface hides a part of it. */
fn lamp_from_sphere(size_in: f32, cosine: f32) -> f32 {
    let size = clamp(size_in, 0.0, 0.9999);
    if (cosine * cosine >= size) {
        return size * max(cosine, 0.0);
    }
    let sine = sqrt(max(1.0 - cosine * cosine, 1e-8));
    let rest = sqrt(1.0 / size - 1.0);
    let edge = sqrt(max(1.0 - cosine * cosine / size, 0.0));
    let turn = cosine * acos(clamp(-cosine * rest / sine, -1.0, 1.0)) - edge * rest;
    return max(turn * size + atan(edge / rest), 0.0) / LAMP_PI;
}

/* The part of a tube above a surface, as its two ends seen from there. Both are the same if
there is none. */
fn lamp_tube_above(lamp: Lamp, point: vec3f, normal: vec3f) -> array<vec3f, 2> {
    var first = lamp.center - lamp.along - point;
    var last = lamp.center + lamp.along - point;
    let heights = vec2f(dot(first, normal), dot(last, normal));
    if (heights.x <= 0.0 && heights.y <= 0.0) {
        return array<vec3f, 2>(last, last);
    }
    if (heights.x < 0.0) {
        first = mix(first, last, heights.x / (heights.x - heights.y));
    } else if (heights.y < 0.0) {
        last = mix(first, last, heights.x / (heights.x - heights.y));
    }
    return array<vec3f, 2>(first, last);
}

/* An angle divided by its sine and a full turn, by its cosine. This fit (Heitz and others, 2016)
is exact to a few millionths, and spares four slow functions for each rectangle. */
fn lamp_edge(cosine: f32) -> f32 {
    let x = abs(cosine);
    let fit = (0.8543985 + (0.4965155 + 0.0145206 * x) * x)
        / (3.4175940 + (4.1616724 + x) * x);
    if (cosine > 0.0) {
        return fit;
    }
    return 0.5 * inverseSqrt(max(1.0 - cosine * cosine, 1e-7)) - fit;
}

/* The share of a surface's surroundings that a lamp fills, by how much each part counts. Times the
lamp's light, it is what a white matte surface sends to every side. */
fn lamp_share(lamp: Lamp, point: vec3f, normal: vec3f) -> f32 {
    let to = lamp.center - point;
    if (lamp.kind == LAMP_SPHERE) {
        let distance2 = max(dot(to, to), 1e-12);
        return lamp_from_sphere(
            lamp.radius * lamp.radius / distance2, dot(to, normal) * inverseSqrt(distance2),
        );
    }
    if (lamp.kind == LAMP_TUBE) {
        // The integral over a thin line
        let ends = lamp_tube_above(lamp, point, normal);
        let direction = normalize(lamp.along);
        let places = vec2f(dot(ends[0], direction), dot(ends[1], direction));
        let aside = to - dot(to, direction) * direction;
        let distance = max(length(aside), max(lamp.radius, 1e-6));
        let angles = atan(places / distance);
        let cosines = distance * inverseSqrt(places * places + distance * distance);
        let sines = places / distance * cosines;
        let out = 0.5 * (angles.y - angles.x + sines.y * cosines.y - sines.x * cosines.x);
        let along = 0.5 * (sines.y * sines.y - sines.x * sines.x);
        let light = out * dot(aside, normal) / distance + along * dot(direction, normal);
        return clamp(2.0 * lamp.radius / (LAMP_PI * distance) * light, 0.0, 1.0);
    }
    // The integral over the edges, then as if it was a sphere for what is below the surface
    let height = dot(to, normalize(cross(lamp.along, lamp.across)));
    if (abs(height) < 1e-4 * (length(lamp.along) + length(lamp.across))) {
        return 0.0;
    }
    let corners = array<vec3f, 4>(
        normalize(to - lamp.along - lamp.across), normalize(to + lamp.along - lamp.across),
        normalize(to + lamp.along + lamp.across), normalize(to - lamp.along + lamp.across),
    );
    var sum = vec3f(0.0);
    for (var i = 0; i < 4; i++) {
        let next = corners[(i + 1) % 4];
        sum += cross(corners[i], next) * lamp_edge(dot(corners[i], next));
    }
    let size = length(sum);
    return lamp_from_sphere(size, dot(sum, normal) * sign(height) / max(size, 1e-12));
}

/* A place of the lamp as seen from a surface, by two numbers from 0 to 1. For a tube, places
which look equally wide are equally likely. */
fn lamp_place(lamp: Lamp, point: vec3f, normal: vec3f, square: vec2f) -> vec3f {
    let to = lamp.center - point;
    if (lamp.kind == LAMP_SPHERE) {
        let direction = to / max(length(to), 1e-6);
        let side = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(direction.x) > 0.7);
        let first = normalize(cross(direction, side));
        let angle = 2.0 * LAMP_PI * square.x;
        return to + lamp.radius * sqrt(square.y)
            * (cos(angle) * first + sin(angle) * cross(direction, first));
    }
    if (lamp.kind == LAMP_TUBE) {
        let ends = lamp_tube_above(lamp, point, normal);
        let direction = normalize(lamp.along);
        let aside = to - dot(to, direction) * direction;
        let distance = max(length(aside), max(lamp.radius, 1e-6));
        let angles = atan(vec2f(dot(ends[0], direction), dot(ends[1], direction)) / distance);
        return aside + distance * tan(mix(angles.x, angles.y, square.x)) * direction;
    }
    let offset = (2.0 * square.x - 1.0) * lamp.along + (2.0 * square.y - 1.0) * lamp.across;
    // One below the surface stands for its opposite
    return to + select(offset, -offset, dot(to + offset, normal) <= 0.0);
}

/* The normal of a flat lamp, or zero. */
fn lamp_facing(lamp: Lamp) -> vec3f {
    if (lamp.kind == LAMP_RECTANGLE) {
        return normalize(cross(lamp.along, lamp.across));
    }
    return vec3f(0.0);
}

/* How wide a lamp is, across the way to it. */
fn lamp_width(lamp: Lamp) -> f32 {
    if (lamp.kind == LAMP_RECTANGLE) {
        return 2.0 * min(length(lamp.along), length(lamp.across));
    }
    return 2.0 * lamp.radius;
}

/* Where a mirrored ray comes closest to a lamp, for its highlight. */
struct LampHighlight {
    // The way there
    to: vec3f,
    // How large the lamp looks, as a solid angle, and half of its extents in the units of the
    // GGX alpha, by which it widens a highlight
    size: f32,
    widening: vec2f,
}

fn lamp_highlight(lamp: Lamp, point: vec3f, ray: vec3f) -> LampHighlight {
    let center = lamp.center - point;
    var found: LampHighlight;
    // Half of what is seen of it along two axes
    var seen = vec2f(lamp.radius);
    if (lamp.kind == LAMP_RECTANGLE) {
        let facing = normalize(cross(lamp.along, lamp.across));
        let height = dot(center, facing);
        let speed = dot(ray, facing);
        // A ray that never meets the plane is closest to where it would far away
        let far = 1e3 * (abs(height) + length(center) + length(lamp.along));
        let way = select(far, min(height / speed, far), height * speed > 1e-9);
        let place = way * ray - center;
        let steps = vec2f(
            dot(place, lamp.along) / dot(lamp.along, lamp.along),
            dot(place, lamp.across) / dot(lamp.across, lamp.across),
        );
        let inside = clamp(steps, vec2f(-1.0), vec2f(1.0));
        found.to = center + inside.x * lamp.along + inside.y * lamp.across;
        seen = vec2f(length(lamp.along), length(lamp.across));
        seen.y *= abs(height) / max(length(found.to), 1e-6);
    } else {
        var nearest = center;
        if (lamp.kind == LAMP_TUBE) {
            // Of the lines along the ray and the tube
            let start = center - lamp.along;
            let whole = 2.0 * lamp.along;
            let along = dot(ray, whole);
            let place = (dot(ray, start) * along - dot(whole, start))
                / max(dot(whole, whole) - along * along, 1e-6 * dot(whole, whole));
            nearest = start + clamp(place, 0.0, 1.0) * whole;
            seen.x = length(lamp.along);
        }
        let aside = dot(nearest, ray) * ray - nearest;
        found.to = nearest + aside * min(lamp.radius / max(length(aside), 1e-6), 1.0);
    }
    let distance = max(length(found.to), 1e-4);
    found.size = 4.0 * seen.x * seen.y / (distance * distance);
    if (lamp.kind == LAMP_SPHERE) {
        found.size *= 0.25 * LAMP_PI;
        found.widening = seen / (2.0 * distance);
    } else {
        found.widening = seen / (sqrt(LAMP_PI) * distance);
    }
    return found;
}
