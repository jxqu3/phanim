/*
Illustrative wave-optics patterns, worked out a pixel at a time over one rectangle. These are
textbook analytic formulas (Fraunhofer slits, the Airy disk, a sum of point sources), not a
wave simulation and not output of the ray tracer.

mob.mode picks the pattern. Drawn by the classes in mobject/wave_optics.py, whose uniform_dtype
says what mob holds here.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT quad_corners.wgsl
#INSERT clip_test.wgsl
#INSERT cie.wgsl

const WAVE_PI: f32 = 3.14159265358979;
const WAVE_SLITS: u32 = 0u;
const WAVE_AIRY: u32 = 1u;
const WAVE_MAX_SOURCES: u32 = 16u;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    // Where the pixel sits on the pattern, from its center, in the pattern's own units
    @location(1) place: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    if (index >= VERTS_PER_QUAD) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let corner = quad_corner(index);
    let projection = project_point(read_vec3(corner, DATA_OFFSET_point));
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    // The corners are upper left, lower left, upper right, lower right. Taking the shape from
    // them lets the pattern follow the rectangle however it is moved, turned or stretched.
    let upper_left = read_vec3(0u, DATA_OFFSET_point);
    let width = max(distance(read_vec3(2u, DATA_OFFSET_point), upper_left), 1e-6);
    let height = distance(read_vec3(1u, DATA_OFFSET_point), upper_left);
    let uv = vec2f(select(-0.5, 0.5, corner >= 2u), select(0.5, -0.5, corner % 2u == 1u));
    out.place = uv * mob.field_width * vec2f(1.0, height / width);
    return out;
}

/* The argument pi w sin(theta) / lambda, for an opening of width w micrometres seen at
offset metres on a screen mob.distance metres away. */
fn diffraction_argument(opening: f32, offset: f32) -> f32 {
    let sine = offset / length(vec2f(offset, mob.distance));
    return WAVE_PI * opening * 1000.0 * sine / mob.wavelength;
}

/*
Fringes finer than a pixel fade to their mean, or they would alias into moire which reads as
real structure. Each pattern measures how far its argument moves across one pixel.
*/
fn slit_intensity(offset: f32) -> f32 {
    let alpha = diffraction_argument(mob.slit_width, offset);
    let beta = diffraction_argument(mob.separation, offset);

    var envelope = 1.0;
    if (abs(alpha) > 1e-4) {
        let ratio = sin(alpha) / alpha;
        envelope = ratio * ratio;
    }
    let envelope_mean = min(0.5 / max(alpha * alpha, 1e-6), 1.0);
    envelope = mix(envelope, envelope_mean,
        smoothstep(0.25 * WAVE_PI, WAVE_PI, fwidth(alpha)));

    let n = max(round(mob.n_slits), 1.0);
    var grating = 1.0;
    if (n > 1.5) {
        // Folded onto one period, which keeps the sines accurate far from the center
        let folded = beta - WAVE_PI * round(beta / WAVE_PI);
        if (abs(folded) > 1e-3) {
            let ratio = sin(n * folded) / (n * sin(folded));
            grating = ratio * ratio;
        }
        grating = mix(grating, 1.0 / n,
            smoothstep(0.5 * WAVE_PI / n, WAVE_PI / n * 1.5, fwidth(beta)));
    }
    return envelope * grating;
}

/* J1(x) / x for x >= 0, by the polynomials of Abramowitz and Stegun 9.4.4 and 9.4.6 */
fn bessel_j1_over_x(x: f32) -> f32 {
    if (x <= 3.0) {
        let t = (x / 3.0) * (x / 3.0);
        return 0.5 + t * (-0.56249985 + t * (0.21093573 + t * (-0.03954289
            + t * (0.00443319 + t * (-0.00031761 + t * 0.00001109)))));
    }
    let t = 3.0 / x;
    let amplitude = 0.79788456 + t * (0.00000156 + t * (0.01659667 + t * (0.00017105
        + t * (-0.00249511 + t * (0.00113653 - t * 0.00020033)))));
    let angle = x - 2.35619449 + t * (0.12499612 + t * (0.00005650 + t * (-0.00637879
        + t * (0.00074348 + t * (0.00079824 - t * 0.00029166)))));
    return amplitude * cos(angle) / (x * sqrt(x));
}

fn airy_intensity(radius: f32) -> f32 {
    let x = diffraction_argument(mob.aperture, radius);
    let amplitude = 2.0 * bessel_j1_over_x(x);
    let mean = min(4.0 / (WAVE_PI * max(x * x * x, 1e-6)), 1.0);
    return mix(amplitude * amplitude, mean, smoothstep(0.5 * WAVE_PI, WAVE_PI, fwidth(x)));
}

/*
The point sources summed as phasors, each falling off as one over the root of the distance.
Gives the wave's value in -1..1, or its time-averaged intensity in 0..1.
*/
fn source_level(place: vec2f) -> f32 {
    let wavenumber = 2.0 * WAVE_PI / mob.wavelength;
    let count = min(u32(round(mob.n_sources)), WAVE_MAX_SOURCES);
    var sum = vec2f(0.0);
    var power = 0.0;
    var total = 0.0;
    for (var i = 0u; i < count; i++) {
        // x, y, amplitude, phase
        let source = mob.sources[i];
        let r = distance(place, source.xy);
        let amplitude = source.z * sqrt(mob.wavelength / max(r, mob.wavelength));
        let angle = wavenumber * r + source.w - mob.phase;
        sum += amplitude * vec2f(cos(angle), sin(angle));
        power += amplitude * amplitude;
        total += abs(source.z);
    }
    total = max(total, 1e-6);
    let fine = smoothstep(0.5 * WAVE_PI, WAVE_PI, wavenumber * length(fwidth(place)));
    if (mob.intensity_display > 0.5) {
        return mix(dot(sum, sum), power, fine) / (total * total);
    }
    // Brightened, the sources having spread thin a few wavelengths out
    let value = clamp(mix(sum.x, 0.0, fine) * mob.brightness * 1.5 / total, -1.0, 1.0);
    return value;
}

fn srgb_encode(linear: vec3f) -> vec3f {
    let low = linear * 12.92;
    let high = 1.055 * pow(max(linear, vec3f(0.0)), vec3f(1.0 / 2.4)) - 0.055;
    return select(high, low, linear <= vec3f(0.0031308));
}

/* The linear color of the light: the one asked for, or the wavelength's own */
fn light_color() -> vec3f {
    if (mob.color.a > 0.5) {
        return pow(mob.color.rgb, vec3f(2.2));
    }
    let rgb = max(cie_xyz_to_rgb(cie_xyz(mob.wavelength)), vec3f(0.0));
    return rgb / max(max(rgb.r, max(rgb.g, rgb.b)), 1e-4);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    clip_test(in.clip_distances);
    let mode = u32(round(mob.mode));
    let color = light_color();

    var rgb: vec3f;
    if (mode == WAVE_SLITS) {
        let level = slit_intensity(in.place.x) * mob.brightness;
        rgb = srgb_encode(color * clamp(level, 0.0, 1.0));
    } else if (mode == WAVE_AIRY) {
        let level = airy_intensity(length(in.place)) * mob.brightness;
        rgb = srgb_encode(color * clamp(level, 0.0, 1.0));
    } else {
        let level = source_level(in.place);
        if (mob.intensity_display > 0.5) {
            rgb = srgb_encode(color * clamp(level * mob.brightness, 0.0, 1.0));
        } else {
            // Mid tone for the undisturbed field, bright for crests and dark for troughs
            rgb = srgb_encode(color) * (0.5 + 0.5 * level);
        }
    }
    return vec4f(rgb, mob.opacity);
}
