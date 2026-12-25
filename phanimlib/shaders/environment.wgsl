/*
Turns the sky, drawn into a cube map by its own shader, into light for PBR surfaces. See
environment.rs for the order of the passes and pbr.wgsl for what reads the result.
*/
#INSERT sky_cube.wgsl
#INSERT sky_filter.wgsl

// Read by environment.rs: the side of a face in pixels, for a sky that stands still and one
// that moves with time, and that of the blurriest level.
const SKY_SIZE: u32 = 256u;
const SKY_MOVING_SIZE: u32 = 128u;
const SKY_BLURRIEST_SIZE: u32 = 8u;
// The level of the source that the diffuse light is summed from has this side
const SKY_DIFFUSE_SIZE: u32 = 16u;

const SAMPLES: u32 = 128u;
const MOVING_SAMPLES: u32 = 32u;
// The most that one sample adds to a texel, or a tiny sun turns into separate specks.
const MOST_PER_SAMPLE: f32 = 8.0;

const PI: f32 = 3.14159265359;

@group(0) @binding(0) var source: texture_cube<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(0) @binding(2) var target_level: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var<storage, read_write> diffuse: array<vec4f, 9>;

fn texel_direction(id: vec3u, size: u32) -> vec3f {
    return sky_face_direction(id.z, (vec2f(id.xy) + 0.5) * 2.0 / f32(size) - 1.0);
}

/* The next smaller level: the middle of four texels reads their average. */
@compute @workgroup_size(8, 8)
fn shrink(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(target_level).x;
    if (any(id.xy >= vec2u(size))) {
        return;
    }
    let light = textureSampleLevel(source, source_sampler, texel_direction(id, size), 0.0);
    textureStore(target_level, id.xy, id.z, light);
}

/* The light a surface of one roughness reflects, seen head on. Samples take a blurrier level
the fewer of them fall into its direction, which leaves no noise. */
@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(target_level).x;
    if (any(id.xy >= vec2u(size))) {
        return;
    }
    let source_size = textureDimensions(source).x;
    let count = firstLeadingBit(source_size / SKY_BLURRIEST_SIZE) + 1u;
    let roughness = sky_level_roughness(firstLeadingBit(source_size / size), count);
    let alpha = roughness * roughness;
    let samples = select(SAMPLES, MOVING_SAMPLES, source_size <= SKY_MOVING_SIZE);
    let texel_angle = 4.0 * PI / (6.0 * f32(source_size * source_size));

    let normal = texel_direction(id, size);
    let aside = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(normal.z) > 0.9);
    let tangent = normalize(cross(aside, normal));
    let basis = mat3x3f(tangent, cross(normal, tangent), normal);

    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < samples; i++) {
        let square = vec2f(
            (f32(i) + 0.5) / f32(samples), f32(reverseBits(i)) * 2.3283064365e-10,
        );
        let half_dir = ggx_visible_normal(vec3f(0.0, 0.0, 1.0), alpha, square);
        let direction = reflect(vec3f(0.0, 0.0, -1.0), half_dir);
        if (direction.z <= 0.0) {
            continue;
        }
        let sin2 = dot(half_dir.xy, half_dir.xy);
        let density = 0.25 * ggx_distribution(half_dir.z, sin2, alpha);
        let angle = 1.0 / (f32(samples) * max(density, 1e-6));
        let level = max(0.5 * log2(angle / texel_angle) + 1.0, 0.0);
        let light = textureSampleLevel(source, source_sampler, basis * direction, level).rgb;
        let most = MOST_PER_SAMPLE * f32(samples);
        let brightest = max(light.r, max(light.g, light.b));
        sum += light * min(1.0, most / max(brightest, 1e-6)) * direction.z;
        weight += direction.z;
    }
    textureStore(target_level, id.xy, id.z, vec4f(sum / max(weight, 1e-6), 1.0));
}

// The sums of each invocation, and in w the angle they cover
var<workgroup> parts: array<array<vec4f, 9>, 64>;

/* The light a white, diffuse surface reflects, by its normal: nine spherical harmonics with
their factors multiplied in, as pbr_sky_diffuse reads them. */
@compute @workgroup_size(64)
fn sum_diffuse(@builtin(local_invocation_index) part: u32) {
    let level = f32(firstLeadingBit(textureDimensions(source).x / SKY_DIFFUSE_SIZE));
    var sums: array<vec3f, 9>;
    var total = 0.0;
    for (var face = 0u; face < 6u; face++) {
        for (var i = part; i < SKY_DIFFUSE_SIZE * SKY_DIFFUSE_SIZE; i += 64u) {
            let texel = vec2u(i % SKY_DIFFUSE_SIZE, i / SKY_DIFFUSE_SIZE);
            let place = (vec2f(texel) + 0.5) * 2.0 / f32(SKY_DIFFUSE_SIZE) - 1.0;
            let n = sky_face_direction(face, place);
            let angle = pow(1.0 + dot(place, place), -1.5);
            let light = textureSampleLevel(source, source_sampler, n, level).rgb * angle;
            total += angle;
            sums[0] += light;
            sums[1] += light * n.x;
            sums[2] += light * n.y;
            sums[3] += light * n.z;
            sums[4] += light * n.x * n.y;
            sums[5] += light * n.y * n.z;
            sums[6] += light * n.z * n.x;
            sums[7] += light * (3.0 * n.z * n.z - 1.0);
            sums[8] += light * (n.x * n.x - n.y * n.y);
        }
    }
    for (var i = 0u; i < 9u; i++) {
        parts[part][i] = vec4f(sums[i], total);
    }
    workgroupBarrier();
    if (part >= 9u) {
        return;
    }
    // Each of the first nine adds up one harmonic
    var sum = vec4f(0.0);
    for (var i = 0u; i < 64u; i++) {
        sum += parts[i][part];
    }
    // The squared factor of each harmonic, times 4 pi and what the cosine keeps of its band
    var factors = array<f32, 9>(1.0, 2.0, 2.0, 2.0, 3.75, 3.75, 3.75, 0.3125, 0.9375);
    diffuse[part] = vec4f(sum.rgb * factors[part] / sum.w, 0.0);
}
