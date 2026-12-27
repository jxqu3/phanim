/*
What temporal techniques need to know about each pixel: which way its surface
faces, how far away it is, and where it was on the screen a frame ago. It reads
the same surface vertices as surface.wgsl, vertex styles included, and is drawn
in a pass of its own, see crates/phanim-render/src/temporal.rs.

Textures are not read, so a pixel cut away by a texture's alpha counts as solid.
*/
#INSERT mobject_uniforms.wgsl
#INSERT frame_uniforms.wgsl
#INSERT read_data.wgsl
#INSERT project_point.wgsl
#INSERT surface_mesh.wgsl
// Not used here, but a vertex style may call what it declares
#INSERT finalize_color.wgsl
#INSERT clip_test.wgsl

// What is known of a surface's last frame: nothing, that its points are the ones
// it has now, or the points themselves. temporal.rs reads these values.
const HISTORY_NONE: u32 = 0u;
const HISTORY_STILL: u32 = 1u;
const HISTORY_MOVED: u32 = 2u;
// Set for a vertex style which reads frame.time: the time it was last drawn at
// is not kept, so its motion is unknown while time runs.
const STYLE_READS_TIME: bool = false;

// The last channel of the velocity: not known, known, and known but of no use for
// averaging colors, since what the surface shows moves otherwise.
const VELOCITY_UNKNOWN: f32 = 0.0;
const VELOCITY_KNOWN: f32 = 1.0;
const VELOCITY_REFLECTS: f32 = 0.5;

@group(3) @binding(0) var<uniform> previous_frame: FrameUniforms;
// One of the values above, then unless it is HISTORY_NONE the rows of the last
// frame's model matrix, then the x, y and z of every record's previous mesh
// point if it is HISTORY_MOVED
@group(3) @binding(1) var<storage, read> history: array<f32>;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_distances: vec4f,
    @location(1) normal: vec3f,
    @location(2) clip: vec4f,
    @location(3) previous_clip: vec4f,
    @location(4) @interpolate(flat) known: u32,
}

struct FragmentOutput {
    // World normal towards the viewer, and clip w, which grows with distance
    @location(0) normal_depth: vec4f,
    // Screen uv now minus the uv a frame ago, the clip w it had then, and one
    // of the values below
    @location(1) velocity: vec4f,
}

// project_point.wgsl's projection, with the previous frame's camera
fn project_previous(point: vec3f) -> vec4f {
    let world = vec4f(point, 1.0);
    let viewed = mix(previous_frame.view * world, world, mob.is_fixed_in_frame);
    let scaled = viewed.xyz * previous_frame.frame_rescale_factors;
    return vec4f(scaled.xy, 0.0, 1.0 - scaled.z);
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VertexOutput {
    var out: VertexOutput;
    let vertex = read_surface_vertex(index);
    if (!vertex.drawn) {
        out.position = vec4f(0.0, 0.0, 0.0, 1.0);
        return out;
    }
    let projection = project_point(vertex.point);
    out.position = projection.position;
    out.clip_distances = projection.clip_distances;
    out.normal = vertex.normal;
    out.clip = projection.position;

    var known = u32(history[0]);
    var previous_point = vertex.point;
    if (known != HISTORY_NONE) {
        var model: array<vec4f, 3>;
        for (var row = 0u; row < 3u; row++) {
            let at = 1u + 4u * row;
            model[row] = vec4f(history[at], history[at + 1u], history[at + 2u], history[at + 3u]);
        }
        if (known == HISTORY_MOVED) {
            let at = 13u + 3u * vertex.index;
            let mesh = vec3f(history[at], history[at + 1u], history[at + 2u]);
            previous_point = place_point(model, mesh);
        } else {
            // Added to the point drawn, which a vertex style may have moved
            let mesh = mesh_point(vertex.index);
            previous_point += place_point(model, mesh) - world_point(mesh);
        }
    }
    if (STYLE_READS_TIME && previous_frame.time != frame.time) {
        known = HISTORY_NONE;
    }
    out.previous_clip = project_previous(previous_point);
    out.known = known;
    return out;
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> FragmentOutput {
    clip_test(in.clip_distances);
    var out: FragmentOutput;
    let normal = normalize(in.normal);
    out.normal_depth = vec4f(select(-normal, normal, front_facing), in.clip.w);
    let previous_w = in.previous_clip.w;
    // Behind the previous camera there is no place on its screen
    if (in.known != HISTORY_NONE && previous_w > 1e-4) {
        let moved = in.clip.xy / in.clip.w - in.previous_clip.xy / previous_w;
        let kind = select(VELOCITY_REFLECTS, VELOCITY_KNOWN, pbr_can_average_frames());
        out.velocity = vec4f(moved * vec2f(0.5, -0.5), previous_w, kind);
    }
    return out;
}
