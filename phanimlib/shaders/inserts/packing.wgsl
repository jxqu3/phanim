// Depths and normals in textures with 16 bits a number.

// Farther away than anything that is drawn, and still a number in 16 bits
const SCREEN_NOTHING: f32 = 60000.0;

/* A clip w as two numbers of 16 bits, a rounded one and what is left. One alone would show steps. */
fn screen_packed_depth(w: f32) -> vec2f {
    let kept = min(w, SCREEN_NOTHING);
    let rounded = unpack2x16float(pack2x16float(vec2f(kept, 0.0))).x;
    return vec2f(rounded, kept - rounded);
}

fn screen_unpacked_depth(packed: vec2f) -> f32 {
    return packed.x + packed.y;
}

/* A direction as two numbers from -1 to 1: the sphere is unfolded from an octahedron. */
fn pbr_packed_normal(normal: vec3f) -> vec2f {
    let flat = normal / (abs(normal.x) + abs(normal.y) + abs(normal.z));
    let folded = (1.0 - abs(flat.yx)) * select(vec2f(-1.0), vec2f(1.0), flat.xy >= vec2f(0.0));
    return select(folded, flat.xy, flat.z >= 0.0);
}

fn pbr_unpacked_normal(packed: vec2f) -> vec3f {
    let up = 1.0 - abs(packed.x) - abs(packed.y);
    let folded = (1.0 - abs(packed.yx)) * select(vec2f(-1.0), vec2f(1.0), packed >= vec2f(0.0));
    return normalize(vec3f(select(folded, packed, up >= 0.0), up));
}
