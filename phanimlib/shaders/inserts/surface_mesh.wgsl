/*
A surface is sent as a grid of points, resolution.x rows of resolution.y of them, and the
mesh over that grid is worked out here rather than being handed over as a list of triangle
indices. Each square of the grid becomes a pair of triangles, so every vertex asks which
square it belongs to and which corner of it that makes it.

Six vertices are drawn for every point of the grid, one square's worth, which is one row and
one column more than there are squares to fill. Those spare ones collapse.
*/

// Which corner of a square each vertex of its two triangles sits at, as steps in
// (row, column) from the corner the square is named by
const SQUARE_CORNERS = array<vec2i, 6>(
    vec2i(0, 0), vec2i(1, 0), vec2i(0, 1),
    vec2i(0, 1), vec2i(1, 0), vec2i(1, 1),
);
const VERTS_PER_SQUARE: u32 = 6u;
// Under this, a step from one point of the grid to the next counts as no step at all
const DEGENERATE_STEP: f32 = 1e-8;
const HAS_SURFACE_VERTEX_STYLE: bool = false;
// The normal of a styled surface is slow to compile, so the shadow pass goes without it
const NEEDS_STYLED_NORMAL: bool = true;

// A point of the surface, which way it faces there, and the record everything else about it
// is read from. Not drawn at all for a vertex past the last row or column of squares.
struct SurfaceVertex {
    drawn: bool,
    point: vec3f,
    normal: vec3f,
    index: u32,
}

/*
The point an rc names, with a step off the grid landing back on the edge of it. Every read of
the grid goes through this, so that asking about a neighbor which does not exist, as the steps
below do at the edge of the grid, answers about the edge instead of a nonsense sample.
*/
fn clamp_to_grid(rc_in: vec2i) -> vec2i {
    return clamp(rc_in, vec2i(0), vec2i(mob.resolution) - vec2i(1));
}

fn grid_index(rc_in: vec2i) -> u32 {
    let shape = vec2i(mob.resolution);
    let rc = clamp_to_grid(rc_in);
    return u32(rc.x * shape.y + rc.y);
}

/*
The mesh is held in its own coordinates. The rows of the model matrix place it in the
world, the last number of each being the translation.
*/
fn place_point(model: array<vec4f, 3>, point: vec3f) -> vec3f {
    let p = vec4f(point, 1.0);
    return vec3f(dot(model[0], p), dot(model[1], p), dot(model[2], p));
}

fn world_point(point: vec3f) -> vec3f {
    return place_point(mob.model, point);
}

// Whether the matrix turns the mesh inside out
fn is_mirrored() -> bool {
    return dot(mob.model[0].xyz, cross(mob.model[1].xyz, mob.model[2].xyz)) < 0.0;
}

// A normal stored with the mesh, by the inverse transpose of the matrix, written as
// cofactors so that a flat matrix still gives a direction
fn world_normal(normal: vec3f) -> vec3f {
    let x = mob.model[0].xyz;
    let y = mob.model[1].xyz;
    let z = mob.model[2].xyz;
    let across = cross(y, z);
    let placed = vec3f(
        dot(across, normal), dot(cross(z, x), normal), dot(cross(x, y), normal),
    );
    return normalize(placed) * select(1.0, -1.0, dot(x, across) < 0.0);
}

fn mesh_point(index: u32) -> vec3f {
    return read_vec3(index, DATA_OFFSET_mesh_point);
}

fn grid_point(rc: vec2i) -> vec3f {
    return world_point(mesh_point(grid_index(rc)));
}

fn apply_surface_vertex_style(point_in: vec3f, normal_in: vec3f) -> vec3f {
    var point = point_in;
    var normal = normal_in;
    ///// INSERT FILL VERTEX POSITION HERE /////
    return point;
}

/*
Which way the surface faces at a point of the grid, from the directions it runs in either
way from there, crossed with one another. Stepping to both neighbors, rather than to one,
keeps this from depending on which corner of which square a vertex is. Clamping at the edges
of the grid leaves the step one sided there.
*/
fn grid_normal_raw_local(rc: vec2i) -> vec3f {
    let row = vec2i(1, 0);
    let col = vec2i(0, 1);
    var du = grid_point(rc + row) - grid_point(rc - row);
    var dv = grid_point(rc + col) - grid_point(rc - col);
    /*
    A row or column of the grid may be a single point, as at the pole of a sphere, where
    stepping along it gets nowhere. A neighboring row or column stands in then, either side
    serving for whichever end of the grid it happens to be, since a step off the grid is
    clamped back onto the same row.
    */
    if (length(du) < DEGENERATE_STEP) {
        du = grid_point(rc + row + col) - grid_point(rc - row + col);
    }
    if (length(du) < DEGENERATE_STEP) {
        du = grid_point(rc + row - col) - grid_point(rc - row - col);
    }
    if (length(dv) < DEGENERATE_STEP) {
        dv = grid_point(rc + col + row) - grid_point(rc - col + row);
    }
    if (length(dv) < DEGENERATE_STEP) {
        dv = grid_point(rc + col - row) - grid_point(rc - col - row);
    }
    return normalize(cross(du, dv));
}

fn grid_normal_raw(rc_in: vec2i) -> vec3f {
    let shape = vec2i(mob.resolution);
    // Clamped, since a styled point asks about the neighbors of a point on the edge of the
    // grid, which has no neighbors of its own. Left unclamped, the steps collapse onto one
    // row and the cross product below is of nothing with nothing, which has no direction.
    let rc = clamp_to_grid(rc_in);
    if (mob.closed_axes.x > 0.5 && (rc.x == 0 || rc.x == shape.x - 1)) {
        let first = grid_normal_raw_local(vec2i(0, rc.y));
        let last = grid_normal_raw_local(vec2i(shape.x - 1, rc.y));
        let seam_normal = first + last;
        if (length(seam_normal) > DEGENERATE_STEP) {
            return normalize(seam_normal);
        }
        return first;
    }
    if (mob.closed_axes.y > 0.5 && (rc.y == 0 || rc.y == shape.y - 1)) {
        let first = grid_normal_raw_local(vec2i(rc.x, 0));
        let last = grid_normal_raw_local(vec2i(rc.x, shape.y - 1));
        let seam_normal = first + last;
        if (length(seam_normal) > DEGENERATE_STEP) {
            return normalize(seam_normal);
        }
        return first;
    }
    return grid_normal_raw_local(rc);
}

fn styled_grid_point(rc_in: vec2i) -> vec3f {
    let rc = clamp_to_grid(rc_in);
    let normal = grid_normal_raw(rc);
    return apply_surface_vertex_style(grid_point(rc), normal);
}

/*
Whether a step is one to measure a surface by, which the step of the grid decides. A row or
column of the grid may be a single point, as at the pole of a sphere, and a style then moves
those coincident samples a little apart, each along a normal of its own. What is left between
them is no longer quite nothing, so it passes for a step, but it is a step across nothing and
no direction to cross a surface by. The grid is asked how the surface runs, and a style's step
has only to be a step at all.
*/
fn step_is_flat(step: vec3f, grid_step: vec3f) -> bool {
    return length(grid_step) < DEGENERATE_STEP || length(step) < DEGENERATE_STEP;
}

fn grid_normal_styled_local(rc: vec2i) -> vec3f {
    let row = vec2i(1, 0);
    let col = vec2i(0, 1);
    /*
    The eight styled points around this one, each measured once into a table. Written out as
    twelve separate calls instead, every one of them pastes a whole raw normal into the shader
    the driver compiles, and compiling that takes seconds: an edit to a style then freezes the
    window for as long as the driver works. The values are the same either way.
    */
    let offsets = array<vec2i, 8>(
        row, -row, col, -col,
        row + col, -row + col, row - col, -row - col,
    );
    var styled: array<vec3f, 8>;
    for (var i = 0u; i < 8u; i++) {
        let neighbor = clamp_to_grid(rc + offsets[i]);
        styled[i] = apply_surface_vertex_style(
            grid_point(neighbor), grid_normal_raw(neighbor),
        );
    }
    var du = styled[0] - styled[1];
    var dv = styled[2] - styled[3];
    if (step_is_flat(du, grid_point(rc + row) - grid_point(rc - row))) {
        du = styled[4] - styled[5];
    }
    if (step_is_flat(du, grid_point(rc + row + col) - grid_point(rc - row + col))) {
        du = styled[6] - styled[7];
    }
    if (step_is_flat(dv, grid_point(rc + col) - grid_point(rc - col))) {
        dv = styled[4] - styled[6];
    }
    if (step_is_flat(dv, grid_point(rc + col + row) - grid_point(rc - col + row))) {
        dv = styled[5] - styled[7];
    }
    return normalize(cross(du, dv));
}

fn grid_normal_styled(rc_in: vec2i) -> vec3f {
    let shape = vec2i(mob.resolution);
    let rc = clamp_to_grid(rc_in);
    if (mob.closed_axes.x > 0.5 && (rc.x == 0 || rc.x == shape.x - 1)) {
        let first = grid_normal_styled_local(vec2i(0, rc.y));
        let last = grid_normal_styled_local(vec2i(shape.x - 1, rc.y));
        let seam_normal = first + last;
        if (length(seam_normal) > DEGENERATE_STEP) {
            return normalize(seam_normal);
        }
        return first;
    }
    if (mob.closed_axes.y > 0.5 && (rc.y == 0 || rc.y == shape.y - 1)) {
        let first = grid_normal_styled_local(vec2i(rc.x, 0));
        let last = grid_normal_styled_local(vec2i(rc.x, shape.y - 1));
        let seam_normal = first + last;
        if (length(seam_normal) > DEGENERATE_STEP) {
            return normalize(seam_normal);
        }
        return first;
    }
    return grid_normal_styled_local(rc);
}

/*
Records may be a plain list of triangles rather than a grid, three records to each, as an
imported mesh is, which is what a resolution of zero says. Then a vertex is a record of its
own, and the surface faces whichever way its triangle does. Where the matrix mirrors, the
corners are taken the other way round, so that the front stays the front, as it does for
rays: what is culled and lit depends on it. A grid needs none of this, its normals being
worked out from the placed points and turning along with its triangles.
*/
fn read_surface_vertex(drawn_index: u32) -> SurfaceVertex {
    var out: SurfaceVertex;
    out.drawn = true;
    var vertex_index = drawn_index;
    if (mob.resolution.x == 0.0) {
        let mirrored = is_mirrored();
        if (mirrored && drawn_index % 3u != 0u) {
            vertex_index = drawn_index + 3u - 2u * (drawn_index % 3u);
        }
        out.index = vertex_index;
        out.point = world_point(mesh_point(vertex_index));
        let first = 3u * (vertex_index / 3u);
        let corner = world_point(mesh_point(first));
        out.normal = normalize(cross(
            world_point(mesh_point(first + 1u)) - corner,
            world_point(mesh_point(first + 2u)) - corner,
        )) * select(1.0, -1.0, mirrored);
        ///// INSERT TRIANGLE NORMAL OVERRIDE /////
        return out;
    }

    let shape = vec2i(mob.resolution);
    let square = i32(vertex_index / VERTS_PER_SQUARE);
    var rc = vec2i(square / shape.y, square % shape.y);
    if (rc.x + 1 >= shape.x || rc.y + 1 >= shape.y) {
        out.drawn = false;
        return out;
    }
    var corners = SQUARE_CORNERS;
    rc += corners[vertex_index % VERTS_PER_SQUARE];

    out.index = grid_index(rc);
    if (HAS_SURFACE_VERTEX_STYLE) {
        out.point = styled_grid_point(rc);
        if (NEEDS_STYLED_NORMAL) {
            out.normal = grid_normal_styled(rc);
        }
    } else {
        out.point = grid_point(rc);
        out.normal = grid_normal_raw(rc);
    }
    return out;
}
