//! Vectorized geometry kernels for phase 2D.
//!
//! These functions back the Python `Mobject`/`VMobject`, `StructuredArray`,
//! `iterables` and `ColoredPencilStyle` fast paths. They operate on plain
//! flat row-major buffers so they can be shared by the PyO3 bindings and the
//! import crate without depending on NumPy.

use std::sync::Arc;

use crate::error::CoreError;

/// Apply an affine map `out = (points - about) * matrix^T + offset + about`.
///
/// `matrix` is row-major with `out_dim` rows and `dim` columns. The `about`
/// point is optional; when absent it is the origin.
pub fn transform_points(
    values: &[f64],
    dim: usize,
    matrix: &[f64],
    out_dim: usize,
    offset: &[f64],
    about: Option<&[f64]>,
) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || out_dim == 0 || !values.len().is_multiple_of(dim) {
        return Err(CoreError::value_error("invalid point array shape"));
    }
    if matrix.len() != out_dim * dim {
        return Err(CoreError::value_error("matrix shape does not match points"));
    }
    if offset.len() != out_dim {
        return Err(CoreError::value_error(
            "offset length does not match output",
        ));
    }
    if let Some(about) = about
        && about.len() != dim
    {
        return Err(CoreError::value_error(
            "about point length does not match points",
        ));
    }
    let rows = values.len() / dim;
    let mut out = Vec::with_capacity(rows * out_dim);
    for row in values.chunks_exact(dim) {
        for r in 0..out_dim {
            let mut sum = offset[r];
            for c in 0..dim {
                let p = row[c] - about.map_or(0.0, |a| a[c]);
                sum += matrix[r * dim + c] * p;
            }
            if let Some(about) = about
                && r < dim
            {
                sum += about[r];
            }
            out.push(sum);
        }
    }
    Ok(out)
}

/// Minimum and maximum for each column of a row-major array.
///
/// Returns `[mins..., maxs...]`, each of length `dim`.
pub fn bounds(values: &[f64], dim: usize) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || !values.len().is_multiple_of(dim) {
        return Err(CoreError::value_error("invalid point array shape"));
    }
    if values.is_empty() {
        return Ok(vec![0.0; 2 * dim]);
    }
    let mut mins = vec![f64::INFINITY; dim];
    let mut maxs = vec![f64::NEG_INFINITY; dim];
    for row in values.chunks_exact(dim) {
        for d in 0..dim {
            let v = row[d];
            if v < mins[d] {
                mins[d] = v;
            }
            if v > maxs[d] {
                maxs[d] = v;
            }
        }
    }
    let mut out = Vec::with_capacity(2 * dim);
    out.extend_from_slice(&mins);
    out.extend_from_slice(&maxs);
    Ok(out)
}

/// Element-wise equality for flat float32 arrays, matching `np.array_equal`.
pub fn arrays_equal_f32(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len() && left.iter().zip(right).all(|(a, b)| a == b)
}

/// Angles closer to zero than this give a straight path, as in `utils/paths.py`.
const SMALLEST_ARC: f64 = 0.01;
/// How many rows `BlendRules::gives` blends before it compares them.
const ROWS_COMPARED: usize = 256;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Moves points to others along circular arcs, see `path_along_arc` in Python.
#[derive(Clone, Debug, PartialEq)]
pub struct ArcPath {
    axis: [f64; 3],
    /// One for all points, one for each of them, or the ends of a range.
    angles: Vec<f64>,
}

/// What all points with the same angle have in common at one time.
#[derive(Clone, Copy)]
struct Turn {
    alpha: f64,
    half_tan: f64,
    cos: f64,
    sin: f64,
}

impl Turn {
    fn new(angle: f64, alpha: f64) -> Self {
        let (sin, cos) = (alpha * angle).sin_cos();
        Self {
            alpha,
            half_tan: (angle / 2.0).tan(),
            cos,
            sin,
        }
    }
}

impl ArcPath {
    pub fn new(angles: Vec<f64>, axis: [f64; 3]) -> Result<Self, CoreError> {
        let length = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
        if angles.is_empty() || length == 0.0 {
            return Err(CoreError::value_error("an arc needs an angle and an axis"));
        }
        Ok(Self {
            axis: axis.map(|x| x / length),
            angles,
        })
    }

    fn angle(&self, row: usize, rows: usize) -> f64 {
        let first = self.angles[0];
        let last = self.angles[self.angles.len() - 1];
        let angle = if self.angles.len() == rows {
            self.angles[row]
        } else if rows < 2 {
            first
        } else {
            first + (last - first) * (row as f64 / (rows - 1) as f64)
        };
        // An arc of no angle has its center infinitely far away
        if angle.abs() < SMALLEST_ARC {
            SMALLEST_ARC
        } else {
            angle
        }
    }

    /// The turn of each row from `first` on, out of `rows` in all.
    fn turns(&self, alpha: f64, first: usize, rows: usize) -> impl Iterator<Item = Turn> + '_ {
        let shared = (self.angles.len() == 1).then(|| Turn::new(self.angles[0], alpha));
        (first..).map(move |row| shared.unwrap_or_else(|| Turn::new(self.angle(row, rows), alpha)))
    }

    fn point(&self, turn: Turn, start: [f64; 3], end: [f64; 3]) -> [f64; 3] {
        // Exactly where it is, rather than off by a rounding step
        if start == end {
            return start;
        }
        // Only the way across the axis is an arc, along it the points go straight ahead
        let rise: f64 = (0..3).map(|i| self.axis[i] * (end[i] - start[i])).sum();
        let half: [f64; 3] =
            std::array::from_fn(|i| 0.5 * (end[i] - start[i] - rise * self.axis[i]));
        let across = cross(self.axis, half);
        let to_center: [f64; 3] = std::array::from_fn(|i| {
            let aside = across[i] / turn.half_tan;
            half[i] + if aside.is_finite() { aside } else { 0.0 }
        });
        let from_center = to_center.map(|x| -x);
        let ahead = cross(self.axis, from_center);
        std::array::from_fn(|i| {
            start[i]
                + turn.alpha * rise * self.axis[i]
                + to_center[i]
                + turn.cos * from_center[i]
                + turn.sin * ahead[i]
        })
    }

    /// Move a flat array of points.
    pub fn points(&self, start: &[f64], end: &[f64], alpha: f64) -> Result<Vec<f64>, CoreError> {
        let (starts, rest) = start.as_chunks::<3>();
        if start.len() != end.len() || !rest.is_empty() {
            return Err(CoreError::value_error("a path needs two arrays of points"));
        }
        let mut out = Vec::with_capacity(start.len());
        for ((start, end), turn) in
            starts
                .iter()
                .zip(end.as_chunks::<3>().0)
                .zip(self.turns(alpha, 0, starts.len()))
        {
            out.extend_from_slice(&self.point(turn, *start, *end));
        }
        Ok(out)
    }
}

/// What happens to a field which is not simply blended.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldRule {
    /// Counts something, so that a value between the two would mean nothing.
    KeepLarger,
    /// Three floats, a point which moves along an arc.
    Along(Arc<ArcPath>),
}

/// How to blend two buffers of the same dtype, which holds nothing but `f32`.
///
/// Animations blend with this, and so does the timeline when it repeats a blend
/// instead of storing what it came to. The bytes have to come out the same, so
/// there must be no second implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendRules {
    /// Floats per row.
    stride: usize,
    /// Where a field begins, how many floats it has, and its rule.
    fields: Vec<(usize, usize, FieldRule)>,
}

impl BlendRules {
    /// Sizes and offsets are in bytes.
    pub fn new(itemsize: usize, fields: Vec<(usize, usize, FieldRule)>) -> Result<Self, CoreError> {
        const SIZE: usize = size_of::<f32>();
        if itemsize == 0 || !itemsize.is_multiple_of(SIZE) {
            return Err(CoreError::value_error("only rows of f32 can be blended"));
        }
        let fields = fields
            .into_iter()
            .map(|(offset, len, rule)| {
                if !offset.is_multiple_of(SIZE)
                    || !len.is_multiple_of(SIZE)
                    || offset + len > itemsize
                    || (matches!(rule, FieldRule::Along(_)) && len != 3 * SIZE)
                {
                    return Err(CoreError::value_error("a blended field has a wrong size"));
                }
                Ok((offset / SIZE, len / SIZE, rule))
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            stride: itemsize / SIZE,
            fields,
        })
    }

    /// Blend two buffers into a third of the same size.
    pub fn blend(
        &self,
        left: &[u8],
        right: &[u8],
        alpha: f64,
        out: &mut [u8],
    ) -> Result<(), CoreError> {
        let rows = self.rows(left, right, out.len())?;
        self.blend_rows(left, right, alpha, 0, rows, out);
        Ok(())
    }

    /// Whether blending two buffers gives exactly these bytes.
    pub fn gives(&self, left: &[u8], right: &[u8], alpha: f64, bytes: &[u8]) -> bool {
        let Ok(rows) = self.rows(left, right, bytes.len()) else {
            return false;
        };
        let size = 4 * self.stride * ROWS_COMPARED;
        let mut blended = vec![0; size.min(bytes.len())];
        left.chunks(size)
            .zip(right.chunks(size))
            .zip(bytes.chunks(size))
            .enumerate()
            .all(|(index, ((left, right), bytes))| {
                let out = &mut blended[..bytes.len()];
                self.blend_rows(left, right, alpha, index * ROWS_COMPARED, rows, out);
                *out == *bytes
            })
    }

    fn rows(&self, left: &[u8], right: &[u8], len: usize) -> Result<usize, CoreError> {
        if left.len() != len || right.len() != len || !len.is_multiple_of(4 * self.stride) {
            return Err(CoreError::value_error(
                "blend arrays must have the same length",
            ));
        }
        Ok(len / (4 * self.stride))
    }

    /// Blend a run of rows, of which the first is number `first` out of `rows`.
    fn blend_rows(
        &self,
        left: &[u8],
        right: &[u8],
        alpha: f64,
        first: usize,
        rows: usize,
        out: &mut [u8],
    ) {
        // Read from bytes, which have no alignment to rely on
        let left = left.as_chunks::<4>().0;
        let right = right.as_chunks::<4>().0;
        let out = out.as_chunks_mut::<4>().0;
        let weight = alpha as f32;
        let rest = 1.0 - weight;
        for ((out, left), right) in out.iter_mut().zip(left).zip(right) {
            let (a, b) = (f32::from_le_bytes(*left), f32::from_le_bytes(*right));
            let blended = a * rest + b * weight;
            // Two equal values would come out a rounding step away from both
            *out = (if a == b { a } else { blended }).to_le_bytes();
        }
        for (offset, len, rule) in &self.fields {
            let field = *offset..offset + len;
            let ends = left
                .chunks_exact(self.stride)
                .zip(right.chunks_exact(self.stride));
            let outs = out.chunks_exact_mut(self.stride);
            match rule {
                FieldRule::KeepLarger => {
                    for (out, (left, right)) in outs.zip(ends) {
                        for index in field.clone() {
                            let a = f32::from_le_bytes(left[index]);
                            let b = f32::from_le_bytes(right[index]);
                            out[index] = a.max(b).to_le_bytes();
                        }
                    }
                }
                FieldRule::Along(path) => {
                    let point = |row: &[[u8; 4]]| -> [f64; 3] {
                        std::array::from_fn(|i| f64::from(f32::from_le_bytes(row[offset + i])))
                    };
                    let turns = path.turns(alpha, first, rows);
                    for ((out, (left, right)), turn) in outs.zip(ends).zip(turns) {
                        let moved = path.point(turn, point(left), point(right));
                        for (out, value) in out[field.clone()].iter_mut().zip(moved) {
                            *out = (value as f32).to_le_bytes();
                        }
                    }
                }
            }
        }
    }
}

/// Resize rows of a 2D float64 array by linear interpolation.
///
/// Matches `phanimlib.utils.iterables.resize_with_interpolation` for 2D
/// arrays: constant arrays repeat their first row, and other arrays use
/// `np.linspace(0, n - 1, length)` sample positions.
pub fn resize_with_interpolation_f64(
    values: &[f64],
    dim: usize,
    length: usize,
) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || !values.len().is_multiple_of(dim) {
        return Err(CoreError::value_error("invalid array shape"));
    }
    let rows = values.len() / dim;
    if rows == length {
        return Ok(values.to_vec());
    }
    if length == 0 {
        return Ok(Vec::new());
    }
    if rows == 0 {
        return Err(CoreError::value_error(
            "cannot resize an empty array with interpolation",
        ));
    }
    let first = &values[..dim];
    let constant = values.chunks_exact(dim).all(|row| row == first);
    if rows == 1 || constant {
        let mut out = Vec::with_capacity(length * dim);
        for _ in 0..length {
            out.extend_from_slice(first);
        }
        return Ok(out);
    }
    let mut out = Vec::with_capacity(length * dim);
    for i in 0..length {
        let t = if length == 1 {
            0.0
        } else {
            i as f64 * (rows - 1) as f64 / (length - 1) as f64
        };
        let lower = t.floor() as usize;
        let upper = t.ceil() as usize;
        let alpha = t - t.floor();
        let lo = &values[lower * dim..(lower + 1) * dim];
        let hi = &values[upper * dim..(upper + 1) * dim];
        for d in 0..dim {
            out.push((1.0 - alpha) * lo[d] + alpha * hi[d]);
        }
    }
    Ok(out)
}

/// Midpoint handles for a jagged polyline, as used by `set_points_as_corners`.
pub fn corner_handles(anchors: &[f64], dim: usize) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || !anchors.len().is_multiple_of(dim) {
        return Err(CoreError::value_error("invalid anchor array shape"));
    }
    let rows = anchors.len() / dim;
    if rows < 2 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity((rows - 1) * dim);
    for i in 0..rows - 1 {
        for d in 0..dim {
            out.push(0.5 * (anchors[i * dim + d] + anchors[(i + 1) * dim + d]));
        }
    }
    Ok(out)
}

/// A quadratic curve segment in a path fill.
struct Quad {
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
}

fn point_close(a: [f64; 2], b: [f64; 2], tolerance: f64) -> bool {
    (a[0] - b[0]).abs() <= tolerance && (a[1] - b[1]).abs() <= tolerance
}

/// Split raw `VMobject` path points into subpaths using the same null-curve
/// end rule as `VMobject.get_subpath_end_indices_from_points`.
fn subpath_end_indices(points: &[[f64; 3]]) -> Vec<usize> {
    let mut ends = Vec::new();
    if points.len() < 3 {
        return vec![points.len().saturating_sub(1)];
    }
    let curves = (points.len() - 1) / 2;
    for i in 0..curves {
        let a0 = points[2 * i];
        let h = points[2 * i + 1];
        let a1 = points[2 * i + 2];
        let on_anchor = a0 == h;
        let distinct_next = (h[0] - a1[0]).abs() > 1e-4
            || (h[1] - a1[1]).abs() > 1e-4
            || (h[2] - a1[2]).abs() > 1e-4;
        if on_anchor && distinct_next {
            ends.push(2 * i);
        }
    }
    ends.push(points.len() - 1);
    ends
}

fn build_quads(points: &[[f64; 3]]) -> Vec<Quad> {
    let mut quads = Vec::new();
    if points.len() < 3 {
        return quads;
    }
    let ends = subpath_end_indices(points);
    let mut starts = vec![0usize];
    starts.extend(
        ends.iter()
            .take(ends.len().saturating_sub(1))
            .map(|e| e + 2),
    );
    for (start, end) in starts.iter().zip(ends.iter()) {
        if end < start || end - start < 2 {
            continue;
        }
        let mut i = *start;
        while i + 2 <= *end {
            quads.push(Quad {
                p0: [points[i][0], points[i][1]],
                p1: [points[i + 1][0], points[i + 1][1]],
                p2: [points[i + 2][0], points[i + 2][1]],
            });
            i += 2;
        }
        // Filled paths are implicitly closed by Skia when the subpath does
        // not end where it started.
        let first = [points[*start][0], points[*start][1]];
        let last = [points[*end][0], points[*end][1]];
        if !point_close(first, last, 1e-8) {
            let mid = [(first[0] + last[0]) * 0.5, (first[1] + last[1]) * 0.5];
            quads.push(Quad {
                p0: last,
                p1: mid,
                p2: first,
            });
        }
    }
    quads
}

fn quad_x_at_t(q: &Quad, t: f64) -> f64 {
    let mt = 1.0 - t;
    mt * mt * q.p0[0] + 2.0 * mt * t * q.p1[0] + t * t * q.p2[0]
}

/// Winding contribution of one quadratic across the horizontal ray at `qy`.
///
/// The curve is treated as a monotonic piece between its y extrema so root
/// endpoints are not counted twice, matching the nonzero fill rule.
fn quad_winding(q: &Quad, qx: f64, qy: f64) -> i32 {
    let a = q.p0[1] - 2.0 * q.p1[1] + q.p2[1];
    let b = 2.0 * (q.p1[1] - q.p0[1]);
    let c = q.p0[1] - qy;
    let eps = 1e-14;
    let mut roots = [0.0_f64; 2];
    let mut root_count = 0usize;
    if a.abs() < eps {
        if b.abs() >= eps {
            let t = -c / b;
            if (0.0..1.0).contains(&t) {
                roots[0] = t;
                root_count = 1;
            }
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sqrt = disc.sqrt();
            for t in [(-b - sqrt) / (2.0 * a), (-b + sqrt) / (2.0 * a)] {
                if (0.0..1.0).contains(&t) && root_count < 2 {
                    // Deduplicate a double root at a tangent point.
                    if root_count == 0 || (t - roots[0]).abs() > 1e-12 {
                        roots[root_count] = t;
                        root_count += 1;
                    }
                }
            }
        }
    }
    let mut winding = 0;
    for t in roots.iter().take(root_count) {
        let t = *t;
        let x = quad_x_at_t(q, t);
        if x <= qx {
            continue;
        }
        // Direction across the ray: positive slope crosses upward.
        let dy = 2.0 * a * t + b;
        winding += if dy > 0.0 { 1 } else { -1 };
    }
    winding
}

/// Nonzero fill test for a `VMobject` path against query points.
///
/// `points` is `(N, 3)` raw VMobject point data and `queries` is `(M, 2)`.
/// This replaces the per-sample `pathops.Path.contains` loop in the colored
/// pencil style with an analytic quadratic scanline test.
pub fn path_contains(points: &[f64], queries: &[f64]) -> Result<Vec<bool>, CoreError> {
    if !points.len().is_multiple_of(3) {
        return Err(CoreError::value_error("points must have shape (N, 3)"));
    }
    if !queries.len().is_multiple_of(2) {
        return Err(CoreError::value_error("queries must have shape (M, 2)"));
    }
    let path: Vec<[f64; 3]> = points.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    let quads = build_quads(&path);
    let mut result = Vec::with_capacity(queries.len() / 2);
    for query in queries.chunks_exact(2) {
        let (qx, qy) = (query[0], query[1]);
        let mut winding = 0;
        for quad in &quads {
            winding += quad_winding(quad, qx, qy);
        }
        result.push(winding != 0);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_points_scales_about_point() {
        let points = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let matrix = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
        let offset = [0.0, 0.0, 0.0];
        let about = [1.0, 1.0, 1.0];
        let out = transform_points(&points, 3, &matrix, 3, &offset, Some(&about)).unwrap();
        assert_eq!(out, vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0]);
    }

    #[test]
    fn resize_interpolates_and_handles_constants() {
        let out = resize_with_interpolation_f64(&[0.0, 1.0, 2.0], 1, 5).unwrap();
        assert_eq!(out, vec![0.0, 0.5, 1.0, 1.5, 2.0]);
        let constant = resize_with_interpolation_f64(&[3.0, 3.0], 1, 3).unwrap();
        assert_eq!(constant, vec![3.0, 3.0, 3.0]);
    }

    #[test]
    fn path_contains_matches_inside_square() {
        // A unit square from 0..1 built as three quadratic edges plus closure.
        let points = [
            0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 1.0, 1.0, 0.0, 0.5, 1.0,
            0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0,
        ];
        let queries = [0.5, 0.5, 2.0, 0.5, 0.1, 0.9, -0.1, 0.5];
        let mask = path_contains(&points, &queries).unwrap();
        assert_eq!(mask, vec![true, false, true, false]);
    }

    fn bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn blended(rules: &BlendRules, left: &[f32], right: &[f32], alpha: f64) -> Vec<f32> {
        let mut out = vec![0; 4 * left.len()];
        rules
            .blend(&bytes(left), &bytes(right), alpha, &mut out)
            .unwrap();
        assert!(rules.gives(&bytes(left), &bytes(right), alpha, &out));
        let floats = out.as_chunks::<4>().0;
        floats.iter().map(|x| f32::from_le_bytes(*x)).collect()
    }

    #[test]
    fn equal_values_are_not_rounded() {
        let rules = BlendRules::new(4, Vec::new()).unwrap();
        let left: Vec<f32> = (1..200_u8).map(|i| 0.1 * f32::from(i)).collect();
        for step in 0..=60 {
            let alpha = f64::from(step) / 60.0;
            assert_eq!(blended(&rules, &left, &left, alpha), left);
        }
        assert_eq!(
            blended(&rules, &[1.0, 2.0, 4.0], &[3.0, 4.0, 8.0], 0.25),
            [1.5, 2.5, 5.0]
        );
    }

    #[test]
    fn each_field_follows_its_own_rule() {
        // A half circle about the z axis, a count and a plain value
        let arc = Arc::new(ArcPath::new(vec![std::f64::consts::PI], [0.0, 0.0, 2.0]).unwrap());
        let fields = vec![
            (0, 12, FieldRule::Along(arc)),
            (12, 4, FieldRule::KeepLarger),
        ];
        let rules = BlendRules::new(20, fields).unwrap();
        let left = [1.0, 0.0, 5.0, 2.0, 0.0];
        let right = [-1.0, 0.0, 5.0, 7.0, 1.0];
        let out = blended(&rules, &left, &right, 0.5);
        for (value, expected) in out.iter().zip([0.0, 1.0, 5.0, 7.0, 0.5]) {
            assert!((value - expected).abs() < 1e-6, "{out:?}");
        }
        assert!(BlendRules::new(20, vec![(12, 12, FieldRule::KeepLarger)]).is_err());
    }

    #[test]
    fn a_range_of_angles_is_spread_over_the_points() {
        let arc = ArcPath::new(vec![0.0, 2.0], [0.0, 0.0, 1.0]).unwrap();
        // Halfway along, a point is off its straight path by half of tan(angle / 4)
        let start = [0.0; 15];
        let end: Vec<f64> = [1.0, 0.0, 0.0].repeat(5);
        let out = arc.points(&start, &end, 0.5).unwrap();
        for (point, angle) in out.chunks(3).zip([SMALLEST_ARC, 0.5, 1.0, 1.5, 2.0]) {
            assert!((point[0] - 0.5).abs() < 1e-9);
            assert!((point[1] + 0.5 * (angle / 4.0).tan()).abs() < 1e-9);
        }
    }

    #[test]
    fn an_arc_goes_straight_along_its_axis() {
        let arc = ArcPath::new(vec![1.0], [0.0, 0.0, 1.0]).unwrap();
        let (start, end) = ([0.0, 0.0, 1.0], [2.0, 0.0, 5.0]);
        for (alpha, height) in [(0.0, 1.0), (0.25, 2.0), (1.0, 5.0)] {
            let out = arc.points(&start, &end, alpha).unwrap();
            assert!((out[2] - height).abs() < 1e-9, "{out:?}");
        }
        let out = arc.points(&start, &end, 1.0).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-9 && out[1].abs() < 1e-9);
    }

    #[test]
    fn rows_are_compared_in_their_place() {
        // The angles depend on the row, and the last block of rows is not full
        let rows = 2 * ROWS_COMPARED + 7;
        let arc = Arc::new(ArcPath::new(vec![0.5, 2.5], [0.0, 0.0, 1.0]).unwrap());
        let rules = BlendRules::new(12, vec![(0, 12, FieldRule::Along(arc))]).unwrap();
        let left: Vec<f32> = (0..3 * rows).map(|i| i as f32 * 0.01).collect();
        let right: Vec<f32> = left.iter().map(|x| x.cos()).collect();
        let mut out = bytes(&blended(&rules, &left, &right, 0.3));
        *out.last_mut().unwrap() ^= 1;
        assert!(!rules.gives(&bytes(&left), &bytes(&right), 0.3, &out));
        assert!(!rules.gives(&bytes(&left), &bytes(&right[3..]), 0.3, &out));
    }
}
