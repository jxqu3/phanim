//! Vectorized geometry kernels for phase 2D.
//!
//! These functions back the Python `Mobject`/`VMobject`, `StructuredArray`,
//! `iterables` and `ColoredPencilStyle` fast paths. They operate on plain
//! flat row-major buffers so they can be shared by the PyO3 bindings and the
//! import crate without depending on NumPy.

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

/// Single-pass in-place float32 blend matching
/// `np.multiply(a, 1 - alpha, out=out); np.add(out, alpha * b, out=out)`.
pub fn blend_f32_into(
    left: &[f32],
    right: &[f32],
    alpha: f32,
    out: &mut [f32],
) -> Result<(), CoreError> {
    if left.len() != right.len() || left.len() != out.len() {
        return Err(CoreError::value_error(
            "blend arrays must have the same length",
        ));
    }
    let one_minus = 1.0_f32 - alpha;
    for i in 0..out.len() {
        let blended = left[i] * one_minus;
        out[i] = blended + alpha * right[i];
    }
    Ok(())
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

    #[test]
    fn blend_uses_float32_arithmetic() {
        let mut out = [0.0_f32; 3];
        blend_f32_into(&[1.0, 2.0, 4.0], &[3.0, 4.0, 8.0], 0.25, &mut out).unwrap();
        assert_eq!(out, [1.5, 2.5, 5.0]);
    }
}
