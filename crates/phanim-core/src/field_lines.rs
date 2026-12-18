//! Field-line tracing kernels for `FieldLines`.
//!
//! The accurate fixed-step RK4 solver and the fast adaptive RK4 solver are
//! direct ports of `phanimlib/mobject/vector_field.py`. Stop rules, loop order
//! and constants must stay equal to the Python reference so both engines give
//! the same paths within floating-point tolerance.

const FAST_MAX_STEP: f64 = 0.3;
const FAST_MIN_STEP: f64 = 0.01;
const FAST_INITIAL_STEP: f64 = 0.1;
const FAST_MAX_TURN: f64 = std::f64::consts::PI / 4.5; // 40 degrees
const FAST_TARGET_TURN: f64 = std::f64::consts::PI / 22.5; // 8 degrees

/// Solver settings for one `FieldLines` instance.
#[derive(Clone, Debug)]
pub struct FieldTraceConfig {
    pub quality_is_fast: bool,
    pub step_size: f64,
    pub max_steps: usize,
    pub max_length: Option<f64>,
    pub min_magnitude: f64,
    pub range_low: Vec<f64>,
    pub range_high: Vec<f64>,
}

/// Linear coordinate-system map cached by the Python `FieldLines` facade.
///
/// `basis_t` has shape `(dim, 3)` row-major, `pinv_t` has shape `(3, dim)`
/// row-major, `point_offset` has length 3 and `coord_offset` length `dim`.
#[derive(Clone, Debug)]
pub struct AffineMapping {
    pub dim: usize,
    pub basis_t: Vec<f64>,
    pub pinv_t: Vec<f64>,
    pub point_offset: [f64; 3],
    pub coord_offset: Vec<f64>,
}

impl AffineMapping {
    pub fn new(
        dim: usize,
        basis_t: Vec<f64>,
        pinv_t: Vec<f64>,
        point_offset: [f64; 3],
        coord_offset: Vec<f64>,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("affine mapping needs at least one coordinate dimension".to_string());
        }
        if basis_t.len() != dim * 3 || pinv_t.len() != 3 * dim || coord_offset.len() != dim {
            return Err("affine mapping arrays have inconsistent shapes".to_string());
        }
        Ok(Self {
            dim,
            basis_t,
            pinv_t,
            point_offset,
            coord_offset,
        })
    }
}

/// Result of tracing every initial row.
#[derive(Clone, Debug)]
pub struct TraceOutput {
    pub paths: Vec<Vec<[f64; 3]>>,
    pub magnitudes: Vec<Vec<f64>>,
}

/// Evaluates the field in coordinate space.
///
/// Receives row-major coordinates of shape `(rows, dim)` and must return
/// row-major field vectors of the same shape.
pub type FieldEvaluator<'a> = dyn FnMut(&[f64], usize) -> Result<Vec<f64>, String> + 'a;

struct FieldSample {
    units: Vec<[f64; 3]>,
    speeds: Vec<f64>,
    coords: Vec<f64>,
}

fn field_at_points(
    points: &[[f64; 3]],
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
) -> Result<FieldSample, String> {
    let n = points.len();
    let dim = affine.dim;
    let mut coords = vec![0.0; n * dim];
    for (row, point) in points.iter().enumerate() {
        for (d, &offset) in affine.coord_offset.iter().enumerate() {
            let mut value = offset;
            for (axis, &p) in point.iter().enumerate() {
                value += p * affine.pinv_t[axis * dim + d];
            }
            coords[row * dim + d] = value;
        }
    }
    let out = evaluator(&coords, dim)?;
    if out.len() != n * dim {
        return Err(format!(
            "field returned {} values, expected {}",
            out.len(),
            n * dim
        ));
    }
    let mut units = vec![[0.0_f64; 3]; n];
    let mut speeds = vec![0.0_f64; n];
    for row in 0..n {
        let base = row * dim;
        let mut vector = [0.0_f64; 3];
        for d in 0..dim {
            let component = out[base + d];
            for (axis, slot) in vector.iter_mut().enumerate() {
                *slot += component * affine.basis_t[d * 3 + axis];
            }
        }
        let speed = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        speeds[row] = speed;
        if speed > 0.0 {
            units[row] = [vector[0] / speed, vector[1] / speed, vector[2] / speed];
        }
    }
    Ok(FieldSample {
        units,
        speeds,
        coords,
    })
}

fn inside_ranges(coords: &[f64], row: usize, config: &FieldTraceConfig) -> bool {
    let dim = config.range_low.len();
    let base = row * dim;
    for d in 0..dim {
        let value = coords[base + d];
        if value < config.range_low[d] - 1e-9 || value > config.range_high[d] + 1e-9 {
            return false;
        }
    }
    true
}

fn add_scaled(point: [f64; 3], delta: [f64; 3], factor: f64) -> [f64; 3] {
    [
        point[0] + delta[0] * factor,
        point[1] + delta[1] * factor,
        point[2] + delta[2] * factor,
    ]
}

fn rk4_body(
    points: &[[f64; 3]],
    k1: &[[f64; 3]],
    signed_h: &[f64],
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
) -> Result<(Vec<[f64; 3]>, FieldSample), String> {
    let n = points.len();
    let mut stage = Vec::with_capacity(n);
    for i in 0..n {
        stage.push(add_scaled(points[i], k1[i], 0.5 * signed_h[i]));
    }
    let k2 = field_at_points(&stage, affine, evaluator)?.units;
    for i in 0..n {
        stage[i] = add_scaled(points[i], k2[i], 0.5 * signed_h[i]);
    }
    let k3 = field_at_points(&stage, affine, evaluator)?.units;
    for i in 0..n {
        stage[i] = add_scaled(points[i], k3[i], signed_h[i]);
    }
    let k4 = field_at_points(&stage, affine, evaluator)?.units;
    let mut new_points = Vec::with_capacity(n);
    for i in 0..n {
        let factor = signed_h[i] / 6.0;
        let mut point = [0.0; 3];
        for axis in 0..3 {
            point[axis] = points[i][axis]
                + factor * (k1[i][axis] + 2.0 * k2[i][axis] + 2.0 * k3[i][axis] + k4[i][axis]);
        }
        new_points.push(point);
    }
    let last = field_at_points(&new_points, affine, evaluator)?;
    Ok((new_points, last))
}

fn trace_accurate(
    initial_points: &[[f64; 3]],
    signs: &[f64],
    config: &FieldTraceConfig,
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
    step_abs: f64,
) -> Result<TraceOutput, String> {
    let n_rows = initial_points.len();
    let initial = field_at_points(initial_points, affine, evaluator)?;
    let mut paths: Vec<Vec<[f64; 3]>> = initial_points.iter().map(|p| vec![*p]).collect();
    let mut magnitudes: Vec<Vec<f64>> = initial.speeds.iter().map(|speed| vec![*speed]).collect();

    let mut active: Vec<usize> = (0..n_rows)
        .filter(|&i| initial.speeds[i] > config.min_magnitude)
        .collect();
    if active.is_empty() {
        return Ok(TraceOutput { paths, magnitudes });
    }
    let mut points: Vec<[f64; 3]> = active.iter().map(|&i| initial_points[i]).collect();
    let mut active_signs: Vec<f64> = active.iter().map(|&i| signs[i]).collect();
    let mut k1: Vec<[f64; 3]> = active.iter().map(|&i| initial.units[i]).collect();
    let mut lengths = vec![0.0_f64; active.len()];

    for _ in 0..config.max_steps {
        if active.is_empty() {
            break;
        }
        let signed_step: Vec<f64> = active_signs.iter().map(|sign| step_abs * sign).collect();
        let (new_points, sample) = rk4_body(&points, &k1, &signed_step, affine, evaluator)?;
        let keep: Vec<bool> = (0..active.len())
            .map(|local| {
                if !inside_ranges(&sample.coords, local, config) {
                    return false;
                }
                if sample.speeds[local] <= config.min_magnitude {
                    return false;
                }
                if let Some(max_length) = config.max_length
                    && lengths[local] + step_abs > max_length + 1e-12
                {
                    return false;
                }
                true
            })
            .collect();
        if !keep.iter().any(|&k| k) {
            break;
        }
        for local in 0..active.len() {
            if !keep[local] {
                continue;
            }
            let index = active[local];
            paths[index].push(new_points[local]);
            magnitudes[index].push(sample.speeds[local]);
        }
        let kept: Vec<usize> = (0..active.len()).filter(|&local| keep[local]).collect();
        active = kept.iter().map(|&local| active[local]).collect();
        points = kept.iter().map(|&local| new_points[local]).collect();
        active_signs = kept.iter().map(|&local| active_signs[local]).collect();
        k1 = kept.iter().map(|&local| sample.units[local]).collect();
        lengths = kept
            .iter()
            .map(|&local| lengths[local] + step_abs)
            .collect();
    }
    Ok(TraceOutput { paths, magnitudes })
}

fn trace_adaptive(
    initial_points: &[[f64; 3]],
    signs: &[f64],
    config: &FieldTraceConfig,
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
) -> Result<TraceOutput, String> {
    let n_rows = initial_points.len();
    let initial = field_at_points(initial_points, affine, evaluator)?;
    let mut paths: Vec<Vec<[f64; 3]>> = initial_points.iter().map(|p| vec![*p]).collect();
    let mut magnitudes: Vec<Vec<f64>> = initial.speeds.iter().map(|speed| vec![*speed]).collect();

    let mut budget = config.step_size * config.max_steps as f64;
    if let Some(max_length) = config.max_length {
        budget = budget.min(max_length);
    }
    let start_h = FAST_INITIAL_STEP.min(FAST_MAX_STEP).min(budget);
    let mut active: Vec<usize> = (0..n_rows)
        .filter(|&i| initial.speeds[i] > config.min_magnitude)
        .collect();
    if active.is_empty() || config.max_steps == 0 || start_h < FAST_MIN_STEP {
        return Ok(TraceOutput { paths, magnitudes });
    }

    let mut points: Vec<[f64; 3]> = active.iter().map(|&i| initial_points[i]).collect();
    let mut active_signs: Vec<f64> = active.iter().map(|&i| signs[i]).collect();
    let mut k1: Vec<[f64; 3]> = active.iter().map(|&i| initial.units[i]).collect();
    let mut active_h = vec![start_h; active.len()];
    let mut lengths = vec![0.0_f64; active.len()];
    let mut steps = vec![0_usize; active.len()];

    loop {
        if active.is_empty() {
            break;
        }
        let current_h = active_h.clone();
        let signed_h: Vec<f64> = current_h
            .iter()
            .zip(&active_signs)
            .map(|(h, sign)| h * sign)
            .collect();
        let (new_points, sample) = rk4_body(&points, &k1, &signed_h, affine, evaluator)?;

        let mut keep = vec![false; active.len()];
        let mut accepted = vec![false; active.len()];
        let mut new_lengths = lengths.clone();
        let mut next_h = current_h.clone();
        for local in 0..active.len() {
            let proposed_len = lengths[local] + current_h[local];
            let dot = k1[local][0] * sample.units[local][0]
                + k1[local][1] * sample.units[local][1]
                + k1[local][2] * sample.units[local][2];
            let turn = dot.clamp(-1.0, 1.0).acos();
            let in_range = inside_ranges(&sample.coords, local, config)
                && sample.speeds[local] > config.min_magnitude
                && proposed_len <= budget + 1e-12
                && steps[local] < config.max_steps;
            if !in_range {
                continue;
            }
            if turn > FAST_MAX_TURN + 1e-12 {
                // A sharp turn is a reason to take a smaller step, not to stop
                // the curve. Only give up once the minimum step is reached.
                if current_h[local] > FAST_MIN_STEP + 1e-12 {
                    keep[local] = true;
                    next_h[local] = (current_h[local] * 0.5).max(FAST_MIN_STEP);
                }
                continue;
            }
            accepted[local] = true;
            new_lengths[local] = proposed_len;
            let ratio = if turn > 1e-12 {
                FAST_TARGET_TURN / turn
            } else {
                2.0
            };
            let ratio = ratio.clamp(0.5, 2.0);
            let raw_next_h = current_h[local] * ratio;
            let remaining = budget - new_lengths[local];
            let mut candidate = raw_next_h.clamp(FAST_MIN_STEP, FAST_MAX_STEP);
            candidate = candidate.min(remaining);
            next_h[local] = candidate;
            keep[local] = raw_next_h > FAST_MIN_STEP + 1e-12
                && remaining >= FAST_MIN_STEP - 1e-12
                && (steps[local] + 1) < config.max_steps;
        }
        if !keep.iter().any(|&k| k) && !accepted.iter().any(|&a| a) {
            break;
        }
        for local in 0..active.len() {
            if !accepted[local] {
                continue;
            }
            let index = active[local];
            paths[index].push(new_points[local]);
            magnitudes[index].push(sample.speeds[local]);
        }
        if !keep.iter().any(|&k| k) {
            break;
        }
        let chosen: Vec<usize> = (0..active.len()).filter(|&local| keep[local]).collect();
        active = chosen.iter().map(|&local| active[local]).collect();
        points = chosen
            .iter()
            .map(|&local| {
                if accepted[local] {
                    new_points[local]
                } else {
                    points[local]
                }
            })
            .collect();
        active_signs = chosen.iter().map(|&local| active_signs[local]).collect();
        k1 = chosen
            .iter()
            .map(|&local| {
                if accepted[local] {
                    sample.units[local]
                } else {
                    k1[local]
                }
            })
            .collect();
        active_h = chosen.iter().map(|&local| next_h[local]).collect();
        lengths = chosen
            .iter()
            .map(|&local| {
                if accepted[local] {
                    new_lengths[local]
                } else {
                    lengths[local]
                }
            })
            .collect();
        steps = chosen
            .iter()
            .map(|&local| steps[local] + usize::from(accepted[local]))
            .collect();
    }
    Ok(TraceOutput { paths, magnitudes })
}

/// Trace all initial rows. `step_abs_override` forces fixed-step accuracy with
/// a caller-provided step, used by `FieldLines.integrate(step)`.
pub fn trace_field_lines(
    initial_points: &[[f64; 3]],
    signs: &[f64],
    config: &FieldTraceConfig,
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
    step_abs_override: Option<f64>,
) -> Result<TraceOutput, String> {
    if initial_points.len() != signs.len() {
        return Err(format!(
            "got {} initial points but {} signs",
            initial_points.len(),
            signs.len()
        ));
    }
    if config.range_low.len() != affine.dim || config.range_high.len() != affine.dim {
        return Err("range arrays do not match the coordinate dimension".to_string());
    }
    if config.quality_is_fast && step_abs_override.is_none() {
        trace_adaptive(initial_points, signs, config, affine, evaluator)
    } else {
        let step_abs = step_abs_override.unwrap_or(config.step_size.abs());
        trace_accurate(initial_points, signs, config, affine, evaluator, step_abs)
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Build quadratic Bezier control points (anchor, handle, anchor, ...) with
/// tangent-intersection handles clamped to each segment length.
pub fn smooth_path_points(anchors: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n = anchors.len();
    if n <= 1 {
        return anchors.to_vec();
    }
    let mut out = vec![[0.0; 3]; 2 * n - 1];
    if n == 2 {
        out[0] = anchors[0];
        out[1] = [
            0.5 * (anchors[0][0] + anchors[1][0]),
            0.5 * (anchors[0][1] + anchors[1][1]),
            0.5 * (anchors[0][2] + anchors[1][2]),
        ];
        out[2] = anchors[1];
        return out;
    }
    let mut unit = Vec::with_capacity(n - 1);
    let mut seg_len = Vec::with_capacity(n - 1);
    for pair in anchors.windows(2) {
        let d = [
            pair[1][0] - pair[0][0],
            pair[1][1] - pair[0][1],
            pair[1][2] - pair[0][2],
        ];
        let len = norm3(d);
        seg_len.push(len);
        if len > 1e-12 {
            unit.push([d[0] / len, d[1] / len, d[2] / len]);
        } else {
            unit.push([0.0; 3]);
        }
    }
    let mut tangents = vec![[0.0; 3]; n];
    tangents[0] = unit[0];
    tangents[n - 1] = unit[n - 2];
    for i in 1..n - 1 {
        let sum = [
            unit[i - 1][0] + unit[i][0],
            unit[i - 1][1] + unit[i][1],
            unit[i - 1][2] + unit[i][2],
        ];
        let len = norm3(sum);
        tangents[i] = if len < 1e-12 {
            unit[i - 1]
        } else {
            [sum[0] / len, sum[1] / len, sum[2] / len]
        };
    }
    for i in 0..n - 1 {
        let p0 = anchors[i];
        let p1 = anchors[i + 1];
        let t0 = tangents[i];
        let t1 = tangents[i + 1];
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let a12 = dot3(t0, t1);
        let b1 = dot3(t0, d);
        let b2 = dot3(t1, d);
        let det = 1.0 - a12 * a12;
        let (a, b) = if det.abs() > 1e-8 {
            ((b1 - b2 * a12) / det, (b2 - a12 * b1) / det)
        } else {
            (0.5 * seg_len[i], 0.5 * seg_len[i])
        };
        let a = a.clamp(0.0, seg_len[i]);
        let b = b.clamp(0.0, seg_len[i]);
        let handle = [
            0.5 * ((p0[0] + a * t0[0]) + (p1[0] - b * t1[0])),
            0.5 * ((p0[1] + a * t0[1]) + (p1[1] - b * t1[1])),
            0.5 * ((p0[2] + a * t0[2]) + (p1[2] - b * t1[2])),
        ];
        out[2 * i] = p0;
        out[2 * i + 1] = handle;
    }
    out[2 * n - 2] = anchors[n - 1];
    out
}

/// Resample magnitudes onto the quadratic control-point rows by linear
/// interpolation over normalized arc position.
pub fn resample_control_values(kept: &[f64], count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if kept.len() <= 1 {
        let value = kept.first().copied().unwrap_or(0.0);
        return vec![value; count];
    }
    let last = (kept.len() - 1) as f64;
    (0..count)
        .map(|i| {
            let t = if count <= 1 {
                0.0
            } else {
                i as f64 / (count - 1) as f64
            };
            let position = t * last;
            let low = (position.floor() as usize).min(kept.len() - 1);
            let high = (low + 1).min(kept.len() - 1);
            let frac = position - low as f64;
            kept[low] + (kept[high] - kept[low]) * frac
        })
        .collect()
}

/// Sample a quadratic chain at 4 points per segment plus the final endpoint.
pub fn sample_drawn_curve(
    control: &[[f64; 3]],
    values: &[f64],
    with_values: bool,
) -> (Vec<[f64; 3]>, Vec<f64>) {
    if control.len() <= 1 {
        let mut sampled_values = Vec::new();
        if with_values && !values.is_empty() {
            sampled_values.push(values[0]);
        }
        return (control.to_vec(), sampled_values);
    }
    let segments = (control.len() - 1) / 2;
    let mut points = Vec::with_capacity(segments * 4 + 1);
    let mut sampled_values = if with_values {
        Vec::with_capacity(segments * 4 + 1)
    } else {
        Vec::new()
    };
    let ts = [0.0_f64, 0.25, 0.5, 0.75];
    for s in 0..segments {
        let p0 = control[2 * s];
        let handle = control[2 * s + 1];
        let p1 = control[2 * s + 2];
        for &t in &ts {
            let omt = 1.0 - t;
            let w0 = omt * omt;
            let w1 = 2.0 * omt * t;
            let w2 = t * t;
            points.push([
                w0 * p0[0] + w1 * handle[0] + w2 * p1[0],
                w0 * p0[1] + w1 * handle[1] + w2 * p1[1],
                w0 * p0[2] + w1 * handle[2] + w2 * p1[2],
            ]);
            if with_values && values.len() == control.len() {
                let v0 = values[2 * s];
                let vh = values[2 * s + 1];
                let v1 = values[2 * s + 2];
                sampled_values.push(w0 * v0 + w1 * vh + w2 * v1);
            }
        }
    }
    let last = control[control.len() - 1];
    points.push(last);
    if with_values && values.len() == control.len() {
        sampled_values.push(values[values.len() - 1]);
    }
    (points, sampled_values)
}

/// Collect arrow centers, unit directions and magnitudes along one drawn path.
///
/// `phase` shifts the spacing grid per line so arrows from lines that start at
/// the same point do not pile up in rings or overlap near that point.
pub fn collect_arrow_samples(
    path: &[[f64; 3]],
    values: &[f64],
    spacing: f64,
    phase: f64,
    centers: &mut Vec<[f64; 3]>,
    directions: &mut Vec<[f64; 3]>,
    arrow_values: &mut Vec<f64>,
) {
    if path.len() < 2 || spacing <= 0.0 {
        return;
    }
    let with_values = values.len() == path.len();
    let mut arc = Vec::with_capacity(path.len());
    arc.push(0.0);
    for pair in path.windows(2) {
        let d = [
            pair[1][0] - pair[0][0],
            pair[1][1] - pair[0][1],
            pair[1][2] - pair[0][2],
        ];
        let last = *arc.last().unwrap_or(&0.0);
        arc.push(last + norm3(d));
    }
    let total = *arc.last().unwrap_or(&0.0);
    if total < 1e-9 {
        return;
    }
    let start = 0.5 * spacing + phase.rem_euclid(0.5 * spacing);
    let mut k = 0usize;
    loop {
        let distance = start + k as f64 * spacing;
        if distance >= total {
            break;
        }
        let mut idx = arc.partition_point(|&value| value < distance);
        idx = idx.clamp(1, path.len() - 1);
        let d = [
            path[idx][0] - path[idx - 1][0],
            path[idx][1] - path[idx - 1][1],
            path[idx][2] - path[idx - 1][2],
        ];
        let len = norm3(d);
        if len >= 1e-9 {
            centers.push(path[idx]);
            directions.push([d[0] / len, d[1] / len, d[2] / len]);
            if with_values {
                arrow_values.push(values.get(idx).copied().unwrap_or(0.0));
            }
        }
        k += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_affine() -> AffineMapping {
        // 2D flat plane: point = (x, y, 0), coordinate = (x, y).
        AffineMapping::new(
            2,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            vec![0.0, 0.0],
        )
        .unwrap()
    }

    fn config(step_size: f64, max_steps: usize, fast: bool) -> FieldTraceConfig {
        FieldTraceConfig {
            quality_is_fast: fast,
            step_size,
            max_steps,
            max_length: None,
            min_magnitude: 0.0,
            range_low: vec![-3.0, -3.0],
            range_high: vec![3.0, 3.0],
        }
    }

    #[test]
    fn rotation_field_traces_a_circle() {
        let affine = identity_affine();
        let cfg = config(0.01, 40, false);
        let initial = [[1.0, 0.0, 0.0]];
        let signs = [1.0];
        let mut evaluator = |coords: &[f64], dim: usize| -> Result<Vec<f64>, String> {
            assert_eq!(dim, 2);
            let mut out = Vec::with_capacity(coords.len());
            for row in coords.chunks_exact(dim) {
                out.push(-row[1]);
                out.push(row[0]);
            }
            Ok(out)
        };
        let result =
            trace_field_lines(&initial, &signs, &cfg, &affine, &mut evaluator, None).unwrap();
        assert_eq!(result.paths.len(), 1);
        for point in &result.paths[0] {
            let radius = (point[0] * point[0] + point[1] * point[1]).sqrt();
            assert!((radius - 1.0).abs() < 1e-6);
        }
        assert_eq!(result.paths[0].len(), 41);
        assert_eq!(result.magnitudes[0].len(), 41);
    }

    #[test]
    fn adaptive_solver_keeps_the_length_budget() {
        let affine = identity_affine();
        let cfg = config(0.02, 100, true);
        let initial = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let signs = [1.0, 1.0];
        let mut evaluator = |coords: &[f64], _dim: usize| -> Result<Vec<f64>, String> {
            let mut out = Vec::with_capacity(coords.len());
            for row in coords.chunks_exact(2) {
                out.push(-row[1]);
                out.push(row[0]);
            }
            Ok(out)
        };
        let result =
            trace_field_lines(&initial, &signs, &cfg, &affine, &mut evaluator, None).unwrap();
        let path = &result.paths[0];
        let mut total = 0.0;
        for pair in path.windows(2) {
            let dx = pair[1][0] - pair[0][0];
            let dy = pair[1][1] - pair[0][1];
            total += (dx * dx + dy * dy).sqrt();
        }
        assert!(total <= 2.0 + 1e-9);
        assert_eq!(result.paths[1].len(), 1);
    }

    #[test]
    fn malformed_shape_is_reported() {
        let affine = identity_affine();
        let cfg = config(0.1, 2, false);
        let initial = [[1.0, 0.0, 0.0]];
        let signs = [1.0];
        let mut evaluator =
            |_coords: &[f64], _dim: usize| -> Result<Vec<f64>, String> { Ok(vec![1.0]) };
        assert!(trace_field_lines(&initial, &signs, &cfg, &affine, &mut evaluator, None).is_err());
    }
}
