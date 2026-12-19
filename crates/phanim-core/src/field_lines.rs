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
pub type FieldEvaluator<'a> = dyn FnMut(&[f64], usize, &mut Vec<f64>) -> Result<(), String> + 'a;

/// Evaluate field speeds (magnitudes) at 3D world points.
pub fn field_speeds_at_points(
    points: &[[f64; 3]],
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
) -> Result<Vec<f64>, String> {
    let mut coords = Vec::new();
    let mut units = Vec::new();
    let mut speeds = Vec::new();
    let mut out = Vec::new();
    field_at_points_into(
        points,
        affine,
        evaluator,
        &mut coords,
        &mut units,
        &mut speeds,
        &mut out,
    )?;
    Ok(speeds)
}

fn inside_ranges(coords: &[f64], row: usize, config: &FieldTraceConfig) -> bool {
    let dim = config.range_low.len();
    let base = row * dim;
    for d in 0..dim {
        let value = coords[base + d];
        // Positive predicates: a NaN coordinate is not inside.
        if !(value >= config.range_low[d] - 1e-9 && value <= config.range_high[d] + 1e-9) {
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

struct TraceWorkspace {
    coords: Vec<f64>,
    out: Vec<f64>,
    units: Vec<[f64; 3]>,
    speeds: Vec<f64>,
    stage: Vec<[f64; 3]>,
    k2: Vec<[f64; 3]>,
    k3: Vec<[f64; 3]>,
    k4: Vec<[f64; 3]>,
    new_points: Vec<[f64; 3]>,
}

impl TraceWorkspace {
    fn new() -> Self {
        Self {
            coords: Vec::new(),
            out: Vec::new(),
            units: Vec::new(),
            speeds: Vec::new(),
            stage: Vec::new(),
            k2: Vec::new(),
            k3: Vec::new(),
            k4: Vec::new(),
            new_points: Vec::new(),
        }
    }
}

fn field_at_points_into(
    points: &[[f64; 3]],
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
    coords_buf: &mut Vec<f64>,
    units_buf: &mut Vec<[f64; 3]>,
    speeds_buf: &mut Vec<f64>,
    out_buf: &mut Vec<f64>,
) -> Result<(), String> {
    let n = points.len();
    let dim = affine.dim;
    coords_buf.clear();
    coords_buf.resize(n * dim, 0.0);
    match dim {
        1 => {
            let c = &affine.pinv_t;
            let off = affine.coord_offset[0];
            for (row, point) in points.iter().enumerate() {
                let mut value = off;
                value += point[0] * c[0];
                value += point[1] * c[1];
                value += point[2] * c[2];
                coords_buf[row] = value;
            }
        }
        2 => {
            let c = &affine.pinv_t;
            let off0 = affine.coord_offset[0];
            let off1 = affine.coord_offset[1];
            for (row, point) in points.iter().enumerate() {
                let mut v0 = off0;
                v0 += point[0] * c[0];
                v0 += point[1] * c[2];
                v0 += point[2] * c[4];
                let mut v1 = off1;
                v1 += point[0] * c[1];
                v1 += point[1] * c[3];
                v1 += point[2] * c[5];
                coords_buf[row * 2] = v0;
                coords_buf[row * 2 + 1] = v1;
            }
        }
        3 => {
            let c = &affine.pinv_t;
            let off0 = affine.coord_offset[0];
            let off1 = affine.coord_offset[1];
            let off2 = affine.coord_offset[2];
            for (row, point) in points.iter().enumerate() {
                let mut v0 = off0;
                v0 += point[0] * c[0];
                v0 += point[1] * c[3];
                v0 += point[2] * c[6];
                let mut v1 = off1;
                v1 += point[0] * c[1];
                v1 += point[1] * c[4];
                v1 += point[2] * c[7];
                let mut v2 = off2;
                v2 += point[0] * c[2];
                v2 += point[1] * c[5];
                v2 += point[2] * c[8];
                let base = row * 3;
                coords_buf[base] = v0;
                coords_buf[base + 1] = v1;
                coords_buf[base + 2] = v2;
            }
        }
        _ => {
            for (row, point) in points.iter().enumerate() {
                for (d, &offset) in affine.coord_offset.iter().enumerate() {
                    let mut value = offset;
                    for (axis, &p) in point.iter().enumerate() {
                        value += p * affine.pinv_t[axis * dim + d];
                    }
                    coords_buf[row * dim + d] = value;
                }
            }
        }
    }
    evaluator(coords_buf, dim, out_buf)?;
    if out_buf.len() != n * dim {
        return Err(format!(
            "field returned {} values, expected {}",
            out_buf.len(),
            n * dim
        ));
    }
    units_buf.clear();
    units_buf.resize(n, [0.0_f64; 3]);
    speeds_buf.clear();
    speeds_buf.resize(n, 0.0_f64);
    let basis = &affine.basis_t;
    for row in 0..n {
        let base = row * dim;
        let mut vector = [0.0_f64; 3];
        match dim {
            1 => {
                let c0 = out_buf[base];
                vector[0] += c0 * basis[0];
                vector[1] += c0 * basis[1];
                vector[2] += c0 * basis[2];
            }
            2 => {
                let c0 = out_buf[base];
                let c1 = out_buf[base + 1];
                vector[0] += c0 * basis[0];
                vector[1] += c0 * basis[1];
                vector[2] += c0 * basis[2];
                vector[0] += c1 * basis[3];
                vector[1] += c1 * basis[4];
                vector[2] += c1 * basis[5];
            }
            3 => {
                let c0 = out_buf[base];
                let c1 = out_buf[base + 1];
                let c2 = out_buf[base + 2];
                vector[0] += c0 * basis[0];
                vector[1] += c0 * basis[1];
                vector[2] += c0 * basis[2];
                vector[0] += c1 * basis[3];
                vector[1] += c1 * basis[4];
                vector[2] += c1 * basis[5];
                vector[0] += c2 * basis[6];
                vector[1] += c2 * basis[7];
                vector[2] += c2 * basis[8];
            }
            _ => {
                for d in 0..dim {
                    let component = out_buf[base + d];
                    for (axis, slot) in vector.iter_mut().enumerate() {
                        *slot += component * basis[d * 3 + axis];
                    }
                }
            }
        }
        let speed = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        speeds_buf[row] = speed;
        if speed > 0.0 {
            units_buf[row] = [vector[0] / speed, vector[1] / speed, vector[2] / speed];
        }
    }
    Ok(())
}

fn rk4_body_into(
    points: &[[f64; 3]],
    k1: &[[f64; 3]],
    signed_h: &[f64],
    affine: &AffineMapping,
    evaluator: &mut FieldEvaluator<'_>,
    ws: &mut TraceWorkspace,
) -> Result<(), String> {
    let n = points.len();
    ws.stage.clear();
    for i in 0..n {
        ws.stage
            .push(add_scaled(points[i], k1[i], 0.5 * signed_h[i]));
    }
    field_at_points_into(
        &ws.stage,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.k2,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    ws.stage.clear();
    for i in 0..n {
        ws.stage
            .push(add_scaled(points[i], ws.k2[i], 0.5 * signed_h[i]));
    }
    field_at_points_into(
        &ws.stage,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.k3,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    ws.stage.clear();
    for i in 0..n {
        ws.stage.push(add_scaled(points[i], ws.k3[i], signed_h[i]));
    }
    field_at_points_into(
        &ws.stage,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.k4,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    ws.new_points.clear();
    for i in 0..n {
        let factor = signed_h[i] / 6.0;
        let mut point = [0.0; 3];
        for axis in 0..3 {
            point[axis] = points[i][axis]
                + factor
                    * (k1[i][axis] + 2.0 * ws.k2[i][axis] + 2.0 * ws.k3[i][axis] + ws.k4[i][axis]);
        }
        ws.new_points.push(point);
    }
    field_at_points_into(
        &ws.new_points,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.units,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    Ok(())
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
    let mut ws = TraceWorkspace::new();
    field_at_points_into(
        initial_points,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.units,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    let mut paths: Vec<Vec<[f64; 3]>> = initial_points.iter().map(|p| vec![*p]).collect();
    let mut magnitudes: Vec<Vec<f64>> = ws.speeds.iter().map(|speed| vec![*speed]).collect();

    let mut active: Vec<usize> = (0..n_rows)
        .filter(|&i| ws.speeds[i] > config.min_magnitude)
        .collect();
    if active.is_empty() {
        return Ok(TraceOutput { paths, magnitudes });
    }
    let mut points: Vec<[f64; 3]> = active.iter().map(|&i| initial_points[i]).collect();
    let mut active_signs: Vec<f64> = active.iter().map(|&i| signs[i]).collect();
    let mut k1: Vec<[f64; 3]> = active.iter().map(|&i| ws.units[i]).collect();
    let mut lengths = vec![0.0_f64; active.len()];
    let mut signed_step = vec![0.0_f64; active.len()];

    for _ in 0..config.max_steps {
        if active.is_empty() {
            break;
        }
        for local in 0..active.len() {
            signed_step[local] = step_abs * active_signs[local];
        }
        rk4_body_into(&points, &k1, &signed_step, affine, evaluator, &mut ws)?;
        let mut write = 0usize;
        for local in 0..active.len() {
            if !inside_ranges(&ws.coords, local, config) {
                continue;
            }
            if !(ws.speeds[local].is_finite() && ws.speeds[local] > config.min_magnitude) {
                continue;
            }
            if !ws.new_points[local].iter().all(|value| value.is_finite()) {
                continue;
            }
            if let Some(max_length) = config.max_length
                && lengths[local] + step_abs > max_length + 1e-12
            {
                continue;
            }
            let index = active[local];
            paths[index].push(ws.new_points[local]);
            magnitudes[index].push(ws.speeds[local]);
            active[write] = index;
            points[write] = ws.new_points[local];
            active_signs[write] = active_signs[local];
            k1[write] = ws.units[local];
            lengths[write] = lengths[local] + step_abs;
            write += 1;
        }
        if write == 0 {
            break;
        }
        active.truncate(write);
        points.truncate(write);
        active_signs.truncate(write);
        k1.truncate(write);
        lengths.truncate(write);
        signed_step.truncate(write);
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
    let mut ws = TraceWorkspace::new();
    field_at_points_into(
        initial_points,
        affine,
        evaluator,
        &mut ws.coords,
        &mut ws.units,
        &mut ws.speeds,
        &mut ws.out,
    )?;
    let mut paths: Vec<Vec<[f64; 3]>> = initial_points.iter().map(|p| vec![*p]).collect();
    let mut magnitudes: Vec<Vec<f64>> = ws.speeds.iter().map(|speed| vec![*speed]).collect();

    let mut budget = config.step_size * config.max_steps as f64;
    if let Some(max_length) = config.max_length {
        budget = budget.min(max_length);
    }
    let start_h = FAST_INITIAL_STEP.min(FAST_MAX_STEP).min(budget);
    let mut active: Vec<usize> = (0..n_rows)
        .filter(|&i| ws.speeds[i] > config.min_magnitude)
        .collect();
    if active.is_empty() || config.max_steps == 0 || start_h < FAST_MIN_STEP {
        return Ok(TraceOutput { paths, magnitudes });
    }

    let mut points: Vec<[f64; 3]> = active.iter().map(|&i| initial_points[i]).collect();
    let mut active_signs: Vec<f64> = active.iter().map(|&i| signs[i]).collect();
    let mut k1: Vec<[f64; 3]> = active.iter().map(|&i| ws.units[i]).collect();
    let mut active_h = vec![start_h; active.len()];
    let mut lengths = vec![0.0_f64; active.len()];
    let mut steps = vec![0_usize; active.len()];
    let mut signed_h = vec![0.0_f64; active.len()];
    let mut keep = vec![false; active.len()];

    loop {
        if active.is_empty() {
            break;
        }
        for local in 0..active.len() {
            signed_h[local] = active_h[local] * active_signs[local];
            keep[local] = false;
        }
        rk4_body_into(&points, &k1, &signed_h, affine, evaluator, &mut ws)?;

        let mut any_keep = false;
        let mut any_accepted = false;
        for local in 0..active.len() {
            let current_h = active_h[local];
            let proposed_len = lengths[local] + current_h;
            let dot = k1[local][0] * ws.units[local][0]
                + k1[local][1] * ws.units[local][1]
                + k1[local][2] * ws.units[local][2];
            let turn = dot.clamp(-1.0, 1.0).acos();
            let in_range = inside_ranges(&ws.coords, local, config)
                && ws.speeds[local].is_finite()
                && ws.speeds[local] > config.min_magnitude
                && ws.new_points[local].iter().all(|value| value.is_finite())
                && proposed_len <= budget + 1e-12
                && steps[local] < config.max_steps;
            if !in_range {
                continue;
            }
            if turn > FAST_MAX_TURN + 1e-12 {
                // A sharp turn is a reason to take a smaller step, not to stop
                // the curve. Only give up once the minimum step is reached.
                if current_h > FAST_MIN_STEP + 1e-12 {
                    keep[local] = true;
                    any_keep = true;
                    active_h[local] = (current_h * 0.5).max(FAST_MIN_STEP);
                }
                continue;
            }
            any_accepted = true;
            let ratio = if turn > 1e-12 {
                FAST_TARGET_TURN / turn
            } else {
                2.0
            };
            let ratio = ratio.clamp(0.5, 2.0);
            let raw_next_h = current_h * ratio;
            let remaining = budget - proposed_len;
            let mut candidate = raw_next_h.clamp(FAST_MIN_STEP, FAST_MAX_STEP);
            candidate = candidate.min(remaining);
            active_h[local] = candidate;
            let next_step = steps[local] + 1;
            let keep_flag = raw_next_h > FAST_MIN_STEP + 1e-12
                && remaining >= FAST_MIN_STEP - 1e-12
                && next_step < config.max_steps;
            let index = active[local];
            paths[index].push(ws.new_points[local]);
            magnitudes[index].push(ws.speeds[local]);
            points[local] = ws.new_points[local];
            k1[local] = ws.units[local];
            lengths[local] = proposed_len;
            steps[local] = next_step;
            if keep_flag {
                keep[local] = true;
                any_keep = true;
            }
        }
        if !any_keep && !any_accepted {
            break;
        }
        if !any_keep {
            break;
        }
        let mut write = 0usize;
        for local in 0..active.len() {
            if !keep[local] {
                continue;
            }
            active[write] = active[local];
            points[write] = points[local];
            active_signs[write] = active_signs[local];
            k1[write] = k1[local];
            active_h[write] = active_h[local];
            lengths[write] = lengths[local];
            steps[write] = steps[local];
            write += 1;
        }
        active.truncate(write);
        points.truncate(write);
        active_signs.truncate(write);
        k1.truncate(write);
        active_h.truncate(write);
        lengths.truncate(write);
        steps.truncate(write);
        signed_h.truncate(write);
        keep.truncate(write);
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

/// Parallelized `trace_field_lines` for `Sync` evaluators (e.g. compiled IR).
/// Splits rows into independent chunks so output is bit-identical to
/// `trace_field_lines`.
pub fn trace_field_lines_parallel<F>(
    initial_points: &[[f64; 3]],
    signs: &[f64],
    config: &FieldTraceConfig,
    affine: &AffineMapping,
    evaluator: &F,
    step_abs_override: Option<f64>,
) -> Result<TraceOutput, String>
where
    F: Fn(&[f64], usize, &mut Vec<f64>) -> Result<(), String> + Sync,
{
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
    let n = initial_points.len();
    if n < 8 {
        let mut eval = |coords: &[f64], dim: usize, out: &mut Vec<f64>| evaluator(coords, dim, out);
        return trace_field_lines(
            initial_points,
            signs,
            config,
            affine,
            &mut eval,
            step_abs_override,
        );
    }
    use rayon::prelude::*;
    let threads = rayon::current_num_threads().max(1);
    let chunk_size = n.div_ceil(threads).max(4);
    let chunk_results: Result<Vec<TraceOutput>, String> = initial_points
        .par_chunks(chunk_size)
        .zip(signs.par_chunks(chunk_size))
        .map(|(pts, sgn)| {
            let mut eval =
                |coords: &[f64], dim: usize, out: &mut Vec<f64>| evaluator(coords, dim, out);
            trace_field_lines(pts, sgn, config, affine, &mut eval, step_abs_override)
        })
        .collect();
    let chunks = chunk_results?;
    let mut paths = Vec::with_capacity(n);
    let mut magnitudes = Vec::with_capacity(n);
    for chunk in chunks {
        paths.extend(chunk.paths);
        magnitudes.extend(chunk.magnitudes);
    }
    Ok(TraceOutput { paths, magnitudes })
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
        let a = a.clamp(0.0, seg_len[i].max(0.0));
        let b = b.clamp(0.0, seg_len[i].max(0.0));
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
        let mut evaluator =
            |coords: &[f64], dim: usize, out: &mut Vec<f64>| -> Result<(), String> {
                assert_eq!(dim, 2);
                out.clear();
                out.reserve(coords.len());
                for row in coords.chunks_exact(dim) {
                    out.push(-row[1]);
                    out.push(row[0]);
                }
                Ok(())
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
        let mut evaluator =
            |coords: &[f64], _dim: usize, out: &mut Vec<f64>| -> Result<(), String> {
                out.clear();
                out.reserve(coords.len());
                for row in coords.chunks_exact(2) {
                    out.push(-row[1]);
                    out.push(row[0]);
                }
                Ok(())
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
    fn parallel_trace_is_bit_identical() {
        let affine = identity_affine();
        let cfg = config(0.02, 50, true);
        let initial: Vec<[f64; 3]> = (0..16)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / 16.0;
                [0.5 * angle.cos(), 0.5 * angle.sin(), 0.0]
            })
            .collect();
        let signs = vec![1.0_f64; initial.len()];
        let evaluator = |coords: &[f64], _dim: usize, out: &mut Vec<f64>| -> Result<(), String> {
            out.clear();
            out.reserve(coords.len());
            for row in coords.chunks_exact(2) {
                out.push(-row[1]);
                out.push(row[0]);
            }
            Ok(())
        };
        let mut sequential_eval =
            |coords: &[f64], dim: usize, out: &mut Vec<f64>| evaluator(coords, dim, out);
        let sequential =
            trace_field_lines(&initial, &signs, &cfg, &affine, &mut sequential_eval, None).unwrap();
        let parallel =
            trace_field_lines_parallel(&initial, &signs, &cfg, &affine, &evaluator, None).unwrap();
        assert_eq!(sequential.paths.len(), parallel.paths.len());
        for (left, right) in sequential.paths.iter().zip(&parallel.paths) {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right) {
                assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
            }
        }
        for (left, right) in sequential.magnitudes.iter().zip(&parallel.magnitudes) {
            assert_eq!(left.len(), right.len());
            for (a, b) in left.iter().zip(right) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn malformed_shape_is_reported() {
        let affine = identity_affine();
        let cfg = config(0.1, 2, false);
        let initial = [[1.0, 0.0, 0.0]];
        let signs = [1.0];
        let mut evaluator =
            |_coords: &[f64], _dim: usize, out: &mut Vec<f64>| -> Result<(), String> {
                out.clear();
                out.push(1.0);
                Ok(())
            };
        assert!(trace_field_lines(&initial, &signs, &cfg, &affine, &mut evaluator, None).is_err());
    }
}
