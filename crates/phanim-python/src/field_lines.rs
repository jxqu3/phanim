//! PyO3 bindings for field-line tracing (`FieldLinesState`).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use phanim_core::error::CoreError;
use phanim_core::field_lines::{
    AffineMapping, FieldTraceConfig, TraceOutput, collect_arrow_samples, resample_control_values,
    sample_drawn_curve, smooth_path_points, trace_field_lines,
};
use phanim_core::storage::Field;
use pyo3::prelude::*;

use crate::bridge::{array1_from_vec, catch_core, detach_core, vec_from_array1, vec_from_array2};
use crate::expr::ExprProgram;

type TraceArrays = (Vec<Py<PyArray1<f64>>>, Vec<Py<PyArray1<f64>>>);

#[pyclass]
pub struct FieldLinesState {
    config: FieldTraceConfig,
    affine: AffineMapping,
}

fn points_from_array(points: &PyReadonlyArray2<'_, f64>) -> Result<Vec<[f64; 3]>, CoreError> {
    let (values, rows, dim) = vec_from_array2(points);
    if dim != 3 {
        return Err(CoreError::value_error(format!(
            "points must have shape (N, 3), got ({rows}, {dim})"
        )));
    }
    Ok((0..rows)
        .map(|row| [values[row * 3], values[row * 3 + 1], values[row * 3 + 2]])
        .collect())
}

fn make_config(
    quality_is_fast: bool,
    step_size: f64,
    max_steps: usize,
    max_length: Option<f64>,
    min_magnitude: f64,
    range_low: &PyReadonlyArray1<'_, f64>,
    range_high: &PyReadonlyArray1<'_, f64>,
) -> FieldTraceConfig {
    FieldTraceConfig {
        quality_is_fast,
        step_size,
        max_steps,
        max_length,
        min_magnitude,
        range_low: vec_from_array1(range_low),
        range_high: vec_from_array1(range_high),
    }
}

#[allow(clippy::too_many_arguments)]
fn make_affine(
    basis_t: &PyReadonlyArray2<'_, f64>,
    pinv_t: &PyReadonlyArray2<'_, f64>,
    point_offset: &PyReadonlyArray1<'_, f64>,
    coord_offset: &PyReadonlyArray1<'_, f64>,
) -> Result<AffineMapping, CoreError> {
    let (basis, dim, basis_cols) = vec_from_array2(basis_t);
    let (pinv, pinv_rows, pinv_cols) = vec_from_array2(pinv_t);
    if basis_cols != 3 || pinv_rows != 3 || pinv_cols != dim {
        return Err(CoreError::value_error(format!(
            "affine matrix shapes ({dim}, {basis_cols}) and ({pinv_rows}, {pinv_cols}) are not compatible"
        )));
    }
    let point_offset_values = vec_from_array1(point_offset);
    if point_offset_values.len() != 3 {
        return Err(CoreError::value_error("point_offset must have length 3"));
    }
    let point_offset = [
        point_offset_values[0],
        point_offset_values[1],
        point_offset_values[2],
    ];
    let coord_offset = vec_from_array1(coord_offset);
    AffineMapping::new(dim, basis, pinv, point_offset, coord_offset).map_err(CoreError::value_error)
}

impl FieldLinesState {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        quality_is_fast: bool,
        step_size: f64,
        max_steps: usize,
        max_length: Option<f64>,
        min_magnitude: f64,
        range_low: &PyReadonlyArray1<'_, f64>,
        range_high: &PyReadonlyArray1<'_, f64>,
        basis_t: &PyReadonlyArray2<'_, f64>,
        pinv_t: &PyReadonlyArray2<'_, f64>,
        point_offset: &PyReadonlyArray1<'_, f64>,
        coord_offset: &PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        catch_core(|| {
            let config = make_config(
                quality_is_fast,
                step_size,
                max_steps,
                max_length,
                min_magnitude,
                range_low,
                range_high,
            );
            let affine = make_affine(basis_t, pinv_t, point_offset, coord_offset)?;
            if affine.dim != config.range_low.len() {
                return Err(CoreError::value_error(
                    "coordinate dimension does not match range arrays",
                ));
            }
            Ok(Self { config, affine })
        })
    }
}

fn output_to_arrays(py: Python<'_>, output: TraceOutput) -> TraceArrays {
    let paths = output
        .paths
        .into_iter()
        .map(|path| {
            let mut flat = Vec::with_capacity(path.len() * 3);
            for point in path {
                flat.extend_from_slice(&point);
            }
            array1_from_vec(py, flat).unbind()
        })
        .collect();
    let magnitudes = output
        .magnitudes
        .into_iter()
        .map(|values| array1_from_vec(py, values).unbind())
        .collect();
    (paths, magnitudes)
}

#[pymethods]
impl FieldLinesState {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        quality_is_fast: bool,
        step_size: f64,
        max_steps: usize,
        max_length: Option<f64>,
        min_magnitude: f64,
        range_low: PyReadonlyArray1<'_, f64>,
        range_high: PyReadonlyArray1<'_, f64>,
        basis_t: PyReadonlyArray2<'_, f64>,
        pinv_t: PyReadonlyArray2<'_, f64>,
        point_offset: PyReadonlyArray1<'_, f64>,
        coord_offset: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Self> {
        Self::from_parts(
            quality_is_fast,
            step_size,
            max_steps,
            max_length,
            min_magnitude,
            &range_low,
            &range_high,
            &basis_t,
            &pinv_t,
            &point_offset,
            &coord_offset,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn configure(
        &mut self,
        quality_is_fast: bool,
        step_size: f64,
        max_steps: usize,
        max_length: Option<f64>,
        min_magnitude: f64,
        range_low: PyReadonlyArray1<'_, f64>,
        range_high: PyReadonlyArray1<'_, f64>,
        basis_t: PyReadonlyArray2<'_, f64>,
        pinv_t: PyReadonlyArray2<'_, f64>,
        point_offset: PyReadonlyArray1<'_, f64>,
        coord_offset: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<()> {
        let next = Self::from_parts(
            quality_is_fast,
            step_size,
            max_steps,
            max_length,
            min_magnitude,
            &range_low,
            &range_high,
            &basis_t,
            &pinv_t,
            &point_offset,
            &coord_offset,
        )?;
        self.config = next.config;
        self.affine = next.affine;
        Ok(())
    }

    #[pyo3(signature = (program, bindings, initial_points, signs, step_abs_override=None))]
    fn trace_compiled(
        &self,
        py: Python<'_>,
        program: &Bound<'_, ExprProgram>,
        bindings: Vec<f64>,
        initial_points: PyReadonlyArray2<'_, f64>,
        signs: PyReadonlyArray1<'_, f64>,
        step_abs_override: Option<f64>,
    ) -> PyResult<TraceArrays> {
        let initial = catch_core(|| points_from_array(&initial_points))?;
        let signs = vec_from_array1(&signs);
        let config = self.config.clone();
        let affine = self.affine.clone();
        let expr = program.borrow().program.clone();
        let output = detach_core(py, move || {
            let mut evaluator =
                |coords: &[f64], dim: usize| expr.eval_vector_field(coords, dim, &bindings);
            trace_field_lines(
                &initial,
                &signs,
                &config,
                &affine,
                &mut evaluator,
                step_abs_override,
            )
            .map_err(CoreError::value_error)
        })?;
        Ok(output_to_arrays(py, output))
    }

    #[pyo3(signature = (callable, initial_points, signs, step_abs_override=None))]
    fn trace_callback(
        &self,
        py: Python<'_>,
        callable: &Bound<'_, PyAny>,
        initial_points: PyReadonlyArray2<'_, f64>,
        signs: PyReadonlyArray1<'_, f64>,
        step_abs_override: Option<f64>,
    ) -> PyResult<TraceArrays> {
        let initial = catch_core(|| points_from_array(&initial_points))?;
        let signs = vec_from_array1(&signs);
        let config = self.config.clone();
        let affine = self.affine.clone();
        let output = catch_core(|| {
            trace_field_lines(
                &initial,
                &signs,
                &config,
                &affine,
                &mut |coords: &[f64], dim: usize| {
                    let rows = coords.len() / dim;
                    let flat = PyArray1::from_vec(py, coords.to_vec());
                    let array = flat.reshape([rows, dim]).map_err(|e| e.to_string())?;
                    let result = callable.call1((array,)).map_err(|e| e.to_string())?;
                    let readonly: PyReadonlyArray2<'_, f64> = result
                        .extract()
                        .map_err(|e| format!("field callback must return a 2D float array: {e}"))?;
                    let (values, got_rows, got_dim) = vec_from_array2(&readonly);
                    if got_rows != rows || got_dim != dim {
                        return Err(format!(
                            "field callback returned shape ({got_rows}, {got_dim}), expected ({rows}, {dim})"
                        ));
                    }
                    Ok(values)
                },
                step_abs_override,
            )
            .map_err(CoreError::value_error)
        })?;
        Ok(output_to_arrays(py, output))
    }
}

#[derive(Clone, Copy)]
struct VmLayout {
    item_floats: usize,
    point: usize,
    stroke: usize,
    width: usize,
}

fn write_f32s(bytes: &mut [u8], base_float: usize, values: &[f32]) {
    let start = base_float * 4;
    let Some(slice) = bytes.get_mut(start..start + values.len() * 4) else {
        return;
    };
    for (chunk, value) in slice.chunks_exact_mut(4).zip(values) {
        chunk.copy_from_slice(&value.to_ne_bytes());
    }
}

fn write_point(bytes: &mut [u8], layout: VmLayout, row: usize, point: [f32; 3]) {
    write_f32s(bytes, row * layout.item_floats + layout.point, &point);
}

fn write_rgba(bytes: &mut [u8], layout: VmLayout, row: usize, rgba: [f32; 4]) {
    write_f32s(bytes, row * layout.item_floats + layout.stroke, &rgba);
}

fn write_width(bytes: &mut [u8], layout: VmLayout, row: usize, width: f32) {
    write_f32s(bytes, row * layout.item_floats + layout.width, &[width]);
}

fn gradient_rgba(value: f64, low: f64, high: f64, colors: &[[f64; 3]]) -> [f32; 4] {
    if colors.is_empty() {
        return [1.0, 1.0, 1.0, 1.0];
    }
    let span = high - low;
    let alpha = if span.abs() < 1e-30 {
        0.0
    } else {
        ((value - low) / span).clamp(0.0, 1.0)
    };
    let scaled = alpha * (colors.len() - 1) as f64;
    let index = (scaled.trunc() as usize).min(colors.len() - 1);
    let next = (index + 1).min(colors.len() - 1);
    let fraction = scaled - scaled.trunc();
    let c0 = colors[index];
    let c1 = colors[next];
    [
        (c0[0] + (c1[0] - c0[0]) * fraction) as f32,
        (c0[1] + (c1[1] - c0[1]) * fraction) as f32,
        (c0[2] + (c1[2] - c0[2]) * fraction) as f32,
        1.0,
    ]
}

fn taper_width_at(row: usize, length: usize, stroke_width: f64) -> f64 {
    if length <= 1 {
        return 0.0;
    }
    let ci = row as f64 * 2.0 / (length - 1) as f64;
    let low = ci.floor() as usize;
    let high = ci.ceil() as usize;
    let weight = ci - low as f64;
    let a = if low == 1 { stroke_width } else { 0.0 };
    let b = if high == 1 { stroke_width } else { 0.0 };
    a * (1.0 - weight) + b * weight
}

#[allow(clippy::too_many_arguments)]
fn write_line_data(
    bytes: &mut [u8],
    layout: VmLayout,
    control: &[[f64; 3]],
    real_len: usize,
    n_points: usize,
    color_by_magnitude: bool,
    was_visible: bool,
    stroke_opacity: f64,
    taper: bool,
    stroke_width: f64,
    resampled: &[f64],
    colormap: &[[f64; 3]],
    mag_low: f64,
    mag_high: f64,
    fixed_line_rgba: [f64; 4],
) -> Result<(), String> {
    if layout.item_floats == 0 {
        return Err("invalid VMobject data layout".to_string());
    }
    let row_count = bytes.len() / (layout.item_floats * 4);
    if row_count < n_points {
        return Err(format!(
            "line data has {row_count} rows, expected {n_points}"
        ));
    }
    let copy_len = real_len.min(control.len()).min(n_points);
    for (row, point) in control.iter().take(copy_len).enumerate() {
        write_point(
            bytes,
            layout,
            row,
            [point[0] as f32, point[1] as f32, point[2] as f32],
        );
    }
    if copy_len > 0 {
        let last = control[copy_len - 1];
        let last_point = [last[0] as f32, last[1] as f32, last[2] as f32];
        for row in copy_len..n_points {
            write_point(bytes, layout, row, last_point);
        }
    }
    if color_by_magnitude {
        let write_len = real_len.min(n_points);
        for row in 0..write_len {
            let value = resampled.get(row).copied().unwrap_or(0.0);
            let rgba = gradient_rgba(value, mag_low, mag_high, colormap);
            write_rgba(
                bytes,
                layout,
                row,
                [rgba[0], rgba[1], rgba[2], stroke_opacity as f32],
            );
        }
        for row in write_len..n_points {
            write_rgba(bytes, layout, row, [0.0; 4]);
        }
    } else if !was_visible {
        let rgba = [
            fixed_line_rgba[0] as f32,
            fixed_line_rgba[1] as f32,
            fixed_line_rgba[2] as f32,
            fixed_line_rgba[3] as f32,
        ];
        for row in 0..n_points {
            write_rgba(bytes, layout, row, rgba);
        }
    }
    if taper {
        let write_len = real_len.min(n_points);
        for row in 0..write_len {
            write_width(
                bytes,
                layout,
                row,
                taper_width_at(row, real_len, stroke_width) as f32,
            );
        }
        for row in write_len..n_points {
            write_width(bytes, layout, row, 0.0);
        }
    }
    Ok(())
}

fn write_hidden_line(
    bytes: &mut [u8],
    layout: VmLayout,
    seed: [f64; 3],
    n_points: usize,
    taper: bool,
) -> Result<(), String> {
    if layout.item_floats == 0 {
        return Err("invalid VMobject data layout".to_string());
    }
    let row_count = bytes.len() / (layout.item_floats * 4);
    if row_count < n_points {
        return Err(format!(
            "line data has {row_count} rows, expected {n_points}"
        ));
    }
    let point = [seed[0] as f32, seed[1] as f32, seed[2] as f32];
    for row in 0..n_points {
        write_point(bytes, layout, row, point);
        write_rgba(bytes, layout, row, [0.0; 4]);
        if taper {
            write_width(bytes, layout, row, 0.0);
        }
    }
    Ok(())
}

fn arrow_world_points(
    center: [f64; 3],
    direction: [f64; 3],
    local_x: &[f64],
    local_y: &[f64],
) -> Vec<[f32; 3]> {
    let mut side = [-direction[1], direction[0], 0.0];
    let mut side_len = (side[0] * side[0] + side[1] * side[1]).sqrt();
    if side_len < 1e-8 {
        side = [0.0, -direction[2], direction[1]];
        side_len = (side[1] * side[1] + side[2] * side[2]).sqrt();
    }
    let side = if side_len < 1e-12 {
        [0.0, 1.0, 0.0]
    } else {
        [side[0] / side_len, side[1] / side_len, side[2] / side_len]
    };
    local_x
        .iter()
        .zip(local_y.iter())
        .map(|(&lx, &ly)| {
            [
                (center[0] + lx * direction[0] + ly * side[0]) as f32,
                (center[1] + lx * direction[1] + ly * side[1]) as f32,
                (center[2] + lx * direction[2] + ly * side[2]) as f32,
            ]
        })
        .collect()
}

fn write_arrow_data(
    bytes: &mut [u8],
    layout: VmLayout,
    world: &[[f32; 3]],
    fill: [f32; 4],
) -> Result<(), String> {
    if layout.item_floats == 0 {
        return Err("invalid VMobject data layout".to_string());
    }
    let row_count = bytes.len() / (layout.item_floats * 4);
    if row_count < world.len() {
        return Err(format!(
            "arrow data has {row_count} rows, expected {}",
            world.len()
        ));
    }
    for (row, point) in world.iter().enumerate() {
        write_point(bytes, layout, row, *point);
        write_rgba(bytes, layout, row, fill);
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn field_lines_update(
    py: Python<'_>,
    line_handles: Vec<u64>,
    seed_points: PyReadonlyArray2<'_, f64>,
    line_visible: Vec<bool>,
    arrow_handles: Vec<u64>,
    paths_flat: PyReadonlyArray2<'_, f64>,
    path_offsets: Vec<usize>,
    magnitudes_flat: PyReadonlyArray1<'_, f64>,
    slot_indices: Vec<usize>,
    max_points_per_line: usize,
    max_line_points: usize,
    color_by_magnitude: bool,
    stroke_width: f64,
    stroke_opacity: f64,
    taper_stroke_width: bool,
    magnitude_low: f64,
    magnitude_high: f64,
    colormap_rgbs: PyReadonlyArray2<'_, f64>,
    fixed_line_rgba: Option<(f64, f64, f64, f64)>,
    fixed_arrow_rgba: Option<(f64, f64, f64, f64)>,
    arrow_spacing: Option<f64>,
    arrow_local_x: PyReadonlyArray1<'_, f64>,
    arrow_local_y: PyReadonlyArray1<'_, f64>,
    itemsize: usize,
    point_offset: usize,
    stroke_offset: usize,
    width_offset: usize,
) -> PyResult<(usize, Option<(Py<PyAny>, Py<PyAny>)>)> {
    let layout = VmLayout {
        item_floats: itemsize / 4,
        point: point_offset,
        stroke: stroke_offset,
        width: width_offset,
    };
    if layout.item_floats == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "itemsize must be at least 4 bytes",
        ));
    }
    let (seed_flat, seed_rows, seed_dim) = vec_from_array2(&seed_points);
    if seed_dim != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "seed_points must have shape (N, 3), got ({seed_rows}, {seed_dim})"
        )));
    }
    let seeds: Vec<[f64; 3]> = (0..seed_rows)
        .map(|row| {
            [
                seed_flat[row * 3],
                seed_flat[row * 3 + 1],
                seed_flat[row * 3 + 2],
            ]
        })
        .collect();
    let (paths_values, path_rows, path_dim) = vec_from_array2(&paths_flat);
    if path_dim != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "paths_flat must have shape (N, 3), got ({path_rows}, {path_dim})"
        )));
    }
    let path_points: Vec<[f64; 3]> = (0..path_rows)
        .map(|row| {
            [
                paths_values[row * 3],
                paths_values[row * 3 + 1],
                paths_values[row * 3 + 2],
            ]
        })
        .collect();
    let magnitudes = vec_from_array1(&magnitudes_flat);
    if path_offsets.len() != slot_indices.len() + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "path_offsets must have slot_indices length + 1 entries",
        ));
    }
    let (color_values, color_rows, color_cols) = vec_from_array2(&colormap_rgbs);
    if color_cols != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "colormap_rgbs must have shape (M, 3)",
        ));
    }
    let colormap: Vec<[f64; 3]> = (0..color_rows)
        .map(|row| {
            [
                color_values[row * 3],
                color_values[row * 3 + 1],
                color_values[row * 3 + 2],
            ]
        })
        .collect();
    let local_x = vec_from_array1(&arrow_local_x);
    let local_y = vec_from_array1(&arrow_local_y);
    if local_x.len() != local_y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "arrow_local_x and arrow_local_y must have the same length",
        ));
    }
    let fixed_line = fixed_line_rgba.unwrap_or((0.0, 0.0, 0.0, 1.0));
    let fixed_line = [fixed_line.0, fixed_line.1, fixed_line.2, fixed_line.3];
    let fixed_arrow = fixed_arrow_rgba.map(|c| [c.0 as f32, c.1 as f32, c.2 as f32, 1.0]);

    let n_lines = line_handles.len();
    let limit = max_points_per_line.max(2);
    let n_points = max_line_points.max(3);
    let mut active_lines = vec![false; n_lines];
    let mut arrow_centers = Vec::new();
    let mut arrow_directions = Vec::new();
    let mut arrow_values = Vec::new();
    let spacing = arrow_spacing.filter(|&value| value > 0.0 && !local_x.is_empty());
    let mut guard = crate::storage::store()?;

    for entry in 0..slot_indices.len() {
        let slot = slot_indices[entry];
        if slot >= n_lines {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "slot index {slot} is out of range for {n_lines} lines"
            )));
        }
        let start = path_offsets[entry];
        let end = path_offsets[entry + 1];
        if start > end || end > path_points.len() || end > magnitudes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "path_offsets are out of range",
            ));
        }
        let path_len = end - start;
        if path_len == 0 {
            continue;
        }
        let (anchors, kept): (Vec<[f64; 3]>, Vec<f64>) = if path_len <= limit {
            (
                path_points[start..end].to_vec(),
                magnitudes[start..end].to_vec(),
            )
        } else {
            let last = path_len - 1;
            let indices: Vec<usize> = (0..limit)
                .map(|i| ((i as f64 * last as f64) / (limit - 1) as f64).floor() as usize)
                .collect();
            let anchors = indices
                .iter()
                .map(|&i| path_points[start + i.min(last)])
                .collect();
            let kept = indices
                .iter()
                .map(|&i| magnitudes[start + i.min(last)])
                .collect();
            (anchors, kept)
        };
        let control = smooth_path_points(&anchors);
        let real_len = control.len();
        let resampled = if color_by_magnitude {
            resample_control_values(&kept, real_len)
        } else {
            Vec::new()
        };
        let handle = line_handles[slot];
        {
            let Some(bytes) = guard.field_bytes_mut(handle, Field::Data) else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "line data buffer is missing",
                ));
            };
            write_line_data(
                bytes,
                layout,
                &control,
                real_len,
                n_points,
                color_by_magnitude,
                line_visible.get(slot).copied().unwrap_or(false),
                stroke_opacity,
                taper_stroke_width,
                stroke_width,
                &resampled,
                &colormap,
                magnitude_low,
                magnitude_high,
                fixed_line,
            )
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        if guard.bump_version(handle, Field::Data).is_none() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "line handle is missing",
            ));
        }
        active_lines[slot] = true;
        if let Some(spacing) = spacing {
            let (sampled, sampled_values) =
                sample_drawn_curve(&control, &resampled, color_by_magnitude);
            let phase = ((slot as f64 + 1.0) * 0.618_033_988_749_894_9).fract() * spacing;
            collect_arrow_samples(
                &sampled,
                &sampled_values,
                spacing,
                phase,
                &mut arrow_centers,
                &mut arrow_directions,
                &mut arrow_values,
            );
        }
    }

    for (slot, active) in active_lines.iter().enumerate() {
        if *active {
            continue;
        }
        let was_visible = line_visible.get(slot).copied().unwrap_or(false);
        if !was_visible {
            continue;
        }
        let seed = seeds.get(slot).copied().unwrap_or([0.0; 3]);
        let handle = line_handles[slot];
        {
            let Some(bytes) = guard.field_bytes_mut(handle, Field::Data) else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "line data buffer is missing",
                ));
            };
            write_hidden_line(bytes, layout, seed, n_points, taper_stroke_width)
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        }
        if guard.bump_version(handle, Field::Data).is_none() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "line handle is missing",
            ));
        }
    }

    let arrow_count = arrow_centers.len();
    let mut extra_points = Vec::new();
    let mut extra_fills = Vec::new();
    let arrow_points = local_x.len();
    for i in 0..arrow_count {
        let fill = if color_by_magnitude {
            let value = arrow_values.get(i).copied().unwrap_or(0.0);
            let rgba = gradient_rgba(value, magnitude_low, magnitude_high, &colormap);
            [rgba[0], rgba[1], rgba[2], 1.0]
        } else {
            fixed_arrow.unwrap_or([1.0, 1.0, 1.0, 1.0])
        };
        let world = arrow_world_points(arrow_centers[i], arrow_directions[i], &local_x, &local_y);
        if i < arrow_handles.len() {
            let handle = arrow_handles[i];
            {
                let Some(bytes) = guard.field_bytes_mut(handle, Field::Data) else {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(
                        "arrow data buffer is missing",
                    ));
                };
                write_arrow_data(bytes, layout, &world, fill)
                    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            }
            if guard.bump_version(handle, Field::Data).is_none() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "arrow handle is missing",
                ));
            }
        } else {
            for point in world {
                extra_points.extend_from_slice(&[
                    point[0] as f64,
                    point[1] as f64,
                    point[2] as f64,
                ]);
            }
            extra_fills.extend_from_slice(&[
                fill[0] as f64,
                fill[1] as f64,
                fill[2] as f64,
                fill[3] as f64,
            ]);
        }
    }
    drop(guard);
    let extra = if arrow_count > arrow_handles.len() {
        let extra_count = arrow_count - arrow_handles.len();
        let points = PyArray1::from_vec(py, extra_points)
            .reshape([extra_count, arrow_points, 3])
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let fills = PyArray1::from_vec(py, extra_fills)
            .reshape([extra_count, 4])
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Some((points.unbind().into_any(), fills.unbind().into_any()))
    } else {
        None
    };
    Ok((arrow_count, extra))
}
