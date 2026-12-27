//! PyO3 bindings for field-line tracing (`FieldLinesState`).

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use phanim_core::error::CoreError;
use phanim_core::field_lines::{
    AffineMapping, FieldTraceConfig, TraceOutput, collect_arrow_samples, field_speeds_at_points,
    resample_control_values, sample_drawn_curve, smooth_path_points, trace_field_lines,
    trace_field_lines_parallel,
};
use phanim_core::storage::Field;
use pyo3::prelude::*;

use crate::bridge::{array1_from_vec, catch_core, detach_core, vec_from_array1, vec_from_array2};
use crate::expr::ExprProgram;

type TraceArrays = (Vec<Py<PyArray1<f64>>>, Vec<Py<PyArray1<f64>>>);

/// Minimum and maximum magnitude, the seeds which drew, their paths and magnitudes.
type TracedLines = (f64, f64, Vec<usize>, Vec<Vec<[f64; 3]>>, Vec<Vec<f64>>);
/// Points and colors of the arrows which found no room, if any.
type OverflowArrows = Option<(Py<PyAny>, Py<PyAny>)>;
/// Arrow count and overflow.
type AppliedLines = (usize, OverflowArrows);
/// Arrow count, rows needed for all arrows and overflow.
type AppliedBatch = (usize, usize, OverflowArrows);
/// Minimum and maximum magnitude, the seeds which drew, arrow count and overflow.
type RefreshedLines = (f64, f64, Vec<usize>, usize, OverflowArrows);
/// Minimum and maximum magnitude, arrow count, rows needed and overflow.
type RefreshedBatch = (f64, f64, usize, usize, OverflowArrows);

/// Calls a field function written in Python for the tracer.
///
/// The tracer only knows errors as text, so the exception itself is kept here and
/// raised again by `finish`, with its type and traceback.
struct FieldCallback<'a, 'py> {
    callable: &'a Bound<'py, PyAny>,
    raised: Option<PyErr>,
}

impl<'a, 'py> FieldCallback<'a, 'py> {
    fn new(callable: &'a Bound<'py, PyAny>) -> Self {
        Self {
            callable,
            raised: None,
        }
    }

    fn call(&mut self, coords: &[f64], dim: usize, out: &mut Vec<f64>) -> Result<(), String> {
        let rows = coords.len() / dim;
        let flat = PyArray1::from_vec(self.callable.py(), coords.to_vec());
        let array = flat.reshape([rows, dim]).map_err(|e| e.to_string())?;
        let result = self.callable.call1((array,)).map_err(|e| {
            let text = e.to_string();
            self.raised = Some(e);
            text
        })?;
        let readonly: PyReadonlyArray2<'_, f64> = result
            .extract()
            .map_err(|e| format!("field callback must return a 2D float array: {e}"))?;
        let (values, got_rows, got_dim) = vec_from_array2(&readonly);
        if got_rows != rows || got_dim != dim {
            return Err(format!(
                "field callback returned shape ({got_rows}, {got_dim}), expected ({rows}, {dim})"
            ));
        }
        out.clear();
        out.extend_from_slice(&values);
        Ok(())
    }

    fn finish<T>(self, result: PyResult<T>) -> PyResult<T> {
        result.map_err(|error| self.raised.unwrap_or(error))
    }
}

#[allow(clippy::too_many_arguments)]
fn trace_callback_paths(
    callable: &Bound<'_, PyAny>,
    seeds: &[[f64; 3]],
    base_config: &FieldTraceConfig,
    affine: &AffineMapping,
    bidirectional: bool,
    min_magnitude_ratio: f64,
) -> PyResult<TracedLines> {
    let mut callback = FieldCallback::new(callable);
    let result = catch_core(|| {
        let mut config = base_config.clone();
        let mut eval =
            |coords: &[f64], dim: usize, out: &mut Vec<f64>| callback.call(coords, dim, out);
        let speeds =
            field_speeds_at_points(seeds, affine, &mut eval).map_err(CoreError::value_error)?;
        let max_speed = speeds.iter().copied().fold(0.0_f64, f64::max);
        let min_magnitude = min_magnitude_ratio * max_speed;
        config.min_magnitude = min_magnitude;
        let n_seeds = seeds.len();
        if n_seeds == 0 {
            return Ok((min_magnitude, max_speed, Vec::new(), Vec::new(), Vec::new()));
        }
        if !bidirectional {
            let signs = vec![1.0_f64; n_seeds];
            let traced = trace_field_lines(seeds, &signs, &config, affine, &mut eval, None)
                .map_err(CoreError::value_error)?;
            let mut slots = Vec::with_capacity(n_seeds);
            let mut out_paths = Vec::with_capacity(n_seeds);
            let mut out_mags = Vec::with_capacity(n_seeds);
            for (i, (path, mag)) in traced.paths.into_iter().zip(traced.magnitudes).enumerate() {
                if !path.is_empty() {
                    slots.push(i);
                    out_paths.push(path);
                    out_mags.push(mag);
                }
            }
            return Ok((min_magnitude, max_speed, slots, out_paths, out_mags));
        }
        let mut initial = Vec::with_capacity(n_seeds * 2);
        initial.extend_from_slice(seeds);
        initial.extend_from_slice(seeds);
        let mut signs = Vec::with_capacity(n_seeds * 2);
        signs.resize(n_seeds, 1.0_f64);
        signs.resize(n_seeds * 2, -1.0_f64);
        let traced = trace_field_lines(&initial, &signs, &config, affine, &mut eval, None)
            .map_err(CoreError::value_error)?;
        let mut slots = Vec::with_capacity(n_seeds);
        let mut out_paths = Vec::with_capacity(n_seeds);
        let mut out_mags = Vec::with_capacity(n_seeds);
        let mut all_paths = traced.paths.into_iter();
        let mut all_mags = traced.magnitudes.into_iter();
        let forward_paths: Vec<_> = all_paths.by_ref().take(n_seeds).collect();
        let back_paths: Vec<_> = all_paths.collect();
        let forward_mags: Vec<_> = all_mags.by_ref().take(n_seeds).collect();
        let back_mags: Vec<_> = all_mags.collect();
        for i in 0..n_seeds {
            let fwd = &forward_paths[i];
            let fwd_m = &forward_mags[i];
            let bck = &back_paths[i];
            let bck_m = &back_mags[i];
            let total_len = if bck.len() > 1 {
                (bck.len() - 1) + fwd.len()
            } else {
                fwd.len()
            };
            if total_len <= 1 {
                continue;
            }
            let mut path = Vec::with_capacity(total_len);
            let mut mag = Vec::with_capacity(total_len);
            if bck.len() > 1 {
                for idx in (1..bck.len()).rev() {
                    path.push(bck[idx]);
                    mag.push(bck_m[idx]);
                }
            }
            path.extend_from_slice(fwd);
            mag.extend_from_slice(fwd_m);
            slots.push(i);
            out_paths.push(path);
            out_mags.push(mag);
        }
        Ok((min_magnitude, max_speed, slots, out_paths, out_mags))
    });
    callback.finish(result)
}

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
            let evaluator = |coords: &[f64], dim: usize, out: &mut Vec<f64>| {
                expr.eval_vector_field_into(coords, dim, &bindings, out)
            };
            trace_field_lines_parallel(
                &initial,
                &signs,
                &config,
                &affine,
                &evaluator,
                step_abs_override,
            )
            .map_err(CoreError::value_error)
        })?;
        Ok(output_to_arrays(py, output))
    }

    #[pyo3(signature = (program, bindings, seed_points, step_abs_override=None))]
    fn trace_bidirectional_compiled(
        &self,
        py: Python<'_>,
        program: &Bound<'_, ExprProgram>,
        bindings: Vec<f64>,
        seed_points: PyReadonlyArray2<'_, f64>,
        step_abs_override: Option<f64>,
    ) -> PyResult<(Vec<usize>, TraceArrays)> {
        let seeds = catch_core(|| points_from_array(&seed_points))?;
        let config = self.config.clone();
        let affine = self.affine.clone();
        let expr = program.borrow().program.clone();
        let (slots, paths, magnitudes) = detach_core(py, move || {
            let n_seeds = seeds.len();
            if n_seeds == 0 {
                return Ok((Vec::new(), Vec::new(), Vec::new()));
            }
            let mut initial = Vec::with_capacity(n_seeds * 2);
            initial.extend_from_slice(&seeds);
            initial.extend_from_slice(&seeds);
            let mut signs = vec![1.0_f64; n_seeds];
            signs.resize(n_seeds * 2, -1.0_f64);
            let evaluator = |coords: &[f64], dim: usize, out: &mut Vec<f64>| {
                expr.eval_vector_field_into(coords, dim, &bindings, out)
            };
            let traced = trace_field_lines_parallel(
                &initial,
                &signs,
                &config,
                &affine,
                &evaluator,
                step_abs_override,
            )
            .map_err(CoreError::value_error)?;
            let mut all_paths = traced.paths.into_iter();
            let mut all_mags = traced.magnitudes.into_iter();
            let forward_paths: Vec<_> = all_paths.by_ref().take(n_seeds).collect();
            let back_paths: Vec<_> = all_paths.collect();
            let forward_mags: Vec<_> = all_mags.by_ref().take(n_seeds).collect();
            let back_mags: Vec<_> = all_mags.collect();
            let mut slots = Vec::with_capacity(n_seeds);
            let mut out_paths = Vec::with_capacity(n_seeds);
            let mut out_mags = Vec::with_capacity(n_seeds);
            for i in 0..n_seeds {
                let fwd = &forward_paths[i];
                let fwd_m = &forward_mags[i];
                let bck = &back_paths[i];
                let bck_m = &back_mags[i];
                let total_len = if bck.len() > 1 {
                    (bck.len() - 1) + fwd.len()
                } else {
                    fwd.len()
                };
                if total_len <= 1 {
                    continue;
                }
                let mut path = Vec::with_capacity(total_len);
                let mut mag = Vec::with_capacity(total_len);
                if bck.len() > 1 {
                    for idx in (1..bck.len()).rev() {
                        path.push(bck[idx]);
                        mag.push(bck_m[idx]);
                    }
                }
                path.extend_from_slice(fwd);
                mag.extend_from_slice(fwd_m);
                slots.push(i);
                out_paths.push(path);
                out_mags.push(mag);
            }
            Ok((slots, out_paths, out_mags))
        })?;
        let arrays = output_to_arrays(py, TraceOutput { paths, magnitudes });
        Ok((slots, arrays))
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
        let mut callback = FieldCallback::new(callable);
        let output = catch_core(|| {
            trace_field_lines(
                &initial,
                &signs,
                &config,
                &affine,
                &mut |coords: &[f64], dim: usize, out: &mut Vec<f64>| {
                    callback.call(coords, dim, out)
                },
                step_abs_override,
            )
            .map_err(CoreError::value_error)
        });
        let output = callback.finish(output)?;
        Ok(output_to_arrays(py, output))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        callable, seed_points, bidirectional, min_magnitude_ratio,
        auto_magnitude_range, magnitude_low, magnitude_high,
        line_handles, line_visible, arrow_handles,
        max_points_per_line, max_line_points, color_by_magnitude,
        stroke_width, stroke_opacity, taper_stroke_width,
        colormap_rgbs, fixed_line_rgba, fixed_arrow_rgba,
        arrow_spacing, arrow_local_x, arrow_local_y,
        itemsize, point_offset, stroke_offset, width_offset
    ))]
    fn refresh_callback(
        &mut self,
        py: Python<'_>,
        callable: &Bound<'_, PyAny>,
        seed_points: PyReadonlyArray2<'_, f64>,
        bidirectional: bool,
        min_magnitude_ratio: f64,
        auto_magnitude_range: bool,
        magnitude_low: f64,
        magnitude_high: f64,
        line_handles: Vec<u64>,
        line_visible: Vec<bool>,
        arrow_handles: Vec<u64>,
        max_points_per_line: usize,
        max_line_points: usize,
        color_by_magnitude: bool,
        stroke_width: f64,
        stroke_opacity: f64,
        taper_stroke_width: bool,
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
    ) -> PyResult<RefreshedLines> {
        let layout = VmLayout {
            item_floats: itemsize / 4,
            point: point_offset,
            stroke: stroke_offset,
            width: width_offset,
            subpath_range: 0,
        };
        if layout.item_floats == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "itemsize must be at least 4 bytes",
            ));
        }
        let seeds = catch_core(|| points_from_array(&seed_points))?;
        let colormap = parse_colormap(&colormap_rgbs)?;
        let local_x = vec_from_array1(&arrow_local_x);
        let local_y = vec_from_array1(&arrow_local_y);
        if local_x.len() != local_y.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "arrow_local_x and arrow_local_y must have the same length",
            ));
        }
        let (min_magnitude, max_speed, slot_indices, paths, magnitudes) = trace_callback_paths(
            callable,
            &seeds,
            &self.config,
            &self.affine,
            bidirectional,
            min_magnitude_ratio,
        )?;
        self.config.min_magnitude = min_magnitude;
        let (mag_low, mag_high) = if auto_magnitude_range {
            (0.0, max_speed)
        } else {
            (magnitude_low, magnitude_high)
        };
        let slices_p: Vec<&[[f64; 3]]> = paths.iter().map(Vec::as_slice).collect();
        let slices_m: Vec<&[f64]> = magnitudes.iter().map(Vec::as_slice).collect();
        let (arrow_count, extra) = apply_field_lines_update(
            py,
            &line_handles,
            &seeds,
            &line_visible,
            &arrow_handles,
            &slices_p,
            &slices_m,
            &slot_indices,
            max_points_per_line,
            max_line_points,
            color_by_magnitude,
            stroke_width,
            stroke_opacity,
            taper_stroke_width,
            mag_low,
            mag_high,
            &colormap,
            fixed_line_rgba,
            fixed_arrow_rgba,
            arrow_spacing,
            &local_x,
            &local_y,
            layout,
        )?;
        Ok((min_magnitude, max_speed, slot_indices, arrow_count, extra))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        callable, seed_points, bidirectional, min_magnitude_ratio,
        auto_magnitude_range, magnitude_low, magnitude_high,
        line_handle, arrow_handle,
        max_points_per_line, color_by_magnitude,
        stroke_width, stroke_opacity, taper_stroke_width,
        colormap_rgbs, fixed_line_rgba, fixed_arrow_rgba,
        arrow_spacing, arrow_local_x, arrow_local_y,
        itemsize, point_offset, stroke_offset, width_offset, subpath_offset
    ))]
    fn refresh_batched_callback(
        &mut self,
        py: Python<'_>,
        callable: &Bound<'_, PyAny>,
        seed_points: PyReadonlyArray2<'_, f64>,
        bidirectional: bool,
        min_magnitude_ratio: f64,
        auto_magnitude_range: bool,
        magnitude_low: f64,
        magnitude_high: f64,
        line_handle: u64,
        arrow_handle: Option<u64>,
        max_points_per_line: usize,
        color_by_magnitude: bool,
        stroke_width: f64,
        stroke_opacity: f64,
        taper_stroke_width: bool,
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
        subpath_offset: usize,
    ) -> PyResult<RefreshedBatch> {
        let layout = VmLayout {
            item_floats: itemsize / 4,
            point: point_offset,
            stroke: stroke_offset,
            width: width_offset,
            subpath_range: subpath_offset,
        };
        if layout.item_floats == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "itemsize must be at least 4 bytes",
            ));
        }
        let seeds = catch_core(|| points_from_array(&seed_points))?;
        let colormap = parse_colormap(&colormap_rgbs)?;
        let local_x = vec_from_array1(&arrow_local_x);
        let local_y = vec_from_array1(&arrow_local_y);
        if local_x.len() != local_y.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "arrow_local_x and arrow_local_y must have the same length",
            ));
        }
        let (min_magnitude, max_speed, slot_indices, paths, magnitudes) = trace_callback_paths(
            callable,
            &seeds,
            &self.config,
            &self.affine,
            bidirectional,
            min_magnitude_ratio,
        )?;
        self.config.min_magnitude = min_magnitude;
        let (mag_low, mag_high) = if auto_magnitude_range {
            (0.0, max_speed)
        } else {
            (magnitude_low, magnitude_high)
        };
        let slices_p: Vec<&[[f64; 3]]> = paths.iter().map(Vec::as_slice).collect();
        let slices_m: Vec<&[f64]> = magnitudes.iter().map(Vec::as_slice).collect();
        let (arrow_count, needed_arrow_rows, overflow_arrows) = apply_field_lines_batched(
            py,
            line_handle,
            arrow_handle,
            &slices_p,
            &slices_m,
            &slot_indices,
            max_points_per_line,
            color_by_magnitude,
            stroke_width,
            stroke_opacity,
            taper_stroke_width,
            mag_low,
            mag_high,
            &colormap,
            fixed_line_rgba,
            fixed_arrow_rgba,
            arrow_spacing,
            &local_x,
            &local_y,
            layout,
        )?;
        Ok((
            min_magnitude,
            max_speed,
            arrow_count,
            needed_arrow_rows,
            overflow_arrows,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        program, bindings, seed_points, bidirectional, min_magnitude_ratio,
        auto_magnitude_range, magnitude_low, magnitude_high,
        line_handles, line_visible, arrow_handles,
        max_points_per_line, max_line_points, color_by_magnitude,
        stroke_width, stroke_opacity, taper_stroke_width,
        colormap_rgbs, fixed_line_rgba, fixed_arrow_rgba,
        arrow_spacing, arrow_local_x, arrow_local_y,
        itemsize, point_offset, stroke_offset, width_offset
    ))]
    fn refresh_compiled(
        &mut self,
        py: Python<'_>,
        program: &Bound<'_, ExprProgram>,
        bindings: Vec<f64>,
        seed_points: PyReadonlyArray2<'_, f64>,
        bidirectional: bool,
        min_magnitude_ratio: f64,
        auto_magnitude_range: bool,
        magnitude_low: f64,
        magnitude_high: f64,
        line_handles: Vec<u64>,
        line_visible: Vec<bool>,
        arrow_handles: Vec<u64>,
        max_points_per_line: usize,
        max_line_points: usize,
        color_by_magnitude: bool,
        stroke_width: f64,
        stroke_opacity: f64,
        taper_stroke_width: bool,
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
    ) -> PyResult<RefreshedLines> {
        let layout = VmLayout {
            item_floats: itemsize / 4,
            point: point_offset,
            stroke: stroke_offset,
            width: width_offset,
            subpath_range: 0,
        };
        if layout.item_floats == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "itemsize must be at least 4 bytes",
            ));
        }
        let seeds = catch_core(|| points_from_array(&seed_points))?;
        let colormap = parse_colormap(&colormap_rgbs)?;
        let local_x = vec_from_array1(&arrow_local_x);
        let local_y = vec_from_array1(&arrow_local_y);
        if local_x.len() != local_y.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "arrow_local_x and arrow_local_y must have the same length",
            ));
        }
        let mut config = self.config.clone();
        let affine = self.affine.clone();
        let expr = program.borrow().program.clone();
        let trace_seeds = seeds.clone();

        let (min_magnitude, max_speed, slot_indices, paths, magnitudes) =
            detach_core(py, move || {
                let eval_fn = |coords: &[f64], dim: usize, out: &mut Vec<f64>| {
                    expr.eval_vector_field_into(coords, dim, &bindings, out)
                };
                let mut eval_mut =
                    |coords: &[f64], dim: usize, out: &mut Vec<f64>| eval_fn(coords, dim, out);
                let speeds = field_speeds_at_points(&trace_seeds, &affine, &mut eval_mut)
                    .map_err(CoreError::value_error)?;
                let max_speed = speeds.iter().copied().fold(0.0_f64, f64::max);
                let min_magnitude = min_magnitude_ratio * max_speed;
                config.min_magnitude = min_magnitude;
                let n_seeds = trace_seeds.len();
                if n_seeds == 0 {
                    return Ok((min_magnitude, max_speed, Vec::new(), Vec::new(), Vec::new()));
                }
                if !bidirectional {
                    let signs = vec![1.0_f64; n_seeds];
                    let traced = trace_field_lines_parallel(
                        &trace_seeds,
                        &signs,
                        &config,
                        &affine,
                        &eval_fn,
                        None,
                    )
                    .map_err(CoreError::value_error)?;
                    let mut slots = Vec::with_capacity(n_seeds);
                    let mut out_paths = Vec::with_capacity(n_seeds);
                    let mut out_mags = Vec::with_capacity(n_seeds);
                    for (i, (path, mag)) in
                        traced.paths.into_iter().zip(traced.magnitudes).enumerate()
                    {
                        if !path.is_empty() {
                            slots.push(i);
                            out_paths.push(path);
                            out_mags.push(mag);
                        }
                    }
                    return Ok((min_magnitude, max_speed, slots, out_paths, out_mags));
                }
                let mut initial = Vec::with_capacity(n_seeds * 2);
                initial.extend_from_slice(&trace_seeds);
                initial.extend_from_slice(&trace_seeds);
                let mut signs = Vec::with_capacity(n_seeds * 2);
                signs.resize(n_seeds, 1.0_f64);
                signs.resize(n_seeds * 2, -1.0_f64);
                let traced =
                    trace_field_lines_parallel(&initial, &signs, &config, &affine, &eval_fn, None)
                        .map_err(CoreError::value_error)?;
                let mut slots = Vec::with_capacity(n_seeds);
                let mut out_paths = Vec::with_capacity(n_seeds);
                let mut out_mags = Vec::with_capacity(n_seeds);
                let mut all_paths = traced.paths.into_iter();
                let mut all_mags = traced.magnitudes.into_iter();
                let forward_paths: Vec<_> = all_paths.by_ref().take(n_seeds).collect();
                let back_paths: Vec<_> = all_paths.collect();
                let forward_mags: Vec<_> = all_mags.by_ref().take(n_seeds).collect();
                let back_mags: Vec<_> = all_mags.collect();
                for i in 0..n_seeds {
                    let fwd = &forward_paths[i];
                    let fwd_m = &forward_mags[i];
                    let bck = &back_paths[i];
                    let bck_m = &back_mags[i];
                    let total_len = if bck.len() > 1 {
                        (bck.len() - 1) + fwd.len()
                    } else {
                        fwd.len()
                    };
                    if total_len <= 1 {
                        continue;
                    }
                    let mut path = Vec::with_capacity(total_len);
                    let mut mag = Vec::with_capacity(total_len);
                    if bck.len() > 1 {
                        for idx in (1..bck.len()).rev() {
                            path.push(bck[idx]);
                            mag.push(bck_m[idx]);
                        }
                    }
                    path.extend_from_slice(fwd);
                    mag.extend_from_slice(fwd_m);
                    slots.push(i);
                    out_paths.push(path);
                    out_mags.push(mag);
                }
                Ok((min_magnitude, max_speed, slots, out_paths, out_mags))
            })?;

        self.config.min_magnitude = min_magnitude;
        let (mag_low, mag_high) = if auto_magnitude_range {
            (0.0, max_speed)
        } else {
            (magnitude_low, magnitude_high)
        };
        let slices_p: Vec<&[[f64; 3]]> = paths.iter().map(Vec::as_slice).collect();
        let slices_m: Vec<&[f64]> = magnitudes.iter().map(Vec::as_slice).collect();
        let (arrow_count, extra) = apply_field_lines_update(
            py,
            &line_handles,
            &seeds,
            &line_visible,
            &arrow_handles,
            &slices_p,
            &slices_m,
            &slot_indices,
            max_points_per_line,
            max_line_points,
            color_by_magnitude,
            stroke_width,
            stroke_opacity,
            taper_stroke_width,
            mag_low,
            mag_high,
            &colormap,
            fixed_line_rgba,
            fixed_arrow_rgba,
            arrow_spacing,
            &local_x,
            &local_y,
            layout,
        )?;
        Ok((min_magnitude, max_speed, slot_indices, arrow_count, extra))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        program, bindings, seed_points, bidirectional, min_magnitude_ratio,
        auto_magnitude_range, magnitude_low, magnitude_high,
        line_handle, arrow_handle,
        max_points_per_line, color_by_magnitude,
        stroke_width, stroke_opacity, taper_stroke_width,
        colormap_rgbs, fixed_line_rgba, fixed_arrow_rgba,
        arrow_spacing, arrow_local_x, arrow_local_y,
        itemsize, point_offset, stroke_offset, width_offset, subpath_offset
    ))]
    fn refresh_batched_compiled(
        &mut self,
        py: Python<'_>,
        program: &Bound<'_, ExprProgram>,
        bindings: Vec<f64>,
        seed_points: PyReadonlyArray2<'_, f64>,
        bidirectional: bool,
        min_magnitude_ratio: f64,
        auto_magnitude_range: bool,
        magnitude_low: f64,
        magnitude_high: f64,
        line_handle: u64,
        arrow_handle: Option<u64>,
        max_points_per_line: usize,
        color_by_magnitude: bool,
        stroke_width: f64,
        stroke_opacity: f64,
        taper_stroke_width: bool,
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
        subpath_offset: usize,
    ) -> PyResult<RefreshedBatch> {
        let layout = VmLayout {
            item_floats: itemsize / 4,
            point: point_offset,
            stroke: stroke_offset,
            width: width_offset,
            subpath_range: subpath_offset,
        };
        if layout.item_floats == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "itemsize must be at least 4 bytes",
            ));
        }
        let seeds = catch_core(|| points_from_array(&seed_points))?;
        let colormap = parse_colormap(&colormap_rgbs)?;
        let local_x = vec_from_array1(&arrow_local_x);
        let local_y = vec_from_array1(&arrow_local_y);
        if local_x.len() != local_y.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "arrow_local_x and arrow_local_y must have the same length",
            ));
        }
        let mut config = self.config.clone();
        let affine = self.affine.clone();
        let expr = program.borrow().program.clone();
        let trace_seeds = seeds.clone();

        let (min_magnitude, max_speed, slot_indices, paths, magnitudes) =
            detach_core(py, move || {
                let eval_fn = |coords: &[f64], dim: usize, out: &mut Vec<f64>| {
                    expr.eval_vector_field_into(coords, dim, &bindings, out)
                };
                let mut eval_mut =
                    |coords: &[f64], dim: usize, out: &mut Vec<f64>| eval_fn(coords, dim, out);
                let speeds = field_speeds_at_points(&trace_seeds, &affine, &mut eval_mut)
                    .map_err(CoreError::value_error)?;
                let max_speed = speeds.iter().copied().fold(0.0_f64, f64::max);
                let min_magnitude = min_magnitude_ratio * max_speed;
                config.min_magnitude = min_magnitude;
                let n_seeds = trace_seeds.len();
                if n_seeds == 0 {
                    return Ok((min_magnitude, max_speed, Vec::new(), Vec::new(), Vec::new()));
                }
                if !bidirectional {
                    let signs = vec![1.0_f64; n_seeds];
                    let traced = trace_field_lines_parallel(
                        &trace_seeds,
                        &signs,
                        &config,
                        &affine,
                        &eval_fn,
                        None,
                    )
                    .map_err(CoreError::value_error)?;
                    let mut slots = Vec::with_capacity(n_seeds);
                    let mut out_paths = Vec::with_capacity(n_seeds);
                    let mut out_mags = Vec::with_capacity(n_seeds);
                    for (i, (path, mag)) in
                        traced.paths.into_iter().zip(traced.magnitudes).enumerate()
                    {
                        if !path.is_empty() {
                            slots.push(i);
                            out_paths.push(path);
                            out_mags.push(mag);
                        }
                    }
                    return Ok((min_magnitude, max_speed, slots, out_paths, out_mags));
                }
                let mut initial = Vec::with_capacity(n_seeds * 2);
                initial.extend_from_slice(&trace_seeds);
                initial.extend_from_slice(&trace_seeds);
                let mut signs = Vec::with_capacity(n_seeds * 2);
                signs.resize(n_seeds, 1.0_f64);
                signs.resize(n_seeds * 2, -1.0_f64);
                let traced =
                    trace_field_lines_parallel(&initial, &signs, &config, &affine, &eval_fn, None)
                        .map_err(CoreError::value_error)?;
                let mut slots = Vec::with_capacity(n_seeds);
                let mut out_paths = Vec::with_capacity(n_seeds);
                let mut out_mags = Vec::with_capacity(n_seeds);
                let mut all_paths = traced.paths.into_iter();
                let mut all_mags = traced.magnitudes.into_iter();
                let forward_paths: Vec<_> = all_paths.by_ref().take(n_seeds).collect();
                let back_paths: Vec<_> = all_paths.collect();
                let forward_mags: Vec<_> = all_mags.by_ref().take(n_seeds).collect();
                let back_mags: Vec<_> = all_mags.collect();
                for i in 0..n_seeds {
                    let fwd = &forward_paths[i];
                    let fwd_m = &forward_mags[i];
                    let bck = &back_paths[i];
                    let bck_m = &back_mags[i];
                    let total_len = if bck.len() > 1 {
                        (bck.len() - 1) + fwd.len()
                    } else {
                        fwd.len()
                    };
                    if total_len <= 1 {
                        continue;
                    }
                    let mut path = Vec::with_capacity(total_len);
                    let mut mag = Vec::with_capacity(total_len);
                    if bck.len() > 1 {
                        for idx in (1..bck.len()).rev() {
                            path.push(bck[idx]);
                            mag.push(bck_m[idx]);
                        }
                    }
                    path.extend_from_slice(fwd);
                    mag.extend_from_slice(fwd_m);
                    slots.push(i);
                    out_paths.push(path);
                    out_mags.push(mag);
                }
                Ok((min_magnitude, max_speed, slots, out_paths, out_mags))
            })?;

        self.config.min_magnitude = min_magnitude;
        let (mag_low, mag_high) = if auto_magnitude_range {
            (0.0, max_speed)
        } else {
            (magnitude_low, magnitude_high)
        };
        let slices_p: Vec<&[[f64; 3]]> = paths.iter().map(Vec::as_slice).collect();
        let slices_m: Vec<&[f64]> = magnitudes.iter().map(Vec::as_slice).collect();
        let (arrow_count, needed_arrow_rows, overflow_arrows) = apply_field_lines_batched(
            py,
            line_handle,
            arrow_handle,
            &slices_p,
            &slices_m,
            &slot_indices,
            max_points_per_line,
            color_by_magnitude,
            stroke_width,
            stroke_opacity,
            taper_stroke_width,
            mag_low,
            mag_high,
            &colormap,
            fixed_line_rgba,
            fixed_arrow_rgba,
            arrow_spacing,
            &local_x,
            &local_y,
            layout,
        )?;
        Ok((
            min_magnitude,
            max_speed,
            arrow_count,
            needed_arrow_rows,
            overflow_arrows,
        ))
    }
}

#[derive(Clone, Copy)]
struct VmLayout {
    item_floats: usize,
    point: usize,
    stroke: usize,
    width: usize,
    subpath_range: usize,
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

fn write_subpath_range(bytes: &mut [u8], layout: VmLayout, row: usize, range: [f32; 2]) {
    write_f32s(
        bytes,
        row * layout.item_floats + layout.subpath_range,
        &range,
    );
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

fn parse_colormap(colormap_rgbs: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 3]>> {
    let (color_values, color_rows, color_cols) = vec_from_array2(colormap_rgbs);
    if color_cols != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "colormap_rgbs must have shape (M, 3)",
        ));
    }
    Ok((0..color_rows)
        .map(|row| {
            [
                color_values[row * 3],
                color_values[row * 3 + 1],
                color_values[row * 3 + 2],
            ]
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn apply_field_lines_update(
    py: Python<'_>,
    line_handles: &[u64],
    seeds: &[[f64; 3]],
    line_visible: &[bool],
    arrow_handles: &[u64],
    paths: &[&[[f64; 3]]],
    magnitudes: &[&[f64]],
    slot_indices: &[usize],
    max_points_per_line: usize,
    max_line_points: usize,
    color_by_magnitude: bool,
    stroke_width: f64,
    stroke_opacity: f64,
    taper_stroke_width: bool,
    magnitude_low: f64,
    magnitude_high: f64,
    colormap: &[[f64; 3]],
    fixed_line_rgba: Option<(f64, f64, f64, f64)>,
    fixed_arrow_rgba: Option<(f64, f64, f64, f64)>,
    arrow_spacing: Option<f64>,
    local_x: &[f64],
    local_y: &[f64],
    layout: VmLayout,
) -> PyResult<AppliedLines> {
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
        let path_slice = paths[entry];
        let mag_slice = magnitudes[entry];
        let path_len = path_slice.len();
        if path_len == 0 {
            continue;
        }
        let (anchors, kept): (Vec<[f64; 3]>, Vec<f64>) = if path_len <= limit {
            (path_slice.to_vec(), mag_slice.to_vec())
        } else {
            let last = path_len - 1;
            let indices: Vec<usize> = (0..limit)
                .map(|i| ((i as f64 * last as f64) / (limit - 1) as f64).floor() as usize)
                .collect();
            let anchors = indices.iter().map(|&i| path_slice[i.min(last)]).collect();
            let kept = indices.iter().map(|&i| mag_slice[i.min(last)]).collect();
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
                colormap,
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
            let rgba = gradient_rgba(value, magnitude_low, magnitude_high, colormap);
            [rgba[0], rgba[1], rgba[2], 1.0]
        } else {
            fixed_arrow.unwrap_or([1.0, 1.0, 1.0, 1.0])
        };
        let world = arrow_world_points(arrow_centers[i], arrow_directions[i], local_x, local_y);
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
) -> PyResult<AppliedLines> {
    let layout = VmLayout {
        item_floats: itemsize / 4,
        point: point_offset,
        stroke: stroke_offset,
        width: width_offset,
        subpath_range: 0,
    };
    if layout.item_floats == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "itemsize must be at least 4 bytes",
        ));
    }
    let seeds = catch_core(|| points_from_array(&seed_points))?;
    let path_points = catch_core(|| points_from_array(&paths_flat))?;
    let magnitudes = vec_from_array1(&magnitudes_flat);
    if path_offsets.len() != slot_indices.len() + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "path_offsets must have slot_indices length + 1 entries",
        ));
    }
    let colormap = parse_colormap(&colormap_rgbs)?;
    let local_x = vec_from_array1(&arrow_local_x);
    let local_y = vec_from_array1(&arrow_local_y);
    if local_x.len() != local_y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "arrow_local_x and arrow_local_y must have the same length",
        ));
    }
    let mut paths: Vec<&[[f64; 3]]> = Vec::with_capacity(slot_indices.len());
    let mut mags: Vec<&[f64]> = Vec::with_capacity(slot_indices.len());
    for entry in 0..slot_indices.len() {
        let start = path_offsets[entry];
        let end = path_offsets[entry + 1];
        if start > end || end > path_points.len() || end > magnitudes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "path_offsets are out of range",
            ));
        }
        paths.push(&path_points[start..end]);
        mags.push(&magnitudes[start..end]);
    }
    apply_field_lines_update(
        py,
        &line_handles,
        &seeds,
        &line_visible,
        &arrow_handles,
        &paths,
        &mags,
        &slot_indices,
        max_points_per_line,
        max_line_points,
        color_by_magnitude,
        stroke_width,
        stroke_opacity,
        taper_stroke_width,
        magnitude_low,
        magnitude_high,
        &colormap,
        fixed_line_rgba,
        fixed_arrow_rgba,
        arrow_spacing,
        &local_x,
        &local_y,
        layout,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_batched_arrows_to_bytes(
    bytes: &mut [u8],
    layout: VmLayout,
    points_flat: &[[f32; 3]],
    fills: &[[f32; 4]],
    arrow_count: usize,
    arrow_points: usize,
) -> Result<(), String> {
    let row_bytes = layout.item_floats * 4;
    if row_bytes == 0 {
        return Err("invalid VMobject data layout".to_string());
    }
    let capacity = bytes.len() / row_bytes;
    if arrow_count == 0 || arrow_points == 0 {
        for row in 0..capacity {
            write_point(bytes, layout, row, [0.0; 3]);
            write_rgba(bytes, layout, row, [0.0; 4]);
            write_subpath_range(bytes, layout, row, [0.0, 0.0]);
        }
        return Ok(());
    }
    let needed = arrow_count * (arrow_points + 1) - 1;
    if capacity < needed {
        return Err(format!(
            "batched arrow data has {capacity} rows, expected {needed}"
        ));
    }
    let mut cursor = 0usize;
    let mut last_pt = [0.0_f32; 3];
    for (i, &fill) in fills[..arrow_count].iter().enumerate() {
        let base = i * arrow_points;
        for r in 0..arrow_points {
            let pt = points_flat[base + r];
            write_point(bytes, layout, cursor, pt);
            write_rgba(bytes, layout, cursor, fill);
            write_subpath_range(
                bytes,
                layout,
                cursor,
                [r as f32, (arrow_points - 1 - r) as f32],
            );
            last_pt = pt;
            cursor += 1;
        }
        if i + 1 < arrow_count {
            write_point(bytes, layout, cursor, last_pt);
            write_rgba(bytes, layout, cursor, [0.0; 4]);
            write_subpath_range(bytes, layout, cursor, [0.0, 0.0]);
            cursor += 1;
        }
    }
    for row in cursor..capacity {
        write_point(bytes, layout, row, last_pt);
        write_rgba(bytes, layout, row, [0.0; 4]);
        write_subpath_range(bytes, layout, row, [0.0, 0.0]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_field_lines_batched(
    py: Python<'_>,
    line_handle: u64,
    arrow_handle: Option<u64>,
    paths: &[&[[f64; 3]]],
    magnitudes: &[&[f64]],
    slot_indices: &[usize],
    max_points_per_line: usize,
    color_by_magnitude: bool,
    stroke_width: f64,
    stroke_opacity: f64,
    taper_stroke_width: bool,
    magnitude_low: f64,
    magnitude_high: f64,
    colormap: &[[f64; 3]],
    fixed_line_rgba: Option<(f64, f64, f64, f64)>,
    fixed_arrow_rgba: Option<(f64, f64, f64, f64)>,
    arrow_spacing: Option<f64>,
    local_x: &[f64],
    local_y: &[f64],
    layout: VmLayout,
) -> PyResult<AppliedBatch> {
    let fixed_line = fixed_line_rgba.unwrap_or((0.0, 0.0, 0.0, 1.0));
    let fixed_line = [
        fixed_line.0 as f32,
        fixed_line.1 as f32,
        fixed_line.2 as f32,
        fixed_line.3 as f32,
    ];
    let fixed_arrow = fixed_arrow_rgba.map(|c| [c.0 as f32, c.1 as f32, c.2 as f32, 1.0]);
    let limit = max_points_per_line.max(2);
    let spacing = arrow_spacing.filter(|&value| value > 0.0 && !local_x.is_empty());

    let mut prepared_controls: Vec<Vec<[f64; 3]>> = Vec::with_capacity(slot_indices.len());
    let mut prepared_resampled: Vec<Vec<f64>> = Vec::with_capacity(slot_indices.len());
    let mut arrow_centers = Vec::new();
    let mut arrow_directions = Vec::new();
    let mut arrow_values = Vec::new();

    for entry in 0..slot_indices.len() {
        let slot = slot_indices[entry];
        let path_slice = paths[entry];
        let mag_slice = magnitudes[entry];
        let path_len = path_slice.len();
        if path_len == 0 {
            continue;
        }
        let (anchors, kept): (Vec<[f64; 3]>, Vec<f64>) = if path_len <= limit {
            (path_slice.to_vec(), mag_slice.to_vec())
        } else {
            let last = path_len - 1;
            let indices: Vec<usize> = (0..limit)
                .map(|i| ((i as f64 * last as f64) / (limit - 1) as f64).floor() as usize)
                .collect();
            let anchors = indices.iter().map(|&i| path_slice[i.min(last)]).collect();
            let kept = indices.iter().map(|&i| mag_slice[i.min(last)]).collect();
            (anchors, kept)
        };
        let control = smooth_path_points(&anchors);
        let real_len = control.len();
        let resampled = if color_by_magnitude {
            resample_control_values(&kept, real_len)
        } else {
            Vec::new()
        };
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
        prepared_controls.push(control);
        prepared_resampled.push(resampled);
    }

    let mut guard = crate::storage::store()?;
    {
        let Some(bytes) = guard.field_bytes_mut(line_handle, Field::Data) else {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "batched line data buffer is missing",
            ));
        };
        let row_bytes = layout.item_floats * 4;
        let capacity = bytes.len() / row_bytes;
        let active_count = prepared_controls.len();
        let needed: usize = if active_count == 0 {
            0
        } else {
            prepared_controls.iter().map(Vec::len).sum::<usize>() + (active_count - 1)
        };
        if capacity < needed {
            return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                "batched line buffer has {capacity} rows, expected {needed}"
            )));
        }
        let mut cursor = 0usize;
        let mut last_pt = [0.0_f32; 3];
        for (idx, control) in prepared_controls.iter().enumerate() {
            let real_len = control.len();
            let resampled = &prepared_resampled[idx];
            for (r, point) in control.iter().enumerate() {
                let pt = [point[0] as f32, point[1] as f32, point[2] as f32];
                write_point(bytes, layout, cursor, pt);
                let rgba = if color_by_magnitude {
                    let value = resampled.get(r).copied().unwrap_or(0.0);
                    let rgb = gradient_rgba(value, magnitude_low, magnitude_high, colormap);
                    [rgb[0], rgb[1], rgb[2], stroke_opacity as f32]
                } else {
                    fixed_line
                };
                write_rgba(bytes, layout, cursor, rgba);
                let width = if taper_stroke_width {
                    taper_width_at(r, real_len, stroke_width) as f32
                } else {
                    stroke_width as f32
                };
                write_width(bytes, layout, cursor, width);
                write_subpath_range(bytes, layout, cursor, [r as f32, (real_len - 1 - r) as f32]);
                last_pt = pt;
                cursor += 1;
            }
            if idx + 1 < active_count {
                write_point(bytes, layout, cursor, last_pt);
                write_rgba(bytes, layout, cursor, [0.0; 4]);
                write_width(bytes, layout, cursor, 0.0);
                write_subpath_range(bytes, layout, cursor, [0.0, 0.0]);
                cursor += 1;
            }
        }
        for row in cursor..capacity {
            write_point(bytes, layout, row, last_pt);
            write_rgba(bytes, layout, row, [0.0; 4]);
            write_width(bytes, layout, row, 0.0);
            write_subpath_range(bytes, layout, row, [0.0, 0.0]);
        }
    }
    if guard.bump_version(line_handle, Field::Data).is_none() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "batched line handle is missing",
        ));
    }

    let arrow_count = arrow_centers.len();
    let arrow_pts = local_x.len();
    let needed_arrow_rows = if arrow_count > 0 && arrow_pts > 0 {
        arrow_count * (arrow_pts + 1) - 1
    } else {
        0
    };
    let mut world_all: Vec<[f32; 3]> = Vec::with_capacity(arrow_count * arrow_pts);
    let mut fills_all: Vec<[f32; 4]> = Vec::with_capacity(arrow_count);
    for i in 0..arrow_count {
        let fill = if color_by_magnitude {
            let value = arrow_values.get(i).copied().unwrap_or(0.0);
            let rgba = gradient_rgba(value, magnitude_low, magnitude_high, colormap);
            [rgba[0], rgba[1], rgba[2], 1.0]
        } else {
            fixed_arrow.unwrap_or([1.0, 1.0, 1.0, 1.0])
        };
        fills_all.push(fill);
        let world = arrow_world_points(arrow_centers[i], arrow_directions[i], local_x, local_y);
        world_all.extend_from_slice(&world);
    }

    let mut overflow = None;
    if let Some(ah) = arrow_handle {
        let row_bytes = layout.item_floats * 4;
        if row_bytes == 0 {
            drop(guard);
            return Err(pyo3::exceptions::PyRuntimeError::new_err(
                "invalid VMobject data layout",
            ));
        }
        let capacity = match guard.field_bytes_mut(ah, Field::Data) {
            Some(buffer) => buffer.len() / row_bytes,
            None => 0,
        };
        if capacity >= needed_arrow_rows {
            let Some(bytes) = guard.field_bytes_mut(ah, Field::Data) else {
                drop(guard);
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "batched arrow data buffer is missing",
                ));
            };
            write_batched_arrows_to_bytes(
                bytes,
                layout,
                &world_all,
                &fills_all,
                arrow_count,
                arrow_pts,
            )
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
            guard.bump_version(ah, Field::Data);
        } else {
            drop(guard);
            let flat_pts: Vec<f32> = world_all.iter().flat_map(|p| *p).collect();
            let flat_fills: Vec<f32> = fills_all.iter().flat_map(|f| *f).collect();
            let pts_arr = PyArray1::from_vec(py, flat_pts)
                .reshape([arrow_count * arrow_pts, 3])
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            let fills_arr = PyArray1::from_vec(py, flat_fills)
                .reshape([arrow_count, 4])
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            overflow = Some((pts_arr.unbind().into_any(), fills_arr.unbind().into_any()));
            return Ok((arrow_count, needed_arrow_rows, overflow));
        }
    }
    drop(guard);
    Ok((arrow_count, needed_arrow_rows, overflow))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn field_lines_update_batched(
    py: Python<'_>,
    line_handle: u64,
    arrow_handle: Option<u64>,
    paths_flat: PyReadonlyArray2<'_, f64>,
    path_offsets: Vec<usize>,
    magnitudes_flat: PyReadonlyArray1<'_, f64>,
    slot_indices: Vec<usize>,
    max_points_per_line: usize,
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
    subpath_offset: usize,
) -> PyResult<AppliedBatch> {
    let layout = VmLayout {
        item_floats: itemsize / 4,
        point: point_offset,
        stroke: stroke_offset,
        width: width_offset,
        subpath_range: subpath_offset,
    };
    if layout.item_floats == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "itemsize must be at least 4 bytes",
        ));
    }
    let path_points = catch_core(|| points_from_array(&paths_flat))?;
    let magnitudes = vec_from_array1(&magnitudes_flat);
    if path_offsets.len() != slot_indices.len() + 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "path_offsets must have slot_indices length + 1 entries",
        ));
    }
    let colormap = parse_colormap(&colormap_rgbs)?;
    let local_x = vec_from_array1(&arrow_local_x);
    let local_y = vec_from_array1(&arrow_local_y);
    if local_x.len() != local_y.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "arrow_local_x and arrow_local_y must have the same length",
        ));
    }
    let mut paths: Vec<&[[f64; 3]]> = Vec::with_capacity(slot_indices.len());
    let mut mags: Vec<&[f64]> = Vec::with_capacity(slot_indices.len());
    for entry in 0..slot_indices.len() {
        let start = path_offsets[entry];
        let end = path_offsets[entry + 1];
        if start > end || end > path_points.len() || end > magnitudes.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "path_offsets are out of range",
            ));
        }
        paths.push(&path_points[start..end]);
        mags.push(&magnitudes[start..end]);
    }
    apply_field_lines_batched(
        py,
        line_handle,
        arrow_handle,
        &paths,
        &mags,
        &slot_indices,
        max_points_per_line,
        color_by_magnitude,
        stroke_width,
        stroke_opacity,
        taper_stroke_width,
        magnitude_low,
        magnitude_high,
        &colormap,
        fixed_line_rgba,
        fixed_arrow_rgba,
        arrow_spacing,
        &local_x,
        &local_y,
        layout,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn field_lines_write_batched_arrows(
    arrow_handle: u64,
    points_flat: PyReadonlyArray2<'_, f32>,
    fills: PyReadonlyArray2<'_, f32>,
    arrow_count: usize,
    arrow_points: usize,
    itemsize: usize,
    point_offset: usize,
    stroke_offset: usize,
    width_offset: usize,
    subpath_offset: usize,
) -> PyResult<()> {
    let layout = VmLayout {
        item_floats: itemsize / 4,
        point: point_offset,
        stroke: stroke_offset,
        width: width_offset,
        subpath_range: subpath_offset,
    };
    let pts_shape = points_flat.as_array();
    let fills_shape = fills.as_array();
    if pts_shape.ncols() < 3 || fills_shape.ncols() < 4 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "arrow points need 3 columns and fills need 4",
        ));
    }
    if arrow_count > 0 && arrow_points > 0 {
        let needed_points = arrow_count * arrow_points;
        if pts_shape.nrows() < needed_points {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "arrow points array has {} rows, expected at least {needed_points}",
                pts_shape.nrows(),
            )));
        }
        if fills_shape.nrows() < arrow_count {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "arrow fills array has {} rows, expected at least {arrow_count}",
                fills_shape.nrows(),
            )));
        }
    }
    let pts: Vec<[f32; 3]> = pts_shape
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect();
    let fls: Vec<[f32; 4]> = fills_shape
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2], r[3]])
        .collect();
    let mut guard = crate::storage::store()?;
    let Some(bytes) = guard.field_bytes_mut(arrow_handle, Field::Data) else {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "batched arrow data buffer is missing",
        ));
    };
    write_batched_arrows_to_bytes(bytes, layout, &pts, &fls, arrow_count, arrow_points)
        .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    guard.bump_version(arrow_handle, Field::Data);
    Ok(())
}
