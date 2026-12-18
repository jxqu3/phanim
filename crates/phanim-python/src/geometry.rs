//! Phase 2D PyO3 bindings for vectorized geometry kernels.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1};
use phanim_core::error::CoreError;
use phanim_core::geometry;
use pyo3::prelude::*;

use crate::bridge::{catch_core, vec_from_array1, vec_from_array2};

#[pyfunction]
pub fn geometry_transform_points(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    matrix: PyReadonlyArray2<'_, f64>,
    offset: PyReadonlyArray1<'_, f64>,
    about: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let (values, _rows, dim) = vec_from_array2(&points);
    let (matrix_values, out_dim, cols) = vec_from_array2(&matrix);
    let offset_values = vec_from_array1(&offset);
    let about_values = about.as_ref().map(vec_from_array1);
    let out = catch_core(|| {
        if cols != dim {
            return Err(CoreError::value_error(format!(
                "matrix must have shape (M, {dim}), got (M, {cols})"
            )));
        }
        geometry::transform_points(
            &values,
            dim,
            &matrix_values,
            out_dim,
            &offset_values,
            about_values.as_deref(),
        )
    })?;
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
pub fn geometry_bounds(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let (values, _rows, dim) = vec_from_array2(&points);
    let out = catch_core(|| geometry::bounds(&values, dim))?;
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
pub fn geometry_arrays_equal_f32(
    left: PyReadonlyArray1<'_, f32>,
    right: PyReadonlyArray1<'_, f32>,
) -> bool {
    let a: Vec<f32> = left
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| left.as_array().iter().copied().collect());
    let b: Vec<f32> = right
        .as_slice()
        .map(|s| s.to_vec())
        .unwrap_or_else(|_| right.as_array().iter().copied().collect());
    geometry::arrays_equal_f32(&a, &b)
}

#[pyfunction]
pub fn geometry_blend_f32(
    left: PyReadonlyArray1<'_, f32>,
    right: PyReadonlyArray1<'_, f32>,
    alpha: f32,
    mut out: PyReadwriteArray1<'_, f32>,
) -> PyResult<()> {
    if let (Ok(left_slice), Ok(right_slice), Ok(out_slice)) =
        (left.as_slice(), right.as_slice(), out.as_slice_mut())
    {
        return catch_core(|| geometry::blend_f32_into(left_slice, right_slice, alpha, out_slice));
    }
    let left_values: Vec<f32> = left.as_array().iter().copied().collect();
    let right_values: Vec<f32> = right.as_array().iter().copied().collect();
    catch_core(|| {
        let mut out_view = out.as_array_mut();
        if out_view.len() != left_values.len() || out_view.len() != right_values.len() {
            return Err(CoreError::value_error(
                "blend arrays must have the same length",
            ));
        }
        let mut temp = vec![0.0_f32; out_view.len()];
        geometry::blend_f32_into(&left_values, &right_values, alpha, &mut temp)?;
        for (slot, value) in out_view.iter_mut().zip(temp) {
            *slot = value;
        }
        Ok(())
    })
}

#[pyfunction]
pub fn geometry_resize_with_interpolation(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    length: usize,
) -> PyResult<Py<PyArray1<f64>>> {
    let (values, _rows, dim) = vec_from_array2(&points);
    let out = catch_core(|| geometry::resize_with_interpolation_f64(&values, dim, length))?;
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
pub fn geometry_corner_handles(
    py: Python<'_>,
    anchors: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let (values, _rows, dim) = vec_from_array2(&anchors);
    let out = catch_core(|| geometry::corner_handles(&values, dim))?;
    Ok(PyArray1::from_vec(py, out).unbind())
}

#[pyfunction]
pub fn geometry_path_contains(
    py: Python<'_>,
    points: PyReadonlyArray2<'_, f64>,
    queries: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyArray1<bool>>> {
    let (path, _path_rows, path_dim) = vec_from_array2(&points);
    let (query_values, _query_rows, query_dim) = vec_from_array2(&queries);
    let out = catch_core(|| {
        if path_dim != 3 {
            return Err(CoreError::value_error(format!(
                "points must have shape (N, 3), got (N, {path_dim})"
            )));
        }
        if query_dim != 2 {
            return Err(CoreError::value_error(format!(
                "queries must have shape (M, 2), got (M, {query_dim})"
            )));
        }
        geometry::path_contains(&path, &query_values)
    })?;
    Ok(PyArray1::from_vec(py, out).unbind())
}
