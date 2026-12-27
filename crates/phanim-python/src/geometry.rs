//! Phase 2D PyO3 bindings for vectorized geometry kernels.

use std::sync::Arc;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1};
use phanim_core::error::CoreError;
use phanim_core::geometry::{self, FieldRule};
use phanim_core::transform::{self, Model};
use pyo3::exceptions::PyValueError;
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

/// The corners around the points of some records as a model matrix places them.
#[pyfunction]
pub fn geometry_transformed_bounds(
    records: PyReadonlyArray1<'_, u8>,
    stride: usize,
    offset: usize,
    model: PyReadonlyArray1<'_, f32>,
) -> PyResult<[f32; 6]> {
    let records = records.as_slice()?;
    let model: Model = model
        .as_slice()?
        .try_into()
        .map_err(|_| PyValueError::new_err("a model matrix has 12 numbers"))?;
    let [low, high] = catch_core(|| transform::placed_bounds(records, stride, offset, &model))?;
    Ok([low[0], low[1], low[2], high[0], high[1], high[2]])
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

/// Moves points along arcs, see `_ArcPath` in `phanimlib/utils/paths.py`.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct ArcPath(Arc<geometry::ArcPath>);

#[pymethods]
impl ArcPath {
    #[new]
    fn new(angles: Vec<f64>, axis: [f64; 3]) -> PyResult<Self> {
        let path = catch_core(|| geometry::ArcPath::new(angles, axis))?;
        Ok(Self(Arc::new(path)))
    }

    /// Move a flat array of points.
    fn points(
        &self,
        py: Python<'_>,
        start: PyReadonlyArray1<'_, f64>,
        end: PyReadonlyArray1<'_, f64>,
        alpha: f64,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let (start, end) = (start.as_slice()?, end.as_slice()?);
        let out = catch_core(|| self.0.points(start, end, alpha))?;
        Ok(PyArray1::from_vec(py, out).unbind())
    }
}

/// How to blend two arrays of one structured dtype.
///
/// `larger` holds the offset and size in bytes of each field to keep the larger
/// value of, and `paths` the offset of each point to move along an arc.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct BlendRules(pub(crate) Arc<geometry::BlendRules>);

#[pymethods]
impl BlendRules {
    #[new]
    fn new(
        itemsize: usize,
        larger: Vec<(usize, usize)>,
        paths: Vec<(usize, Bound<'_, ArcPath>)>,
    ) -> PyResult<Self> {
        let larger = larger
            .into_iter()
            .map(|(offset, len)| (offset, len, FieldRule::KeepLarger));
        let paths = paths
            .into_iter()
            .map(|(offset, path)| (offset, 12, FieldRule::Along(Arc::clone(&path.get().0))));
        let rules =
            catch_core(|| geometry::BlendRules::new(itemsize, larger.chain(paths).collect()))?;
        Ok(Self(Arc::new(rules)))
    }

    /// Blend the bytes of two arrays into those of a third.
    fn blend(
        &self,
        left: PyReadonlyArray1<'_, u8>,
        right: PyReadonlyArray1<'_, u8>,
        alpha: f64,
        mut out: PyReadwriteArray1<'_, u8>,
    ) -> PyResult<()> {
        let (left, right) = (left.as_slice()?, right.as_slice()?);
        let out = out.as_slice_mut()?;
        catch_core(|| self.0.blend(left, right, alpha, out))
    }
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
