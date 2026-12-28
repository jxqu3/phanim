//! Bindings for `phanim_core::shadow`.

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use phanim_core::error::CoreError;
use phanim_core::shadow::{self, CasterLayout};
use phanim_core::storage::Field;
use pyo3::prelude::*;

use crate::bridge::{catch_core, vec_from_array2};
use crate::timeline::TimelineNode;

#[pyfunction]
pub fn shadow_light_axes(forward: [f64; 3]) -> [[f64; 3]; 2] {
    shadow::light_axes(forward)
}

#[pyfunction]
pub fn shadow_narrowest_cone(
    eye: [f64; 3],
    points: PyReadonlyArray2<'_, f64>,
    widest: f64,
) -> PyResult<Option<([f64; 3], f64)>> {
    let (values, _rows, dim) = vec_from_array2(&points);
    catch_core(|| {
        if dim != 3 {
            return Err(CoreError::value_error("points must have shape (N, 3)"));
        }
        Ok(shadow::narrowest_cone(eye, values.as_chunks().0, widest))
    })
}

/// The box around a surface as the six numbers of its lowest and highest corner, or None if
/// it casts no shadow. The buffers are the node of a recorded mobject, or arrays of bytes.
/// `layout` has the members of `CasterLayout`, in this order.
#[pyfunction]
pub fn shadow_caster_bounds(
    data: &Bound<'_, PyAny>,
    uniforms: &Bound<'_, PyAny>,
    layout: (usize, usize, usize, usize, usize),
) -> PyResult<Option<[f32; 6]>> {
    let (stride, point, model, casts_shadow, fixed_in_frame) = layout;
    let layout = CasterLayout {
        stride,
        point,
        model,
        casts_shadow,
        fixed_in_frame,
    };
    let bounds = with_bytes(data, Field::Data, |data| {
        with_bytes(uniforms, Field::Uniforms, |uniforms| {
            catch_core(|| shadow::caster_bounds(data, uniforms, &layout))
        })
    })?;
    Ok(bounds.map(|[low, high]| [low[0], low[1], low[2], high[0], high[1], high[2]]))
}

fn with_bytes<T>(
    buffer: &Bound<'_, PyAny>,
    field: Field,
    read: impl FnOnce(&[u8]) -> PyResult<T>,
) -> PyResult<T> {
    if let Ok(node) = buffer.cast::<TimelineNode>() {
        return read(&node.get().shared_bytes(field)?);
    }
    let array: PyReadonlyArray1<'_, u8> = buffer.extract()?;
    read(array.as_slice()?)
}
