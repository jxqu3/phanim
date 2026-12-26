//! Phase 6 PyO3 bindings for engine-owned mobject storage and tree metadata.

use std::sync::{LazyLock, Mutex};

use numpy::PyReadonlyArray1;
use phanim_core::storage::{Field, MobjectStore, ResizeMode};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type FieldInfo = (u64, usize, usize, String, u64);

static STORE: LazyLock<Mutex<MobjectStore>> = LazyLock::new(|| Mutex::new(MobjectStore::new()));

pub(crate) fn store() -> PyResult<std::sync::MutexGuard<'static, MobjectStore>> {
    STORE
        .lock()
        .map_err(|_| PyRuntimeError::new_err("mobject store lock was poisoned"))
}

fn field_from_u8(value: u8) -> PyResult<Field> {
    Field::from_u8(value).ok_or_else(|| PyValueError::new_err(format!("unknown field {value}")))
}

fn mode_from_u8(value: u8) -> PyResult<ResizeMode> {
    match value {
        0 => Ok(ResizeMode::Periodic),
        1 => Ok(ResizeMode::PreserveOrder),
        2 => Ok(ResizeMode::Interpolate),
        other => Err(PyValueError::new_err(format!(
            "unknown resize mode {other}"
        ))),
    }
}

#[pyfunction]
pub fn storage_create_handle() -> PyResult<u64> {
    Ok(store()?.create_handle())
}

#[pyfunction]
pub fn storage_release_handle(handle: u64) -> PyResult<bool> {
    crate::timeline::forget(handle);
    Ok(store()?.release_handle(handle))
}

#[pyfunction]
pub fn storage_handle_exists(handle: u64) -> PyResult<bool> {
    Ok(store()?.handle_exists(handle))
}

#[pyfunction]
#[pyo3(signature = (handle, field, itemsize, dtype, version, bytes=None))]
pub fn storage_attach_buffer<'py>(
    handle: u64,
    field: u8,
    itemsize: usize,
    dtype: String,
    version: u64,
    bytes: Option<Bound<'py, PyAny>>,
) -> PyResult<(u64, usize, usize)> {
    let field = field_from_u8(field)?;
    if itemsize == 0 {
        return Err(PyValueError::new_err("itemsize must be positive"));
    }
    let attached = match bytes {
        None => store()?.attach_buffer(handle, field, itemsize, dtype, version, None),
        Some(obj) => {
            if let Ok(array) = obj.extract::<PyReadonlyArray1<'_, u8>>() {
                let slice = array.as_slice().map_err(|_| {
                    PyValueError::new_err("storage buffer payload must be contiguous")
                })?;
                store()?.attach_buffer(handle, field, itemsize, dtype, version, Some(slice))
            } else {
                let payload = obj.extract::<Vec<u8>>()?;
                store()?.attach_buffer(handle, field, itemsize, dtype, version, Some(&payload))
            }
        }
    };
    attached.ok_or_else(|| PyValueError::new_err(format!("unknown mobject handle {handle}")))
}

#[pyfunction]
pub fn storage_resize_field(
    handle: u64,
    field: u8,
    new_len: usize,
    mode: u8,
) -> PyResult<(u64, usize, usize, usize)> {
    let field = field_from_u8(field)?;
    let mode = mode_from_u8(mode)?;
    store()?
        .resize_field(handle, field, new_len, mode)
        .ok_or_else(|| PyValueError::new_err(format!("cannot resize handle {handle}")))
}

#[pyfunction]
pub fn storage_replace_bytes<'py>(
    handle: u64,
    field: u8,
    itemsize: usize,
    dtype: String,
    version: u64,
    bytes: Bound<'py, PyAny>,
) -> PyResult<(u64, usize)> {
    let field = field_from_u8(field)?;
    if itemsize == 0 {
        return Err(PyValueError::new_err("itemsize must be positive"));
    }
    let replaced = if let Ok(array) = bytes.extract::<PyReadonlyArray1<'_, u8>>() {
        let slice = array
            .as_slice()
            .map_err(|_| PyValueError::new_err("storage buffer payload must be contiguous"))?;
        store()?.replace_field_bytes(handle, field, itemsize, dtype, version, slice)
    } else {
        let payload = bytes.extract::<Vec<u8>>()?;
        store()?.replace_field_bytes(handle, field, itemsize, dtype, version, &payload)
    };
    replaced.ok_or_else(|| PyValueError::new_err(format!("unknown mobject handle {handle}")))
}

#[pyfunction]
pub fn storage_field_info(handle: u64, field: u8) -> PyResult<Option<FieldInfo>> {
    let field = field_from_u8(field)?;
    Ok(store()?.field_info(handle, field))
}

#[pyfunction]
pub fn storage_buffer_address(buffer_id: u64) -> PyResult<Option<usize>> {
    Ok(store()?.buffer_address(buffer_id))
}

#[pyfunction]
pub fn storage_buffer_len(buffer_id: u64) -> PyResult<Option<usize>> {
    Ok(store()?.buffer_len(buffer_id))
}

#[pyfunction]
pub fn storage_release_buffer(buffer_id: u64) -> PyResult<bool> {
    Ok(store()?.release_buffer(buffer_id))
}

#[pyfunction]
pub fn storage_field_bytes<'py>(
    py: Python<'py>,
    handle: u64,
    field: u8,
) -> PyResult<Option<Py<PyBytes>>> {
    let field = field_from_u8(field)?;
    let guard = store()?;
    Ok(guard
        .field_bytes(handle, field)
        .map(|bytes| PyBytes::new(py, bytes).unbind()))
}

#[pyfunction]
pub fn storage_field_version(handle: u64, field: u8) -> PyResult<Option<u64>> {
    let field = field_from_u8(field)?;
    Ok(store()?.version(handle, field))
}

#[pyfunction]
pub fn storage_set_field_version(handle: u64, field: u8, version: u64) -> PyResult<bool> {
    let field = field_from_u8(field)?;
    Ok(store()?.set_version(handle, field, version))
}

#[pyfunction]
pub fn storage_bump_field_version(handle: u64, field: u8) -> PyResult<Option<u64>> {
    let field = field_from_u8(field)?;
    Ok(store()?.bump_version(handle, field))
}

#[pyfunction]
pub fn storage_children(handle: u64) -> PyResult<Option<Vec<u64>>> {
    Ok(store()?.children(handle).map(<[u64]>::to_vec))
}

#[pyfunction]
pub fn storage_parents(handle: u64) -> PyResult<Option<Vec<u64>>> {
    Ok(store()?.parents(handle).map(<[u64]>::to_vec))
}

#[pyfunction]
pub fn storage_set_children(handle: u64, children: Vec<u64>) -> PyResult<bool> {
    Ok(store()?.set_children(handle, children))
}

#[pyfunction]
pub fn storage_append_child(parent: u64, child: u64) -> PyResult<bool> {
    Ok(store()?.append_child(parent, child))
}

#[pyfunction]
pub fn storage_insert_child(parent: u64, index: usize, child: u64) -> PyResult<bool> {
    Ok(store()?.insert_child(parent, index, child))
}

#[pyfunction]
pub fn storage_remove_child_at(parent: u64, index: usize) -> PyResult<Option<u64>> {
    Ok(store()?.remove_child_at(parent, index))
}

#[pyfunction]
pub fn storage_replace_child(parent: u64, index: usize, child: u64) -> PyResult<bool> {
    Ok(store()?.replace_child(parent, index, child))
}

#[pyfunction]
pub fn storage_set_parents(handle: u64, parents: Vec<u64>) -> PyResult<bool> {
    Ok(store()?.set_parents(handle, parents))
}

#[pyfunction]
pub fn storage_append_parent(child: u64, parent: u64) -> PyResult<bool> {
    Ok(store()?.append_parent(child, parent))
}

#[pyfunction]
pub fn storage_remove_parent(child: u64, parent: u64) -> PyResult<bool> {
    Ok(store()?.remove_parent(child, parent))
}

#[pyfunction]
pub fn storage_family(handle: u64, recurse: bool) -> PyResult<Option<Vec<u64>>> {
    Ok(store()?.family(handle, recurse))
}

#[pyfunction]
pub fn storage_detach_children(handle: u64) -> PyResult<bool> {
    Ok(store()?.set_children(handle, Vec::new()))
}

#[pyfunction]
pub fn storage_tree_revision() -> PyResult<u64> {
    Ok(store()?.tree_revision())
}

#[pyfunction]
pub fn storage_touch_tree() -> PyResult<()> {
    store()?.touch_tree();
    Ok(())
}

#[pyfunction]
pub fn storage_z_index(handle: u64) -> PyResult<Option<f64>> {
    Ok(store()?.z_index(handle))
}

#[pyfunction]
pub fn storage_set_z_index(handle: u64, z_index: f64) -> PyResult<bool> {
    Ok(store()?.set_z_index(handle, z_index))
}

pub(crate) fn field_bytes_for_render(handle: u64, field: u8) -> PyResult<Option<Vec<u8>>> {
    let field = field_from_u8(field)?;
    Ok(store()?.field_bytes(handle, field).map(<[u8]>::to_vec))
}
