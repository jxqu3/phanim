//! Phase 4 PyO3 bindings for the timeline snapshot store.

use std::sync::{LazyLock, Mutex};

use numpy::{PyReadonlyArray1, PyReadwriteArray1, PyUntypedArrayMethods};
use phanim_core::snapshot::SnapshotStore;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3::types::PyDict;

static STORE: LazyLock<Mutex<SnapshotStore>> = LazyLock::new(|| Mutex::new(SnapshotStore::new()));

fn store() -> PyResult<std::sync::MutexGuard<'static, SnapshotStore>> {
    STORE
        .lock()
        .map_err(|_| PyRuntimeError::new_err("snapshot store lock was poisoned"))
}

fn contiguous_bytes<'a>(array: &'a PyReadonlyArray1<'_, u8>) -> PyResult<&'a [u8]> {
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err("snapshot buffers must be contiguous"))
}

#[pyfunction]
pub fn snapshot_create<'py>(
    arrays: Vec<PyReadonlyArray1<'py, u8>>,
) -> PyResult<(u64, Vec<usize>, Vec<bool>)> {
    let mut buffers: Vec<&[u8]> = Vec::with_capacity(arrays.len());
    for array in &arrays {
        buffers.push(contiguous_bytes(array)?);
    }
    let creation = store()?.create_snapshot(&buffers);
    Ok((creation.snapshot_id, creation.blob_ids, creation.reused))
}

#[pyfunction]
pub fn snapshot_release(snapshot_id: u64) -> PyResult<bool> {
    Ok(store()?.release_snapshot(snapshot_id))
}

#[pyfunction]
pub fn snapshot_blob_equals(blob_id: usize, array: PyReadonlyArray1<'_, u8>) -> PyResult<bool> {
    let bytes = contiguous_bytes(&array)?;
    Ok(store()?.blob_equals(blob_id, bytes))
}

#[pyfunction]
pub fn snapshot_restore_blob(
    blob_id: usize,
    mut destination: PyReadwriteArray1<'_, u8>,
) -> PyResult<bool> {
    let guard = store()?;
    let len = destination.len();
    if let Some(blob) = guard.blob(blob_id) {
        if blob.len() != len {
            return Ok(false);
        }
        if let Ok(slice) = destination.as_slice_mut() {
            slice.copy_from_slice(blob);
            return Ok(true);
        }
        let mut index = 0usize;
        for slot in destination.as_array_mut().iter_mut() {
            *slot = blob[index];
            index += 1;
        }
        return Ok(true);
    }
    Ok(false)
}

#[pyfunction]
pub fn snapshot_blob_bytes<'py>(py: Python<'py>, blob_id: usize) -> PyResult<Py<PyBytes>> {
    let guard = store()?;
    let Some(blob) = guard.blob(blob_id) else {
        return Err(PyValueError::new_err(format!(
            "unknown snapshot blob {blob_id}"
        )));
    };
    Ok(PyBytes::new(py, blob).unbind())
}

#[pyfunction]
pub fn snapshot_blob_len(blob_id: usize) -> PyResult<Option<usize>> {
    Ok(store()?.blob(blob_id).map(<[u8]>::len))
}

#[pyfunction]
pub fn snapshot_stats(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let stats = store()?.stats();
    let dict = PyDict::new(py);
    dict.set_item("live_blobs", stats.live_blobs)?;
    dict.set_item("live_bytes", stats.live_bytes)?;
    dict.set_item("snapshots", stats.snapshots)?;
    dict.set_item("dedup_hits", stats.dedup_hits)?;
    dict.set_item("dedup_bytes_saved", stats.dedup_bytes_saved)?;
    Ok(dict.unbind())
}

#[pyfunction]
pub fn snapshot_clear() -> PyResult<()> {
    store()?.clear();
    Ok(())
}
