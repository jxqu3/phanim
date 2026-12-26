//! PyO3 bindings for recording and restoring timeline frames.
//!
//! A frame is a tree of `TimelineNode`s, one per member of the scene. Nodes are
//! immutable and shared: a member whose whole subtree did not change keeps the
//! node of the frame before. They are Python objects so that the garbage
//! collector sees the attributes they hold, which often lead back to the scene.
//!
//! No lock may be held while Python code can run, and dropping a reference can
//! run Python code. So references are only cloned under `MEMBERS`.

use std::collections::HashSet;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use numpy::{
    PyArray1, PyArrayDyn, PyArrayMethods, PyReadwriteArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use phanim_core::storage::{Field, IdMap};
use phanim_core::timeline::{Blob, BlobStore};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PySet, PyTuple, PyWeakrefMethods, PyWeakrefReference};

use crate::storage::store;

static BLOBS: LazyLock<Mutex<BlobStore>> = LazyLock::new(|| Mutex::new(BlobStore::new()));
static MEMBERS: LazyLock<Mutex<Members>> = LazyLock::new(Mutex::default);

/// What a live mobject is known to hold.
struct Member {
    /// The node it was last recorded as or restored to. Weak, so that a mobject
    /// does not keep old frames alive.
    node: Py<PyWeakrefReference>,
    /// An attribute was assigned since.
    changed: bool,
    /// Attributes which are not restored may differ from the node, so the next
    /// recording has to look at all of them.
    inexact: bool,
}

#[derive(Default)]
struct Members {
    known: IdMap<Member>,
    /// Members which were gone when a frame was restored, and the live mobjects
    /// made in their place.
    stand_ins: IdMap<u64>,
    stands_for: IdMap<u64>,
    /// Members of a type which copies itself.
    generic: HashSet<u64>,
}

impl Members {
    fn resolve(&self, handle: u64) -> u64 {
        self.stand_ins.get(&handle).copied().unwrap_or(handle)
    }
}

fn poisoned<T>(_: T) -> PyErr {
    PyRuntimeError::new_err("timeline lock was poisoned")
}

fn members() -> PyResult<MutexGuard<'static, Members>> {
    MEMBERS.lock().map_err(poisoned)
}

fn blobs() -> PyResult<MutexGuard<'static, BlobStore>> {
    BLOBS.lock().map_err(poisoned)
}

fn field_from_u8(value: u8) -> PyResult<Field> {
    Field::from_u8(value).ok_or_else(|| PyValueError::new_err(format!("unknown field {value}")))
}

/// Forget a mobject which is gone.
pub(crate) fn forget(handle: u64) {
    let Ok(mut members) = MEMBERS.lock() else {
        return;
    };
    let known = members.known.remove(&handle);
    members.generic.remove(&handle);
    if let Some(original) = members.stands_for.remove(&handle) {
        members.stand_ins.remove(&original);
    }
    drop(members);
    drop(known);
}

/// The Python attributes of one member. Shared by nodes until one changes.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct TimelineAttributes {
    /// What Python needs to compare, restore and copy them.
    #[pyo3(get)]
    record: Py<PyAny>,
    /// Arrays can be written in place, so each live one is paired with the copy
    /// that was recorded.
    arrays: Mutex<Vec<(Py<PyAny>, Py<PyAny>)>>,
    /// Holds other values which can change in place, so Python compares them.
    #[pyo3(get)]
    watched: bool,
    /// The type copies itself, so that a frame holds a copy instead.
    #[pyo3(get)]
    generic: bool,
}

#[pymethods]
impl TimelineAttributes {
    #[new]
    fn new(
        record: Py<PyAny>,
        arrays: Vec<(Py<PyAny>, Py<PyAny>)>,
        watched: bool,
        generic: bool,
    ) -> Self {
        Self {
            record,
            arrays: Mutex::new(arrays),
            watched,
            generic,
        }
    }

    /// Pair the recorded copies with the arrays the mobject holds now.
    fn watch_arrays(&self, arrays: Vec<(Py<PyAny>, Py<PyAny>)>) -> PyResult<()> {
        let old = std::mem::replace(&mut *self.arrays.lock().map_err(poisoned)?, arrays);
        drop(old);
        Ok(())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.record)?;
        if let Ok(arrays) = self.arrays.try_lock() {
            for (live, copy) in arrays.iter() {
                visit.call(live)?;
                visit.call(copy)?;
            }
        }
        Ok(())
    }
}

impl TimelineAttributes {
    fn arrays_current(&self, py: Python<'_>) -> PyResult<bool> {
        let mut unknown = Vec::new();
        for (live, copy) in self.arrays.lock().map_err(poisoned)?.iter() {
            match same_numbers(live.bind(py), copy.bind(py)) {
                Some(true) => {}
                Some(false) => return Ok(false),
                None => unknown.push((live.clone_ref(py), copy.clone_ref(py))),
            }
        }
        // These call into Python, so only after the lock is given up
        for (live, copy) in &unknown {
            if !same_array(live.bind(py), copy.bind(py))? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Compare two arrays of one element type, or None if they are not of it.
fn same_elements<T: numpy::Element + Copy, B: PartialEq>(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    bits: impl Fn(T) -> B,
) -> Option<bool> {
    let left = left.cast::<PyArrayDyn<T>>().ok()?;
    let right = right.cast::<PyArrayDyn<T>>().ok()?;
    if left.shape() != right.shape() {
        return Some(false);
    }
    // Most are points. Copying so few numbers is cheaper than a checked borrow.
    if left.len() <= 16 {
        let (left, right) = (left.to_vec().ok()?, right.to_vec().ok()?);
        return Some(left.into_iter().map(&bits).eq(right.into_iter().map(&bits)));
    }
    let (left, right) = (left.try_readonly().ok()?, right.try_readonly().ok()?);
    let (left, right) = (left.as_slice().ok()?, right.as_slice().ok()?);
    Some(
        left.iter()
            .zip(right)
            .all(|(left, right)| bits(*left) == bits(*right)),
    )
}

/// Compare two arrays of a common number type without calling into Python.
fn same_numbers(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> Option<bool> {
    same_elements(left, right, f64::to_bits)
        .or_else(|| same_elements(left, right, f32::to_bits))
        .or_else(|| same_elements(left, right, |value: i64| value))
}

/// Whether two arrays of the same dtype hold the same bytes in the same shape.
fn same_array(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> PyResult<bool> {
    let (left, right) = (
        left.cast::<PyUntypedArray>()?,
        right.cast::<PyUntypedArray>()?,
    );
    Ok(left.shape() == right.shape()
        && left
            .call_method0("tobytes")?
            .eq(right.call_method0("tobytes")?)?)
}

/// One member in one or more frames.
#[pyclass(frozen, weakref, module = "phanimlib._phanim")]
pub struct TimelineNode {
    #[pyo3(get)]
    handle: u64,
    fields: [Arc<Blob>; 2],
    #[pyo3(get)]
    attributes: Py<TimelineAttributes>,
    children: Vec<Py<TimelineNode>>,
    /// Whether this member or one below it has a type which copies itself.
    #[pyo3(get)]
    generic: bool,
    /// Where Python keeps a weak reference to the mobject copy made from this.
    shell: Mutex<Option<Py<PyAny>>>,
}

#[pymethods]
impl TimelineNode {
    #[getter]
    fn children<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.children.iter().map(|child| child.bind(py)))
    }

    #[getter]
    fn shell(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let shell = self.shell.lock().map_err(poisoned)?;
        Ok(shell.as_ref().map(|shell| shell.clone_ref(py)))
    }

    #[setter]
    fn set_shell(&self, shell: Py<PyAny>) -> PyResult<()> {
        let old = self.shell.lock().map_err(poisoned)?.replace(shell);
        drop(old);
        Ok(())
    }

    fn blob_id(&self, field: u8) -> PyResult<u64> {
        Ok(self.blob(field)?.id())
    }

    fn blob_len(&self, field: u8) -> PyResult<usize> {
        Ok(self.blob(field)?.bytes().len())
    }

    fn blob_bytes<'py>(&self, py: Python<'py>, field: u8) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, self.blob(field)?.bytes()))
    }

    fn blob_equals(&self, field: u8, array: &Bound<'_, PyArray1<u8>>) -> PyResult<bool> {
        let array = array.readonly();
        let bytes = array
            .as_slice()
            .map_err(|_| PyValueError::new_err("timeline buffers must be contiguous"))?;
        Ok(self.blob(field)?.bytes() == bytes)
    }

    /// Copy the bytes over an array of the same size. False if the size differs.
    fn copy_blob_into(
        &self,
        field: u8,
        mut destination: PyReadwriteArray1<'_, u8>,
    ) -> PyResult<bool> {
        let bytes = self.blob(field)?.bytes();
        let destination = destination
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("timeline buffers must be contiguous"))?;
        if destination.len() != bytes.len() {
            return Ok(false);
        }
        destination.copy_from_slice(bytes);
        Ok(true)
    }

    /// Whether both record the same member with the same content.
    fn same(&self, other: &TimelineNode) -> bool {
        std::ptr::eq(self, other)
            || (self.handle == other.handle
                && self.attributes.is(&other.attributes)
                && self.fields[0].id() == other.fields[0].id()
                && self.fields[1].id() == other.fields[1].id()
                && self.children.len() == other.children.len()
                && self
                    .children
                    .iter()
                    .zip(&other.children)
                    .all(|(left, right)| left.is(right) || left.get().same(right.get())))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        visit.call(&self.attributes)?;
        for child in &self.children {
            visit.call(child)?;
        }
        Ok(())
    }
}

impl TimelineNode {
    fn blob(&self, field: u8) -> PyResult<&Blob> {
        Ok(&self.fields[field_from_u8(field)? as usize])
    }
}

/// Take over which members had an attribute assigned.
fn drain_changed(changed: &Bound<'_, PySet>) -> PyResult<()> {
    if changed.is_empty() {
        return Ok(());
    }
    let handles: Vec<u64> = changed
        .iter()
        .map(|handle| handle.extract())
        .collect::<PyResult<_>>()?;
    changed.clear();
    let mut members = members()?;
    for handle in handles {
        // One which is not known yet is looked at in full anyway
        if let Some(member) = members.known.get_mut(&handle) {
            member.changed = true;
        }
    }
    Ok(())
}

struct Known<'py> {
    node: Option<Bound<'py, TimelineNode>>,
    changed: bool,
    inexact: bool,
}

fn known(py: Python<'_>, handle: u64) -> PyResult<Known<'_>> {
    let (node, changed, inexact) = {
        let members = members()?;
        let Some(member) = members.known.get(&handle) else {
            return Ok(Known {
                node: None,
                changed: true,
                inexact: true,
            });
        };
        (member.node.clone_ref(py), member.changed, member.inexact)
    };
    Ok(Known {
        node: node.bind(py).upgrade_as::<TimelineNode>()?,
        changed,
        inexact,
    })
}

fn remember(handle: u64, node: &Bound<'_, TimelineNode>, inexact: bool) -> PyResult<()> {
    let member = Member {
        node: PyWeakrefReference::new(node.as_any())?.unbind(),
        changed: false,
        inexact,
    };
    let old = members()?.known.insert(handle, member);
    drop(old);
    Ok(())
}

struct Capture<'a, 'py> {
    py: Python<'py>,
    record: &'a Bound<'py, PyAny>,
    is_current: &'a Bound<'py, PyAny>,
    path: Vec<u64>,
}

impl<'py> Capture<'_, 'py> {
    fn member(&mut self, handle: u64) -> PyResult<Option<Bound<'py, TimelineNode>>> {
        let py = self.py;
        let Known {
            node: last,
            changed,
            inexact,
        } = known(py, handle)?;

        let (fields, child_handles) = {
            let store = store()?;
            let Some(child_handles) = store.children(handle) else {
                return Ok(None);
            };
            let field = |field: Field| -> PyResult<Arc<Blob>> {
                let (dtype, bytes) = store.field_content(handle, field).unwrap_or(("", &[]));
                if let Some(last) = &last {
                    let blob = &last.get().fields[field as usize];
                    if blob.matches(dtype, bytes) {
                        return Ok(Arc::clone(blob));
                    }
                }
                Ok(blobs()?.store(dtype, bytes))
            };
            (
                [field(Field::Data)?, field(Field::Uniforms)?],
                child_handles.to_vec(),
            )
        };

        let old = last.as_ref().map(|last| &last.get().attributes);
        let mut kept = None;
        if let Some(old) = old
            && !changed
            && !inexact
            && old.get().arrays_current(py)?
            && (!old.get().watched || self.is_current.call1((handle, old))?.extract::<bool>()?)
        {
            kept = Some(old.clone_ref(py));
        }
        let attributes = if let Some(kept) = kept {
            kept
        } else {
            let made = self.record.call1((handle, old))?;
            if made.is_none() {
                return Ok(None);
            }
            let made = made.cast_into::<TimelineAttributes>()?;
            if made.get().generic {
                members()?.generic.insert(handle);
            }
            made.unbind()
        };

        // A tree can be made cyclic, and has to end all the same
        self.path.push(handle);
        let mut children = Vec::with_capacity(child_handles.len());
        for child in child_handles {
            if !self.path.contains(&child)
                && let Some(child) = self.member(child)?
            {
                children.push(child);
            }
        }
        self.path.pop();

        if let Some(last) = &last {
            let node = last.get();
            if attributes.is(&node.attributes)
                && fields
                    .iter()
                    .zip(&node.fields)
                    .all(|(new, old)| Arc::ptr_eq(new, old))
                && children.len() == node.children.len()
                && children
                    .iter()
                    .zip(&node.children)
                    .all(|(new, old)| new.is(old))
            {
                if changed || inexact {
                    remember(handle, last, false)?;
                }
                return Ok(Some(last.clone()));
            }
        }
        let generic = attributes.get().generic || children.iter().any(|child| child.get().generic);
        let node = Bound::new(
            py,
            TimelineNode {
                handle,
                fields,
                attributes,
                children: children.into_iter().map(Bound::unbind).collect(),
                generic,
                shell: Mutex::new(None),
            },
        )?;
        remember(handle, &node, false)?;
        Ok(Some(node))
    }
}

/// Whether a tree is known to have a member of a type which copies itself.
fn has_generic(handle: u64) -> PyResult<bool> {
    let mut store = store()?;
    let members = members()?;
    if members.generic.is_empty() {
        return Ok(false);
    }
    let family = store.family(handle, true).unwrap_or_default();
    Ok(family.iter().any(|member| members.generic.contains(member)))
}

/// Record the mobjects with these handles and everything below them.
///
/// Gives None for a root which holds a member of a type which copies itself.
///
/// `changed` holds the handles of the mobjects which had an attribute assigned,
/// and is emptied. `record(handle, last)` returns the `TimelineAttributes` of a
/// mobject, which are `last` if they are equal. `is_current(handle, last)` only
/// compares what can change in place.
#[pyfunction]
pub fn timeline_capture<'py>(
    py: Python<'py>,
    roots: Vec<u64>,
    changed: &Bound<'py, PySet>,
    record: &Bound<'py, PyAny>,
    is_current: &Bound<'py, PyAny>,
) -> PyResult<Vec<Option<Bound<'py, TimelineNode>>>> {
    drain_changed(changed)?;
    let mut capture = Capture {
        py,
        record,
        is_current,
        path: Vec::new(),
    };
    roots
        .into_iter()
        .map(|handle| {
            if has_generic(handle)? {
                return Ok(None);
            }
            let node = capture.member(handle)?.ok_or_else(|| {
                PyValueError::new_err(format!("mobject handle {handle} cannot be recorded"))
            })?;
            Ok((!node.get().generic).then_some(node))
        })
        .collect()
}

/// The handle of the mobject which shows a recorded member.
#[pyfunction]
pub fn timeline_resolve(handle: u64) -> PyResult<u64> {
    Ok(members()?.resolve(handle))
}

/// Let a live mobject take the place of a member which is gone.
#[pyfunction]
pub fn timeline_stand_in(gone: u64, live: u64) -> PyResult<()> {
    let mut members = members()?;
    if let Some(before) = members.stands_for.insert(live, gone) {
        members.stand_ins.remove(&before);
    }
    if let Some(before) = members.stand_ins.insert(gone, live)
        && before != live
    {
        members.stands_for.remove(&before);
    }
    Ok(())
}

#[pyfunction]
pub fn timeline_is_stand_in(handle: u64) -> PyResult<bool> {
    Ok(members()?.stands_for.contains_key(&handle))
}

/// The nodes whose live mobject has other children than recorded, parents first.
#[pyfunction]
pub fn timeline_changed_trees<'py>(
    py: Python<'py>,
    roots: Vec<Bound<'py, TimelineNode>>,
) -> PyResult<Vec<Bound<'py, TimelineNode>>> {
    let mut found = Vec::new();
    let store = store()?;
    let members = members()?;
    let mut stack: Vec<&Py<TimelineNode>> = roots.iter().rev().map(Bound::as_unbound).collect();
    while let Some(node) = stack.pop() {
        let recorded = node.get();
        let Some(live) = store.children(members.resolve(recorded.handle)) else {
            // Its parent is in the list already, and makes a new one
            continue;
        };
        if live.len() != recorded.children.len()
            || live
                .iter()
                .zip(&recorded.children)
                .any(|(live, child)| *live != members.resolve(child.get().handle))
        {
            found.push(node.bind(py).clone());
        }
        stack.extend(recorded.children.iter().rev());
    }
    Ok(found)
}

/// Write recorded buffers into the live mobjects, where they differ.
///
/// Returns the handles of the mobjects written to, and what is left to Python:
/// `(node, live handle, fields which do not fit, whether attributes may differ)`.
/// `timeline_held` then has to be called for each of these.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn timeline_restore<'py>(
    py: Python<'py>,
    roots: Vec<Bound<'py, TimelineNode>>,
    changed: &Bound<'py, PySet>,
) -> PyResult<(
    Vec<u64>,
    Vec<(Bound<'py, TimelineNode>, u64, Vec<u8>, bool)>,
)> {
    drain_changed(changed)?;
    let mut written = Vec::new();
    let mut left = Vec::new();
    let mut stack: Vec<Bound<'py, TimelineNode>> = roots.into_iter().rev().collect();
    while let Some(node) = stack.pop() {
        let recorded = node.get();
        let handle = members()?.resolve(recorded.handle);
        let mut unfit = Vec::new();
        {
            let mut store = store()?;
            let mut any = false;
            for field in [Field::Data, Field::Uniforms] {
                let blob = &recorded.fields[field as usize];
                let Some((dtype, bytes)) = store.field_content(handle, field) else {
                    continue;
                };
                if !blob.fits(dtype, bytes.len()) {
                    unfit.push(field as u8);
                } else if bytes != blob.bytes() {
                    // A new version makes the renderer upload the array again,
                    // so one which holds the frame already keeps its version.
                    if let Some(bytes) = store.field_bytes_mut(handle, field) {
                        bytes.copy_from_slice(blob.bytes());
                    }
                    store.bump_version(handle, field);
                    any = true;
                }
            }
            if any {
                written.push(handle);
            }
        }
        let Known {
            node: last,
            changed,
            inexact,
        } = known(py, handle)?;
        let attributes = recorded.attributes.get();
        let same = !changed
            && last
                .as_ref()
                .is_some_and(|last| last.get().attributes.is(&recorded.attributes))
            && attributes.arrays_current(py)?;
        if same && !attributes.watched && unfit.is_empty() {
            if !last.is_some_and(|last| last.is(&node)) {
                remember(handle, &node, inexact)?;
            }
        } else {
            left.push((node.clone(), handle, unfit, !same || attributes.watched));
        }
        stack.extend(recorded.children.iter().rev().map(|c| c.bind(py).clone()));
    }
    Ok((written, left))
}

/// Note that a mobject now holds what a node recorded.
#[pyfunction]
pub fn timeline_held(handle: u64, node: &Bound<'_, TimelineNode>, inexact: bool) -> PyResult<()> {
    remember(handle, node, inexact)
}

#[pyfunction]
pub fn timeline_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let stats = blobs()?.stats();
    let dict = PyDict::new(py);
    dict.set_item("live_blobs", stats.live_blobs)?;
    dict.set_item("live_bytes", stats.live_bytes)?;
    dict.set_item("dedup_hits", stats.dedup_hits)?;
    dict.set_item("dedup_bytes_saved", stats.dedup_bytes_saved)?;
    Ok(dict)
}
