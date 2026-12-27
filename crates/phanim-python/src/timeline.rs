//! PyO3 bindings for recording and restoring timeline frames.
//!
//! A frame is a tree of `TimelineNode`s, one per member of the scene. Nodes are
//! immutable and shared: a member whose whole subtree did not change keeps the
//! node of the frame before. They are Python objects so that the garbage
//! collector sees the attributes they hold, which often lead back to the scene.
//!
//! No lock may be held while Python code can run, and dropping a reference can
//! run Python code. So references are only cloned under `MEMBERS`.
//!
//! The memory budget is kept by a thread of its own, which only sees the blobs.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};

use numpy::{
    PyArray1, PyArrayDyn, PyArrayMethods, PyReadwriteArray1, PyUntypedArray, PyUntypedArrayMethods,
};
use phanim_core::geometry::BlendRules as Rules;
use phanim_core::storage::{Field, IdMap, MobjectStore};
use phanim_core::timeline::{Blob, BlobStore, Recipe, Shared, keep_within};
use pyo3::PyTraverseError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::gc::PyVisit;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PySet, PyTuple, PyWeakrefMethods, PyWeakrefReference};

use crate::geometry::BlendRules;
use crate::storage::store;

static BLOBS: LazyLock<Mutex<BlobStore>> = LazyLock::new(|| Mutex::new(BlobStore::new()));
static MEMBERS: LazyLock<Mutex<Members>> = LazyLock::new(Mutex::default);
/// What the buffers of a mobject were last blended from, until they are recorded.
static BLENDS: LazyLock<Mutex<IdMap<Notes>>> = LazyLock::new(Mutex::default);

/// How many frames in a row may turn out to hold something else than their blend
/// before the animation is recorded without recipes.
const MAX_MISSES: u8 = 3;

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

/// The two buffers which an animation blends between.
struct Ends {
    places: [(u64, Field); 2],
    found: Mutex<Found>,
}

#[derive(Default)]
struct Found {
    /// Made with the first recipe, and shared by all of them.
    blobs: Option<Arc<[Arc<Blob>; 2]>>,
    misses: u8,
}

/// One for each field of a mobject.
type Notes = [Option<Blend>; 2];

struct Blend {
    ends: Arc<Ends>,
    alpha: f64,
    rules: Arc<Rules>,
}

impl Blend {
    /// The blob of a buffer which holds this blend and nothing else, if it does.
    ///
    /// Anything may have written to the buffer since, so its bytes are compared.
    fn blob(
        self,
        store: &MobjectStore,
        dtype: &str,
        bytes: &[u8],
        last: Option<&Arc<Blob>>,
    ) -> PyResult<Option<Arc<Blob>>> {
        if !Recipe::is_between(self.alpha) {
            return Ok(None);
        }
        let mut found = self.ends.found.lock().map_err(poisoned)?;
        if found.misses >= MAX_MISSES {
            return Ok(None);
        }
        let recipe = |blobs: &Arc<[Arc<Blob>; 2]>| Recipe {
            ends: Arc::clone(blobs),
            alpha: self.alpha,
            rules: Arc::clone(&self.rules),
        };
        let mut made = None;
        if let Some(blobs) = &found.blobs {
            made = Some(recipe(blobs)).filter(|recipe| recipe.gives(dtype, bytes));
        } else if let [Some(start), Some(end)] = self
            .ends
            .places
            .map(|(handle, field)| store.field_content(handle, field))
            && start.0 == dtype
            && end.0 == dtype
            // Checked before the ends are copied, as many blends are written over
            && self.rules.gives(start.1, end.1, self.alpha, bytes)
        {
            let mut blobs = blobs()?;
            let ends = [start, end].map(|(dtype, bytes)| blobs.store(dtype, bytes, None));
            made = Some(recipe(found.blobs.insert(Arc::new(ends))));
        }
        let Some(recipe) = made else {
            found.misses += 1;
            if found.misses == MAX_MISSES {
                found.blobs = None;
            }
            return Ok(None);
        };
        found.misses = 0;
        if let Some(last) = last
            && last.is_made_by(&recipe)
        {
            return Ok(Some(Arc::clone(last)));
        }
        Ok(Some(blobs()?.store_recipe(dtype, bytes.len(), recipe)))
    }
}

/// Lets the frames of one blend be recorded as how it was made.
#[pyclass(frozen, module = "phanimlib._phanim")]
pub struct BlendEnds {
    target: (u64, Field),
    ends: Arc<Ends>,
}

#[pymethods]
impl BlendEnds {
    /// Say that the buffer was just blended this far, by these rules.
    fn note(&self, rules: &Bound<'_, BlendRules>, alpha: f64) -> PyResult<()> {
        let blend = Blend {
            ends: Arc::clone(&self.ends),
            alpha,
            rules: Arc::clone(&rules.get().0),
        };
        let mut blends = BLENDS.lock().map_err(poisoned)?;
        blends.entry(self.target.0).or_default()[self.target.1 as usize] = Some(blend);
        Ok(())
    }
}

/// Prepare for an animation which blends a buffer of `size` bytes between two others.
/// Each is given as its handle and field. None if it is too small to gain from it.
#[pyfunction]
pub fn timeline_blend_ends(
    target: (u64, u8),
    start: (u64, u8),
    end: (u64, u8),
    size: usize,
) -> PyResult<Option<BlendEnds>> {
    if !Recipe::pays_off(size) {
        return Ok(None);
    }
    let place = |(handle, field)| Ok::<_, PyErr>((handle, field_from_u8(field)?));
    Ok(Some(BlendEnds {
        target: place(target)?,
        ends: Arc::new(Ends {
            places: [place(start)?, place(end)?],
            found: Mutex::default(),
        }),
    }))
}

fn poisoned<T>(_: T) -> PyErr {
    PyRuntimeError::new_err("timeline lock was poisoned")
}

/// The blobs to bring within a budget, see `keep_within`.
struct Job {
    number: u64,
    shared: Arc<Shared>,
    blobs: Vec<Arc<Blob>>,
    ahead: usize,
    budget: usize,
}

/// The thread which packs blobs. A newer job ends the one it works on.
struct Keeper {
    jobs: Sender<Job>,
    latest: AtomicU64,
    /// The last job which was seen to, and why the last one which failed did.
    done: Mutex<(u64, Option<String>)>,
    finished: Condvar,
}

static KEEPER: LazyLock<Keeper> = LazyLock::new(|| {
    let (jobs, incoming) = channel();
    // Where no thread can be had, `send` fails and the budget is not kept
    let _ = std::thread::Builder::new()
        .name("phanim-timeline".into())
        .spawn(move || keep(&incoming));
    Keeper {
        jobs,
        latest: AtomicU64::new(0),
        done: Mutex::default(),
        finished: Condvar::new(),
    }
});

fn keep(incoming: &Receiver<Job>) {
    while let Ok(mut job) = incoming.recv() {
        while let Ok(newer) = incoming.try_recv() {
            job = newer;
        }
        let kept = keep_within(&job.shared, &job.blobs, job.ahead, job.budget, || {
            KEEPER.latest.load(Ordering::Relaxed) != job.number
        });
        // Before the job counts as done, so that the blobs are free by then
        let number = job.number;
        drop(job);
        if let Ok(mut done) = KEEPER.done.lock() {
            done.0 = number;
            if let Err(error) = kept {
                done.1 = Some(error.to_string());
            }
        }
        KEEPER.finished.notify_all();
    }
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
    if let Ok(mut blends) = BLENDS.lock() {
        blends.remove(&handle);
    }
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
        Ok(self.blob(field)?.len())
    }

    fn blob_bytes<'py>(&self, py: Python<'py>, field: u8) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.blob(field)?.read()?))
    }

    fn blob_equals(&self, field: u8, array: &Bound<'_, PyArray1<u8>>) -> PyResult<bool> {
        let array = array.readonly();
        let bytes = array
            .as_slice()
            .map_err(|_| PyValueError::new_err("timeline buffers must be contiguous"))?;
        Ok(*self.blob(field)?.read()? == *bytes)
    }

    /// Copy the bytes over an array of the same size. False if the size differs.
    fn copy_blob_into(
        &self,
        field: u8,
        mut destination: PyReadwriteArray1<'_, u8>,
    ) -> PyResult<bool> {
        let bytes = self.blob(field)?.read()?;
        let destination = destination
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("timeline buffers must be contiguous"))?;
        if destination.len() != bytes.len() {
            return Ok(false);
        }
        destination.copy_from_slice(&bytes);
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

    /// A buffer to draw from, kept alive without the node.
    pub(crate) fn shared_bytes(&self, field: Field) -> PyResult<Arc<[u8]>> {
        Ok(self.fields[field as usize].read()?)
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

        let blends = BLENDS.lock().map_err(poisoned)?.remove(&handle);
        let [data_blend, uniforms_blend] = blends.unwrap_or_default();
        let (fields, child_handles) = {
            let store = store()?;
            let Some(child_handles) = store.children(handle) else {
                return Ok(None);
            };
            let field = |field: Field, blend: Option<Blend>| -> PyResult<Arc<Blob>> {
                let (dtype, bytes) = store.field_content(handle, field).unwrap_or(("", &[]));
                let before = last.as_ref().map(|last| &last.get().fields[field as usize]);
                if let Some(blend) = blend
                    && let Some(blob) = blend.blob(&store, dtype, bytes, before)?
                {
                    return Ok(blob);
                }
                if let Some(blob) = before
                    && blob.matches(dtype, bytes)
                {
                    return Ok(Arc::clone(blob));
                }
                Ok(blobs()?.store(dtype, bytes, before))
            };
            (
                [
                    field(Field::Data, data_blend)?,
                    field(Field::Uniforms, uniforms_blend)?,
                ],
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

/// The members of recorded roots, in the order in which `MobjectStore::family` gives
/// those of live ones: parents first, and each once for every root.
#[pyfunction]
pub fn timeline_family<'py>(
    py: Python<'py>,
    roots: Vec<Bound<'py, TimelineNode>>,
) -> Vec<Bound<'py, TimelineNode>> {
    let mut family = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut stack: Vec<&Py<TimelineNode>> = Vec::new();
    for root in &roots {
        seen.clear();
        stack.push(root.as_unbound());
        while let Some(node) = stack.pop() {
            let member = node.get();
            if seen.insert(member.handle) {
                family.push(node.bind(py).clone());
                stack.extend(member.children.iter().rev());
            }
        }
    }
    family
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
                    continue;
                }
                let recorded = blob.read()?;
                if *bytes != *recorded {
                    // A new version makes the renderer upload the array again,
                    // so one which holds the frame already keeps its version.
                    if let Some(bytes) = store.field_bytes_mut(handle, field) {
                        bytes.copy_from_slice(&recorded);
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

/// What a `TimelineCarrier` knows so far. Nodes and attributes are found by the
/// address of the old one, which is kept alive beside the new one.
#[derive(Default)]
struct Carried {
    handles: IdMap<u64>,
    /// The attributes the new mobjects were last seen with, by their handle.
    current: IdMap<Py<TimelineAttributes>>,
    attributes: HashMap<usize, (Py<TimelineAttributes>, Py<TimelineAttributes>)>,
    nodes: HashMap<usize, (Py<TimelineNode>, Py<TimelineNode>)>,
}

/// Gives the frames of one scene to another which was built by the same code.
///
/// `pair` finds out which mobjects of the two scenes belong together, by their
/// place in the tree. `carry` then makes nodes of the new scene from old ones.
/// They share the buffers, and what frames had in common stays shared.
#[pyclass(frozen, module = "phanimlib._phanim")]
#[derive(Default)]
pub struct TimelineCarrier {
    carried: Mutex<Carried>,
}

#[pymethods]
impl TimelineCarrier {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Pair the members of two states, or None if their trees differ.
    ///
    /// Returns those left to Python to compare: `(old, new, fields which differ,
    /// whether the attributes may differ)`.
    #[allow(clippy::type_complexity)]
    fn pair<'py>(
        &self,
        py: Python<'py>,
        old: Vec<Bound<'py, TimelineNode>>,
        new: Vec<Bound<'py, TimelineNode>>,
    ) -> PyResult<
        Option<
            Vec<(
                Bound<'py, TimelineNode>,
                Bound<'py, TimelineNode>,
                Vec<u8>,
                bool,
            )>,
        >,
    > {
        if old.len() != new.len() {
            return Ok(None);
        }
        let mut there: IdMap<u64> = IdMap::default();
        let mut back: IdMap<u64> = IdMap::default();
        let mut seen = HashSet::new();
        let mut current = Vec::new();
        let mut left = Vec::new();
        let mut stack: Vec<_> = old.into_iter().zip(new).rev().collect();
        while let Some((old, new)) = stack.pop() {
            if !seen.insert((old.as_ptr() as usize, new.as_ptr() as usize)) {
                continue;
            }
            let (before, after) = (old.get(), new.get());
            if *there.entry(before.handle).or_insert(after.handle) != after.handle
                || *back.entry(after.handle).or_insert(before.handle) != before.handle
                || before.children.len() != after.children.len()
            {
                return Ok(None);
            }
            let fields: Vec<u8> = (0u8..)
                .zip(before.fields.iter().zip(&after.fields))
                .filter(|(_, (before, after))| !before.equals(after))
                .map(|(field, _)| field)
                .collect();
            let known = self
                .carried
                .lock()
                .map_err(poisoned)?
                .attributes
                .get(&(before.attributes.as_ptr() as usize))
                .is_some_and(|(_, known)| known.is(&after.attributes));
            current.push((after.handle, after.attributes.clone_ref(py)));
            let children = before.children.iter().zip(&after.children).rev();
            stack.extend(children.map(|(a, b)| (a.bind(py).clone(), b.bind(py).clone())));
            if !fields.is_empty() || !known {
                left.push((old, new, fields, !known));
            }
        }
        let mut replaced = Vec::new();
        {
            let mut carried = self.carried.lock().map_err(poisoned)?;
            carried.handles.extend(there);
            for (handle, attributes) in current {
                replaced.extend(carried.current.insert(handle, attributes));
            }
        }
        drop(replaced);
        Ok(Some(left))
    }

    /// The new mobject which belongs to an old one.
    fn paired(&self, handle: u64) -> PyResult<Option<u64>> {
        let carried = self.carried.lock().map_err(poisoned)?;
        Ok(carried.handles.get(&handle).copied())
    }

    /// Note which attributes a new mobject has where an old one had these.
    fn note_attributes(
        &self,
        old: Py<TimelineAttributes>,
        new: Py<TimelineAttributes>,
    ) -> PyResult<()> {
        let replaced = self
            .carried
            .lock()
            .map_err(poisoned)?
            .attributes
            .insert(old.as_ptr() as usize, (old, new));
        drop(replaced);
        Ok(())
    }

    /// The nodes which show old roots with the paired mobjects, or None if some
    /// member cannot be shown with them.
    ///
    /// `attributes(old, current, handle)` gives the `TimelineAttributes` for the
    /// mobject with this handle, and `stranger(handle)` a new handle for a member
    /// without a partner. Either may give None.
    fn carry<'py>(
        &self,
        roots: Vec<Bound<'py, TimelineNode>>,
        attributes: &Bound<'py, PyAny>,
        stranger: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Vec<Bound<'py, TimelineNode>>>> {
        let mut result = Vec::with_capacity(roots.len());
        for root in roots {
            // There is no mobject the scene could list in place of another root
            if self.paired(root.get().handle)?.is_none() {
                return Ok(None);
            }
            let Some(node) = self.carry_node(&root, attributes, stranger)? else {
                return Ok(None);
            };
            result.push(node);
        }
        Ok(Some(result))
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Ok(carried) = self.carried.try_lock() {
            for attributes in carried.current.values() {
                visit.call(attributes)?;
            }
            for (old, new) in carried.attributes.values() {
                visit.call(old)?;
                visit.call(new)?;
            }
            for (old, new) in carried.nodes.values() {
                visit.call(old)?;
                visit.call(new)?;
            }
        }
        Ok(())
    }

    fn __clear__(&self) {
        let old = match self.carried.lock() {
            Ok(mut carried) => std::mem::take(&mut *carried),
            Err(_) => return,
        };
        drop(old);
    }
}

impl TimelineCarrier {
    fn carry_node<'py>(
        &self,
        old: &Bound<'py, TimelineNode>,
        make: &Bound<'py, PyAny>,
        stranger: &Bound<'py, PyAny>,
    ) -> PyResult<Option<Bound<'py, TimelineNode>>> {
        let py = old.py();
        let node = old.get();
        let key = old.as_ptr() as usize;
        let (done, partner, known) = {
            let carried = self.carried.lock().map_err(poisoned)?;
            let attributes = node.attributes.as_ptr() as usize;
            (
                carried.nodes.get(&key).map(|(_, new)| new.clone_ref(py)),
                carried.handles.get(&node.handle).copied(),
                carried
                    .attributes
                    .get(&attributes)
                    .map(|(_, new)| new.clone_ref(py)),
            )
        };
        if let Some(done) = done {
            return Ok(Some(done.into_bound(py)));
        }
        let handle = if let Some(partner) = partner {
            partner
        } else {
            let given = stranger.call1((node.handle,))?;
            let Some(handle) = given.extract::<Option<u64>>()? else {
                return Ok(None);
            };
            let mut carried = self.carried.lock().map_err(poisoned)?;
            carried.handles.insert(node.handle, handle);
            handle
        };
        let attributes = if let Some(known) = known {
            known
        } else {
            let current = {
                let carried = self.carried.lock().map_err(poisoned)?;
                carried.current.get(&handle).map(|now| now.clone_ref(py))
            };
            let made = make.call1((&node.attributes, current, handle))?;
            if made.is_none() {
                return Ok(None);
            }
            let made = made.cast_into::<TimelineAttributes>()?.unbind();
            self.note_attributes(node.attributes.clone_ref(py), made.clone_ref(py))?;
            made
        };

        let mut children = Vec::with_capacity(node.children.len());
        for child in &node.children {
            let Some(child) = self.carry_node(child.bind(py), make, stranger)? else {
                return Ok(None);
            };
            children.push(child.unbind());
        }
        if distinct(&node.children) != distinct(&children) {
            // One new mobject cannot be in the places of two
            return Ok(None);
        }
        let new = Bound::new(
            py,
            TimelineNode {
                handle,
                fields: node.fields.clone(),
                attributes,
                children,
                generic: node.generic,
                shell: Mutex::new(None),
            },
        )?;
        let pair = (old.clone().unbind(), new.clone().unbind());
        let replaced = {
            let mut carried = self.carried.lock().map_err(poisoned)?;
            carried.nodes.insert(key, pair)
        };
        drop(replaced);
        Ok(Some(new))
    }
}

/// How many mobjects are among these.
fn distinct(nodes: &[Py<TimelineNode>]) -> usize {
    let handles: HashSet<u64> = nodes.iter().map(|node| node.get().handle).collect();
    handles.len()
}

#[pyfunction]
pub fn timeline_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let stats = blobs()?.stats();
    let dict = PyDict::new(py);
    dict.set_item("live_blobs", stats.live_blobs)?;
    dict.set_item("live_recipes", stats.live_recipes)?;
    dict.set_item("live_bytes", stats.live_bytes)?;
    dict.set_item("held_bytes", stats.held_bytes)?;
    dict.set_item("disk_bytes", stats.disk_bytes)?;
    dict.set_item("dedup_hits", stats.dedup_hits)?;
    dict.set_item("dedup_bytes_saved", stats.dedup_bytes_saved)?;
    Ok(dict)
}

/// Keep the memory which recorded buffers take up within `budget` bytes.
///
/// `roots` are those of the recorded states, the ones needed soonest first. The
/// buffers below the first `ahead` of them are unpacked, and the others packed
/// from the last one on. This goes on in a thread of its own, which a later call
/// takes over. `wait` returns only once it is done.
#[pyfunction]
pub fn timeline_keep(
    py: Python<'_>,
    roots: Vec<Bound<'_, TimelineNode>>,
    ahead: usize,
    budget: usize,
    wait: bool,
) -> PyResult<()> {
    let mut found = Vec::new();
    let mut nodes: HashSet<*const TimelineNode> = HashSet::new();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut stack: Vec<&Py<TimelineNode>> = Vec::new();
    let mut soon = 0;
    for (index, root) in roots.iter().enumerate() {
        stack.push(root.as_unbound());
        while let Some(node) = stack.pop() {
            let node = node.get();
            if !nodes.insert(std::ptr::from_ref(node)) {
                continue;
            }
            for blob in &node.fields {
                // What a recipe blends between is needed before it, and may be in no frame
                let ends = blob.recipe().map_or(&[][..], |recipe| &recipe.ends[..]);
                for blob in ends.iter().chain([blob]) {
                    if seen.insert(blob.id()) {
                        found.push(Arc::clone(blob));
                    }
                }
            }
            stack.extend(&node.children);
        }
        if index < ahead {
            soon = found.len();
        }
    }
    let number = KEEPER.latest.fetch_add(1, Ordering::Relaxed) + 1;
    let job = Job {
        number,
        shared: blobs()?.shared(),
        blobs: found,
        ahead: soon,
        budget,
    };
    KEEPER
        .jobs
        .send(job)
        .map_err(|_| PyRuntimeError::new_err("the timeline thread is gone"))?;
    let failed = py.detach(|| {
        let mut done = KEEPER.done.lock().map_err(poisoned)?;
        while wait && done.0 < number {
            done = KEEPER.finished.wait(done).map_err(poisoned)?;
        }
        Ok::<_, PyErr>(done.1.take())
    })?;
    match failed {
        Some(error) => Err(PyRuntimeError::new_err(error)),
        None => Ok(()),
    }
}
