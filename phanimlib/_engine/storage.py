"""Phase 6 Python bridge to engine-owned mobject storage and tree metadata.

The Rust `MobjectStore` owns the canonical `data`/`uniforms` byte buffers and
the mobject tree links. This module gives Python structured-array views over
those buffers, a small weak/strong handle registry, and list-style proxies for
`submobjects` and `parents`.
"""

from __future__ import annotations

import ctypes
import json
import weakref

import numpy as np

_CORE = None


def core():
    global _CORE
    if _CORE is None:
        from phanimlib import _phanim

        _CORE = _phanim
    return _CORE


class _RustBufferOwner:
    """Keeps one Rust buffer allocation alive for numpy views onto it."""

    __slots__ = ("buffer_id", "buf", "__weakref__")

    def __init__(self, buffer_id: int, address: int, nbytes: int):
        self.buffer_id = int(buffer_id)
        self.buf = (ctypes.c_ubyte * max(1, int(nbytes))).from_address(int(address))
        # The ctypes array keeps this owner alive through numpy's memoryview
        # base, so an escaped field view cannot outlive the Rust allocation.
        self.buf._owner = self

    def __del__(self):
        try:
            core().storage_release_buffer(self.buffer_id)
        except Exception:
            pass


def _views(address: int, nbytes: int, dtype: np.dtype):
    owner = _RustBufferOwner(0, address, nbytes)
    raw = np.ctypeslib.as_array(owner.buf)[:nbytes]
    owner.buffer_id = 0  # set by caller after construction
    array_view = raw.view(dtype)
    floats_view = raw.view(np.float32)
    return owner, raw, array_view, floats_view


def _install_views(
    target,
    *,
    handle: int,
    field: int,
    buffer_id: int,
    address: int,
    nbytes: int,
    dtype: np.dtype,
    descriptor: str,
):
    owner = _RustBufferOwner(buffer_id, address, nbytes)
    raw = np.ctypeslib.as_array(owner.buf)[:nbytes]
    target._engine_handle = int(handle)
    target._engine_field = int(field)
    target._engine_buffer_id = int(buffer_id)
    target._engine_descriptor = descriptor
    target._owner = owner
    target.array = raw.view(dtype)
    target.floats = raw.view(np.float32)
    target.bytes = raw


def _descriptor(dtype: np.dtype) -> str:
    try:
        return json.dumps(dtype.descr)
    except Exception:
        return str(dtype)


def attach_array(target, handle: int, field: int) -> None:
    """Copy a freshly created Python array into engine storage and rebind it."""
    array = np.ascontiguousarray(target.array)
    dtype = array.dtype
    nbytes = array.nbytes
    descriptor = _descriptor(dtype)
    payload = array.view(np.uint8).reshape(-1)
    version = int(getattr(target, "_version", 1))
    buffer_id, address, _rows = core().storage_attach_buffer(
        int(handle),
        int(field),
        dtype.itemsize,
        descriptor,
        version,
        payload,
    )
    _install_views(
        target,
        handle=handle,
        field=field,
        buffer_id=buffer_id,
        address=address,
        nbytes=nbytes,
        dtype=dtype,
        descriptor=descriptor,
    )


def replace_array_bytes(target, array: np.ndarray | None = None) -> None:
    """Replace the engine buffer for an attached array from supplied values."""
    if array is None:
        array = target.array
    array = np.ascontiguousarray(array, dtype=target.array.dtype)
    dtype = array.dtype
    nbytes = array.nbytes
    descriptor = _descriptor(dtype)
    payload = array.view(np.uint8).reshape(-1)
    version = int(target._version)
    buffer_id, address = core().storage_replace_bytes(
        int(target._engine_handle),
        int(target._engine_field),
        dtype.itemsize,
        descriptor,
        version,
        payload,
    )
    _install_views(
        target,
        handle=target._engine_handle,
        field=target._engine_field,
        buffer_id=buffer_id,
        address=address,
        nbytes=nbytes,
        dtype=dtype,
        descriptor=descriptor,
    )


def resize_array(target, length: int, mode: int) -> int:
    buffer_id, address, rows, itemsize = core().storage_resize_field(
        int(target._engine_handle),
        int(target._engine_field),
        int(length),
        int(mode),
    )
    dtype = target.array.dtype
    nbytes = rows * itemsize
    descriptor = target._engine_descriptor
    _install_views(
        target,
        handle=target._engine_handle,
        field=target._engine_field,
        buffer_id=buffer_id,
        address=address,
        nbytes=nbytes,
        dtype=dtype,
        descriptor=descriptor,
    )
    return rows


def field_version(target) -> int | None:
    return core().storage_field_version(int(target._engine_handle), int(target._engine_field))


def set_field_version(target, version: int) -> None:
    core().storage_set_field_version(
        int(target._engine_handle), int(target._engine_field), int(version)
    )


def field_bytes(target) -> bytes:
    data = core().storage_field_bytes(int(target._engine_handle), int(target._engine_field))
    return bytes(data) if data is not None else b""


# Registry and tree-link ownership ------------------------------------------

_registry: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()
_child_refs: dict[int, dict[int, object]] = {}
_parent_refs: dict[int, dict[int, object]] = {}


def _release_handle(handle: int) -> None:
    try:
        core().storage_release_handle(handle)
    except Exception:
        pass
    _child_refs.pop(handle, None)
    _parent_refs.pop(handle, None)
    for mapping in (_child_refs, _parent_refs):
        for holder, refs in list(mapping.items()):
            if handle in refs:
                del refs[handle]
                if not refs:
                    mapping.pop(holder, None)
    _registry.pop(handle, None)


def new_handle(obj) -> int:
    handle = int(core().storage_create_handle())
    _registry[handle] = obj
    weakref.finalize(obj, _release_handle, handle)
    return handle


def register_handle(handle: int, obj) -> None:
    _registry[int(handle)] = obj
    weakref.finalize(obj, _release_handle, int(handle))


def resolve(handle: int):
    return _registry.get(int(handle))


def refresh_links(handle: int, known: dict[int, object] | None = None) -> None:
    handle = int(handle)
    known = known or {}

    def lookup(other: int):
        obj = known.get(other)
        if obj is None:
            obj = _registry.get(other)
        return obj

    owner = lookup(handle)
    children = list(core().storage_children(handle) or ())
    parents = list(core().storage_parents(handle) or ())

    old_children = _child_refs.get(handle, {})
    new_children: dict[int, object] = {}
    for cid in children:
        obj = lookup(cid)
        if obj is not None:
            new_children[cid] = obj
            if owner is not None:
                _parent_refs.setdefault(cid, {})[handle] = owner
    for cid in old_children:
        if cid not in new_children:
            refs = _parent_refs.get(cid)
            if refs is not None:
                refs.pop(handle, None)
                if not refs:
                    _parent_refs.pop(cid, None)
    if new_children:
        _child_refs[handle] = new_children
    else:
        _child_refs.pop(handle, None)

    old_parents = _parent_refs.get(handle, {})
    new_parents: dict[int, object] = {}
    for pid in parents:
        obj = lookup(pid)
        if obj is not None:
            new_parents[pid] = obj
            if owner is not None:
                _child_refs.setdefault(pid, {})[handle] = owner
    for pid in old_parents:
        if pid not in new_parents:
            refs = _child_refs.get(pid)
            if refs is not None:
                refs.pop(handle, None)
                if not refs:
                    _child_refs.pop(pid, None)
    if new_parents:
        _parent_refs[handle] = new_parents
    else:
        _parent_refs.pop(handle, None)


def handle_of(obj) -> int:
    handle = getattr(obj, "_engine_handle", None)
    if handle is None:
        raise ValueError(f"{type(obj).__name__} has no engine handle")
    return int(handle)


class _TreeProxy:
    """List-compatible facade over a mobject's Rust `children`/`parents` links."""

    __slots__ = ("_handle", "_children", "__weakref__")

    def __init__(self, handle: int, children: bool):
        self._handle = int(handle)
        self._children = bool(children)

    def _ids(self) -> list[int]:
        getter = core().storage_children if self._children else core().storage_parents
        return list(getter(self._handle) or ())

    def _objects(self) -> list:
        result = []
        for handle in self._ids():
            obj = _registry.get(handle)
            if obj is not None:
                result.append(obj)
        return result

    def _assign(self, objects: list, known: dict[int, object] | None = None) -> None:
        objects = list(objects)
        ids = [handle_of(obj) for obj in objects]
        known_map: dict[int, object] = {}
        owner = _registry.get(self._handle)
        if owner is not None:
            known_map[self._handle] = owner
        for obj, handle in zip(objects, ids):
            known_map[handle] = obj
        if known:
            known_map.update(known)
        if self._children:
            core().storage_set_children(self._handle, ids)
        else:
            core().storage_set_parents(self._handle, ids)
        refresh_links(self._handle, known_map)
        for other in ids:
            refresh_links(other, known_map)

    def _mutation_known(self, objects: list, extra: dict[int, object] | None = None):
        known: dict[int, object] = dict(extra or {})
        owner = _registry.get(self._handle)
        if owner is not None:
            known[self._handle] = owner
        for obj in objects:
            if obj is not None:
                known[handle_of(obj)] = obj
        return known

    def __len__(self) -> int:
        return len(self._ids())

    def __iter__(self):
        return iter(self._objects())

    def __getitem__(self, index):
        ids = self._ids()
        if isinstance(index, slice):
            objects = []
            for handle in ids[index]:
                obj = _registry.get(handle)
                if obj is not None:
                    objects.append(obj)
            return objects
        try:
            handle = ids[index]
        except IndexError:
            raise IndexError("list index out of range") from None
        obj = _registry.get(handle)
        if obj is not None:
            return obj
        # A missing registry entry is skipped by _objects(), so fall back to
        # keep the same index meaning when a link has gone stale.
        return self._objects()[index]

    def __setitem__(self, index, value) -> None:
        objects = self._objects()
        if isinstance(index, slice):
            values = list(value)
            objects[index] = values
            self._assign(objects, self._mutation_known(values))
        else:
            objects[index] = value
            self._assign(objects, self._mutation_known([value]))

    def __delitem__(self, index) -> None:
        objects = self._objects()
        cover = objects[index] if isinstance(index, slice) else [objects[index]]
        del objects[index]
        self._assign(objects, self._mutation_known([], {handle_of(x): x for x in cover if x is not None}))

    def __contains__(self, item) -> bool:
        return item in self._objects()

    def __eq__(self, other) -> bool:
        if isinstance(other, _TreeProxy):
            other = other._objects()
        try:
            return self._objects() == list(other)
        except TypeError:
            return False

    def __ne__(self, other) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        return repr(self._objects())

    def __add__(self, other):
        return self._objects() + list(other)

    def __radd__(self, other):
        return list(other) + self._objects()

    def __iadd__(self, other):
        self.extend(other)
        return self

    def append(self, obj) -> None:
        objects = self._objects()
        if isinstance(obj, list):
            raise TypeError("append expects a mobject")
        objects.append(obj)
        self._assign(objects, self._mutation_known([obj]))

    def extend(self, values) -> None:
        values = list(values)
        objects = self._objects()
        objects.extend(values)
        self._assign(objects, self._mutation_known(values))

    def insert(self, index: int, obj) -> None:
        objects = self._objects()
        objects.insert(index, obj)
        self._assign(objects, self._mutation_known([obj]))

    def remove(self, obj) -> None:
        objects = self._objects()
        objects.remove(obj)
        self._assign(objects, self._mutation_known([], {handle_of(obj): obj}))

    def pop(self, index: int = -1):
        objects = self._objects()
        obj = objects.pop(index)
        self._assign(objects, self._mutation_known([], {handle_of(obj): obj}))
        return obj

    def clear(self) -> None:
        self._assign([])

    def index(self, obj, start: int = 0, stop: int | None = None) -> int:
        objects = self._objects()
        if stop is None:
            return objects.index(obj, start)
        return objects.index(obj, start, stop)

    def count(self, obj) -> int:
        return self._objects().count(obj)

    def sort(self, *, key=None, reverse: bool = False) -> None:
        objects = self._objects()
        objects.sort(key=key, reverse=reverse)
        self._assign(objects)

    def reverse(self) -> None:
        objects = self._objects()
        objects.reverse()
        self._assign(objects)

    def copy(self) -> list:
        return self._objects()

    def __copy__(self):
        return list(self._objects())

    def __deepcopy__(self, memo):
        import copy as _copy

        return [_copy.deepcopy(obj, memo) for obj in self._objects()]


__all__ = [
    "attach_array",
    "core",
    "field_bytes",
    "field_version",
    "handle_of",
    "new_handle",
    "refresh_links",
    "register_handle",
    "replace_array_bytes",
    "resize_array",
    "resolve",
    "set_field_version",
    "_TreeProxy",
]
