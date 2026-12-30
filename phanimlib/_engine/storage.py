"""Phase 6 Python bridge to engine-owned mobject storage and tree metadata.

The Rust `MobjectStore` owns the canonical `data`/`uniforms` byte buffers and
the mobject tree links. This module gives Python structured-array views over
those buffers, a small weak/strong handle registry, and list-style proxies for
`submobjects` and `parents`.
"""

from __future__ import annotations

import ctypes
import functools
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


# Asked for with every buffer, and a program only ever has a handful of layouts
@functools.lru_cache(maxsize=None)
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

# Handles of the mobjects which had an attribute assigned since the timeline last
# recorded or restored a frame, see Mobject.__setattr__. It empties this set.
changed_members: set[int] = set()
# Every set which is told of such an assignment. The others belong to renderers.
attribute_watchers: tuple[set[int], ...] = (changed_members,)


def _stop_watching(changed: set[int]) -> None:
    global attribute_watchers
    # By identity, since two empty sets are equal
    attribute_watchers = tuple(other for other in attribute_watchers if other is not changed)


def watch_attributes(owner) -> set[int]:
    """A set like `changed_members` for `owner` to empty, filled for as long as that lives."""
    global attribute_watchers
    changed: set[int] = set()
    attribute_watchers = (*attribute_watchers, changed)
    weakref.finalize(owner, _stop_watching, changed)
    return changed


def _release_handle(handle: int) -> None:
    try:
        core().storage_release_handle(handle)
    except Exception:
        pass
    _registry.pop(handle, None)
    for changed in attribute_watchers:
        changed.discard(handle)


def new_handle(obj) -> int:
    handle = int(core().storage_create_handle())
    _registry[handle] = obj
    weakref.finalize(obj, _release_handle, handle)
    return handle


def unused_handle() -> int:
    """A handle which belongs to no mobject and never will."""
    handle = int(core().storage_create_handle())
    core().storage_release_handle(handle)
    return handle


def register_handle(handle: int, obj) -> None:
    _registry[int(handle)] = obj
    weakref.finalize(obj, _release_handle, int(handle))


def resolve(handle: int):
    return _registry.get(int(handle))


def _link_proxy(owner, children: bool):
    if owner is None:
        return None
    attrs = getattr(owner, "__dict__", None)
    if attrs is None:
        return None
    proxy = attrs.get("submobjects" if children else "parents")
    return proxy if isinstance(proxy, _TreeProxy) else None


def _resolve_link_refs(
    ids: list[int],
    known: dict[int, object],
    old_refs: dict[int, object],
) -> dict[int, object]:
    refs: dict[int, object] = {}
    for other in ids:
        obj = known.get(other)
        if obj is None:
            obj = _registry.get(other)
        if obj is None:
            obj = old_refs.get(other)
        if obj is not None:
            refs[other] = obj
    return refs


def refresh_links(handle: int, known: dict[int, object] | None = None) -> None:
    """Sync the proxies' strong refs with the engine's tree links.

    Strong child refs live on the parent's `submobjects` proxy and strong
    parent refs live on the child's `parents` proxy. Both sit inside the Python
    mobject graph, so unreachable trees can be collected by cyclic GC.
    """
    handle = int(handle)
    known = known or {}
    owner = known.get(handle)
    if owner is None:
        owner = _registry.get(handle)
    children_ids = list(core().storage_children(handle) or ())
    parents_ids = list(core().storage_parents(handle) or ())

    children_proxy = _link_proxy(owner, True)
    parents_proxy = _link_proxy(owner, False)
    old_children = dict(children_proxy._refs) if children_proxy is not None else {}
    old_parents = dict(parents_proxy._refs) if parents_proxy is not None else {}
    new_children = _resolve_link_refs(children_ids, known, old_children)
    new_parents = _resolve_link_refs(parents_ids, known, old_parents)

    if children_proxy is not None:
        children_proxy._refs = new_children
    if parents_proxy is not None:
        parents_proxy._refs = new_parents

    for child_handle, child in new_children.items():
        child_parents = _link_proxy(child, False)
        if child_parents is not None and owner is not None:
            child_parents._refs[handle] = owner
    for child_handle, old_child in old_children.items():
        if child_handle in new_children:
            continue
        old_child_parents = _link_proxy(old_child, False)
        if old_child_parents is not None:
            old_child_parents._refs.pop(handle, None)

    for parent_handle, parent in new_parents.items():
        parent_children = _link_proxy(parent, True)
        if parent_children is not None and owner is not None:
            parent_children._refs[handle] = owner
    for parent_handle, old_parent in old_parents.items():
        if parent_handle in new_parents:
            continue
        old_parent_children = _link_proxy(old_parent, True)
        if old_parent_children is not None:
            old_parent_children._refs.pop(handle, None)


def handle_of(obj) -> int:
    handle = getattr(obj, "_engine_handle", None)
    if handle is None:
        raise ValueError(f"{type(obj).__name__} has no engine handle")
    return int(handle)


class _TreeProxy:
    """List-compatible facade over a mobject's Rust `children`/`parents` links."""

    __slots__ = ("_handle", "_children", "_refs", "__weakref__")

    def __init__(self, handle: int, children: bool):
        self._handle = int(handle)
        self._children = bool(children)
        self._refs: dict[int, object] = {}

    def _ids(self) -> list[int]:
        getter = core().storage_children if self._children else core().storage_parents
        return list(getter(self._handle) or ())

    def _object(self, handle: int):
        obj = self._refs.get(handle)
        if obj is None:
            obj = _registry.get(handle)
        return obj

    def _objects(self) -> list:
        result = []
        for handle in self._ids():
            obj = self._object(handle)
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

    def _refresh_link(self, other_id: int, *objects) -> None:
        refresh_links(other_id, self._mutation_known(list(objects)))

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
                obj = self._object(handle)
                if obj is not None:
                    objects.append(obj)
            return objects
        try:
            handle = ids[index]
        except IndexError:
            raise IndexError("list index out of range") from None
        obj = self._object(handle)
        if obj is not None:
            return obj
        # A missing registry entry is skipped by _objects(), so fall back to
        # keep the same index meaning when a link has gone stale.
        return self._objects()[index]

    def __setitem__(self, index, value) -> None:
        if self._children and not isinstance(index, slice):
            ids = self._ids()
            try:
                old_id = ids[index]
            except IndexError:
                raise IndexError("list assignment index out of range") from None
            old_obj = self._object(old_id)
            new_id = handle_of(value)
            position = index if index >= 0 else len(ids) + index
            core().storage_replace_child(self._handle, position, new_id)
            known = self._mutation_known([old_obj, value])
            refresh_links(old_id, known)
            if new_id != old_id:
                refresh_links(new_id, known)
            return
        objects = self._objects()
        if isinstance(index, slice):
            values = list(value)
            objects[index] = values
            self._assign(objects, self._mutation_known(values))
        else:
            objects[index] = value
            self._assign(objects, self._mutation_known([value]))

    def __delitem__(self, index) -> None:
        if not isinstance(index, slice):
            ids = self._ids()
            try:
                other_id = ids[index]
            except IndexError:
                raise IndexError("list assignment index out of range") from None
            obj = self._object(other_id)
            if self._children:
                position = index if index >= 0 else len(ids) + index
                core().storage_remove_child_at(self._handle, position)
            else:
                core().storage_remove_parent(self._handle, other_id)
            self._refresh_link(other_id, obj)
            return
        objects = self._objects()
        cover = objects[index]
        del objects[index]
        self._assign(objects, self._mutation_known([], {handle_of(x): x for x in cover if x is not None}))

    def __contains__(self, item) -> bool:
        try:
            other_id = handle_of(item)
        except ValueError:
            return False
        return self._refs.get(other_id) is item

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
        if isinstance(obj, list):
            raise TypeError("append expects a mobject")
        other_id = handle_of(obj)
        if self._children:
            core().storage_append_child(self._handle, other_id)
        else:
            core().storage_append_parent(self._handle, other_id)
        self._refresh_link(other_id, obj)

    def extend(self, values) -> None:
        for obj in list(values):
            self.append(obj)

    def insert(self, index: int, obj) -> None:
        if not self._children:
            objects = self._objects()
            objects.insert(index, obj)
            self._assign(objects, self._mutation_known([obj]))
            return
        other_id = handle_of(obj)
        ids = self._ids()
        length = len(ids)
        position = max(0, length + index) if index < 0 else min(index, length)
        core().storage_insert_child(self._handle, position, other_id)
        self._refresh_link(other_id, obj)

    def remove(self, obj) -> None:
        other_id = handle_of(obj)
        ids = self._ids()
        try:
            position = ids.index(other_id)
        except ValueError:
            raise ValueError("list.remove(x): x not in list") from None
        if self._children:
            core().storage_remove_child_at(self._handle, position)
        else:
            core().storage_remove_parent(self._handle, other_id)
        self._refresh_link(other_id, obj)

    def pop(self, index: int = -1):
        ids = self._ids()
        if not ids:
            raise IndexError("pop from empty list")
        try:
            other_id = ids[index]
        except IndexError:
            raise IndexError("pop index out of range") from None
        obj = self._object(other_id)
        if self._children:
            position = index if index >= 0 else len(ids) + index
            core().storage_remove_child_at(self._handle, position)
        else:
            core().storage_remove_parent(self._handle, other_id)
        self._refresh_link(other_id, obj)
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
    "watch_attributes",
    "_TreeProxy",
]
