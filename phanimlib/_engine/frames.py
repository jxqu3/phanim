"""Recorded scene states: what a timeline frame, an undo step or a checkpoint holds.

A state is one Rust ``TimelineNode`` for every root of the scene. Rust walks the live
tree, compares the buffers and shares what did not change, so Python code only runs for
members which had an attribute assigned, see ``Mobject.__setattr__``. A restore goes the
same way back and leaves alone what already holds the recorded values.
"""

from __future__ import annotations

import operator
import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from phanimlib import _phanim
from phanimlib._engine import storage as _storage
from phanimlib.mobject.mobject import Mobject, PBRGroup, _pbr_ray_tracing_group

if TYPE_CHECKING:
    from typing import Any, Iterable
    from phanimlib.scene.scene import Scene, SceneState

_MISSING = object()
_SIMPLE = (str, int, float, bool, type(None))
_CONTAINERS = (dict, list, set, tuple)

# Links and buffers are recorded apart, and the bounding box is computed again
_NOT_RECORDED = frozenset({
    "data", "uniforms", "submobjects", "parents", "family", "target", "saved_state",
    "bounding_box", "_needs_new_bounding_box", "_engine_handle",
    "_has_updaters_in_family", "_has_time_based_updaters_in_family",
})
# Recorded only for the copies made of a state: neither compared nor restored
_BOOKKEEPING = frozenset({
    "_is_animating", "skip_box_interpolation", "updating_suspended",
    "_pbr_stack", "_pbr_original", "_pbr_override_original", "_pbr_syncing",
    "_rt_stack", "_rt_original", "_bound", "_rt_bound",
})
# Restored whatever type they have, and taken away again where they were not set
_DRAWING = (
    "pointlike_uniform_keys", "shader_file", "texture_filter", "depth_test",
    "shader_code_replacements", "shader_code_target", "_applied_style_modifiers",
    "_shader_style_slots", "_shader_style_owners", "_is_style_decoration",
    "_style_modifier_ref",
)
_REMOVED_WHEN_ABSENT = (*_DRAWING, "_pbr_override", "_rt_explicit")
# Containers written in place, which a record copies. They are compared at every
# recording: those every mobject has where they hold something, the others where set.
_EVERY_MOBJECT_HAS = ("textures", "updaters", "shader_code_replacements")
_CHANGING_IN_PLACE = (
    *_EVERY_MOBJECT_HAS, "_applied_style_modifiers",
    "_shader_style_slots", "_shader_style_owners",
)

# The methods a record can stand in for. A type with its own is copied instead.
_KNOWN_METHODS = {
    "copy": {
        "Mobject.copy", "VMobject.copy", "Matrix.copy", "Zone.copy", "BraceLabel.copy",
        "PBRGroup.copy",
    },
    "looks_identical": {"Mobject.looks_identical", "ValueTracker.looks_identical"},
    "become": {"Mobject.become", "ValueTracker.become", "Zone.become", "PBRGroup.become"},
}
_generic_types: dict[type, bool] = {}

# Without PBR, every state has this one
_NONE_TRACED: frozenset[int] = frozenset()
# Chunks which hold unpacked frames, until `close_chunks`
_open_chunks: weakref.WeakSet = weakref.WeakSet()


def has_own_methods(cls: type) -> bool:
    return any(
        getattr(getattr(cls, name), "__qualname__", "") not in known
        for name, known in _KNOWN_METHODS.items()
    )


def is_generic(mob: Mobject) -> bool:
    """Whether frames hold a full copy of this mobject, since its type copies itself."""
    if not getattr(mob, "_snapshot_native_shell", True):
        return True
    cls = type(mob)
    generic = _generic_types.get(cls)
    if generic is None:
        generic = _generic_types[cls] = has_own_methods(cls)
    return generic


class MobjectReference:
    """An attribute naming another mobject, without keeping that alive."""

    __slots__ = ("handle", "live")

    def __init__(self, mob: Mobject):
        self.handle = mob._engine_handle
        self.live = weakref.ref(mob)


class AttributeRecord:
    """The values of one member's attributes at the time they last changed."""

    __slots__ = (
        "type", "source", "values", "compared", "watched", "extra",
        "dtypes", "defaults", "look",
    )

    def __init__(self, mob: Mobject, last: AttributeRecord | None = None):
        self.type = type(mob)
        self.source = weakref.ref(mob)
        self.values: dict[str, Any] = {}
        self.compared = 0
        # How the renderer draws it, see `renderer/display_list.py`
        self.look = None
        known = {} if last is None else last.values
        for name, value in mob.__dict__.items():
            if name in _NOT_RECORDED:
                continue
            # Records are never written to, so they can share what did not change
            recorded = known.get(name, _MISSING)
            if value is not recorded and not _same_value(name, value, recorded):
                recorded = _frozen(name, value)
            self.values[name] = recorded
            self.compared += name not in _BOOKKEEPING
        self.watched = tuple(
            name for name in _CHANGING_IN_PLACE
            if self.values.get(name) or (
                name in self.values and name not in _EVERY_MOBJECT_HAS
            )
        )
        self.extra = mob._timeline_extra()
        self.dtypes = (mob.data.dtype, mob.uniforms.dtype)
        self.defaults = (mob.data.defaults.copy(), mob.uniforms.defaults.copy())

    def array_pairs(self, mob: Mobject) -> list[tuple[np.ndarray, np.ndarray]]:
        """The mobject's own arrays, each with the copy recorded of it."""
        attributes = mob.__dict__
        return [
            (attributes[name], value)
            for name, value in self.values.items()
            if isinstance(value, np.ndarray) and name not in _BOOKKEEPING
        ]


def _frozen(name: str, value):
    if isinstance(value, np.ndarray):
        # Keep the memory layout, so that the bytes can be compared as they are
        return value.copy(order="K")
    if isinstance(value, Mobject):
        return MobjectReference(value) if hasattr(value, "_engine_handle") else value
    if name == "textures":
        return {key: source.copy() for key, source in value.items()}
    if name in _CHANGING_IN_PLACE and isinstance(value, _CONTAINERS):
        return type(value)(value)
    return value


def _same_textures(left: dict, right: dict) -> bool:
    if left.keys() != right.keys():
        return False
    for key, source in left.items():
        other = right[key]
        if source is other:
            continue
        if type(source) is not type(other):
            return False
        first, second = vars(source), vars(other)
        # A version only counts the writes, and copies start again from zero
        if first.keys() != second.keys() or any(
            value is not second[name] and not (
                isinstance(value, _SIMPLE) and value == second[name]
            )
            for name, value in first.items() if name != "version"
        ):
            return False
    return True


def _same_array(left, right) -> bool:
    return (
        isinstance(left, np.ndarray)
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )


def _same_value(name: str, value, recorded) -> bool:
    if value is recorded:
        return True
    if isinstance(recorded, np.ndarray):
        return _same_array(value, recorded)
    if isinstance(recorded, MobjectReference):
        return isinstance(value, Mobject) and (
            value.__dict__.get("_engine_handle") == recorded.handle
        )
    if type(value) is not type(recorded):
        return False
    if name == "textures":
        return _same_textures(value, recorded)
    if isinstance(value, _SIMPLE) or isinstance(value, _CONTAINERS):
        try:
            return bool(value == recorded)
        except Exception:
            # A container of arrays, say
            return False
    return False


def _matches(record: AttributeRecord, mob: Mobject) -> bool:
    values = record.values
    compared = 0
    for name, value in mob.__dict__.items():
        if name in _NOT_RECORDED or name in _BOOKKEEPING:
            continue
        recorded = values.get(name, _MISSING)
        if value is not recorded and not _same_value(name, value, recorded):
            return False
        compared += 1
    return (
        compared == record.compared
        and type(mob) is record.type
        and (mob.data.dtype, mob.uniforms.dtype) == record.dtypes
        and mob._timeline_extra_is(record.extra)
    )


def _record_attributes(handle: int, last):
    """Called by Rust for a member whose attributes may have changed."""
    mob = _storage.resolve(handle)
    if mob is None:
        return None
    if last is not None and _matches(last.record, mob):
        # An attribute can hold another array with the same content
        last.watch_arrays(last.record.array_pairs(mob))
        return last
    record = AttributeRecord(mob, None if last is None else last.record)
    return _phanim.TimelineAttributes(
        record,
        record.array_pairs(mob),
        bool(record.watched) or record.extra is not None,
        is_generic(mob),
    )


def _is_current(handle: int, last) -> bool:
    """Called by Rust for a member with values which can change in place."""
    mob = _storage.resolve(handle)
    if mob is None:
        return False
    record = last.record
    return all(
        _same_value(name, mob.__dict__.get(name, _MISSING), record.values[name])
        for name in record.watched
    ) and mob._timeline_extra_is(record.extra)


# Recording --------------------------------------------------------------------


def init_state(
    state: SceneState,
    scene: Scene,
    ignore: list[Mobject] | None = None,
    reference_state: SceneState | None = None,
) -> None:
    state.time = scene.time
    state.num_plays = scene.num_plays
    last = reference_state
    roots = OrderedDict.fromkeys(scene.mobjects)
    for mob in ignore or ():
        roots.pop(mob, None)
    # All of them, since a state also says which effects there are. Those without settings
    # to record have None.
    state.effect_states = tuple(
        (effect, effect._timeline_state())
        for effect in scene.camera.post_processing_effects
    )
    if last is not None and _same_effects(state.effect_states, last.effect_states):
        state.effect_states = last.effect_states
    state.render_state = scene.camera.render_state.snapshot()

    nodes = _phanim.timeline_capture(
        [mob._engine_handle for mob in roots],
        _storage.changed_members,
        _record_attributes,
        _is_current,
    )
    state._roots = tuple(roots)
    if last is not None and len(roots) == len(last._roots) and all(
        map(operator.is_, state._roots, last._roots)
    ):
        state._roots = last._roots
    state._entries = tuple(
        mob.copy() if node is None else node for mob, node in zip(roots, nodes)
    )
    state._copies = None
    state._ray_traced = _find_ray_traced(scene)


def _same_effects(left: tuple, right: tuple) -> bool:
    return len(left) == len(right) and all(
        effect is other and _same_value("settings", settings, others)
        for (effect, settings), (other, others) in zip(left, right)
    )


# Packing ------------------------------------------------------------------------


def pack_states(states: list[SceneState]) -> int:
    """
    Keep the first of these states, which follow each other, as a part of one packed chunk.
    Returns how many. They unpack themselves when they are asked for their records.
    """
    chunk = _phanim.TimelineChunk([state._recorded_nodes() for state in states])
    for index, state in enumerate(states[:len(chunk)]):
        state._pack(chunk, index)
    return len(chunk)


def unpacked_roots(chunk, index: int) -> tuple:
    if not chunk.is_open:
        _open_chunks.add(chunk)
    return chunk.roots(index)


def close_chunks(needed: set) -> None:
    """Let go of the unpacked frames of all chunks but these."""
    for chunk in list(_open_chunks):
        if chunk not in needed:
            _open_chunks.discard(chunk)
            chunk.close()


def _find_ray_traced(scene: Scene) -> frozenset[int]:
    """
    The handles of the members in the scope of a group which traces rays. That group does not
    have to be in the scene itself, so the nodes cannot tell.
    """
    if not PBRGroup._was_used:
        return _NONE_TRACED
    revision = int(_storage.core().storage_tree_revision())
    roots = tuple(scene.mobjects)
    known = scene.__dict__.get("_known_ray_traced")
    if (
        known is not None
        and known[0] == revision
        and len(known[1]) == len(roots)
        and all(map(operator.is_, known[1], roots))
        and all(group.ray_tracing == mode for group, mode in known[2])
    ):
        return known[3]
    groups: dict[int, PBRGroup] = {}
    traced = set()
    for root in roots:
        for mob in root.get_family():
            group = _pbr_ray_tracing_group(mob)
            if group is None:
                continue
            groups[id(group)] = group
            if group.ray_tracing != "off":
                traced.add(mob._engine_handle)
    found = frozenset(traced)
    if known is not None and known[3] == found:
        found = known[3]
    modes = [(group, group.ray_tracing) for group in groups.values()]
    scene._known_ray_traced = (revision, roots, modes, found)
    return found


def entries_match(left: tuple, right: tuple) -> bool:
    return len(left) == len(right) and all(
        first is second or (
            isinstance(first, _phanim.TimelineNode)
            and isinstance(second, _phanim.TimelineNode)
            and first.same(second)
        )
        for first, second in zip(left, right)
    )


# Copies of recorded members ---------------------------------------------------


class RecordedArray:
    """Read-only view of the buffer a node holds."""

    def __init__(self, node, field: int, record: AttributeRecord):
        self._node = node
        self._field = field
        # Buffers with equal ids hold equal bytes
        self._snapshot_blob_id = node.blob_id(field)
        self._dtype = np.dtype(record.dtypes[field])
        self._length = node.blob_len(field) // self._dtype.itemsize
        self._uniforms = field == 1
        self.defaults = record.defaults[field].copy()
        self.version = 1
        self.skip_interpolation = False
        self.blend_in_one_pass = False
        self._array: np.ndarray | None = None
        self._floats: np.ndarray | None = None
        self._bytes: np.ndarray | None = None

    def _materialize(self) -> np.ndarray:
        if self._array is None:
            raw = self._node.blob_bytes(self._field)
            array = np.frombuffer(raw, dtype=self._dtype, count=self._length)
            self._array = array
            self._floats = array.view(np.float32)
            self._bytes = array.view(np.uint8)
        return self._array

    def holds(self, array: np.ndarray) -> bool:
        """Whether an array has the same bytes."""
        return self._node.blob_equals(self._field, _flat_bytes(array))

    def write_into(self, destination: np.ndarray) -> bool:
        """Copy the bytes over an array. False if it has another size."""
        return self._node.copy_blob_into(self._field, destination)

    @property
    def array(self) -> np.ndarray:
        return self._materialize()

    @property
    def floats(self) -> np.ndarray:
        self._materialize()
        return self._floats

    @property
    def bytes(self) -> np.ndarray:
        self._materialize()
        return self._bytes

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    def __len__(self) -> int:
        return self._length

    def __contains__(self, key: str) -> bool:
        return key in self._dtype.names

    def keys(self):
        return tuple(name for name in self._dtype.names if not name.startswith("_"))

    def __getitem__(self, key):
        if self._uniforms and isinstance(key, str):
            return self.array[key][0]
        return self.array[key]

    def update(self, values=None, **kwargs) -> None:
        # Recorded arrays are read-only; `match` copies values out of them.
        return None

    def copy(self):
        """A writable copy, for a member which is made from a recorded one."""
        if self._uniforms:
            from phanimlib.renderer.uniform_block import Uniforms

            result = Uniforms(self._dtype)
        else:
            from phanimlib.utils.structured_array import StructuredArray

            result = StructuredArray(self._dtype, self._length)
        result.array[:] = self.array
        result.defaults[:] = self.defaults
        result.version = self.version
        return result


def restore_array(live: Mobject, recorded: RecordedArray, *, uniforms: bool) -> bool:
    """Write a recorded buffer into a live mobject. False where the layout differs."""
    target = live.uniforms if uniforms else live.data
    if target.dtype != recorded.dtype:
        return False
    if len(target) != len(recorded):
        if uniforms:
            # Uniform blocks are always one row, but a different layout is
            # handled by the regular `match` path.
            return False
        live.resize_points(len(recorded))
        target = live.data
    destination = target.bytes.reshape(-1)
    # A new version makes the renderer upload the array again, so an array which
    # already holds the recorded bytes keeps its version. Most of a scene is static
    # from one playback frame to the next.
    if recorded.holds(destination):
        return True
    if not np.shares_memory(destination, target.array):
        destination = destination.copy()
    if not recorded.write_into(np.ascontiguousarray(destination)):
        return False
    # `np.ascontiguousarray` may copy if the destination view was not
    # contiguous. `StructuredArray.bytes` is contiguous in practice, so write
    # through the original view when they share memory.
    if not np.shares_memory(destination, target.array):
        target.bytes[:] = destination
    target.note_change()
    return True


def _flat_bytes(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.uint8).reshape(-1)


def _new_copy(node, children: list[Mobject]) -> Mobject:
    """A read-only copy of one member, still naming live mobjects."""
    record = node.attributes.record
    copied = record.type.__new__(record.type)
    attributes = copied.__dict__
    attributes.update(record.values)
    attributes.update(
        submobjects=children,
        parents=[],
        target=None,
        saved_state=None,
        data=RecordedArray(node, 0, record),
        uniforms=RecordedArray(node, 1, record),
        bounding_box=np.zeros((3, 3)),
        _needs_new_bounding_box=True,
        _has_updaters_in_family=None,
        _has_time_based_updaters_in_family=None,
    )
    for name in _CHANGING_IN_PLACE:
        if name in attributes:
            attributes[name] = _frozen(name, attributes[name])
    family = [copied]
    seen = {id(copied)}
    for child in children:
        for member in child._snapshot_family:
            if id(member) not in seen:
                seen.add(id(member))
                family.append(member)
    attributes["_snapshot_family"] = family
    # Which live mobject this was taken from, so that `Mobject.become` can match
    # children by identity rather than position
    attributes["_snapshot_source"] = record.source
    return copied


def describe(node) -> Mobject:
    """A read-only copy of one member without its children, to look things up in."""
    return _new_copy(node, [])


def _name_copies(node, copied: Mobject, copies: dict[int, Mobject]) -> None:
    """Let the attributes naming mobjects name their copies."""
    attributes = copied.__dict__
    for name, value in list(attributes.items()):
        if isinstance(value, MobjectReference):
            attributes[name] = copies.get(value.handle) or value.live()
    extra = node.attributes.record.extra
    if extra is not None:
        copied._timeline_extra_to_copy(extra, copies)


def copy_of(root) -> Mobject:
    """The mobjects a node recorded, as read-only copies which later calls share."""
    copies: dict[int, Mobject] = {}
    new = []

    def visit(node):
        copied = copies.get(node.handle)
        if copied is not None:
            return copied
        children = [visit(child) for child in node.children]
        reference = node.shell
        copied = reference() if reference is not None else None
        if copied is None:
            copied = _new_copy(node, children)
            node.shell = weakref.ref(copied)
            new.append((node, copied))
        copies[node.handle] = copied
        return copied

    result = visit(root)
    for node, copied in new:
        _name_copies(node, copied, copies)
    return result


# Restoring --------------------------------------------------------------------


def _live(handle: int) -> Mobject | None:
    return _storage.resolve(_phanim.timeline_resolve(handle))


def _stand_in_for(node) -> Mobject:
    mob = _new_copy(node, [])
    _name_copies(node, mob, {})
    mob = mob.copy()
    for name in ("_snapshot_family", "_snapshot_source"):
        mob.__dict__.pop(name, None)
    return mob


def _restore_children(node, mob: Mobject) -> None:
    """Give a live mobject the children it was recorded with.

    A child which is gone is replaced by a stand-in. Where a scene makes new children
    at every frame, as a changing number does, the stand-ins are used again.
    """
    nodes = node.children
    wanted = [_live(child.handle) for child in nodes]
    if None in wanted:
        taken = {id(child) for child in wanted}
        spare = [
            child for child in mob.submobjects
            if id(child) not in taken
            and _phanim.timeline_is_stand_in(child._engine_handle)
        ]
        for index, child in enumerate(nodes):
            if wanted[index] is not None:
                continue
            cls = child.attributes.record.type
            stand_in = next((mob for mob in spare if type(mob) is cls), None)
            if stand_in is None:
                stand_in = _stand_in_for(child)
            else:
                spare.remove(stand_in)
            _phanim.timeline_stand_in(child.handle, stand_in._engine_handle)
            wanted[index] = stand_in
            _restore_children(child, stand_in)
    mob.set_submobjects(wanted)


def _restore_attributes(record: AttributeRecord, mob: Mobject, family: set[int]) -> None:
    current = mob.__dict__
    values = record.values
    for name in _REMOVED_WHEN_ABSENT:
        if name in current and name not in values:
            delattr(mob, name)
    for name, value in values.items():
        if name in _BOOKKEEPING or name == "updaters":
            continue
        held = current.get(name, _MISSING)
        if _same_value(name, held, value):
            continue
        if isinstance(value, np.ndarray):
            if (
                isinstance(held, np.ndarray)
                and held.shape == value.shape
                and held.dtype == value.dtype
                and held.flags.writeable
            ):
                held[...] = value
            else:
                setattr(mob, name, value.copy())
        elif isinstance(value, MobjectReference):
            # Only what the scene shows is known to be as it was recorded
            handle = _phanim.timeline_resolve(value.handle)
            named = _storage.resolve(handle)
            if named is not None and named is not held and handle in family:
                setattr(mob, name, named)
        elif isinstance(value, _SIMPLE) or name in _DRAWING or name == "textures":
            setattr(mob, name, _frozen(name, value))


def _refresh_boxes(mobs: Iterable[Mobject]) -> None:
    """Have the bounding boxes of these and of all which hold them computed again."""
    seen = set()
    stack = list(mobs)
    while stack:
        mob = stack.pop()
        if id(mob) in seen:
            continue
        seen.add(id(mob))
        mob.__dict__["_needs_new_bounding_box"] = True
        stack.extend(mob.parents)


def _restore_nodes(nodes: list) -> None:
    changed = _storage.changed_members
    moved_trees = _phanim.timeline_changed_trees(nodes)
    for node in moved_trees:
        mob = _live(node.handle)
        if mob is not None:
            _restore_children(node, mob)

    written, left = _phanim.timeline_restore(nodes, changed)
    moved = [mob for handle in written if (mob := _storage.resolve(handle)) is not None]
    roots = {node.handle for node in nodes}
    family: set[int] = set()
    has_extra = False
    if any(attributes for _, _, _, attributes in left):
        for node in nodes:
            root = _live(node.handle)
            family.update(mob._engine_handle for mob in root.get_family())
    for node, handle, unfit, attributes in left:
        mob = _storage.resolve(handle)
        if mob is None:
            continue
        record = node.attributes.record
        for field in unfit:
            array = RecordedArray(node, field, record)
            if field == 1:
                mob.set_uniforms(array)
            elif mob.data.dtype == array.dtype:
                mob.resize_points(len(array))
                array.write_into(mob.data.bytes.reshape(-1))
                mob.data.note_change()
            else:
                mob._become_data(_new_copy(node, []))
            moved.append(mob)
        if attributes:
            _restore_attributes(record, mob, family)
            if record.extra is not None and not mob._timeline_extra_is(record.extra):
                mob._timeline_extra_restore(record.extra)
                has_extra = True
            if node.handle in roots and mob.updaters != record.values["updaters"]:
                mob.updaters = list(record.values["updaters"])
                mob.refresh_has_updater_status()
            node.attributes.watch_arrays(record.array_pairs(mob))
    for node, handle, _, attributes in left:
        changed.discard(handle)
        _phanim.timeline_held(handle, node, attributes)
    if has_extra:
        # Such as a material, which its group writes into the uniforms of the members
        _phanim.timeline_restore(nodes, changed)
    _refresh_boxes(moved)


def restore_mobjects(state: SceneState) -> list[Mobject]:
    """Give the live mobjects of a state what it recorded, and return them."""
    from phanimlib.scene.scene import _trim_submobjects_to_match

    nodes = []
    for mob, entry in zip(state._roots, state._entries):
        if isinstance(entry, _phanim.TimelineNode):
            nodes.append(entry)
            continue
        # Order first, so trimming pairs each live child with the copied child it
        # came from rather than with whatever sits in that slot.
        mob._adopt_submobject_order(entry)
        _trim_submobjects_to_match(mob, entry)
        mob.become(entry, match_updaters=True)
    if nodes:
        _restore_nodes(nodes)
    return list(state._roots)
