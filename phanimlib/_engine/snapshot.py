"""Phase 4 timeline snapshot backend.

Frames are recorded by `frames.py` now. This stays to check that against, see
`timeline_check.py`, until gate 5 of TIMELINE_PLAN.md.

The Rust snapshot store owns canonical `data` and `uniforms` byte buffers and
shares equal buffers between frames. Snapshot mobjects keep lightweight Python
metadata shells whose `data`/`uniforms` are proxy objects pointing at those
buffers.
"""

from __future__ import annotations

import weakref
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from phanimlib.mobject.mobject import Mobject, _SNAPSHOT_SKIP_ATTRS

if TYPE_CHECKING:
    from phanimlib.mobject.mobject import Mobject
    from phanimlib.scene.scene import Scene, SceneState


def enabled() -> bool:
    from phanimlib import _engine

    return _engine.extension_available()


def _core():
    from phanimlib import _phanim
    return _phanim


def _release_snapshot(snapshot_id: int) -> None:
    try:
        from phanimlib import _phanim

        _phanim.snapshot_release(int(snapshot_id))
    except Exception:
        # The interpreter may already be tearing down.
        pass


class _SnapshotLease:
    """Keeps one Rust snapshot alive while any state or shell can read it.

    Shells are shared between timeline states, so a snapshot may only be
    released once the last state or array built from it is gone. Each array
    holds the lease of the snapshot it came from, and a state holds its own;
    the finalizer runs when the last of those is collected.
    """

    def __init__(self, snapshot_id: int):
        self.snapshot_id = int(snapshot_id)
        self._finalizer = weakref.finalize(
            self, _release_snapshot, self.snapshot_id,
        )


class SnapshotArray:
    """Read-only view of a structured array stored in the Rust snapshot store."""

    def __init__(
        self,
        blob_id: int,
        dtype: np.dtype,
        length: int,
        defaults: np.ndarray,
        *,
        uniforms: bool = False,
        lease: "_SnapshotLease | None" = None,
    ):
        self._snapshot_blob_id = int(blob_id)
        self._dtype = np.dtype(dtype)
        self._length = int(length)
        self._uniforms = uniforms
        # Keeps the Rust blob ids alive while this array can still be read.
        self._snapshot_lease = lease
        self.defaults = defaults.copy()
        self.version = 1
        self.skip_interpolation = False
        self.blend_in_one_pass = False
        self._array: np.ndarray | None = None
        self._floats: np.ndarray | None = None
        self._bytes: np.ndarray | None = None

    def _materialize(self) -> np.ndarray:
        if self._array is None:
            raw = self._read()
            array = np.frombuffer(raw, dtype=self._dtype, count=self._length)
            self._array = array
            self._floats = array.view(np.float32)
            self._bytes = array.view(np.uint8)
        return self._array

    def _read(self) -> bytes:
        return _core().snapshot_blob_bytes(self._snapshot_blob_id)

    def holds(self, array: np.ndarray) -> bool:
        """Whether an array has the same bytes."""
        return blob_equals(self._snapshot_blob_id, array)

    def write_into(self, destination: np.ndarray) -> bool:
        """Copy the bytes over an array. False if it has another size."""
        return _core().snapshot_restore_blob(self._snapshot_blob_id, destination)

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
        # Snapshot arrays are read-only; `match` copies values out of them.
        return None

    def copy(self):
        # `_trim_submobjects_to_match` may copy a missing snapshot submobject
        # as a placeholder before `become` restores it. Return a writable
        # plain array copy like StructuredArray.copy.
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


def _is_snapshot_array(value) -> bool:
    return getattr(value, "_snapshot_blob_id", None) is not None


def _node_native(live: Mobject) -> bool:
    if not bool(getattr(live, "_snapshot_native_shell", True)):
        return False
    copy_impl = getattr(type(live).copy, "__qualname__", "")
    if copy_impl not in {
        "Mobject.copy",
        "VMobject.copy",
        "Matrix.copy",
        "Zone.copy",
        "BraceLabel.copy",
        "PBRGroup.copy",
    }:
        return False
    identical_impl = getattr(type(live).looks_identical, "__qualname__", "")
    if identical_impl not in {"Mobject.looks_identical", "ValueTracker.looks_identical"}:
        return False
    return True


def _iter_live_family(root: Mobject) -> list[Mobject]:
    return list(root.get_family())


def _collect_root_buffers(root: Mobject) -> tuple[list[np.ndarray], dict[int, tuple[int, int]]] | None:
    """Return flat buffer order for a root, or None when it needs the generic copy path."""
    family = _iter_live_family(root)
    if any(not _node_native(node) for node in family):
        return None
    if any(type(node).__name__ == "VideoFrames" for node in family):
        return None
    buffers: list[np.ndarray] = []
    positions: dict[int, int] = {}
    for node in family:
        positions[id(node)] = len(buffers)
        buffers.append(node.data.bytes)
        buffers.append(node.uniforms.bytes)
    return buffers, positions


_snapshot_attr_cache: dict[type, tuple[frozenset, tuple, tuple]] = {}


def _snapshot_attr_layout(live: Mobject) -> tuple[frozenset, tuple, tuple]:
    cls = type(live)
    cached = _snapshot_attr_cache.get(cls)
    if cached is not None:
        return cached
    simple = (str, int, float, bool, type(None))
    plain_attrs = []
    nonsimple_attrs = []
    for attr, value in live.__dict__.items():
        if attr in _SNAPSHOT_SKIP_ATTRS:
            continue
        if isinstance(value, np.ndarray) or isinstance(value, simple):
            plain_attrs.append(attr)
        else:
            nonsimple_attrs.append(attr)
    cached = (
        frozenset(live.__dict__.keys()),
        tuple(plain_attrs),
        tuple(nonsimple_attrs),
    )
    _snapshot_attr_cache[cls] = cached
    return cached


def _new_snapshot_shell(
    live: Mobject,
    data_blob: int,
    uniform_blob: int,
    lease: _SnapshotLease,
) -> Mobject:
    # Snapshot shells are immutable timeline data, not scene mobjects. Keep
    # them out of the Rust mobject store so creating a shell needs no engine
    # handle, tree links or link refresh work.
    shell = live.__class__.__new__(live.__class__)
    shell_dict = shell.__dict__
    shell_dict.update(live.__dict__)
    shell_dict.pop("_engine_handle", None)
    shell_dict.pop("submobjects", None)
    shell_dict.pop("parents", None)
    shell_dict.pop("family", None)
    shell_dict["submobjects"] = []
    shell_dict["parents"] = []
    shell_dict["target"] = None
    shell_dict["saved_state"] = None
    shell_dict["data"] = SnapshotArray(
        data_blob,
        live.data.dtype,
        len(live.data),
        live.data.defaults,
        lease=lease,
    )
    shell_dict["uniforms"] = SnapshotArray(
        uniform_blob,
        live.uniforms.dtype,
        len(live.uniforms),
        live.uniforms.defaults,
        uniforms=True,
        lease=lease,
    )
    shell_dict["textures"] = {
        name: src.copy() for name, src in live.textures.items()
    }
    if hasattr(live, "_shader_style_slots"):
        shell_dict["_shader_style_slots"] = set(live._shader_style_slots)
    if hasattr(live, "_shader_style_owners"):
        shell_dict["_shader_style_owners"] = dict(live._shader_style_owners)
    shell_dict["updaters"] = list(live.updaters)
    # Which live node this shell was taken from, so a restore can match
    # children by identity rather than position, see Mobject.become. Weak, so
    # a snapshot never keeps an old mobject tree alive.
    shell_dict["_snapshot_source"] = weakref.ref(live)
    shell_dict["_snapshot_family"] = [shell]
    live_keys, plain_attrs, nonsimple_attrs = _snapshot_attr_layout(live)
    shell_dict["_snapshot_live_keys"] = live_keys
    shell_dict["_snapshot_plain_attrs"] = plain_attrs
    shell_dict["_snapshot_nonsimple_attrs"] = nonsimple_attrs
    return shell


def _copy_extra_attrs(live: Mobject, shell: Mobject) -> None:
    # `shell` already has copied scalar attributes. Copy ndarrays like
    # Mobject.copy does; references to family mobjects are remapped after the
    # whole shell tree is linked.
    shell_dict = shell.__dict__
    skip = {"data", "uniforms", "submobjects", "family", "parents", "updaters"}
    for attr, value in live.__dict__.items():
        if attr in skip:
            continue
        if isinstance(value, np.ndarray):
            shell_dict[attr] = value.copy()


def _remap_mobject_attrs(
    live: Mobject,
    shell: Mobject,
    root_mapping: dict[int, Mobject],
) -> None:
    snapshot_family = shell.__dict__.get("_snapshot_family")
    if snapshot_family is not None and len(snapshot_family) == 1:
        live._snapshot_finish_shell(shell, root_mapping)
        return
    family_live = live.get_family()
    family_shell = shell.get_family()
    for attr, value in list(live.__dict__.items()):
        if attr in {"data", "uniforms", "submobjects", "family", "parents", "updaters"}:
            continue
        if isinstance(value, Mobject) and value is not live and value in family_live:
            setattr(shell, attr, family_shell[family_live.index(value)])
    live._snapshot_finish_shell(shell, root_mapping)


def _subtree_can_reuse(
    previous: Mobject | None,
    live: Mobject,
    assignments: dict[int, tuple[int, int]],
) -> bool:
    if previous is None or type(previous) is not type(live):
        return False
    data = getattr(previous, "data", None)
    uniforms = getattr(previous, "uniforms", None)
    if not _is_snapshot_array(data) or not _is_snapshot_array(uniforms):
        return False
    # A shell may only stand in for the live node it was taken from: its
    # children are matched to that tree by identity during restore.
    source = getattr(previous, "_snapshot_source", None)
    if source is None or source() is not live:
        return False
    blob_data, blob_uniforms = assignments[id(live)]
    if data._snapshot_blob_id != blob_data or uniforms._snapshot_blob_id != blob_uniforms:
        return False
    if len(previous.submobjects) != len(live.submobjects):
        return False
    if data.dtype != live.data.dtype or uniforms.dtype != live.uniforms.dtype:
        return False
    if len(previous.data) != len(live.data) or len(previous.uniforms) != len(live.uniforms):
        return False
    if not live._snapshot_extra_equal(previous):
        return False
    for prev_child, live_child in zip(previous.submobjects, live.submobjects):
        if not _subtree_can_reuse(prev_child, live_child, assignments):
            return False
    return True


def _build_shell_tree(
    live: Mobject,
    previous: Mobject | None,
    assignments: dict[int, tuple[int, int]],
    lease: _SnapshotLease,
    *,
    root_checked: bool = False,
) -> tuple[Mobject, dict[int, Mobject], list[tuple[Mobject, Mobject]]]:
    """Build or reuse snapshot shells recursively.

    Returns the root shell, a map from live object id to shell object, and the
    list of newly created (live, shell) pairs that still need attribute remaps.
    """
    if (
        not root_checked
        and previous is not None
        and _subtree_can_reuse(previous, live, assignments)
    ):
        mapping = {
            id(live_node): shell_node
            for live_node, shell_node in zip(live.get_family(), previous.get_family())
        }
        return previous, mapping, []

    live_children = list(live.submobjects)
    prev_children = (
        list(previous.submobjects)
        if previous is not None and len(previous.submobjects) == len(live_children)
        else None
    )
    children = []
    mapping: dict[int, Mobject] = {}
    new_pairs: list[tuple[Mobject, Mobject]] = []
    for index, live_child in enumerate(live_children):
        prev_child = prev_children[index] if prev_children is not None else None
        child_shell, child_map, child_new = _build_shell_tree(
            live_child, prev_child, assignments, lease
        )
        children.append(child_shell)
        mapping.update(child_map)
        new_pairs.extend(child_new)

    blob_data, blob_uniforms = assignments[id(live)]
    shell = _new_snapshot_shell(live, blob_data, blob_uniforms, lease)
    _copy_extra_attrs(live, shell)
    if children:
        shell.submobjects = children
        family = [shell]
        for child in children:
            family.extend(child.__dict__.get("_snapshot_family", [child]))
        object.__setattr__(shell, "_snapshot_family", family)
    mapping[id(live)] = shell
    new_pairs.append((live, shell))
    return shell, mapping, new_pairs


def _apply_shell_mappings(
    new_pairs: list[tuple[Mobject, Mobject]],
    root_live: Mobject,
    root_shell: Mobject,
) -> None:
    root_mapping = {
        id(live_node): shell_node
        for live_node, shell_node in zip(root_live.get_family(), root_shell.get_family())
    }
    for live, shell in reversed(new_pairs):
        _remap_mobject_attrs(live, shell, root_mapping)


def init_state(
    state: SceneState,
    scene: Scene,
    ignore: list[Mobject] | None = None,
    reference_state: SceneState | None = None,
) -> None:
    from phanimlib import _phanim
    from phanimlib.scene.scene import _trim_submobjects_to_match  # noqa: F401

    state.time = scene.time
    state.num_plays = scene.num_plays
    state._snapshot_backend = "rust"
    roots = OrderedDict.fromkeys(scene.mobjects)
    if ignore:
        for mob in ignore:
            roots.pop(mob, None)

    effect_states = []
    for effect in scene.camera.post_processing_effects:
        effect_state = effect._timeline_state()
        if effect_state is not None:
            effect_states.append((effect, effect_state))
    state.effect_states = tuple(effect_states)
    state.render_state = scene.camera.render_state.snapshot()

    if reference_state is not None:
        last_roots = reference_state.mobjects_to_copies
    elif scene.undo_stack:
        last_roots = scene.undo_stack[-1].mobjects_to_copies
    else:
        last_roots = {}

    buffers: list[np.ndarray] = []
    root_assignments: dict[Mobject, dict[int, tuple[int, int]] | None] = {}
    for mob in roots:
        collected = _collect_root_buffers(mob)
        if collected is None:
            root_assignments[mob] = None
        else:
            root_buffers, positions = collected
            buffers.extend(root_buffers)
            root_assignments[mob] = positions

    snapshot_id, blob_ids, _reused = _phanim.snapshot_create(
        [np.ascontiguousarray(buffer, dtype=np.uint8).reshape(-1) for buffer in buffers]
    )
    state._snapshot_id = snapshot_id
    # The state and every shell made from this snapshot share the lease, so
    # the Rust blobs outlive both only while some array can still read them.
    lease = _SnapshotLease(snapshot_id)
    state._snapshot_lease = lease

    shells: OrderedDict = OrderedDict()
    offset = 0
    for mob in roots:
        previous = last_roots.get(mob)
        positions = root_assignments[mob]
        if positions is None:
            # Unknown/custom mobject copy hook: keep the generic Python copy path.
            shells[mob] = mob.copy()
            continue
        assignments: dict[int, tuple[int, int]] = {}
        for live_id, position in positions.items():
            assignments[live_id] = (blob_ids[offset + position], blob_ids[offset + position + 1])
        offset += len(positions) * 2

        if previous is not None:
            same_updaters = (
                [u.func for u in previous.updaters]
                == [u.func for u in mob.updaters]
            )
            if (
                same_updaters
                and _subtree_can_reuse(previous, mob, assignments)
            ):
                shells[mob] = previous
                continue

        shell, _mapping, new_pairs = _build_shell_tree(
            mob, previous, assignments, lease, root_checked=previous is not None
        )
        _apply_shell_mappings(new_pairs, mob, shell)
        shells[mob] = shell

    state.mobjects_to_copies = shells


def restore_array(live, snapshot_array: SnapshotArray, *, uniforms: bool) -> bool:
    target = live.uniforms if uniforms else live.data
    if target.dtype != snapshot_array.dtype:
        return False
    if len(target) != len(snapshot_array):
        if uniforms:
            # Uniform blocks are always one row, but a different layout is
            # handled by the regular `match` path.
            return False
        live.resize_points(len(snapshot_array))
        target = live.data
    destination = target.bytes.reshape(-1)
    # A new version makes the renderer upload the array again, so an array which
    # already holds the snapshot keeps its version. Most of a scene is static
    # from one playback frame to the next.
    if snapshot_array.holds(destination):
        return True
    if not np.shares_memory(destination, target.array):
        destination = destination.copy()
    if not snapshot_array.write_into(np.ascontiguousarray(destination)):
        return False
    # `np.ascontiguousarray` may copy if the destination view was not
    # contiguous. `StructuredArray.bytes` is contiguous in practice, so write
    # through the original view when they share memory.
    if not np.shares_memory(destination, target.array):
        target.bytes[:] = destination
    target.note_change()
    return True


def restore_data(live, snapshot_data: SnapshotArray) -> bool:
    return restore_array(live, snapshot_data, uniforms=False)


def restore_uniforms(live, snapshot_uniforms: SnapshotArray) -> bool:
    return restore_array(live, snapshot_uniforms, uniforms=True)


def blob_equals(blob_id: int, array: np.ndarray) -> bool:
    core = _core()
    if core is None:
        return False
    return bool(core.snapshot_blob_equals(blob_id, np.ascontiguousarray(array, dtype=np.uint8).reshape(-1)))


def snapshot_stats() -> dict:
    core = _core()
    if core is None:
        return {}
    return dict(core.snapshot_stats())


def clear_snapshot_store() -> None:
    core = _core()
    if core is not None:
        core.snapshot_clear()


__all__ = [
    "SnapshotArray",
    "blob_equals",
    "clear_snapshot_store",
    "enabled",
    "init_state",
    "restore_data",
    "restore_uniforms",
    "snapshot_stats",
]
