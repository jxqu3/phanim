"""Compares recorded states of two scenes, and gives the frames of one to the other.

A reload runs the same code again, which makes the same mobjects once more. ``Carrier``
pairs those of the old scene with those of the new one by their place in the tree, and
then makes states of the new scene out of old ones. The result names nothing of the old
scene, so that can be released. See ``scene/fast_forward.py`` for what this is for.
"""

from __future__ import annotations

import itertools
import sys
import weakref
from typing import TYPE_CHECKING

import numpy as np

from phanimlib import _phanim
from phanimlib._engine import storage as _storage
from phanimlib._engine.frames import (
    _BOOKKEEPING,
    _CHANGING_IN_PLACE,
    _CONTAINERS,
    _MISSING,
    _SIMPLE,
    AttributeRecord,
    MobjectReference,
    close_chunks,
    pack_states,
)
from phanimlib.constants import FRAME_HEIGHT
from phanimlib.mobject.mobject import Mobject, Updater
from phanimlib.renderer.lighting import Light

if TYPE_CHECKING:
    from typing import Any
    from phanimlib.scene.scene import SceneState

# How far numbers may be apart, as a share of the largest of them or of the frame's height,
# to still count as the same up to rounding
TOLERANCE = 1e-6

EXACT = "exact"
CLOSE = "close"


class CannotCarry(Exception):
    """Two states differ, or a frame shows something the new scene does not have."""


class CopiesItself(CannotCarry):
    """A state holds a mobject which has no record to compare or carry over."""


class Carrier:
    def __init__(self):
        self._nodes = _phanim.TimelineCarrier()
        # What stands for an old light, sky or effect, by the id of that one, which is
        # kept so that the id stays its own
        self._objects: dict[int, tuple[Any, Any]] = {}
        self._render_states: dict[int, tuple[dict, dict]] = {}
        # One record for each type of mobject seen, by the old type
        self._examples: dict[type, AttributeRecord] = {}
        # New handles of members which were only there between two ends, by the old ones
        self._strangers: dict[int, int] = {}

    # Comparing

    def compare(self, old: SceneState, new: SceneState) -> str:
        """
        Pair the mobjects of two states which should be the same. Returns EXACT, or CLOSE
        where numbers differ by rounding. Raises CannotCarry if there is more to it.
        """
        for entry in (*old._entries, *new._entries):
            if not isinstance(entry, _phanim.TimelineNode):
                raise CopiesItself(f"{type(entry).__name__} copies itself")
        members = self._nodes.pair(list(old._entries), list(new._entries))
        if members is None:
            raise CannotCarry("there are other mobjects")
        if any(self._nodes.paired(old) != new for old, new in self._strangers.items()):
            # Frames which were carried over already name a stand-in for it
            raise CannotCarry("a mobject from within a play is back")
        close = False
        for before, after, fields, unknown in members:
            left, right = before.attributes.record, after.attributes.record
            if not _same_type(left.type, right.type):
                raise CannotCarry(f"{left.type.__name__} became {right.type.__name__}")
            self._examples[left.type] = right
            for field in fields:
                self._compare_buffers(before, after, field)
                close = True
            if unknown:
                if self._compare_attributes(left, right):
                    self._nodes.note_attributes(before.attributes, after.attributes)
                else:
                    close = True
        self._compare_effects(old.effect_states, new.effect_states)
        if not self._same_setting(old.render_state, new.render_state):
            raise CannotCarry("the camera has other settings")
        return CLOSE if close else EXACT

    def _compare_buffers(self, before, after, field: int) -> None:
        left, right = before.attributes.record, after.attributes.record
        name = ("data", "uniforms")[field]
        if left.dtypes[field] == right.dtypes[field]:
            arrays = [
                np.frombuffer(node.blob_bytes(field), dtype=left.dtypes[field])
                for node in (before, after)
            ]
            if _close_arrays(*arrays):
                return
        raise CannotCarry(f"{left.type.__name__} has other {name}")

    def _compare_attributes(self, left: AttributeRecord, right: AttributeRecord) -> bool:
        """Whether they are equal, or else differ by rounding."""
        kind = left.type.__name__
        exact = True
        for name in (left.values.keys() | right.values.keys()) - _BOOKKEEPING:
            # `Mobject.become` sets some which are otherwise those of the class
            before, after = (
                record.values[name] if name in record.values
                else getattr(record.type, name, _MISSING)
                for record in (left, right)
            )
            if before is _MISSING or after is _MISSING:
                raise CannotCarry(f"only one {kind} has {name}")
            same = self._compare_values(name, before, after)
            if same is None:
                raise CannotCarry(f"{kind}.{name} differs")
            exact &= same
        if left.dtypes != right.dtypes:
            raise CannotCarry(f"{kind} has another layout")
        if left.extra is not None or right.extra is not None:
            mob = right.source()
            extra = None if mob is None else mob._timeline_extra_for(left.extra, self._partner)
            if extra is None or not mob._timeline_extra_is(extra):
                raise CannotCarry(f"{kind} has other contents")
        return exact

    def _compare_values(self, name: str, before, after) -> bool | None:
        """True if equal, False if equal up to rounding, None if different."""
        if before is after:
            return True
        if isinstance(before, MobjectReference) or isinstance(after, MobjectReference):
            if type(before) is not type(after):
                return None
            partner = self._nodes.paired(before.handle)
            # One which is not part of the scene is only known to be of the same type
            if partner is not None:
                return True if partner == after.handle else None
            left, right = before.live(), after.live()
            known = left is not None and right is not None
            return None if known and not _same_type(type(left), type(right)) else True
        if isinstance(before, np.ndarray) and isinstance(after, np.ndarray):
            if before.dtype != after.dtype or before.shape != after.shape:
                return None
            if before.tobytes() == after.tobytes():
                return True
            return False if _close_arrays(before, after) else None
        if not _same_type(type(before), type(after)):
            return None
        if isinstance(before, float) and before != after:
            if before != before and after != after:
                return True
            return False if _close_arrays(np.array(before), np.array(after)) else None
        if isinstance(before, _SIMPLE):
            return True if before == after else None
        if name in _CHANGING_IN_PLACE:
            return True if self._alike(before, after) else None
        # Anything else is held as it is, not as it was: a list may have grown since. The
        # same code made both, and what it draws has been compared.
        return True

    def _alike(self, before, after) -> bool:
        """Whether two values which code of both scenes made are the same in content."""
        if before is after:
            return True
        if not _same_type(type(before), type(after)):
            return False
        if isinstance(before, _SIMPLE):
            return before == after or before != before and after != after
        if isinstance(before, bytes):
            return before == after
        if isinstance(before, np.ndarray):
            return (
                before.dtype == after.dtype
                and before.shape == after.shape
                and before.tobytes() == after.tobytes()
            )
        if isinstance(before, dict):
            return self._alike(list(before), list(after)) and self._alike(
                list(before.values()), list(after.values())
            )
        if isinstance(before, (set, frozenset)):
            simple = all(isinstance(value, _SIMPLE) for value in before)
            return before == after if simple else len(before) == len(after)
        if isinstance(before, _CONTAINERS):
            return len(before) == len(after) and all(map(self._alike, before, after))
        if isinstance(before, Updater):
            return before.takes_dt == after.takes_dt and self._alike(before.func, after.func)
        if callable(before):
            names = [getattr(value, "__qualname__", None) for value in (before, after)]
            return names[0] == names[1]
        if type(before).__module__.startswith("phanimlib.renderer.texture"):
            left, right = vars(before), vars(after)
            return left.keys() == right.keys() and all(
                self._alike(left[key], right[key]) for key in left if key != "version"
            )
        return True

    def _compare_effects(self, old: tuple, new: tuple) -> None:
        if len(old) != len(new):
            raise CannotCarry("there are other effects")
        for (before, left), (after, right) in zip(old, new):
            if not _same_type(type(before), type(after)) or not self._alike(left, right):
                raise CannotCarry(f"the settings of {type(before).__name__} differ")
            self._objects[id(before)] = (before, after)

    def _same_setting(self, before, after) -> bool:
        """
        Compare settings as `RenderState.snapshot` gives them. A light or a mobject comes
        in front of its values, and is paired with the one in its place.
        """
        if isinstance(before, dict):
            return before.keys() == after.keys() and all(
                self._same_setting(value, after[name]) for name, value in before.items()
            )
        if isinstance(before, tuple) and isinstance(after, tuple):
            if len(before) != len(after):
                return False
            if before and isinstance(before[0], (Light, Mobject)):
                if not _same_type(type(before[0]), type(after[0])):
                    return False
                self._objects[id(before[0])] = (before[0], after[0])
                before, after = before[1:], after[1:]
            return all(map(self._same_setting, before, after))
        return self._alike(before, after)

    # Carrying over

    def _partner(self, handle: int) -> Mobject | None:
        partner = self._nodes.paired(handle)
        return None if partner is None else _storage.resolve(partner)

    def carry(self, old: SceneState) -> SceneState:
        """The same state with the mobjects of the new scene."""
        from phanimlib.scene.scene import SceneState

        if not all(isinstance(entry, _phanim.TimelineNode) for entry in old._entries):
            raise CopiesItself("a mobject copies itself")
        nodes = self._nodes.carry(list(old._entries), self._carry_attributes, self._stranger)
        roots = None if nodes is None else [_storage.resolve(node.handle) for node in nodes]
        if roots is None or None in roots:
            raise CannotCarry("a mobject was there for a part of it only")
        state = SceneState.__new__(SceneState)
        state.time = old.time
        state.num_plays = old.num_plays
        state.effect_states = tuple(
            (self._object(effect), settings) for effect, settings in old.effect_states
        )
        state.render_state = self._carry_render_state(old.render_state)
        state._roots = tuple(roots)
        state._entries = tuple(nodes)
        state._copies = None
        traced = map(self._nodes.paired, old._ray_traced)
        state._ray_traced = frozenset(handle for handle in traced if handle is not None)
        return state

    def carry_all(self, old: list[SceneState]) -> list[SceneState]:
        """
        States which follow each other. The packed ones are unpacked one chunk at a time, and
        packed again in the same way, so that both scenes share the table.
        """
        states = []
        for chunk, part in itertools.groupby(old, lambda state: state._chunk):
            part = list(part)
            carried = [self.carry(state) for state in part]
            states += carried
            if chunk is None:
                continue
            packed = 0
            while packed < len(carried):
                packed += pack_states(carried[packed:])
            self._nodes.keep_only(part[-1]._recorded_nodes())
            close_chunks({chunk})
        return states

    def _stranger(self, handle: int) -> int:
        """
        A handle for a member which was only there between the two ends, as the digits of a
        changing number are. It belongs to no mobject, so that a restore makes a stand-in.
        """
        fresh = _storage.unused_handle()
        self._strangers[handle] = fresh
        return fresh

    def _carry_attributes(self, old, current, handle: int):
        """Called by Rust for attributes which no mobject of the new scene is known to have."""
        record = old.record
        mob = _storage.resolve(handle)
        example = self._examples.get(record.type) if current is None else current.record
        if example is None:
            if _is_reloaded(record.type):
                return None
            example = AttributeRecord.__new__(AttributeRecord)
            example.type, example.values = record.type, {}
        new = AttributeRecord.__new__(AttributeRecord)
        new.type = example.type
        new.source = weakref.ref(mob) if mob is not None else _nothing
        new.values = {}
        for name, value in record.values.items():
            value = self._carry_value(name, value, example.values.get(name, _MISSING))
            if value is not _MISSING:
                new.values[name] = value
        new.compared = sum(name not in _BOOKKEEPING for name in new.values)
        new.watched = tuple(name for name in record.watched if name in new.values)
        new.extra = record.extra
        if new.extra is not None:
            if mob is None:
                return None
            new.extra = mob._timeline_extra_for(new.extra, self._partner)
            if new.extra is None:
                return None
        new.dtypes = record.dtypes
        new.defaults = record.defaults
        new.look = None
        # The live arrays are paired with these once the mobject is restored to them
        return _phanim.TimelineAttributes(new, [], old.watched, old.generic)

    def _carry_value(self, name: str, value, current):
        if isinstance(value, np.ndarray) or isinstance(value, _SIMPLE):
            return value
        if isinstance(value, MobjectReference):
            partner = self._partner(value.handle)
            return current if partner is None else MobjectReference(partner)
        if name in _CHANGING_IN_PLACE and name != "updaters" and _is_plain(value):
            return value
        # It may lead back to the old scene, and in the new one the same code made another
        if name in _CHANGING_IN_PLACE and current is not _MISSING:
            if not self._alike(value, current):
                raise CannotCarry(f"{name} changes on the way")
        return current

    def _object(self, old):
        try:
            return self._objects[id(old)][1]
        except KeyError:
            raise CannotCarry(f"{type(old).__name__} was there for a part of it only") from None

    def _carry_render_state(self, old: dict) -> dict:
        # Frames share one object for as long as nothing changes
        known = self._render_states.get(id(old))
        if known is None:
            carried = {name: self._carry_setting(value) for name, value in old.items()}
            known = self._render_states[id(old)] = (old, carried)
        return known[1]

    def _carry_setting(self, value):
        if not isinstance(value, tuple) or not value:
            return value
        if isinstance(value[0], (Light, Mobject)):
            return self._object(value[0]), *map(self._carry_setting, value[1:])
        return tuple(map(self._carry_setting, value))


def _nothing() -> None:
    """In place of a weak reference to a mobject which is gone."""
    return None


def _is_reloaded(cls: type) -> bool:
    """Whether a type may have been defined once more since."""
    found = sys.modules.get(cls.__module__)
    for part in cls.__qualname__.split("."):
        found = getattr(found, part, None)
    return found is not cls


def _same_type(left: type, right: type) -> bool:
    """Whether two types are the same, or the same code defined both."""
    return left is right or (
        left.__module__ == right.__module__ and left.__qualname__ == right.__qualname__
    )


def _is_plain(value) -> bool:
    if isinstance(value, dict):
        return _is_plain(list(value)) and _is_plain(list(value.values()))
    if isinstance(value, _CONTAINERS):
        return all(map(_is_plain, value))
    if isinstance(value, type):
        return not _is_reloaded(value)
    return isinstance(value, _SIMPLE)


def _close_arrays(left: np.ndarray, right: np.ndarray) -> bool:
    """Whether two arrays of one dtype hold the same up to rounding."""
    if left.shape != right.shape:
        return False
    if left.dtype.names:
        return all(_close_arrays(left[name], right[name]) for name in left.dtype.names)
    if not np.issubdtype(left.dtype, np.inexact):
        return left.tobytes() == right.tobytes()
    if left.size == 0:
        return True
    finite = np.isfinite(left)
    if not np.array_equal(finite, np.isfinite(right)):
        return False
    if not np.array_equal(left[~finite], right[~finite], equal_nan=True):
        return False
    left, right = left[finite], right[finite]
    scale = max(FRAME_HEIGHT, np.abs(left).max(initial=0))
    return bool(np.abs(left - right).max(initial=0) <= TOLERANCE * scale)


__all__ = ["CLOSE", "EXACT", "CannotCarry", "Carrier", "CopiesItself"]
