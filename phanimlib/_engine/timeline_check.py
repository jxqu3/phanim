"""Check mode of the timeline, on with ``PHANIM_CHECK_TIMELINE=1``.

Every recorded state is compared with the live scene and with what the previous
implementation records. It is slow, and goes away with ``snapshot.py`` after gate 5 of
TIMELINE_PLAN.md.
"""

from __future__ import annotations

import types

import numpy as np

from phanimlib._engine import snapshot
from phanimlib.mobject.mobject import _SNAPSHOT_SKIP_ATTRS

_SIMPLE = (str, int, float, bool, type(None))
# These change the picture, but the previous implementation did not compare them. It can
# hold an old value, so only the live scene says what is right.
_OVERLOOKED = (
    "depth_test", "texture_filter", "shader_file", "shader_code_target",
    "shader_code_replacements", "pointlike_uniform_keys", "_applied_style_modifiers",
    "_shader_style_slots", "_is_style_decoration",
)

states_checked = 0


class TimelineMismatch(AssertionError):
    pass


def _family(root) -> list:
    # A child in two groups is listed once for a live mobject
    return list(dict.fromkeys(root.get_family()))


def _is_plain(value) -> bool:
    return isinstance(value, np.ndarray) or isinstance(value, _SIMPLE)


def _same(left, right) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (
            isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == right.dtype
            and left.shape == right.shape
            and left.tobytes() == right.tobytes()
        )
    return left == right or (left != left and right != right)


def _difference(expected, copied) -> str | None:
    """How a recorded copy differs from a live mobject or another copy of it."""
    if type(expected) is not type(copied):
        return f"type {type(copied).__name__}"
    for name in ("data", "uniforms"):
        left, right = getattr(expected, name), getattr(copied, name)
        if left.dtype != right.dtype or left.array.tobytes() != right.array.tobytes():
            return name
    left, right = vars(expected), vars(copied)
    for name in left.keys() | right.keys():
        if name in _SNAPSHOT_SKIP_ATTRS or name.startswith("_snapshot_"):
            continue
        first, second = left.get(name), right.get(name)
        if (_is_plain(first) or _is_plain(second)) and not _same(first, second):
            # Groups the copy is not part of are left out of it
            if name != "fill_group":
                return f"{name}: {first!r} became {second!r}"
    return None


def check_state(state, scene, ignore, reference_state) -> None:
    global states_checked
    old = types.SimpleNamespace()
    reference = getattr(reference_state, "_checked", None)
    stack, scene.undo_stack = scene.undo_stack, []
    try:
        snapshot.init_state(old, scene, ignore, reference)
    finally:
        scene.undo_stack = stack
    state._checked = old

    def fail(index, mob, what):
        raise TimelineMismatch(
            f"t={scene.time:g}: member {index} ({type(mob).__name__}) {what}"
        )

    copies = state.mobjects_to_copies
    if list(copies) != list(old.mobjects_to_copies):
        raise TimelineMismatch(f"t={scene.time:g}: other mobjects")
    for mob, copied in copies.items():
        live, new = _family(mob), _family(copied)
        previous = _family(old.mobjects_to_copies[mob])
        if not len(live) == len(new) == len(previous):
            fail(0, mob, f"has {len(live)} members, {len(new)} and {len(previous)} recorded")
        for index, (member, recorded, before) in enumerate(zip(live, new, previous)):
            source = vars(recorded).get("_snapshot_source")
            if source is not None and source() is not member:
                fail(index, member, "was taken from another mobject")
            if (what := _difference(member, recorded)) is not None:
                fail(index, member, f"differs from the live one in {what}")
            if (what := _difference(before, recorded)) is not None:
                fail(index, member, f"differs from the previous implementation in {what}")
            for name in _OVERLOOKED:
                if getattr(member, name, None) != getattr(recorded, name, None):
                    fail(index, member, f"differs from the live one in {name}")
    states_checked += 1
