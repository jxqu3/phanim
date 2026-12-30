"""What the renderer, scene and memory tabs of the debug window show.

It is collected a few times a second and only for the open tab. Nothing here may change the
scene, or the recorded frames would no longer be what the video has.
"""

from __future__ import annotations

import math
import time
import weakref
from collections import Counter
from typing import NamedTuple, TYPE_CHECKING

import numpy as np

from phanimlib import _phanim
from phanimlib._engine.frames import MobjectReference
from phanimlib.config import manim_config
from phanimlib.mobject.mobject import Mobject
from phanimlib.renderer.display_list import is_drawn
from phanimlib.renderer.pbr_quality import PBR_QUALITIES

if TYPE_CHECKING:
    from typing import Any, Iterator, Sequence, Union
    from phanimlib.scene.scene import Scene

    # A mobject of the scene or a copy of one, or the node which recorded it
    Part = Union[Mobject, _phanim.TimelineNode]
    # A name, a value and what it means
    Fact = tuple[str, str, str]

# How often a tab changes at most, and how much longer it has to wait after a slow one, as a
# multiple of what that took
_INTERVAL = 0.25
_PAUSE_FACTOR = 20
# How many parts of a mobject are listed, and how many results of a search
_MOST_ROWS = 200
_LONGEST_NAME = 40
# Marks an id that was made from a place in the tree, which no handle has
_PLACE_ID = 1 << 63
# Attributes which name mobjects, but say nothing about what they are
_NO_NAMES = frozenset({"target", "saved_state"})


class _Row(NamedTuple):
    """A mobject of the tree, see ``MobjectRow`` in debug_window/pages.rs."""

    id: int
    depth: int
    kind: str
    name: str
    parts: int
    points: int
    updaters: int
    is_drawn: bool
    is_open: bool
    more: int = 0


class Inspector:
    """Fills those tabs, and knows which mobjects are open in the tree."""

    def __init__(self):
        # Whether the picture is newer than what is shown
        self.is_outdated = True
        self._next = 0.0
        self._search = ""
        # The ids of the open mobjects
        self._open: set[int] = set()
        # Where each of them was in the tree, by which the scene after a reload has them open
        # again: its mobjects are others
        self._places: dict[int, tuple] = {}
        self._reopen: set[tuple] = set()
        self._scene = None

    # What the window asks for

    def change_tab(self, tab: str | None) -> None:
        if tab is None:
            # The next window begins with an empty search
            self._search = ""
        self._show_soon()

    def toggle(self, mobject_id: int) -> None:
        if mobject_id in self._open:
            self._open.discard(mobject_id)
            self._places.pop(mobject_id, None)
        else:
            self._open.add(mobject_id)
        self._show_soon()

    def search_for(self, text: str) -> None:
        self._search = text
        self._show_soon()

    def _show_soon(self) -> None:
        self.is_outdated = True
        self._next = 0.0

    def show(self, tab: str | None, scene: Scene | None, rust_window: Any) -> None:
        """Collect what the open tab shows and send it, if it is time to."""
        if tab not in ("renderer", "scene", "memory") or scene is None:
            return
        start = time.perf_counter()
        # Frames are packed while the picture stands still
        if start < self._next or not (self.is_outdated or tab == "memory"):
            return
        if tab == "renderer":
            page = renderer_page(scene)
            if page is not None:
                rust_window.show_renderer(*page)
        elif tab == "scene":
            rust_window.show_scene(*self.scene_page(scene))
        else:
            rust_window.show_memory(*memory_page(scene))
        self.is_outdated = False
        end = time.perf_counter()
        self._next = end + max(_INTERVAL, _PAUSE_FACTOR * (end - start))

    # The scene

    def scene_page(self, scene: Scene) -> tuple[list[Fact], list[_Row], str]:
        if self._scene is None or self._scene() is not scene:
            # Without keeping an old one alive
            self._scene = weakref.ref(scene)
            self._reopen.update(self._places.values())
            self._places.clear()
            self._open.clear()
        roots = _shown_roots(scene)
        search = self._search.strip()
        if search:
            rows = _find(roots, _names_in(scene), search.lower())
        else:
            rows = []
            self._add_rows(rows, roots, _names_in(scene), 0, 0, ())
        return _scene_facts(scene, roots), rows, search

    def _add_rows(
        self,
        rows: list[_Row],
        parts: Sequence[tuple[int | None, Part]],
        names: dict[int, str],
        parent_id: int,
        depth: int,
        place: tuple,
    ) -> None:
        """List mobjects, each followed by its parts if it is open."""
        kinds: Counter[str] = Counter()
        for index, (handle, part) in enumerate(parts[:_MOST_ROWS]):
            row_id = handle
            if row_id is None:
                row_id = hash((parent_id, index)) & (_PLACE_ID - 1) | _PLACE_ID
            kind = _type_of(part).__name__
            own_place = (*place, (kind, kinds[kind]))
            kinds[kind] += 1
            if own_place in self._reopen:
                self._reopen.discard(own_place)
                self._open.add(row_id)
            children = _children_of(part)
            is_open = bool(children) and row_id in self._open
            rows.append(_make_row(part, row_id, depth, names, len(children), is_open))
            if is_open:
                self._places[row_id] = own_place
                # The parts of a copy are made anew for every frame, so their handles say nothing
                is_copy = handle != _handle_of(part)
                below = [(None if is_copy else _handle_of(child), child) for child in children]
                self._add_rows(rows, below, _names_in(part), row_id, depth + 1, own_place)
        if len(parts) > _MOST_ROWS:
            rows.append(_Row(0, depth, "", "", 0, 0, 0, False, False, len(parts) - _MOST_ROWS))


def _shown_roots(scene: Scene) -> list[tuple[int | None, Part]]:
    """
    The mobjects on screen, each with its handle. Those are the recorded ones where there are
    any, and a copy comes with the handle of what it was made from. Asking for
    ``give_shown_state`` would change the scene.
    """
    state = scene.timeline.shown_state
    if state is None:
        return [(mob._engine_handle, mob) for mob in scene.mobjects]
    return [
        (mob._engine_handle if isinstance(entry, Mobject) else entry.handle, entry)
        for mob, entry in zip(state._roots, state._entries)
    ]


def _type_of(part: Part) -> type:
    return type(part) if isinstance(part, Mobject) else part.attributes.record.type


def _children_of(part: Part) -> Sequence[Part]:
    return part.submobjects if isinstance(part, Mobject) else part.children


def _handle_of(part: Part) -> int | None:
    if isinstance(part, Mobject):
        return part.__dict__.get("_engine_handle")
    return part.handle


def _names_in(holder: Scene | Part) -> dict[int, str]:
    """What the attributes of a scene or mobject call other mobjects, by their handles."""
    if isinstance(holder, _phanim.TimelineNode):
        attributes = holder.attributes.record.values
    else:
        attributes = vars(holder)
    names: dict[int, str] = {}
    for name, value in attributes.items():
        if not isinstance(value, (Mobject, MobjectReference)):
            continue
        if name.startswith("_") or name in _NO_NAMES:
            continue
        handle = value.handle if isinstance(value, MobjectReference) else _handle_of(value)
        if handle is not None:
            names.setdefault(handle, f"self.{name}")
    return names


def _name_of(part: Part, handle: int | None, names: dict[int, str]) -> str:
    """What the scene calls it, or else a name of its own, such as that of a zone or a text."""
    if handle in names:
        return names[handle]
    attributes = vars(part) if isinstance(part, Mobject) else part.attributes.record.values
    for key in ("name", "text", "string"):
        name = attributes.get(key)
        if isinstance(name, str) and name:
            name = " ".join(name.split())
            return name if len(name) <= _LONGEST_NAME else name[:_LONGEST_NAME] + "..."
    return ""


def _make_row(
    part: Part, row_id: int, depth: int, names: dict[int, str], parts: int, is_open: bool
) -> _Row:
    if isinstance(part, Mobject):
        points, updaters = len(part.data), part.updaters
    else:
        record = part.attributes.record
        points = part.blob_len(0) // record.dtypes[0].itemsize
        updaters = record.values.get("updaters", ())
    return _Row(
        id=row_id,
        depth=depth,
        kind=_type_of(part).__name__,
        name=_name_of(part, row_id, names),
        parts=parts,
        points=points,
        updaters=len(updaters),
        is_drawn=is_drawn(part),
        is_open=is_open,
    )


def _walk(
    roots: Sequence[tuple[int | None, Part]], names: dict[int, str]
) -> Iterator[tuple[int | None, Part, dict[int, str], tuple[str, ...]]]:
    """Every mobject in the order of the tree, with the types of those it is a part of."""
    stack = [(handle, part, names, ()) for handle, part in reversed(roots)]
    while stack:
        item = stack.pop()
        yield item
        _, part, _, above = item
        children = _children_of(part)
        if children:
            inner, path = _names_in(part), (*above, _type_of(part).__name__)
            stack.extend(
                (_handle_of(child), child, inner, path) for child in reversed(children)
            )


def _find(
    roots: Sequence[tuple[int | None, Part]], names: dict[int, str], search: str
) -> list[_Row]:
    rows: list[_Row] = []
    left_out = 0
    for handle, part, own_names, above in _walk(roots, names):
        name = _name_of(part, handle, own_names)
        if search not in _type_of(part).__name__.lower() and search not in name.lower():
            continue
        if len(rows) == _MOST_ROWS:
            left_out += 1
            continue
        row = _make_row(part, handle or 0, 0, own_names, len(_children_of(part)), False)
        if above:
            inside = "in " + " > ".join(above)
            row = row._replace(name=f"{name}, {inside}" if name else inside)
        rows.append(row)
    if left_out:
        rows.append(_Row(0, 0, "", "", 0, 0, 0, False, False, left_out))
    return rows


def _scene_facts(scene: Scene, roots: Sequence[tuple[int | None, Part]]) -> list[Fact]:
    timeline, camera = scene.timeline, scene.camera
    frame = camera.get_preview_frame()
    nodes = [part for _, part in roots if not isinstance(part, Mobject)]
    count = len(_phanim.timeline_family(nodes)) + sum(
        len(part.get_family()) for _, part in roots if isinstance(part, Mobject)
    )
    if timeline.shown_state is None:
        source = "the scene as it is now"
    else:
        source = f"recorded frame {timeline.current_index + 1} of {len(timeline.frames)}"
    is_moved = not np.allclose(camera.get_preview_view_offset(), np.identity(4), atol=1e-6)
    return [
        ("on screen", source, "Playback and scrubbing show recorded frames."),
        ("mobjects", f"{len(roots)}, {count} with all their parts", ""),
        (
            "camera position", _point_text(camera.get_location()),
            "Moved by hand, apart from the scene's own camera." if is_moved else "",
        ),
        ("looks at", _point_text(frame.get_center()), ""),
        ("frame height", f"{frame.get_height():.3g}", "In scene units, at the point it looks at."),
        ("field of view", f"{math.degrees(frame.get_field_of_view()):.1f}°", "From top to bottom."),
    ]


def _point_text(point: Sequence[float]) -> str:
    # Without a negative zero
    return ", ".join(f"{round(float(value), 2) + 0.0:.2f}" for value in point)


# The renderer


def renderer_page(
    scene: Scene,
) -> tuple[list[tuple[str, list[Fact]]], list[tuple[str, int, int, int]], bool] | None:
    camera = scene.camera
    renderer = camera.renderer
    frame, native = renderer.last_frame, renderer.native
    if frame is None:
        return None
    groups = [
        ("Frame", [
            ("GPU", renderer.adapter_name, ""),
            ("graphics API", native.backend_name(), ""),
            ("size", f"{frame.size[0]}x{frame.size[1]}", "How many pixels are drawn."),
            (
                "render scale", f"{100 * camera._preview_render_scale():.0f}%",
                "The share of the window's width and height that is drawn. The slider over the "
                "preview changes it.",
            ),
            (
                "antialiasing",
                f"{frame.samples} samples" if frame.samples > 1 else "off",
                "Samples per pixel, from Scene.samples. Curves have smooth edges without it.",
            ),
        ]),
        ("Light and effects", _light_facts(renderer, frame)),
    ]
    if renderer.ray_tracing_wanted or renderer.ray_tracing_active:
        groups.append(("Ray tracing", _ray_tracing_facts(renderer)))
    passes, reused_bundle = native.draw_stats()
    return groups, passes, reused_bundle


def _light_facts(renderer: Any, frame: Any) -> list[Fact]:
    quality = PBR_QUALITIES[frame.shown_quality]
    is_switched_off = frame.quality != frame.shown_quality
    shadows, bounces, lamps = "none", "none", "none"
    if frame.shadow_maps:
        shadows = f"{frame.shadow_maps} of {frame.shadow_size}x{frame.shadow_size}"
    if frame.voxel_cubes:
        sizes = ", ".join(f"{size:g}" for size in frame.voxel_cubes)
        bounces = (
            f"{quality.bounces}x, in cubes of {quality.voxels}x{quality.voxels}x{quality.voxels} "
            f"voxels, {sizes} wide"
        )
        lamps = f"{renderer.native.lamp_count()} of at most {quality.lamps}"
    allowed = renderer.camera._preview_allows("effects_enabled")
    effects = ", ".join(type(effect).__name__ for effect in frame.effects) or "none"
    return [
        (
            "PBR quality",
            f"{frame.quality}, switched off" if is_switched_off else frame.quality,
            "From Camera.set_pbr_quality. The effects button over the preview switches it off.",
        ),
        ("shadow maps", shadows, "One for each light that casts shadows."),
        ("ambient occlusion", "on" if frame.has_ao else "off", ""),
        ("reflections", "on" if frame.has_reflections else "only of the sky", ""),
        ("bounced light", bounces, "Light that surfaces pass on to each other, and that glows."),
        (
            "listed lamps", lamps,
            "Glowing surfaces that light others directly. The rest do so through the voxels.",
        ),
        ("light of a sky", "on" if frame.has_sky else "off", ""),
        (
            "effects",
            effects if allowed or not frame.effects else f"{effects}, switched off",
            "In the order they are applied.",
        ),
        ("tone curve", frame.tone_mapping, ""),
        ("exposure", f"{frame.exposure:g}", ""),
    ]


def _ray_tracing_facts(renderer: Any) -> list[Fact]:
    if not renderer.ray_tracing_active:
        return [("state", "switched off", "The button over the preview switches it on.")]
    info = renderer.acceleration_info or {}
    names = (
        ("surfaces", "instances", "Those that rays can meet."),
        ("meshes", "blas", "Each is built again when its points change, but not when it moves."),
        ("triangles", "triangles", ""),
        ("left out", "skipped", "Surfaces past the limit of triangles or memory. No ray meets them."),
        ("lamps", "emitters", "Glowing surfaces that light others."),
        ("meshes built so far", "blas_builds", "If this goes up in every frame, that takes time."),
    )
    return [
        (name, f"{info[key]:,}".replace(",", " "), hint)
        for name, key, hint in names if key in info
    ]


# Memory


def memory_page(scene: Scene) -> tuple[list[Fact], int, int, tuple | None]:
    timeline = scene.timeline
    stats = _phanim.timeline_stats()
    facts = [
        ("frames", str(len(timeline.frames)), ""),
        (
            "on disk", _size_text(stats["disk_bytes"]),
            "In a temporary file, which is gone when the preview closes.",
        ),
        (
            "content", _size_text(stats["live_bytes"]),
            "What the points and settings in these frames would take up without being compressed "
            "or worked out again. What several frames share counts once.",
        ),
    ]
    budget = int(manim_config.timeline.memory_budget_mb * 1024 ** 2)
    return facts, timeline.memory_bytes(stats), budget, scene.camera.renderer.native.memory_report()


def _size_text(count: int) -> str:
    return f"{count / 1024 ** 2:.1f} MB"
