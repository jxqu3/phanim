"""What the renderer has to know of each mobject it draws.

The same ``DrawItem`` describes a live mobject and one recorded by the timeline, so that
``RustEngineRenderer.submit`` does not care where a frame comes from. Whatever depends on
the preview's switches is decided there and not here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from phanimlib import _phanim
from phanimlib._engine import frames as _frames
from phanimlib.mobject.mobject import Mobject, _is_3d_surface
from phanimlib.renderer.drawing import SurfaceDrawing

if TYPE_CHECKING:
    from typing import Any
    from phanimlib.scene.scene import SceneState

# Buffers of live mobjects are told apart by counting the writes, recorded ones by the id of
# their blob. This keeps the two from meeting where a mobject is drawn both ways in turn.
_RECORDED_VERSIONS = 1 << 62


class DrawItem:
    """One mobject to draw, as it is now or as it was recorded."""

    __slots__ = (
        "mobject", "node", "look", "drawing_class", "uid", "draws",
        "depth_test", "stroke_behind", "fill_group", "sort_to_camera", "z_index",
        "texture_filter", "texture_wrap", "textures",
        # Whether it takes part in PBR, uses it, and is in the scope of a ray-tracing group
        "is_3d", "uses_pbr", "ray_traced",
        # How to find what its shadow depends on, see `_caster_layout`
        "caster",
        # What to upload, see `optional_buffer` in crates/phanim-python/src/renderer.rs
        "data", "data_version", "uniforms", "uniform_version",
    )

    def source(self) -> Mobject:
        """A mobject to read anything else from. That of a recorded item is read-only."""
        if self.mobject is None:
            self.mobject = _frames.describe(self.node)
        return self.mobject


def _caster_layout(mob: Mobject, drawing_class: type) -> tuple[bool, tuple] | None:
    """
    Whether a style moves the vertices of a surface that may cast shadows, and the
    `CasterLayout` of crates/phanim-core/src/shadow.rs. None for anything else.
    """
    if not (mob.depth_test and issubclass(drawing_class, SurfaceDrawing)):
        return None
    uniforms = mob.uniforms.dtype.fields
    return drawing_class.moves_vertices(mob), (
        mob.data.dtype.itemsize,
        mob.data.dtype.fields[mob.point_key][1],
        uniforms["model"][1],
        # The second of its four numbers
        uniforms["pbr_light_options"][1] + 4,
        uniforms["is_fixed_in_frame"][1],
    )


class _Look:
    """What the attributes of a recorded mobject say of how it is drawn.

    Kept on their record, which frames share for as long as no attribute changes.
    """

    __slots__ = (
        "drawing_class", "draws", "depth_test", "stroke_behind", "fill_group",
        "sort_to_camera", "z_index", "texture_filter", "texture_wrap", "textures",
        "surface", "caster", "materials",
    )

    def __init__(self, mob: Mobject):
        self.drawing_class = mob.drawing_class
        self.draws = bool(self.drawing_class.draws(mob))
        self.depth_test = bool(mob.depth_test)
        self.stroke_behind = bool(getattr(mob, "stroke_behind", False))
        group = getattr(mob, "fill_group", None)
        self.fill_group = getattr(group, "handle", None)
        self.sort_to_camera = bool(getattr(mob, "sort_to_camera", False))
        self.z_index = float(mob.z_index)
        self.texture_filter = mob.texture_filter
        self.texture_wrap = getattr(mob, "_texture_wrap", "clamp,clamp")
        self.textures = mob.textures
        self.surface = _is_3d_surface(mob)
        self.caster = _caster_layout(mob, self.drawing_class)
        # Material keys by the renderer's generation, ray tracing and GI mask
        self.materials: dict[tuple, str] = {}


def is_drawn(part) -> bool:
    """Whether a mobject, or the node which recorded one, is given to the GPU."""
    if isinstance(part, Mobject):
        return bool(part.drawing_class.draws(part)) and len(part.data) > 0
    record = part.attributes.record
    if record.look is None:
        record.look = _Look(_frames.describe(part))
    return record.look.draws and part.blob_len(0) > 0


def _recorded_item(node, last: DrawItem | None) -> DrawItem:
    record = node.attributes.record
    item = DrawItem()
    item.mobject = None
    item.node = node
    look = record.look
    if look is None:
        look = record.look = _Look(item.source())
    item.look = look
    item.drawing_class = look.drawing_class
    item.uid = node.handle
    item.draws = look.draws and node.blob_len(0) > 0
    item.depth_test = look.depth_test
    item.stroke_behind = look.stroke_behind
    item.fill_group = look.fill_group
    item.sort_to_camera = look.sort_to_camera
    item.z_index = look.z_index
    item.texture_filter = look.texture_filter
    item.texture_wrap = look.texture_wrap
    item.textures = look.textures
    item.caster = look.caster
    item.data = item.uniforms = node
    item.data_version = _RECORDED_VERSIONS + node.blob_id(0)
    item.uniform_version = _RECORDED_VERSIONS + node.blob_id(1)
    item.ray_traced = False
    if not look.surface:
        item.is_3d = item.uses_pbr = False
    elif (
        last is not None and last.look is look
        and last.uniform_version == item.uniform_version
    ):
        item.is_3d, item.uses_pbr = last.is_3d, last.uses_pbr
    else:
        uniforms = np.frombuffer(node.blob_bytes(1), dtype=record.dtypes[1])[0]
        item.is_3d = not uniforms["is_fixed_in_frame"]
        item.uses_pbr = bool(uniforms["pbr_params"][3] > 0.5)
    return item


class RecordedItems:
    """Describes recorded frames, keeping what the one drawn before has in common."""

    def __init__(self):
        self._last: dict[int, DrawItem] = {}

    def collect(self, state: SceneState, live_items) -> list[DrawItem]:
        """
        The items of a state in the order of the scene. ``live_items`` gives those of a
        mobject, for the types which are recorded as a copy.
        """
        last, current = self._last, {}
        traced = state._ray_traced
        items: list[DrawItem] = []

        def add(nodes: list[Any]) -> None:
            for node in _phanim.timeline_family(nodes):
                handle = node.handle
                item = last.get(handle)
                if item is None or item.node is not node:
                    item = _recorded_item(node, item)
                current[handle] = item
                if item.draws:
                    item.ray_traced = handle in traced
                    items.append(item)

        nodes: list[Any] = []
        for entry in state._entries:
            if isinstance(entry, Mobject):
                add(nodes)
                nodes = []
                items.extend(live_items(entry))
            else:
                nodes.append(entry)
        add(nodes)
        self._last = current
        return items
