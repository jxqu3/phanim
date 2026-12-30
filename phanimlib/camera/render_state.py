"""The render settings of a camera, kept in one place so that seeking restores all of them."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields

import numpy as np

from phanimlib.mobject.mobject import Mobject, Point
from phanimlib.renderer.lighting import Light, shadow_view_projection
from phanimlib.renderer.pbr_quality import PBR_QUALITIES

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from phanimlib.mobject.types.image_mobject import Skybox


# Only what every light has. A subclass may hold anything else.
_LIGHT_SETTINGS = tuple(vars(Light((0.0, 0.0, 0.0))))


def _freeze(value: Any) -> Any:
    """
    A setting as a value which later changes in place cannot reach. A light comes with the
    object it was read from, so that restoring can write into that same object.
    """
    if isinstance(value, Light):
        return value, tuple((name, _freeze(getattr(value, name))) for name in _LIGHT_SETTINGS)
    if isinstance(value, Point):
        return value, tuple(value.get_location().tolist())
    if isinstance(value, Mobject):
        return value, (value.uniforms.array.tobytes(), value.data.array.tobytes())
    if isinstance(value, np.ndarray):
        return tuple(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _thaw(value: Any) -> Any:
    """What to assign to get back to a frozen setting."""
    if not isinstance(value, tuple):
        return value
    if isinstance(value[0], Light):
        light, items = value
        for name, item in items:
            setattr(light, name, _thaw(item))
        return light
    if isinstance(value[0], Point):
        point, location = value
        if tuple(point.get_location().tolist()) != location:
            point.set_location(location)
        return point
    if isinstance(value[0], Mobject):
        mobject, state = value
        for held, content in zip((mobject.uniforms, mobject.data), state):
            if held.array.tobytes() != content:
                held.set_array(np.frombuffer(content, dtype=held.dtype).copy())
        return mobject
    return np.array(value, dtype=float)


def _thaw_copy(value: Any, copies: dict[Mobject, Mobject]) -> Any:
    """
    A frozen setting to read from, with a light or mobject of its own. ``copies`` keeps those
    of the mobjects, so that a sky which fades is not loaded again for every frame.
    """
    if isinstance(value, tuple):
        if isinstance(value[0], Light):
            return _thaw((copy.copy(value[0]), value[1]))
        if isinstance(value[0], Point):
            return Point(value[1])
        if isinstance(value[0], Mobject):
            if value[0] not in copies:
                copies[value[0]] = value[0].copy()
            return _thaw((copies[value[0]], value[1]))
    return _thaw(value)


@dataclass(eq=False)
class RenderState:
    """
    Every setting of a camera which decides how a frame looks, apart from where it is seen
    from and the effects. The camera exposes each one as an attribute of its own.

    A setting added here is part of every snapshot by itself. It has to be a number, a bool, a
    string, a list or array of numbers, a Light, a Point, or a mobject without submobjects,
    of which the uniforms and data are kept.
    """

    # Where the key light is, as a mobject. The two share one position, see key_position.
    light_source: Point
    key_light: Light
    fill_light: Light
    rim_light: Light
    background_rgba: list[float]
    ambient_color: np.ndarray = field(default_factory=lambda: np.ones(3))
    ambient_intensity: float = 0.12
    # Whether the ambient light is the built-in one, which the light of a sky replaces
    use_default_ambient: bool = True
    # The sky that lights PBR surfaces instead of one in the scene
    environment: Skybox | None = None
    shadows_enabled: bool = False
    shadow_resolution: int = 2048
    shadow_softness: float = 1.0
    # Whether nothing was said about shadows, so that pbr_quality decides about them
    use_default_shadows: bool = True
    # One of renderer.pbr_quality.PBR_QUALITIES
    pbr_quality: str = "off"
    # How much ambient occlusion darkens, from 0 to 1, with any quality but "off"
    ao: float = 1.0
    # How far away things darken a place, in scene units. None is a share of the frame.
    ao_radius: float | None = None
    # Whether light bounces between surfaces, with any quality but "off", and what that light
    # is multiplied by
    gi: bool = True
    gi_intensity: float = 1.0
    # The center and size of the cube it bounces in. None follows the camera.
    gi_bounds: list[float] | None = None
    # Whether surfaces reflect what is on the screen, with a quality that has it
    reflections: bool = True
    # The curve from light to display colors, one of renderer.shader_source.TONE_MAPPINGS
    tone_mapping: str = "standard"
    # What light is multiplied by before that curve
    exposure: float = 1.0

    def __post_init__(self):
        self._snapshot: dict[str, Any] = {}
        self._shared_position = self._key_positions()

    def snapshot(self) -> dict[str, Any]:
        """
        The settings by name, as values. A state which has not changed gives the same object
        again, since one is taken for every frame.
        """
        self.key_position()
        state = {item.name: _freeze(getattr(self, item.name)) for item in fields(self)}
        if state != self._snapshot:
            self._snapshot = state
        return self._snapshot

    def restore(self, snapshot: dict[str, Any]) -> None:
        if self.snapshot() != snapshot:
            for name, value in snapshot.items():
                setattr(self, name, _thaw(value))
            self.background_rgba = list(self.background_rgba)
            self._shared_position = self._key_positions()
        self._snapshot = snapshot

    @classmethod
    def recorded(
        cls, snapshot: dict[str, Any], copies: dict[Mobject, Mobject]
    ) -> RenderState:
        """The settings of a snapshot, apart from those the camera has now."""
        return cls(**{name: _thaw_copy(value, copies) for name, value in snapshot.items()})

    def key_position(self) -> np.ndarray:
        """
        Where the key light is. Both light_source and key_light can be moved, also in place,
        so the one which was moved since the last call takes the other one along.
        """
        source, light = self._key_positions()
        last_source, last_light = self._shared_position
        if source != last_source:
            self.key_light.position = np.array(source)
        elif light != last_light:
            self.light_source.set_location(light)
        else:
            return self.key_light.position
        self._shared_position = self._key_positions()
        return self.key_light.position

    def _key_positions(self) -> tuple[tuple, tuple]:
        # A Point keeps single precision, so the two are not compared with each other
        return (
            tuple(self.light_source.get_location().tolist()),
            tuple(np.asarray(self.key_light.position, dtype=float).tolist()),
        )

    def shadows_on(self, quality: str | None = None) -> bool:
        """Whether there are raster shadows, for a frame of this quality or of the set one."""
        if self.use_default_shadows:
            return (quality or self.pbr_quality) != "off"
        return self.shadows_enabled

    def shadow_size(self, quality: str | None = None) -> int:
        """How many pixels wide each shadow map is."""
        if self.use_default_shadows:
            return PBR_QUALITIES[quality or self.pbr_quality].shadow_resolution
        return self.shadow_resolution

    def shadow_lights(self, quality: str | None = None) -> list[tuple[int, Light, np.ndarray]]:
        """Each light which casts raster shadows, with its layer of the map and its position."""
        if not self.shadows_on(quality):
            return []
        lights = (
            (self.key_light, self.key_position()),
            (self.fill_light, self.fill_light.position),
            (self.rim_light, self.rim_light.position),
        )
        return [
            (layer, light, position)
            for layer, (light, position) in enumerate(lights)
            if light.shadow and light.intensity > 0
        ]

    def shadows_active(self) -> bool:
        return bool(self.shadow_lights())

    def get_uniforms(self, quality: str | None = None) -> dict[str, Any]:
        """The part of the frame uniforms that these settings decide."""
        key, fill, rim = self.key_light, self.fill_light, self.rim_light
        key_position = self.key_position()
        shadows_active = bool(self.shadows_on(quality) and key.shadow)
        shadow_matrix = (
            shadow_view_projection(
                key_position,
                key.shadow_target,
                key.shadow_angle,
                key.shadow_distance,
            )
            if shadows_active
            else np.identity(4)
        )
        return dict(
            light_position=key_position,
            exposure=self.exposure,
            ambient_color=self.ambient_color,
            ambient_intensity=self.ambient_intensity,
            key_color=(*key.color, key.intensity),
            fill_position=fill.position,
            fill_intensity=fill.intensity,
            fill_color=(*fill.color, fill.intensity),
            rim_position=rim.position,
            rim_intensity=rim.intensity,
            rim_color=(*rim.color, rim.intensity),
            shadow_view_proj=shadow_matrix.T.flatten(),
            shadow_enabled=1.0 if shadows_active else 0.0,
            shadow_bias=key.shadow_bias,
            shadow_softness=self.shadow_softness,
        )
