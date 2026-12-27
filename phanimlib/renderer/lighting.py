"""Small point-light descriptions used by the built-in surface lighting."""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from phanimlib.constants import WHITE
from phanimlib.utils.color import color_to_rgb
from phanimlib.utils.space_ops import cross


class Light:
    """A point light with an RGB color and a non-negative intensity.

    Positions are in scene coordinates. The built-in renderer currently treats
    lights as having no distance falloff, so intensity remains predictable as a
    scene is scaled.

    The shadow fields describe the light's shadow map when
    ``Camera.enable_shadows()`` is on. ``shadow_angle`` is the half-angle of the
    light's cone in degrees (default 60, so a 120 degree cone), ``shadow_distance``
    is the far plane in scene units, and ``shadow_bias`` is extra compare bias in
    shadow-map depth units (0 to 1, default 0). While ``shadow_angle`` and
    ``shadow_target`` have their default values, the cone is narrowed to what casts
    shadows. ``radius`` is the light's radius in scene units, which makes shadows
    soft; 0 is a hard point light. None, the default, is automatic: a small light, or
    a hard one while ``Camera.set_pbr_quality`` is ``"off"``.
    """

    def __init__(
        self,
        position,
        color=WHITE,
        intensity: float = 1.0,
        shadow: bool = True,
        shadow_angle: float = 60.0,
        shadow_distance: float = 100.0,
        shadow_bias: float = 0.0,
        shadow_target=(0.0, 0.0, 0.0),
        radius: float | None = None,
    ):
        self.position = np.asarray(position, dtype=float).reshape(3).copy()
        self.color = self._color_array(color)
        self.intensity = float(intensity)
        self.shadow = bool(shadow)
        self.shadow_angle = float(shadow_angle)
        self.shadow_distance = float(shadow_distance)
        self.shadow_bias = float(shadow_bias)
        self.shadow_target = np.asarray(shadow_target, dtype=float).reshape(3).copy()
        self.radius = None if radius is None else float(radius)
        self._validate()

    def _validate(self) -> None:
        if not np.all(np.isfinite(self.position)):
            raise ValueError("Light position must contain finite values")
        if not np.all(np.isfinite(self.color)) or np.any(self.color < 0):
            raise ValueError("Light color must contain finite, non-negative RGB values")
        if not np.isfinite(self.intensity) or self.intensity < 0:
            raise ValueError("Light intensity must be a finite, non-negative value")
        if not np.isfinite(self.shadow_angle) or not 0 < self.shadow_angle < 90:
            raise ValueError("Light shadow_angle must be between 0 and 90 degrees")
        if not np.isfinite(self.shadow_distance) or self.shadow_distance <= 0:
            raise ValueError("Light shadow_distance must be a positive finite value")
        if not np.isfinite(self.shadow_bias):
            raise ValueError("Light shadow_bias must be finite")
        if not np.all(np.isfinite(self.shadow_target)):
            raise ValueError("Light shadow_target must contain finite values")
        if self.radius is not None and (not np.isfinite(self.radius) or self.radius < 0):
            raise ValueError("Light radius must be None or a finite, non-negative value")

    @staticmethod
    def _color_array(color) -> np.ndarray:
        if isinstance(color, (tuple, list, np.ndarray)):
            return np.asarray(color, dtype=float).reshape(3).copy()
        return np.asarray(color_to_rgb(color), dtype=float).reshape(3).copy()

    def set_position(self, position) -> Light:
        self.position = np.asarray(position, dtype=float).reshape(3).copy()
        self._validate()
        return self

    def set_color(self, color) -> Light:
        self.color = self._color_array(color)
        self._validate()
        return self

    def set_intensity(self, intensity: float) -> Light:
        self.intensity = float(intensity)
        self._validate()
        return self

    def set_radius(self, radius: float | None) -> Light:
        self.radius = None if radius is None else float(radius)
        self._validate()
        return self


# The cone of a light which was given none
_DEFAULT_ANGLE = 60.0
_DEFAULT_TARGET = (0.0, 0.0, 0.0)
# Each step of a fitted cone is narrower by this, down to about half a degree
_CONE_STEP = 2.0 ** -0.5
_CONE_STEPS = 16


def _light_axes(forward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which way is right and up in the shadow map of a light that looks along forward."""
    up_hint = (
        np.array([0.0, 0.0, 1.0])
        if abs(forward[2]) < 0.99
        else np.array([0.0, 1.0, 0.0])
    )
    right = cross(forward, up_hint)
    right /= np.linalg.norm(right)
    return right, cross(right, forward)


def _fitted_shadow_cone(light: Light, position, corners: np.ndarray):
    """
    The target and half-angle of a light's shadow map: its own if it was given any, or else
    the narrowest cone around the corners of what casts shadows. Direction and angle move in
    steps, or the edges of shadows would crawl whenever a caster moves.
    """
    own = (light.shadow_target, light.shadow_angle)
    if (
        len(corners) == 0
        or light.shadow_angle != _DEFAULT_ANGLE
        or tuple(light.shadow_target) != _DEFAULT_TARGET
    ):
        return own
    eye = np.asarray(position, dtype=float).reshape(3)
    corners = np.asarray(corners, dtype=float)
    fitted = _narrowest_cone(eye.tobytes(), corners.tobytes())
    return own if fitted is None else fitted


# Room for the three lights of a few cameras. While nothing moves, no cone is fitted again.
@lru_cache(maxsize=16)
def _narrowest_cone(eye_bytes: bytes, corner_bytes: bytes):
    """The fitted target and half-angle, or None if no cone fits. Keyed on the values."""
    eye = np.frombuffer(eye_bytes)
    corners = np.frombuffer(corner_bytes).reshape(-1, 3)
    middle = (corners.min(axis=0) + corners.max(axis=0)) / 2 - eye
    distance = float(np.linalg.norm(middle))
    if distance < 1e-9:
        return None
    rays = corners - eye
    fitted = None
    tangent = np.tan(np.radians(_DEFAULT_ANGLE))
    for _ in range(_CONE_STEPS):
        step = tangent / 4
        aim = np.round(middle / distance / step) * step
        length = float(np.linalg.norm(aim))
        if length > 1e-9:
            aim /= length
            depths = rays @ aim
            sides = np.abs(rays @ np.array(_light_axes(aim)).T).max(axis=1)
            if np.any(depths <= 0) or np.any(sides > 0.98 * tangent * depths):
                # A narrower cone fits no better, unless its direction was rounded badly
                if fitted is not None:
                    break
            else:
                target = eye + aim * distance
                # Shared by every caller
                target.flags.writeable = False
                fitted = (target, float(np.degrees(np.arctan(tangent))))
        tangent *= _CONE_STEP
    return fitted


def _near_plane(far: float) -> float:
    # A small near plane relative to the far plane, so a light close to a
    # surface does not clip that surface out of the shadow map. The map is
    # float32 depth, so the precision is still enough.
    return max(1e-5, far * 1e-4)


def shadow_view_projection(
    position,
    target=(0.0, 0.0, 0.0),
    angle_degrees: float = 60.0,
    distance: float = 100.0,
) -> np.ndarray:
    """A light's view-projection matrix, acting on column vectors.

    The light looks from ``position`` toward ``target`` inside a square cone
    with the given half-angle, with clip depth in the [0, 1] range wgpu uses.
    """
    eye = np.asarray(position, dtype=float).reshape(3)
    aim = np.asarray(target, dtype=float).reshape(3)
    forward = aim - eye
    length = float(np.linalg.norm(forward))
    if length < 1e-12:
        forward = np.array([0.0, 0.0, -1.0])
    else:
        forward = forward / length
    right, up = _light_axes(forward)

    far = float(distance)
    near = _near_plane(far)
    focal = 1.0 / np.tan(np.radians(angle_degrees))
    matrix = np.zeros((4, 4), dtype=float)
    matrix[0, :3] = focal * right
    matrix[0, 3] = -focal * float(np.dot(right, eye))
    matrix[1, :3] = focal * up
    matrix[1, 3] = -focal * float(np.dot(up, eye))
    scale = far / (far - near)
    matrix[2, :3] = scale * forward
    matrix[2, 3] = -scale * float(np.dot(forward, eye)) - near * far / (far - near)
    matrix[3, :3] = forward
    matrix[3, 3] = -float(np.dot(forward, eye))
    return matrix


class _ShadowView(NamedTuple):
    """What the shadow map of one light is drawn and read with, see pbr_shadow."""

    matrix: np.ndarray
    # The tangent of the cone's half-angle, the compare bias, the light's radius, and the
    # most taps to filter soft shadows with
    settings: tuple[float, float, float, float]
    # How the depth in the map follows from the distance along the light's axis:
    # the first of these minus the second divided by the distance
    depth: tuple[float, float, float, float]

    @property
    def soft(self) -> bool:
        return self.settings[2] > 0


def _shadow_view(
    light: Light,
    position,
    corners: np.ndarray,
    automatic_radius: float = 0.0,
    taps: int = 128,
) -> _ShadowView:
    """
    The shadow map of a light at a position, given the corners of what casts shadows.
    A light that was given no radius has automatic_radius times the distance to its target.
    """
    target, angle = _fitted_shadow_cone(light, position, corners)
    far = light.shadow_distance
    near = _near_plane(far)
    matrix = shadow_view_projection(position, target, angle, far)
    radius = light.radius
    if radius is None:
        radius = automatic_radius * float(np.linalg.norm(np.subtract(target, position)))
    return _ShadowView(
        matrix,
        (np.tan(np.radians(angle)), light.shadow_bias, radius, float(taps)),
        (far / (far - near), near * far / (far - near), 0.0, 0.0),
    )
