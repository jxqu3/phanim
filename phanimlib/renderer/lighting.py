"""Small point-light descriptions used by the built-in surface lighting."""

from __future__ import annotations

import numpy as np

from phanimlib.constants import WHITE
from phanimlib.utils.color import color_to_rgb


class Light:
    """A point light with an RGB color and a non-negative intensity.

    Positions are in scene coordinates. The built-in renderer currently treats
    lights as having no distance falloff, so intensity remains predictable as a
    scene is scaled.

    The shadow fields describe the key light's shadow map when
    ``Camera.enable_shadows()`` is on. ``shadow_angle`` is the half-angle of the
    light's cone in degrees (default 60, so a 120 degree cone), ``shadow_distance``
    is the far plane in scene units, and ``shadow_bias`` is extra compare bias in
    shadow-map depth units (0 to 1, default 0). Only the key light casts raster
    shadows. ``radius`` is the light's radius in scene units for ray-traced
    soft shadows; 0 is a hard point light.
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
        radius: float = 0.0,
    ):
        self.position = np.asarray(position, dtype=float).reshape(3).copy()
        self.color = self._color_array(color)
        self.intensity = float(intensity)
        self.shadow = bool(shadow)
        self.shadow_angle = float(shadow_angle)
        self.shadow_distance = float(shadow_distance)
        self.shadow_bias = float(shadow_bias)
        self.shadow_target = np.asarray(shadow_target, dtype=float).reshape(3).copy()
        self.radius = float(radius)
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
        if not np.isfinite(self.radius) or self.radius < 0:
            raise ValueError("Light radius must be a finite, non-negative value")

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

    def set_radius(self, radius: float) -> Light:
        self.radius = float(radius)
        self._validate()
        return self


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
    up_hint = (
        np.array([0.0, 0.0, 1.0])
        if abs(forward[2]) < 0.99
        else np.array([0.0, 1.0, 0.0])
    )
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    far = float(distance)
    # A small near plane relative to the far plane, so a light close to a
    # surface does not clip that surface out of the shadow map. The map is
    # float32 depth, so the precision is still enough.
    near = max(1e-5, far * 1e-4)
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
