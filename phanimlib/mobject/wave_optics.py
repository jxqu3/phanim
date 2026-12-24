"""
Illustrative wave-optics patterns: slit diffraction, the Airy disk and interfering point
sources. They are textbook analytic formulas drawn by ``wave_optics.wgsl``, not a wave
simulation, and have nothing to do with the ray tracer.
"""

from __future__ import annotations

import numpy as np

from phanimlib.constants import BLUE_C, DL, DR, TAU, UL, UR
from phanimlib.mobject.mobject import Mobject
from phanimlib.renderer.shader_source import _shader_int_constant
from phanimlib.renderer.shader_source import read_shader_file
from phanimlib.renderer.uniform_block import COMMON_UNIFORMS
from phanimlib.renderer.uniform_block import uniform_block_dtype
from phanimlib.utils.color import color_to_rgb

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable, Sequence
    from phanimlib.typing import ManimColor, Self


__all__ = ["WaveOpticsPattern", "SlitPattern", "AiryPattern", "WaveSources"]

MAX_SOURCES = _shader_int_constant(
    read_shader_file("wave_optics.wgsl"), "WAVE_MAX_SOURCES"
)


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not (value > 0 and np.isfinite(value)):
        raise ValueError(f"{name} must be a positive number, got {value}")
    return value


class WaveOpticsPattern(Mobject):
    """
    A rectangle whose shader draws an illustrative wave-optics pattern, as an unlit picture.
    Use ``SlitPattern``, ``AiryPattern`` or ``WaveSources``.

    ``width`` and ``height`` are its size in the scene, ``brightness`` scales the intensity
    (above 1 brings out faint outer fringes) and ``color`` replaces the color of the
    wavelength. It can be moved, turned, stretched and fixed in frame like any mobject.
    """
    shader_file: str = "wave_optics.wgsl"
    data_dtype: np.dtype = np.dtype([('point', np.float32, (3,))])
    verts_per_record: int = 6
    vertices: int = 6
    uniform_dtype: np.dtype = uniform_block_dtype(
        *COMMON_UNIFORMS,
        ("mode", 1),
        ("wavelength", 1),
        ("opacity", 1),
        ("brightness", 1),
        ("color", 4),
        ("slit_width", 1),
        ("separation", 1),
        ("n_slits", 1),
        ("distance", 1),
        ("field_width", 1),
        ("aperture", 1),
        ("phase", 1),
        ("n_sources", 1),
        ("intensity_display", 1),
        ("sources", 4, MAX_SOURCES),
    )
    # Which pattern the shader draws
    mode: int = 0

    def __init__(
        self,
        wavelength: float,
        field_width: float,
        width: float,
        height: float,
        brightness: float = 1.0,
        color: ManimColor | None = None,
        opacity: float = 1.0,
        **kwargs
    ):
        self.initial_size = (_positive("width", width), _positive("height", height))
        super().__init__(**kwargs)
        self.set_uniform(
            mode=float(self.mode),
            field_width=_positive("field_width", field_width),
        )
        self.set_wavelength(wavelength)
        self.set_brightness(brightness)
        self.set_opacity(opacity)
        self.set_color(color)

    def init_data(self) -> None:
        super().init_data(length=4)
        self.data["point"] = [UL, DL, UR, DR]

    def init_points(self) -> None:
        width, height = self.initial_size
        self.set_width(width, stretch=True)
        self.set_height(height, stretch=True)

    def init_colors(self) -> None:
        # The color follows the wavelength unless one is asked for, see set_color
        pass

    def set_wavelength(self, wavelength: float) -> Self:
        self.set_uniform(wavelength=_positive("wavelength", wavelength))
        return self

    def set_brightness(self, brightness: float) -> Self:
        self.set_uniform(brightness=_positive("brightness", brightness))
        return self

    def set_color(self, color: ManimColor | None, opacity=None, recurse=True) -> Self:
        """Draws the pattern in this color; ``None`` leaves the wavelength's own"""
        if color is not None:
            self.set_uniform(color=[*color_to_rgb(color), 1.0])
        if opacity is not None:
            self.set_opacity(opacity)
        return self

    def set_opacity(self, opacity: float, recurse: bool = True) -> Self:
        self.set_uniform(opacity=opacity)
        return self


class SlitPattern(WaveOpticsPattern):
    """
    The far-field (Fraunhofer) intensity behind ``n_slits`` long slits, as seen on a screen:
    the single-slit envelope times the N-slit interference factor. Illustrative only.

    ``wavelength`` is in nanometres, ``slit_width`` and ``separation`` (center to center)
    in micrometres, ``distance`` to the screen and ``screen_width`` in metres.
    ``screen_width`` is what the rectangle's width stands for, whatever its size in the scene.
    """
    mode: int = 0

    def __init__(
        self,
        wavelength: float = 550.0,
        slit_width: float = 20.0,
        separation: float = 100.0,
        n_slits: int = 2,
        distance: float = 1.0,
        screen_width: float = 0.1,
        width: float = 8.0,
        height: float = 2.0,
        **kwargs
    ):
        super().__init__(wavelength, screen_width, width, height, **kwargs)
        if int(n_slits) != n_slits or n_slits < 1:
            raise ValueError(f"n_slits must be a whole number of at least 1, got {n_slits}")
        self.set_uniform(n_slits=float(n_slits))
        self.set_slit_width(slit_width)
        self.set_separation(separation)
        self.set_distance(distance)

    def set_slit_width(self, slit_width: float) -> Self:
        self.set_uniform(slit_width=_positive("slit_width", slit_width))
        return self

    def set_separation(self, separation: float) -> Self:
        self.set_uniform(separation=_positive("separation", separation))
        return self

    def set_distance(self, distance: float) -> Self:
        self.set_uniform(distance=_positive("distance", distance))
        return self


class AiryPattern(WaveOpticsPattern):
    """
    The far-field intensity behind a circular aperture, ``(2 J1(x) / x)^2``. Illustrative only.

    ``wavelength`` is in nanometres, the ``aperture`` diameter in micrometres, ``distance``
    and ``screen_width`` in metres.
    """
    mode: int = 1

    def __init__(
        self,
        wavelength: float = 550.0,
        aperture: float = 100.0,
        distance: float = 1.0,
        screen_width: float = 0.05,
        width: float = 4.0,
        height: float = 4.0,
        **kwargs
    ):
        super().__init__(wavelength, screen_width, width, height, **kwargs)
        self.set_aperture(aperture)
        self.set_distance(distance)

    def set_aperture(self, aperture: float) -> Self:
        self.set_uniform(aperture=_positive("aperture", aperture))
        return self

    def set_distance(self, distance: float) -> Self:
        self.set_uniform(distance=_positive("distance", distance))
        return self


class WaveSources(WaveOpticsPattern):
    """
    A top view of up to 16 coherent point sources, summed with ``cos(k r - phase) / sqrt(r)``.
    Illustrative only: no barriers, reflections or solved wave equation.

    Each source is ``(x, y)``, ``(x, y, amplitude)`` or ``(x, y, amplitude, phase)``, measured
    from the center. Positions and ``wavelength`` are in scene units of the rectangle as first
    made; scaling it later scales the picture. ``display`` is ``"field"`` for the moving wave
    or ``"intensity"`` for its time average.
    """
    mode: int = 2

    def __init__(
        self,
        sources: Sequence[Iterable[float]] = ((-1.0, 0.0), (1.0, 0.0)),
        wavelength: float = 0.5,
        display: str = "field",
        width: float = 8.0,
        height: float = 4.5,
        color: ManimColor = BLUE_C,
        **kwargs
    ):
        super().__init__(wavelength, width, width, height, color=color, **kwargs)
        self.set_sources(sources)
        self.set_display(display)

    def set_sources(self, sources: Sequence[Iterable[float]]) -> Self:
        rows = [list(map(float, source)) for source in sources]
        if not 1 <= len(rows) <= MAX_SOURCES:
            raise ValueError(f"Give between 1 and {MAX_SOURCES} sources, got {len(rows)}")
        held = np.zeros((MAX_SOURCES, 4))
        held[:, 2] = 1.0
        for row, source in zip(held, rows):
            if not 2 <= len(source) <= 4:
                raise ValueError("A source is (x, y[, amplitude[, phase]])")
            row[:len(source)] = source
        self.set_uniform(sources=held, n_sources=float(len(rows)))
        return self

    def set_display(self, display: str) -> Self:
        if display not in ("field", "intensity"):
            raise ValueError(f'display must be "field" or "intensity", got {display!r}')
        self.set_uniform(intensity_display=float(display == "intensity"))
        return self

    def set_phase(self, phase: float) -> Self:
        """The sources' common phase in radians; increasing it moves the wavefronts outward"""
        self.set_uniform(phase=float(phase))
        return self

    def get_phase(self) -> float:
        return float(self.uniforms["phase"])

    def start_oscillating(self, frequency: float = 1.0) -> Self:
        """
        Moves the wavefronts at ``frequency`` periods a second until ``clear_updaters()``.
        """
        def oscillate(mob, dt):
            mob.set_phase((mob.get_phase() + TAU * frequency * dt) % TAU)

        self.add_updater(oscillate)
        return self
