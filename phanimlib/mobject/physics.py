from __future__ import annotations

import math

import numpy as np

from phanimlib.constants import BLUE, GREY_B, ORIGIN, OUT, RED
from phanimlib.mobject.geometry import Circle
from phanimlib.mobject.mobject import Group
from phanimlib.mobject.svg.text_mobject import Text
from phanimlib.mobject.three_dimensions import Sphere, SurfaceMesh
from phanimlib.mobject.types.vectorized_mobject import VGroup

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable, Optional
    from phanimlib.typing import ManimColor


def _positive_float(name: str, value) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _nonneg_float(name: str, value) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return result


def _nonneg_int(name: str, value) -> int:
    result = int(value)
    if result != value or result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _label_font_size(radius: float, font_size: Optional[float]) -> int:
    if font_size is not None:
        return max(4, int(round(float(font_size))))
    return max(4, int(round(radius * 123)))


def _electron_shells(electrons: int) -> list[int]:
    """Fill shells with the 2, 8, 18, 32 pattern of the Bohr model."""
    capacities = (2, 8, 18, 32)
    shells = []
    remaining = electrons
    index = 0
    while remaining > 0:
        capacity = capacities[min(index, len(capacities) - 1)]
        count = min(remaining, capacity)
        shells.append(count)
        remaining -= count
        index += 1
    return shells


def _nucleus_positions(count: int, nucleon_radius: float) -> np.ndarray:
    """Place nucleons in a compact, deterministic sunflower spiral."""
    if count <= 0:
        return np.zeros((0, 3), dtype=float)
    spacing = 1.15 * nucleon_radius
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    positions = np.zeros((count, 3), dtype=float)
    for index in range(1, count):
        distance = spacing * math.sqrt(index)
        angle = index * golden_angle
        positions[index, 0] = distance * math.cos(angle)
        positions[index, 1] = distance * math.sin(angle)
    return positions


def _nucleus_positions_3d(count: int, nucleon_radius: float) -> np.ndarray:
    """Pack nucleons into a compact ball, nearest lattice sites first."""
    if count <= 0:
        return np.zeros((0, 3), dtype=float)
    spacing = 1.15 * nucleon_radius
    limit = int(math.ceil(count ** (1.0 / 3.0)))
    sites = sorted(
        (x * x + y * y + z * z, x, y, z)
        for x in range(-limit, limit + 1)
        for y in range(-limit, limit + 1)
        for z in range(-limit, limit + 1)
    )
    positions = np.array(
        [(x, y, z) for _, x, y, z in sites[:count]], dtype=float,
    )
    return positions * spacing


def _sphere_points(count: int, radius: float) -> np.ndarray:
    """Spread ``count`` points evenly over a sphere with a sunflower spiral."""
    if count <= 0:
        return np.zeros((0, 3), dtype=float)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    indices = np.arange(count, dtype=float)
    z = 1.0 - 2.0 * (indices + 0.5) / count
    ring = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    angles = indices * golden_angle
    return radius * np.stack(
        [ring * np.cos(angles), ring * np.sin(angles), z], axis=1,
    )


def _orbital_electrons(count: int, radius: float, shell_index: int) -> np.ndarray:
    """Electron positions on one shell, turned a little per shell."""
    points = _sphere_points(count, radius)
    if count:
        angle = shell_index * math.pi * (3.0 - math.sqrt(5.0))
        cos, sin = math.cos(angle), math.sin(angle)
        rotation = np.array([
            [cos, -sin, 0.0],
            [sin, cos, 0.0],
            [0.0, 0.0, 1.0],
        ])
        points = points @ rotation.T
    return points


def _atom_orbitals(protons: int, orbitals: Optional[Iterable[int]]) -> list[int]:
    if orbitals is None:
        return _electron_shells(protons)
    return [
        _nonneg_int("orbital electron count", count)
        for count in orbitals
    ]


def _resolution_pair(name: str, value) -> tuple[int, int]:
    counts = tuple(_nonneg_int(name, count) for count in value)
    if len(counts) != 2 or min(counts) < 1:
        raise ValueError(f"{name} must be a pair of positive integers")
    return counts


class Particle(VGroup):
    """A colored circle with a centered label.

    Parameters
    ----------
    label
        Text drawn at the center, for example ``"+"`` or ``"-"``. An empty
        string or ``None`` leaves the circle without a label.
    color
        Color of the circle outline, fill and default label.
    radius
        Radius of the circle in frame units.
    font_size
        Label font size. ``None`` picks a size from ``radius``.
    label_color
        Label color. ``None`` uses ``color``.
    fill_opacity
        Opacity of the circle fill.
    stroke_width
        Width of the circle outline.

    The circle is available as ``circle`` and the label mobject as
    ``label_mobject`` (``None`` when the label is empty).
    """

    def __init__(
        self,
        label: Optional[str] = "+",
        color: ManimColor = RED,
        radius: float = 0.26,
        *,
        font_size: Optional[float] = None,
        label_color: Optional[ManimColor] = None,
        fill_opacity: float = 0.35,
        stroke_width: float = 3.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        radius = _positive_float("radius", radius)
        self.label = "" if label is None else str(label)
        self.radius = radius
        self.color = color
        self.circle = Circle(
            radius=radius,
            stroke_color=color,
            stroke_width=stroke_width,
            fill_color=color,
            fill_opacity=fill_opacity,
        )
        self.label_mobject = None
        self.add(self.circle)
        if self.label:
            text = Text(
                self.label,
                font_size=_label_font_size(radius, font_size),
                color=label_color or color,
            )
            text.move_to(ORIGIN)
            self.label_mobject = text
            self.add(text)


class ThreeDParticle(Group):
    """A 3D sphere with a centered label, like `Particle` but in 3D.

    Parameters
    ----------
    label
        Text drawn on the front of the sphere. An empty string or ``None``
        leaves the sphere without a label.
    color
        Sphere color and default label color.
    radius
        Sphere radius in frame units.
    font_size
        Label font size. ``None`` picks a size from ``radius``.
    label_color
        Label color. ``None`` uses ``color``.
    resolution
        Sphere ``(u, v)`` sample counts.

    The sphere is available as ``sphere`` and the label mobject as
    ``label_mobject`` (``None`` when the label is empty).
    """

    def __init__(
        self,
        label: Optional[str] = "+",
        color: ManimColor = RED,
        radius: float = 0.4,
        *,
        font_size: Optional[float] = None,
        label_color: Optional[ManimColor] = None,
        resolution: tuple[int, int] = (32, 32),
        **kwargs,
    ):
        super().__init__(**kwargs)
        radius = _positive_float("radius", radius)
        self.label = "" if label is None else str(label)
        self.radius = radius
        self.color = color
        self.sphere = Sphere(radius=radius, color=color, resolution=resolution)
        self.label_mobject = None
        self.add(self.sphere)
        if self.label:
            text = Text(
                self.label,
                font_size=_label_font_size(radius, font_size),
                color=label_color or color,
            )
            text.move_to(OUT * (radius * 1.02))
            self.label_mobject = text
            self.add(text)


class BohrAtom(VGroup):
    """A Bohr model atom with a nucleus and electron shells.

    Parameters
    ----------
    protons
        Number of protons in the nucleus. Red particles with a ``+`` label.
    neutrons
        Number of neutrons in the nucleus. Grey particles without a label.
    orbitals
        Electron count for each shell, for example ``[2, 1]`` for lithium.
        When ``None``, the protons fill shells with the 2, 8, 18, 32 pattern.
    proton_color, neutron_color, electron_color, shell_color
        Colors of the parts.
    nucleon_radius, electron_radius
        Radii of the nucleon and electron particles.
    shell_radius, shell_spacing
        Radius of the first shell and distance between shell radii.
    shell_stroke_width
        Stroke width of the shell circles.

    Fields: ``protons``, ``neutrons`` and ``orbitals`` keep the values you
    passed in. Subgroups: ``nucleus`` holds the nucleon particles, ``shells``
    holds the shell circles and ``electrons`` holds the electron particles.
    """

    def __init__(
        self,
        protons: int = 1,
        neutrons: int = 0,
        orbitals: Optional[Iterable[int]] = None,
        *,
        proton_color: ManimColor = RED,
        neutron_color: ManimColor = GREY_B,
        electron_color: ManimColor = BLUE,
        shell_color: ManimColor = GREY_B,
        nucleon_radius: float = 0.14,
        electron_radius: float = 0.1,
        shell_radius: float = 0.95,
        shell_spacing: float = 0.55,
        shell_stroke_width: float = 1.5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.protons = _nonneg_int("protons", protons)
        self.neutrons = _nonneg_int("neutrons", neutrons)
        if self.protons + self.neutrons < 1:
            raise ValueError("BohrAtom needs at least one proton or neutron")
        self.orbitals = _atom_orbitals(self.protons, orbitals)
        nucleon_radius = _positive_float("nucleon_radius", nucleon_radius)
        electron_radius = _positive_float("electron_radius", electron_radius)
        shell_radius = _positive_float("shell_radius", shell_radius)
        shell_spacing = _positive_float("shell_spacing", shell_spacing)
        shell_stroke_width = _nonneg_float(
            "shell_stroke_width", shell_stroke_width,
        )

        total_nucleons = self.protons + self.neutrons
        positions = _nucleus_positions(total_nucleons, nucleon_radius)
        self.nucleus = VGroup()
        for index, position in enumerate(positions):
            is_proton = (index * self.protons) % total_nucleons < self.protons
            particle = Particle(
                "+" if is_proton else "",
                color=proton_color if is_proton else neutron_color,
                radius=nucleon_radius,
            )
            particle.move_to(position)
            self.nucleus.add(particle)
        nucleus_extent = (
            float(np.max(np.linalg.norm(positions, axis=1))) + nucleon_radius
            if total_nucleons
            else nucleon_radius
        )

        first_radius = max(
            shell_radius, nucleus_extent + electron_radius + 0.1,
        )
        self.shell_radii = [
            first_radius + index * shell_spacing
            for index in range(len(self.orbitals))
        ]
        self.shells = VGroup()
        self.electrons = VGroup()
        for radius, count in zip(self.shell_radii, self.orbitals):
            self.shells.add(
                Circle(
                    radius=radius,
                    arc_center=ORIGIN,
                    stroke_color=shell_color,
                    stroke_width=shell_stroke_width,
                    fill_opacity=0.0,
                )
            )
            for index in range(count):
                angle = math.pi / 2.0 + math.tau * index / count
                point = radius * np.array([math.cos(angle), math.sin(angle), 0.0])
                electron = Particle(
                    "-", color=electron_color, radius=electron_radius,
                )
                electron.move_to(point)
                self.electrons.add(electron)

        self.add(self.shells, self.nucleus, self.electrons)


class ThreeDAtom(Group):
    """A 3D Bohr model atom with a nucleus and spherical electron shells.

    Parameters
    ----------
    protons
        Number of protons in the nucleus. Red particles with a ``+`` label.
    neutrons
        Number of neutrons in the nucleus. Grey particles without a label.
    orbitals
        Electron count for each shell, for example ``[2, 1]`` for lithium.
        When ``None``, the protons fill shells with the 2, 8, 18, 32 pattern.
    proton_color, neutron_color, electron_color, shell_color
        Colors of the parts.
    nucleon_radius, electron_radius
        Radii of the nucleon and electron spheres.
    shell_radius, shell_spacing
        Radius of the first shell and distance between shell radii.
    shell_stroke_width
        Stroke width of the shell wireframes.
    particle_resolution
        Sphere ``(u, v)`` sample counts for the nucleons and electrons.
    shell_resolution
        Meridians and latitudes drawn on each shell wireframe.

    Fields: ``protons``, ``neutrons`` and ``orbitals`` keep the values you
    passed in. Subgroups: ``nucleus`` holds the nucleon particles, ``shells``
    holds the shell wireframes and ``electrons`` holds the electron particles.
    """

    def __init__(
        self,
        protons: int = 1,
        neutrons: int = 0,
        orbitals: Optional[Iterable[int]] = None,
        *,
        proton_color: ManimColor = RED,
        neutron_color: ManimColor = GREY_B,
        electron_color: ManimColor = BLUE,
        shell_color: ManimColor = GREY_B,
        nucleon_radius: float = 0.14,
        electron_radius: float = 0.1,
        shell_radius: float = 0.95,
        shell_spacing: float = 0.55,
        shell_stroke_width: float = 1.5,
        particle_resolution: tuple[int, int] = (16, 16),
        shell_resolution: tuple[int, int] = (8, 5),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.protons = _nonneg_int("protons", protons)
        self.neutrons = _nonneg_int("neutrons", neutrons)
        if self.protons + self.neutrons < 1:
            raise ValueError("ThreeDAtom needs at least one proton or neutron")
        self.orbitals = _atom_orbitals(self.protons, orbitals)
        nucleon_radius = _positive_float("nucleon_radius", nucleon_radius)
        electron_radius = _positive_float("electron_radius", electron_radius)
        shell_radius = _positive_float("shell_radius", shell_radius)
        shell_spacing = _positive_float("shell_spacing", shell_spacing)
        shell_stroke_width = _nonneg_float(
            "shell_stroke_width", shell_stroke_width,
        )
        particle_resolution = _resolution_pair(
            "particle_resolution", particle_resolution,
        )
        shell_resolution = _resolution_pair(
            "shell_resolution", shell_resolution,
        )

        total_nucleons = self.protons + self.neutrons
        positions = _nucleus_positions_3d(total_nucleons, nucleon_radius)
        self.nucleus = Group()
        for index, position in enumerate(positions):
            is_proton = (index * self.protons) % total_nucleons < self.protons
            particle = ThreeDParticle(
                "+" if is_proton else "",
                color=proton_color if is_proton else neutron_color,
                radius=nucleon_radius,
                resolution=particle_resolution,
                depth_test=True,
            )
            particle.move_to(position)
            self.nucleus.add(particle)
        nucleus_extent = (
            float(np.max(np.linalg.norm(positions, axis=1))) + nucleon_radius
            if total_nucleons
            else nucleon_radius
        )

        first_radius = max(
            shell_radius, nucleus_extent + electron_radius + 0.1,
        )
        self.shell_radii = [
            first_radius + index * shell_spacing
            for index in range(len(self.orbitals))
        ]
        self.shells = VGroup()
        self.electrons = Group()
        for shell_index, (radius, count) in enumerate(
            zip(self.shell_radii, self.orbitals)
        ):
            sphere = Sphere(
                radius=radius,
                resolution=(
                    2 * shell_resolution[0] - 1,
                    2 * shell_resolution[1] - 1,
                ),
            )
            self.shells.add(
                SurfaceMesh(
                    sphere,
                    resolution=shell_resolution,
                    stroke_color=shell_color,
                    stroke_width=shell_stroke_width,
                )
            )
            for point in _orbital_electrons(count, radius, shell_index):
                electron = ThreeDParticle(
                    "-",
                    color=electron_color,
                    radius=electron_radius,
                    resolution=particle_resolution,
                    depth_test=True,
                )
                electron.move_to(point)
                self.electrons.add(electron)

        self.add(self.shells, self.nucleus, self.electrons)

