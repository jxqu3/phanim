"""What Camera.set_pbr_quality turns on for surfaces without ray tracing."""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np


class PBRQuality(NamedTuple):
    """How much a frame may spend on the light of PBR surfaces."""

    # Pixels along each side of a shadow map, unless enable_shadows was called
    shadow_resolution: int
    # The most taps per pixel for the shadow of a light with a radius
    shadow_taps: int
    # Whether pixels on the edges of soft shadows look for themselves where the prepass is too
    # coarse. All do while a light has no radius.
    sharp_shadows: bool
    # The lines ambient occlusion searches through each texel, and the steps to each side
    ao_slices: int
    ao_steps: int
    # How many voxels light bounces between, along each side of a cube, and how many cubes
    voxels: int
    voxel_cubes: int
    # How often it does
    bounces: int
    # How many cones look for that light, from each texel of the prepass or from every second
    # along both axes
    cones: int
    cone_step: int
    # How many of the strongest lamps light surfaces directly, up to LAMP_MOST in lamps.wgsl,
    # and to how many of them each texel traces a cone for their shadows
    lamps: int
    lamp_cones: int
    # Whether opaque surfaces reflect what is on the screen and what light bounces between. If not,
    # they reflect the sky as far as nothing blocks it.
    reflections: bool
    # How often glass takes a new look at what is behind it. Glass that shares a look with other
    # glass does not show it.
    glass_layers: int


class VoxelCube(NamedTuple):
    low: tuple[float, float, float]
    size: float
    # How far from the center of the grid cones use it, and which share of them
    reach: float
    share: float


class VoxelGrid(NamedTuple):
    """The cubes that light bounces in, from the finest to the widest."""

    cubes: list[VoxelCube]
    center: tuple[float, float, float]
    # The outer share of the reach in which cones leave a cube one by one
    edge: float


# "off" only has shadows if they are turned on by themselves
PBR_QUALITIES = {
    "off": PBRQuality(2048, 128, True, 0, 0, 0, 0, 0, 0, 1, 0, 0, False, 1),
    "low": PBRQuality(1024, 32, False, 1, 4, 64, 2, 1, 2, 2, 0, 0, False, 1),
    "medium": PBRQuality(2048, 64, False, 2, 6, 128, 2, 2, 2, 1, 8, 1, True, 2),
    "high": PBRQuality(2048, 128, True, 3, 6, 128, 3, 3, 2, 1, 16, 1, True, 4),
}

# How large a light without a radius is with any quality but "off", as a share of its distance
# to what it lights. Then shadows are as soft in an atom as in a solar system.
AUTOMATIC_RADIUS = 0.02
# How far away things darken a place by default, as a share of the frame's height
AUTOMATIC_AO_RADIUS = 0.15
# The same in voxels while light bounces between them, which finds what is farther away
AO_VOXELS = 1.0

# The finest voxel cube is this many times as wide as the frame is high, up to a factor of
# 2 ** 0.5, since its size is a power of two
FINEST_CUBE = 2.0
# Cubes move in steps of this share of their size. That is the widest sample of a cone
# (VOXEL_WIDEST_PARTS in voxel_trace.wgsl), so all its samples stay in place in the scene, and
# light does not change where the camera moves.
CUBE_STEPS = 8
# While the frame's height doubles, the widest cube fades in and the finest out, each within
# this share of the way
CUBE_FADE = 0.3
CUBE_EDGE = 0.25
# How many voxels a cube with bounds goes on past them on each side. A wall that lies on a side
# would be outside of it by a rounding error, and cones would leave before they meet all of it.
BOUNDS_MARGIN = 2


def place_voxels(
    center: Sequence[float],
    height: float,
    cube_count: int,
    voxels: int,
    bounds: Sequence[float] | None = None,
) -> VoxelGrid:
    """
    The cubes for a camera frame with this center and height, or the one with the given
    bounds: its center and size. It depends on nothing else, so no frame depends on another.
    voxels is how many there are along each side of a cube.
    """
    if bounds is not None:
        *middle, size = map(float, bounds)
        size *= voxels / (voxels - 2 * BOUNDS_MARGIN)
        low = tuple(value - size / 2 for value in middle)
        return VoxelGrid([VoxelCube(low, size, size / 2, 1.0)], tuple(middle), 0.0)
    octave = math.log2(height * FINEST_CUBE) + 0.5
    # From 0 to 1 while the finest cube has this size
    way = octave - math.floor(octave)
    cubes = []
    for index in range(cube_count):
        size = 2.0 ** (math.floor(octave) + index)
        step = size / CUBE_STEPS
        middle = np.round(np.asarray(center, dtype=float) / step) * step
        share = 1.0
        if index == 0:
            share = min(share, (1.0 - way) / CUBE_FADE)
        if index == cube_count - 1:
            share = min(share, way / CUBE_FADE)
        # What is left of the cube wherever its middle was rounded to
        reach = (size - step) / 2
        cubes.append(VoxelCube(tuple((middle - size / 2).tolist()), size, reach, share))
    return VoxelGrid(cubes, tuple(map(float, center)), CUBE_EDGE)


def automatic_ao_radius(quality: PBRQuality, height: float, bounds=None, *, gi: bool) -> float:
    """How far away things darken a place, for a frame of this height."""
    if not gi:
        return AUTOMATIC_AO_RADIUS * height
    # Not the size of the present voxels, which jumps while zooming
    size = FINEST_CUBE * height if bounds is None else float(bounds[3])
    return AO_VOXELS * size / quality.voxels


def check_pbr_quality(level: str) -> str:
    if level not in PBR_QUALITIES:
        known = ", ".join(repr(name) for name in PBR_QUALITIES)
        raise ValueError(f"Unknown PBR quality {level!r}, choose one of {known}")
    return level
