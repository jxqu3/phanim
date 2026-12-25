"""What Camera.set_pbr_quality turns on for surfaces without ray tracing."""

from __future__ import annotations

from typing import NamedTuple


class PBRQuality(NamedTuple):
    """How much a frame may spend on the light of PBR surfaces."""

    # Pixels along each side of a shadow map, unless enable_shadows was called
    shadow_resolution: int
    # The most taps per pixel for the shadow of a light with a radius
    shadow_taps: int
    # Whether what is worked out on the screen has the size of the frame, or half of it
    full_size: bool
    # The lines ambient occlusion searches through each texel, and the steps to each side
    ao_slices: int
    ao_steps: int


# "off" only has shadows if they are turned on by themselves
PBR_QUALITIES = {
    "off": PBRQuality(2048, 128, False, 0, 0),
    "low": PBRQuality(1024, 32, False, 1, 4),
    "medium": PBRQuality(2048, 64, False, 2, 6),
    "high": PBRQuality(2048, 128, True, 3, 6),
}

# How large a light without a radius is with any quality but "off", as a share of its distance
# to what it lights. Then shadows are as soft in an atom as in a solar system.
AUTOMATIC_RADIUS = 0.02
# How far away things darken a place by default, as a share of the frame's height
AUTOMATIC_AO_RADIUS = 0.15


def check_pbr_quality(level: str) -> str:
    if level not in PBR_QUALITIES:
        known = ", ".join(repr(name) for name in PBR_QUALITIES)
        raise ValueError(f"Unknown PBR quality {level!r}, choose one of {known}")
    return level
