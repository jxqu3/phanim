from __future__ import annotations

import numpy as np

from phanimlib.utils.structured_array import StructuredArray
from phanimlib._engine import layout as _layout

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Callable


"""
A mobject's uniforms travel in one block. Each kind of mobject lays out the block it wants
with uniform_block_dtype, starting with the members every kind has, see Mobject.uniform_dtype,
and the struct its shaders read is generated from that same dtype, see uniform_block_code, so
the two sides cannot disagree.
"""
# How many shader styles one mobject can read the parameters of at once: slot 0 is
# style_params, and the rest are rows of style_params_extra, see ShaderStyle.
STYLE_PARAM_SLOTS = 4
# What every mobject holds, as a name and a number of floats. First in every block, so that
# the inserts reading them work wherever they are used.
COMMON_UNIFORMS = (
    ("is_fixed_in_frame", 1),
    ("shading", 3),
    # The PBR material selector: metallic, roughness, dielectric specular
    # strength and the shading model (0 keeps the legacy lighting path).
    ("pbr_params", 4),
    # Emission color and strength, added after the reflected light.
    ("pbr_emission", 4),
    # Ray-traced options: shadows, AO, reflections and a deterministic seed.
    ("pbr_options", 4),
    # Transmission strength (`x`), index of refraction (`y`), ray-traced
    # reflection sample count (`z`) and Abbe number (`w`, 0 disables
    # spectral dispersion).
    ("pbr_transmission", 4),
    # Ray-traced sample counts: soft shadow samples (`x`), ambient occlusion
    # samples (`y`), spectral band count (`z`) and absorption (`w`).
    ("pbr_rt_samples", 4),
    # Optical material fields: grating spacing (`x`, nanometres), highest
    # grating order (`y`), grating efficiency (`z`) and thin-film thickness
    # (`w`, nanometres).
    ("pbr_optics", 4),
    # Thin-film index of refraction (`x`) and the direction a grating spreads
    # its orders in (`yzw`).
    ("pbr_optics_extra", 4),
    # Whether emission lights other surfaces (`x`), whether the surface casts
    # shadows (`y`) and how many rays it spends on emitted light (`z`). The engine writes
    # whether its mesh is open into `w` while ray tracing.
    ("pbr_light_options", 4),
    ("clip_plane0", 4),
    ("clip_plane1", 4),
    ("clip_plane2", 4),
    ("clip_plane3", 4),
    # Generic four-value block for shader styles on vector paths and surfaces.
    ("style_params", 4),
    # One extra four-value block for each further style on the same mobject.
    ("style_params_extra", 4, STYLE_PARAM_SLOTS - 1),
    # The rows of the 3x4 matrix which places a mesh in the world, the identity
    # for kinds which keep no transform, see utils/transforms.py.
    ("model", 4, 3),
)
# What a block member of each size is called in a shader. A mat4 is in there, being four vec4
# columns and nothing else; a mat3 is not, its columns being padded out to vec4.
BLOCK_MEMBER_TYPES = _layout.BLOCK_MEMBER_TYPES
# A block puts its array elements four floats apart whatever they hold, so anything narrower
# is declared as a vec4f and read from its first components.
ARRAY_ELEMENT_SIZE = 4


def uniform_block_dtype(*members: tuple[str, int] | tuple[str, int, int]) -> np.dtype:
    """
    Lays out members, each given as a name and how many floats it holds, exactly as std140
    does, so a mobject's uniforms can be handed to the gpu as they sit.

    A member given a third number holds that many of itself, e.g. ("colors", 4, 9) for nine
    colors, and is read from python as an array of that many rows.

    The rules reproduced are that a member is aligned to its own size, rounded up to four
    floats for anything wider than two, and that the block as a whole is rounded up likewise.
    What that alignment skips over is declared as a field rather than left as a gap, numpy not
    carrying the contents of a gap over when copying, which would leave whatever the memory
    held to be compared against and sent.
    """
    names: list[str] = []
    formats: list[Any] = []

    def add(name: str, shape: tuple[int, ...]) -> None:
        names.append(name)
        formats.append(np.float32 if shape == (1,) else (np.float32, shape))

    size_so_far = 0
    for name, size, *rest in members:
        count = rest[0] if rest else 1
        if count > 1 and size != ARRAY_ELEMENT_SIZE:
            raise ValueError(
                f"An array in a block holds {ARRAY_ELEMENT_SIZE} floats to an element, so "
                f"{name} cannot hold {count} of {size}"
            )
        if size not in BLOCK_MEMBER_TYPES:
            raise ValueError(f"No room in a block for {name}, of {size} floats")
        skipped = -size_so_far % (size if size <= 2 else 4)
        if skipped:
            add(f"_pad{len(names)}", (skipped,))
        add(name, (size,) if count == 1 else (count, size))
        size_so_far += skipped + count * size
    if -size_so_far % 4:
        add(f"_pad{len(names)}", (-size_so_far % 4,))
    # Left to pack the fields itself, numpy places them back to back, which is where the
    # padding above has been chosen to put them
    return np.dtype({"names": names, "formats": formats})


def uniform_block_code(dtype: np.dtype) -> str:
    """
    A dtype written as the members of a shader struct, which is where a shader gets them,
    leaving nothing for the two sides to disagree about. WGSL lays a struct out as std140 does
    for everything declared here, so the padding uniform_block_dtype inserted is left out and
    the compiler arrives at the same offsets.
    """
    return _layout.uniform_block_code(dtype)


class Uniforms(StructuredArray):
    """
    A mobject's uniforms: one value each for the whole of it, laid out to match the block its
    shaders declare. Reading one gives the value itself rather than the row holding it.
    """

    def __init__(self, dtype: np.dtype):
        super().__init__(dtype, length=1)

    def __getitem__(self, key: str) -> Any:
        return self.array[key][0]

    def apply(self, key: str, func: Callable[[np.ndarray], np.ndarray]) -> None:
        """
        Passes one uniform through a function written for many rows of values, e.g. one
        that moves points, which reading a single value back has to be dressed up as.
        """
        self[key] = func(self[key][np.newaxis])[0]
