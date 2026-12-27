from __future__ import annotations

import os
import re
from functools import lru_cache

import numpy as np

from phanimlib.renderer.uniform_block import uniform_block_code
from phanimlib.utils.directories import get_shader_dir
from phanimlib.utils.file_ops import find_file

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence
    import numpy as np


"""
Where a shader finds each thing it reads, grouped by how often it changes. These numbers are
the contract between the source generated here and the bind groups the renderer sets: a shader
declares them in the inserts, and what is below is what those agree with.
"""
FRAME_GROUP = 0
MOBJECT_GROUP = 1
RESOURCE_GROUP = 2
# Within the resource group: a mobject's records first, then a sampler and a texture for each
# image its kind names, see texture_binding_code
DATA_BINDING = 0
SAMPLER_BINDING = 1
FIRST_TEXTURE_BINDING = 2


def get_shader_code(
    filename: str,
    data_dtype: np.dtype,
    uniform_dtype: np.dtype,
    texture_names: tuple[str, ...] = (),
    texture_kinds: tuple[str, ...] = (),
    replacements: tuple[tuple[str, str], ...] = (),
) -> str | None:
    """
    Reads a shader from file, filling in what its source depends on about the mobject it will
    be drawing: where the fields of a record sit, what it holds for the whole of itself, and
    which binding each image it named is at.

    Called once per kind of mobject, when its material is built, so nothing here is cached
    beyond the reading of the files themselves.
    """
    code = read_shader_file(filename)
    if code is None:
        return None
    code = (
        code
        .replace("// DATA_LAYOUT", data_layout_code(data_dtype))
        .replace("// MOBJECT_UNIFORMS", uniform_block_code(uniform_dtype))
        .replace("// TEXTURES", texture_binding_code(texture_names, texture_kinds))
    )
    for old, new in replacements:
        code = code.replace(old, new)
    return code


def data_layout_code(dtype: np.dtype) -> str:
    """
    Where each field of a record sits, in floats, for a shader to index by. No shader is handed
    vertex attributes: each reads the records of its buffer itself, as a flat array of floats,
    see inserts/read_data.wgsl.
    """
    from phanimlib._engine.layout import data_layout_code as _layout_code

    return _layout_code(dtype)


def _texture_kinds() -> dict[str, tuple[str, str]]:
    """The texture-kind table, read from the Rust side that owns it."""
    from phanimlib import _phanim

    return {
        name: (wgsl_type, view_dimension)
        for name, wgsl_type, view_dimension in _phanim.texture_kinds()
    }


# What an image is declared as in a shader, and how its view is bound, see
# renderer.texture.TextureSource.kind. Rust owns the table
# (phanim_render::resources::TEXTURE_KINDS) and hands it over, so a new kind is
# added there once.
TEXTURE_KINDS = _texture_kinds()


def _texture_wgsl_type(kind: str) -> str:
    """The WGSL declaration for a kind name, or a clear error when the table has none."""
    try:
        return TEXTURE_KINDS[kind][0]
    except KeyError:
        raise ValueError(
            f"Unknown texture kind {kind!r}, "
            f"expected one of {', '.join(map(repr, TEXTURE_KINDS))}"
        ) from None


def texture_binding_code(
    texture_names: tuple[str, ...], texture_kinds: tuple[str, ...] = (),
) -> str:
    """
    How a shader declares the images its kind of mobject named, and the sampler they share,
    each from the binding it was actually put in and as whatever its kind says: one image, or
    a stack the shader picks from.

    A kind left out is a 2d texture, as it is in the Rust builder.
    """
    if not texture_names:
        return ""
    lines = [f"@group({RESOURCE_GROUP}) @binding({SAMPLER_BINDING}) "
             f"var image_sampler: sampler;"]
    for index, name in enumerate(texture_names):
        kind = texture_kinds[index] if index < len(texture_kinds) else "2d"
        lines.append(
            f"@group({RESOURCE_GROUP}) @binding({FIRST_TEXTURE_BINDING + index}) "
            f"var {name}: {_texture_wgsl_type(kind)};"
        )
    return "\n".join(lines)


@lru_cache()
def read_shader_file(filename: str) -> str | None:
    """The source of one shader, with the files it names by "#INSERT" pasted into it"""
    if not filename:
        return None

    try:
        filepath = find_file(
            filename,
            directories=[get_shader_dir(), "/"],
            extensions=[],
        )
    except IOError:
        return None

    with open(filepath, "r", encoding="utf-8") as f:
        result = f.read()

    # Functions shared between shaders live in files of their own, named by "#INSERT" lines
    insertions = re.findall(r"^#INSERT .*\.wgsl$", result, flags=re.MULTILINE)
    for line in insertions:
        name = line.replace("#INSERT ", "")
        inserted_code = read_shader_file(os.path.join("inserts", name))
        if inserted_code is None:
            raise FileNotFoundError(f"Shader {filename!r} inserts {name!r}, which does not exist")
        result = result.replace(line, inserted_code)
    return result


def _shader_files_signature() -> tuple[tuple[str, int, int], ...]:
    """Path, modification time and size of every WGSL file."""
    from pathlib import Path

    entries = []
    for path in sorted(Path(get_shader_dir()).rglob("*.wgsl")):
        try:
            stat = path.stat()
        except OSError:
            continue
        entries.append((str(path), stat.st_mtime_ns, stat.st_size))
    return tuple(entries)


_shader_files_seen = _shader_files_signature()


def clear_shader_cache_if_changed() -> bool:
    """Drop read_shader_file when a WGSL file changed since the last check.

    Returns whether the cache was cleared.
    """
    global _shader_files_seen
    signature = _shader_files_signature()
    if signature == _shader_files_seen:
        return False
    _shader_files_seen = signature
    read_shader_file.cache_clear()
    return True


def _shader_int_constant(source: str | None, name: str) -> int:
    """The value of a ``const NAME: u32 = N;`` declaration in WGSL source."""
    match = re.search(
        rf"const\s+{re.escape(name)}\s*:\s*(?:u32|i32)\s*=\s*(\d+)\s*[ui]?\s*;",
        source or "",
    )
    if match is None:
        raise RuntimeError(
            f"The shader source does not declare {name}, which Python reads from it"
        )
    return int(match.group(1))


def _shader_float_constant(source: str | None, name: str) -> float:
    """The value of a ``const NAME: f32 = X;`` declaration in WGSL source."""
    match = re.search(rf"const\s+{re.escape(name)}\s*:\s*f32\s*=\s*([\d.]+)\s*;", source or "")
    if match is None:
        raise RuntimeError(
            f"The shader source does not declare {name}, which Python reads from it"
        )
    return float(match.group(1))


# The tone curves of the display pass by name, as the shader numbers them.
TONE_MAPPINGS = {
    name.lower(): int(number)
    for name, number in re.findall(
        r"const\s+TONE_MAPPING_(\w+)\s*:\s*i32\s*=\s*(\d+)\s*;",
        read_shader_file(os.path.join("inserts", "tonemap.wgsl")) or "",
    )
}


def tone_mapping_index(name: str) -> int:
    """The number of a tone curve in the shader."""
    try:
        return TONE_MAPPINGS[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown tone mapping {name!r}, "
            f"expected one of {', '.join(map(repr, TONE_MAPPINGS))}"
        ) from None


_COLOR_SPACE = read_shader_file(os.path.join("inserts", "color_space.wgsl"))
MAX_LIGHT = _shader_float_constant(_COLOR_SPACE, "MAX_LIGHT")
DISPLAY_EXPONENT = _shader_float_constant(_COLOR_SPACE, "DISPLAY_EXPONENT")


def color_function_code(snippet: str) -> str:
    """
    A snippet for the color function, which reads and writes linear light as every snippet
    does. What comes after it lights written colors, so it is converted there and back.
    """
    return "\n".join((
        "color = vec4f(written_to_linear(color.rgb), color.a);",
        snippet,
        "color = vec4f(linear_to_written(color.rgb), color.a);",
    ))


# How many colors a colormap is sampled at, which is the length of the shader array the
# generated snippet declares. The shader declares it, so the two cannot disagree.
COLORMAP_STOPS = _shader_int_constant(
    read_shader_file(os.path.join("inserts", "finalize_color.wgsl")),
    "COLORMAP_STOPS",
)


def get_colormap_code(rgb_list: Sequence[float]) -> str:
    """A list of colors as a shader array literal, for a snippet coloring by a value"""
    colors = list(rgb_list)
    # A shader array holds a fixed number of colors, so any other count is spread over these
    if len(colors) != COLORMAP_STOPS:
        colors = resample_colors(colors, COLORMAP_STOPS)
    text = ", ".join("vec3f({}, {}, {})".format(*rgb) for rgb in colors)
    return f"array<vec3f, {COLORMAP_STOPS}>({text})"


def resample_colors(colors: Sequence, count: int) -> list:
    """The same colors over that many stops, by straight lines between the ones given"""
    colors = list(colors)
    last = len(colors) - 1
    if last <= 0:
        return [colors[0] if colors else (0.0, 0.0, 0.0)] * count
    from phanimlib import _phanim

    array = np.asarray(colors, dtype=np.float64)
    if array.ndim == 2:
        flat = _phanim.color_resample(
            np.ascontiguousarray(array), int(count)
        )
        resampled_array = np.asarray(flat, dtype=np.float64).reshape(
            (int(count), array.shape[1])
        )
        return [tuple(row) for row in resampled_array]
    resampled = []
    for index in range(count):
        position = index * last / (count - 1)
        low = min(int(position), last)
        high = min(low + 1, last)
        weight = position - low
        resampled.append(tuple(
            start + (end - start) * weight
            for start, end in zip(colors[low], colors[high])
        ))
    return resampled
