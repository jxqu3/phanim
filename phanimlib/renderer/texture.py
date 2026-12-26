"""Texture source descriptors for the Rust renderer."""

from __future__ import annotations

from itertools import count

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


# How an image is read between its pixels.
FILTER_MODES = {
    "linear": "linear",
    "nearest": "nearest",
}


def check_texture_filter(texture_filter: str) -> str:
    """Return the filter back when it is valid, otherwise raise."""
    if texture_filter not in FILTER_MODES:
        raise ValueError(
            f"No such texture filter {texture_filter!r}, "
            f"expected one of {', '.join(map(repr, FILTER_MODES))}"
        )
    return texture_filter


class TextureSource(object):
    """Inert description of where one of a mobject's images comes from."""

    def sharing_key(self) -> Any:
        """Key the texture is shared under, or None to never share it."""
        raise NotImplementedError

    def kind(self) -> str:
        """How the image is declared and bound, one of shader_source.TEXTURE_KINDS."""
        return "2d"

    def copy(self) -> TextureSource:
        """The source a copy of the holding mobject reads from."""
        return self


class ImageFile(TextureSource):
    """An image file, shared by every mobject naming that path."""

    def __init__(self, path: str):
        self.path = str(path)

    def sharing_key(self) -> str:
        return self.path

    def holds_light(self) -> bool:
        """Whether the pixels are linear light of any brightness rather than colors."""
        return self.path.lower().endswith(".hdr")

    def kind(self) -> str:
        return "2d-light" if self.holds_light() else "2d"


# Versions of pixels which are not shared. No two get the same one, except for a copy, so a
# recorded frame and the live mobject can be drawn in turn.
_versions = count(1)


class LayeredPixels(TextureSource):
    """Pixels as a stack of layers, one picked per draw by the shader."""

    def __init__(self, layers: np.ndarray, key: Any = None):
        self.layers = layers
        self.key = key
        self.version = 0 if key is not None else next(_versions)

    def set_layers(self, layers: np.ndarray) -> None:
        self.layers = layers
        self.version = self.version + 1 if self.key is not None else next(_versions)

    def sharing_key(self) -> Any:
        return self.key

    def kind(self) -> str:
        return "2d-array"

    def copy(self) -> LayeredPixels:
        if self.key is not None:
            return self
        result = LayeredPixels(self.layers)
        result.version = self.version
        return result
