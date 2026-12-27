"""SVG-backed text and math objects rendered with Typst through Rust."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from phanimlib.mobject.svg.svg_mobject import (
    RAW_PATH_TO_POINTS,
    SVGMobject,
    get_svg_content_height,
)
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.typst_file_writing import suspend_preview_audio_during_typst_work
from phanimlib.utils.typst_file_writing import typst_to_svg


_REFERENCE_SIZE = 144


def _document(content: str, preamble: str = "") -> str:
    # Auto-sized pages avoid importing a full letter/A4 page into the scene.
    # Keep in step with typst_document_source in crates/phanim-import/src/typst.rs.
    return (
        "#set page(width: auto, height: auto, margin: 0pt)\n"
        f"#set text(size: {_REFERENCE_SIZE}pt, fill: white, font: \"Fira Sans\")\n"
        "#show math.equation: set text(font: \"Fira Math\")\n"
        f"{preamble}\n{content}"
    )


@lru_cache(maxsize=256)
def _typst_layout(content: str, preamble: str = "") -> str:
    """Return the simplified SVG for a Typst document."""
    from phanimlib._engine import import_engine

    return import_engine.typst_document(content, preamble)


@lru_cache(maxsize=1)
def _typst_scale_factor() -> float:
    svg = _typst_layout("0")
    height = get_svg_content_height(svg)
    if height <= 0:
        raise ValueError("Typst produced an SVG with no measurable content height")
    return 1.0 / (_REFERENCE_SIZE * height)


class Typst(SVGMobject):
    """Render Typst markup as a scalable vector mobject.

    ``font_size`` follows the same convention as :class:`Tex`: 144 gives a
    reference glyph height of one Manim unit.
    """

    cache_raw_svg_paths = True
    # Keep imported geometry in Typst's own units; font_size scales it below.
    # This avoids a second SVG parse just to measure its height first.
    height = None

    def __init__(
        self,
        text: str,
        font_size: int = 48,
        typst_preamble: str = "",
        **kwargs,
    ):
        self.typst_string = text
        self.font_size = font_size
        # Applied last, the size of the glyphs being that of font_size until then
        height = kwargs.pop("height", None)
        width = kwargs.pop("width", None)
        with suspend_preview_audio_during_typst_work():
            svg = _typst_layout(text, typst_preamble)
            super().__init__(
                svg_string=svg,
                # None keeps fills written in the Typst document, including
                # `#text(fill: ...)`; an explicit color overrides them all.
                color=kwargs.pop("color", None),
                **kwargs,
            )
            scale_factor = _typst_scale_factor() * font_size
            self.scale(scale_factor)
            # Points scale with the mobject, stroke widths do not. The SVG
            # importer left them in Typst user units, so a fraction bar would
            # keep a slab-thick stroke unless the same conversion is applied.
            self.scale_stroke_widths(scale_factor)
            # Written after the scale, whose side effect multiplies whatever the attribute
            # holds, so that the size reported is the one asked for
            self.font_size = font_size
            if height is not None:
                self.set_height(height)
            if width is not None:
                self.set_width(width)
            self.scale_stroke_widths(self.font_size / font_size)

    def mobjects_from_svg_string(self, svg_string: str) -> list[VMobject]:
        return SVGMobject.mobjects_from_svg_string(
            self, svg_string, vmobject_f32_points=False
        )

    def _handle_scale_side_effects(self, scale_factor):
        self.font_size *= scale_factor
        return self


class MathTypst(Typst):
    """Render Typst math syntax, such as ``sum_(k=1)^n k``."""

    def __init__(self, formula: str, **kwargs):
        self.formula = formula
        super().__init__(f"${formula}$", **kwargs)
