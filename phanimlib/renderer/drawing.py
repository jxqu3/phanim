"""Drawing descriptors for the Rust renderer.

Each mobject names a drawing class. The Rust engine reads the class attributes and
descriptor methods below to build its materials, pipelines and display list; there
is no Python GPU implementation anymore.
"""

from __future__ import annotations

from phanimlib.renderer.shader_source import read_shader_file

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from phanimlib.mobject.mobject import Mobject


class Drawing(object):
    """Description of how one kind of mobject is drawn."""

    merges = False
    records_between = 0

    @classmethod
    def draws(cls, mobject: Mobject) -> bool:
        """Whether this mobject has anything to draw."""
        return bool(mobject.shader_file)

    @classmethod
    def key(
        cls,
        mobject: Mobject,
        ray_tracing: bool = False,
        hdr: bool = False,
    ) -> tuple:
        """What two mobjects have to agree about to share one material."""
        return (
            cls,
            mobject.shader_file,
            mobject.data.dtype,
            mobject.uniforms.dtype,
            tuple((name, source.kind()) for name, source in mobject.textures.items()),
            tuple(mobject.shader_code_replacements.items()),
            mobject.verts_per_record,
            mobject.vertices,
            bool(ray_tracing),
            bool(hdr),
        )

    @classmethod
    def module_specs(cls, mobject: Mobject) -> list[tuple[str, str, dict[str, str]]]:
        """Which shader modules this drawing needs."""
        return [("main", mobject.shader_file, mobject.shader_code_replacements)]


class SurfaceDrawing(Drawing):
    """An opaque or sorted triangle surface."""

    @classmethod
    def module_specs(cls, mobject: Mobject) -> list[tuple[str, str, dict[str, str]]]:
        return [
            *super().module_specs(mobject),
            ("shadow", "shadow_surface.wgsl", {}),
            # With the replacements, since these can move vertices and normals
            ("temporal", "temporal_surface.wgsl", mobject.shader_code_replacements),
        ]


class VDrawing(Drawing):
    """A vectorized mobject, drawn with fill, stroke and fill-border passes."""

    merges = True
    records_between = 1
    fill_file = "fill.wgsl"
    stroke_file = "stroke.wgsl"
    border_declaration = "const IS_FILL_BORDER: bool = false;"

    @classmethod
    def draws(cls, mobject: Mobject) -> bool:
        return True

    @classmethod
    def key(
        cls,
        mobject: Mobject,
        ray_tracing: bool = False,
        hdr: bool = False,
    ) -> tuple:
        return (
            *super().key(mobject, ray_tracing, hdr),
            mobject.shader_code_target,
        )

    @classmethod
    def module_specs(cls, mobject: Mobject) -> list[tuple[str, str, dict[str, str]]]:
        source = read_shader_file(cls.stroke_file)
        declaration = cls.border_declaration
        if source is not None and declaration not in source:
            raise ValueError(
                f"The stroke shader no longer declares {declaration!r}, so a fill's border "
                f"would be compiled as an ordinary stroke and vanish"
            )
        border = {declaration: declaration.replace("false", "true")}
        target = mobject.shader_code_target
        replacements = mobject.shader_code_replacements
        nothing: dict[str, str] = {}
        for_fill = replacements if target in (None, "fill") else nothing
        for_stroke = replacements if target in (None, "stroke") else nothing
        return [
            ("fill", cls.fill_file, for_fill),
            ("stroke", cls.stroke_file, for_stroke),
            ("border", cls.stroke_file, {**for_stroke, **border}),
        ]
