"""Helpers for compiling Typst source to SVG through the Rust importer."""

from __future__ import annotations

from functools import lru_cache
from contextlib import contextmanager


@contextmanager
def suspend_preview_audio_during_typst_work():
    """Keep the preview soundtrack from underrunning during SVG generation."""
    from phanimlib.config import manim_config

    scene = getattr(manim_config.run, "current_scene", None)
    timeline = getattr(scene, "timeline", None)
    suspend = getattr(timeline, "suspend_audio", None)
    suspended = bool(suspend()) if callable(suspend) else False
    try:
        yield
    finally:
        if suspended:
            timeline.resume_audio()


@lru_cache(maxsize=1)
def warm_typst_compiler() -> None:
    """Warm Typst's font/compiler state through a small document compile."""
    from phanimlib._engine import import_engine

    try:
        import_engine.typst_document("0", "")
    except Exception:
        return None


@lru_cache(maxsize=256)
def typst_to_svg(source: str) -> str:
    """Compile an in-memory Typst document and return its SVG source."""
    from phanimlib._engine import import_engine

    return import_engine.typst_svg(source)


def simplify_typst_svg(svg: str) -> str:
    """Expand Typst glyph references and remove the auto-sized page background."""
    from phanimlib._engine import import_engine

    return import_engine.simplify_typst_svg(svg)
