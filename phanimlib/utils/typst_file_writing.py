"""Helpers for compiling Typst source to SVG through the Rust importer."""

from __future__ import annotations

from functools import lru_cache
from contextlib import contextmanager
import threading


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


_warm_thread: threading.Thread | None = None
_warm_thread_lock = threading.Lock()


def _warm_typst_compiler() -> None:
    """Compile a tiny document so Typst's fonts and compiler are initialized."""
    from phanimlib._engine import import_engine

    try:
        import_engine.typst_document("0", "")
    except Exception:
        return None


def warm_typst_compiler() -> None:
    """Warm Typst's font/compiler state in the background.

    The first Typst compile initializes the font book and the compiler, so it is
    started once, off the main thread, instead of delaying the first frame. The
    Rust importer releases the GIL while compiling, so the scene keeps building
    meanwhile.
    """
    global _warm_thread
    with _warm_thread_lock:
        if _warm_thread is not None:
            return
        _warm_thread = threading.Thread(
            target=_warm_typst_compiler,
            name="phanim-typst-warm",
            daemon=True,
        )
        _warm_thread.start()


@lru_cache(maxsize=256)
def typst_to_svg(source: str) -> str:
    """Compile an in-memory Typst document and return its SVG source."""
    from phanimlib._engine import import_engine

    return import_engine.typst_svg(source)


def simplify_typst_svg(svg: str) -> str:
    """Expand Typst glyph references and remove the auto-sized page background."""
    from phanimlib._engine import import_engine

    return import_engine.simplify_typst_svg(svg)
