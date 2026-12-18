"""Phase 2E Typst, LaTeX and SVG import wrappers.

Wrappers return ``None`` when the import subsystem is not on Rust, so the
existing Python paths stay selectable with ``PHANIM_ENGINE=python``.
"""

from __future__ import annotations

import numpy as np


def enabled() -> bool:
    from phanimlib import _engine

    return (
        _engine.subsystem_engine("import") == "rust"
        and _engine.extension_available()
    )


def _core():
    if not enabled():
        return None
    try:
        from phanimlib import _phanim
    except ImportError:
        return None
    return _phanim


def typst_svg(source: str):
    core = _core()
    if core is None:
        return None
    return core.import_typst_svg(source)


def typst_document(content: str, preamble: str = ""):
    core = _core()
    if core is None:
        return None
    return core.import_typst_document(content, preamble)


def typst_records(content: str, preamble: str = ""):
    core = _core()
    if core is None:
        return None
    return _convert_records(core.import_typst_records(content, preamble))


def _convert_records(raw_records):
    records = []
    for (
        kind,
        points_flat,
        params_flat,
        transform,
        fill,
        fill_opacity,
        stroke,
        stroke_opacity,
        stroke_width,
    ) in raw_records:
        points = np.asarray(points_flat, dtype=np.float64)
        if kind == "path":
            points = points.reshape((-1, 3))
        else:
            points = None
        params = np.asarray(params_flat, dtype=np.float64)
        records.append({
            "kind": kind,
            "points": points,
            "params": params,
            "transform": tuple(float(value) for value in transform),
            "fill": fill,
            "fill_opacity": float(fill_opacity),
            "stroke": stroke,
            "stroke_opacity": float(stroke_opacity),
            "stroke_width": float(stroke_width),
        })
    return records


def svg_records(
    svg_text: str,
    simple_cubic_approx: bool = False,
    vmobject_f32_points: bool = True,
):
    core = _core()
    if core is None:
        return None
    return _convert_records(
        core.import_svg_records(svg_text, simple_cubic_approx, vmobject_f32_points)
    )


def svg_content_height(svg_text: str):
    core = _core()
    if core is None:
        return None
    return float(core.import_svg_content_height(svg_text))


def simplify_typst_svg(svg_text: str):
    core = _core()
    if core is None:
        return None
    return core.import_simplify_typst_svg(svg_text)


def raw_path_points(path_d: str):
    core = _core()
    if core is None:
        return None
    flat = core.import_raw_path_points(path_d)
    if flat is None:
        return None
    return np.asarray(flat, dtype=np.float64).reshape((-1, 3))


def raw_path_cache_size():
    core = _core()
    return None if core is None else int(core.import_raw_path_cache_size())


def clear_raw_path_cache():
    core = _core()
    if core is not None:
        core.import_clear_raw_path_cache()


def tex_template(yaml_text: str, template_name: str):
    core = _core()
    if core is None:
        return None
    return core.import_tex_template(yaml_text, template_name)


def latex_to_svg(full_tex: str, compiler: str, cache_dir: str):
    core = _core()
    if core is None:
        return None
    return core.import_latex_to_svg(full_tex, compiler, cache_dir)


def clear_typst_cache():
    core = _core()
    if core is not None:
        core.import_typst_clear_cache()


__all__ = [
    "clear_raw_path_cache",
    "clear_typst_cache",
    "enabled",
    "latex_to_svg",
    "raw_path_cache_size",
    "raw_path_points",
    "simplify_typst_svg",
    "svg_content_height",
    "svg_records",
    "tex_template",
    "typst_document",
    "typst_records",
    "typst_svg",
]
