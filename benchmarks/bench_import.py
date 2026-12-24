"""Typst, LaTeX, SVG and glTF import benchmarks (cold and cached)."""

from __future__ import annotations

import shutil
import sys

from common import ROOT, measure, print_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def clear_typst_caches():
    try:
        from phanimlib import _phanim
        from phanimlib.mobject.svg.svg_mobject import (
            RAW_PATH_TO_POINTS,
            SVG_HASH_TO_MOB_MAP,
        )
        from phanimlib.mobject.svg.typst_mobject import _typst_layout, _typst_scale_factor
        from phanimlib.utils.typst_file_writing import typst_to_svg

        typst_to_svg.cache_clear()
        _typst_layout.cache_clear()
        _typst_scale_factor.cache_clear()
        RAW_PATH_TO_POINTS.clear()
        SVG_HASH_TO_MOB_MAP.clear()
        _phanim.import_typst_clear_cache()
        _phanim.import_clear_raw_path_cache()
    except Exception:
        pass


def clear_svg_caches():
    try:
        from phanimlib import _phanim
        from phanimlib.mobject.svg.svg_mobject import (
            PATH_TO_POINTS,
            RAW_PATH_TO_POINTS,
            SVG_HASH_TO_MOB_MAP,
        )

        PATH_TO_POINTS.clear()
        RAW_PATH_TO_POINTS.clear()
        SVG_HASH_TO_MOB_MAP.clear()
        _phanim.import_clear_raw_path_cache()
    except Exception:
        pass


SVG_SAMPLE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<g transform="translate(5 5)">
<path d="M10 80 C 40 10, 65 10, 95 80 S 150 150, 180 80"
 fill="#336699" stroke="#ffffff" stroke-width="2"/>
<circle cx="50" cy="50" r="20" fill="#ff8800"/>
</g></svg>"""


# The cube has two primitives; the helmet is one textured mesh and is not in git
GLTF_SAMPLES = {
    "cube": ROOT / "tests" / "fixtures" / "gltf_cube.glb",
    "helmet": ROOT / "tests" / "assets" / "DamagedHelmet.glb",
}


def run() -> dict:
    results = {}

    try:
        from phanimlib.mobject.svg.typst_mobject import MathTypst, Typst

        clear_typst_caches()
        results["typst_cold_ms"] = measure(
            lambda: (clear_typst_caches(), Typst("benchmark text")),
            repeats=3,
            warmup=0,
        )
        Typst("benchmark text")
        results["typst_object_cached_ms"] = measure(
            lambda: Typst("benchmark text"), repeats=5, warmup=1
        )
        clear_typst_caches()
        results["typst_math_cold_ms"] = measure(
            lambda: (clear_typst_caches(), MathTypst("sum_(k=1)^n k")),
            repeats=2,
            warmup=0,
        )
        clear_typst_caches()
        results["typst_glyph_heavy_cold_ms"] = measure(
            lambda: (
                clear_typst_caches(),
                MathTypst("integral_0^infinity e^(-x^2) dif x = sqrt(pi)/2", font_size=48),
            ),
            repeats=2,
            warmup=0,
        )
        MathTypst("integral_0^infinity e^(-x^2) dif x = sqrt(pi)/2", font_size=48)
        results["typst_glyph_heavy_cached_ms"] = measure(
            lambda: MathTypst(
                "integral_0^infinity e^(-x^2) dif x = sqrt(pi)/2", font_size=48
            ),
            repeats=3,
            warmup=1,
        )
    except Exception as error:
        results["typst_error"] = str(error)

    try:
        from phanimlib.mobject.svg.svg_mobject import SVGMobject

        clear_svg_caches()
        results["svg_cold_ms"] = measure(
            lambda: (clear_svg_caches(), SVGMobject(svg_string=SVG_SAMPLE)),
            repeats=3,
            warmup=0,
        )
        SVGMobject(svg_string=SVG_SAMPLE)
        results["svg_cached_ms"] = measure(
            lambda: SVGMobject(svg_string=SVG_SAMPLE), repeats=5, warmup=1
        )
    except Exception as error:
        results["svg_error"] = str(error)

    has_latex = shutil.which("latex") is not None and shutil.which("dvisvgm") is not None
    if has_latex:
        try:
            from phanimlib.mobject.svg.tex_mobject import Tex
            from phanimlib.utils.tex_file_writing import latex_to_svg

            latex_to_svg.cache_clear()
            results["latex_cold_ms"] = measure(
                lambda: (latex_to_svg.cache_clear(), Tex(r"x^2 + y^2 = r^2")),
                repeats=1,
                warmup=0,
            )
            Tex(r"x^2 + y^2 = r^2")
            results["latex_cached_ms"] = measure(
                lambda: Tex(r"x^2 + y^2 = r^2"), repeats=3, warmup=1
            )
            from phanimlib.mobject.svg.svg_mobject import SVG_HASH_TO_MOB_MAP

            clear_typst_caches()
            SVG_HASH_TO_MOB_MAP.clear()
            results["latex_glyph_heavy_cold_ms"] = measure(
                lambda: (
                    latex_to_svg.cache_clear(),
                    SVG_HASH_TO_MOB_MAP.clear(),
                    Tex(r"e^{i\pi} + \int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}"),
                ),
                repeats=1,
                warmup=0,
            )
        except Exception as error:
            results["latex_error"] = str(error)
    else:
        results["latex_skipped"] = "latex or dvisvgm not found"

    try:
        from phanimlib._engine.import_gltf import clear_gltf_cache, gltf_scene
        from phanimlib.mobject.types.three_d_model import GLTFModel

        for name, path in GLTF_SAMPLES.items():
            if not path.exists():
                results[f"gltf_{name}_skipped"] = f"{path.name} not found"
                continue
            # The parse alone, then the whole model with its images and mobjects
            results[f"gltf_{name}_parse_cold_ms"] = measure(
                lambda: (clear_gltf_cache(), gltf_scene(path)), repeats=5, warmup=1
            )
            results[f"gltf_{name}_parse_cached_ms"] = measure(
                lambda: gltf_scene(path), repeats=5, warmup=1
            )
            results[f"gltf_{name}_model_cold_ms"] = measure(
                lambda: (clear_gltf_cache(), GLTFModel(str(path))), repeats=5, warmup=1
            )
            results[f"gltf_{name}_model_cached_ms"] = measure(
                lambda: GLTFModel(str(path)), repeats=5, warmup=1
            )
    except Exception as error:
        results["gltf_error"] = str(error)

    return results


if __name__ == "__main__":
    print_json("import", run())
