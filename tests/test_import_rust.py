import os
import shutil
import unittest
from unittest.mock import patch

import numpy as np

from phanimlib import _engine, _phanim


HAS_LATEX = shutil.which("latex") is not None and shutil.which("dvisvgm") is not None
HAS_XELATEX = HAS_LATEX and shutil.which("xelatex") is not None


def _set_engine(name):
    return patch.dict(os.environ, {"PHANIM_ENGINE": name}, clear=False)


def _clear_import_caches():
    from phanimlib.mobject.svg import svg_mobject, typst_mobject
    from phanimlib.utils import typst_file_writing

    svg_mobject.SVG_HASH_TO_MOB_MAP.clear()
    svg_mobject.PATH_TO_POINTS.clear()
    svg_mobject.RAW_PATH_TO_POINTS.clear()
    typst_mobject._typst_layout.cache_clear()
    typst_file_writing.typst_to_svg.cache_clear()
    try:
        _phanim.import_clear_raw_path_cache()
    except Exception:
        pass


SVG_SAMPLE = """<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 100 100">
<defs><path id="p" d="M0 0 L10 0 L10 10 Z"/></defs>
<g fill="red" opacity="0.5" transform="rotate(30 50 50) scale(2)">
<rect x="5" y="5" width="20" height="10" rx="2" fill="#00ff00" stroke="blue" stroke-width="3"/>
<ellipse cx="40" cy="40" rx="10" ry="5"/>
<line x1="0" y1="0" x2="10" y2="10"/>
<polygon points="1,1 5,1 5,5"/>
<polyline points="2,2 4,4 6,2"/>
<use x="20" y="10" href="#p"/>
</g>
<path d="M 10 10 A 5 5 0 0 1 20 10" fill="none" stroke="#123456"/>
</svg>"""


class ImportKernelTests(unittest.TestCase):
    def setUp(self):
        _clear_import_caches()

    def tearDown(self):
        _clear_import_caches()

    def test_capability_flag_is_enabled(self):
        self.assertTrue(_engine.capability_flags()["import"])
        self.assertEqual(_engine.subsystem_engine("import"), "rust")

    def test_typst_differential_points_and_height(self):
        from phanimlib.mobject.svg.typst_mobject import MathTypst, Typst

        sources = [
            lambda: Typst("Hello"),
            lambda: Typst("#text(fill: red)[Red] blue"),
            lambda: Typst("#circle(radius: 1cm)"),
            lambda: MathTypst("sum_(k=1)^n k = (n(n+1))/2"),
        ]
        for make in sources:
            _clear_import_caches()
            with _set_engine("rust"):
                rust = make()
            _clear_import_caches()
            with _set_engine("python"):
                reference = make()
            self.assertEqual(len(rust.submobjects), len(reference.submobjects))
            self.assertAlmostEqual(rust.get_height(), reference.get_height(), places=4)
            self.assertAlmostEqual(rust.get_width(), reference.get_width(), places=4)
            for a, b in zip(rust.submobjects, reference.submobjects):
                self.assertEqual(a.get_num_points(), b.get_num_points())
                np.testing.assert_allclose(a.get_points(), b.get_points(), atol=1e-4)
                np.testing.assert_allclose(a.get_center(), b.get_center(), atol=1e-4)

    def test_typst_document_cache_and_reference_height(self):
        from phanimlib.mobject.svg.typst_mobject import Typst, _typst_layout

        _typst_layout.cache_clear()
        with _set_engine("rust"):
            first = Typst("cache check")
            misses = _typst_layout.cache_info().misses
            second = Typst("cache check")
            info = _typst_layout.cache_info()
        self.assertEqual(info.misses, misses)
        self.assertGreaterEqual(info.hits, 1)
        self.assertAlmostEqual(first.get_height(), second.get_height())
        with _set_engine("rust"):
            self.assertAlmostEqual(Typst("0", font_size=144).get_height(), 1.0, places=3)

    def test_svg_differential_geometry_styles_and_transforms(self):
        from phanimlib.mobject.svg.svg_mobject import SVGMobject, get_svg_content_height

        _clear_import_caches()
        with _set_engine("rust"):
            rust = SVGMobject(svg_string=SVG_SAMPLE)
            rust_height = get_svg_content_height(SVG_SAMPLE)
        _clear_import_caches()
        with _set_engine("python"):
            reference = SVGMobject(svg_string=SVG_SAMPLE)
            reference_height = get_svg_content_height(SVG_SAMPLE)
        self.assertEqual(len(rust.submobjects), len(reference.submobjects))
        self.assertAlmostEqual(rust_height, reference_height, places=3)
        for a, b in zip(rust.submobjects, reference.submobjects):
            self.assertAlmostEqual(a.get_width(), b.get_width(), places=4)
            self.assertAlmostEqual(a.get_height(), b.get_height(), places=4)
            np.testing.assert_allclose(a.get_center(), b.get_center(), atol=1e-4)
            self.assertEqual(a.get_fill_color(), b.get_fill_color())
            self.assertAlmostEqual(a.get_fill_opacity(), b.get_fill_opacity(), places=5)
            self.assertEqual(a.get_stroke_color(), b.get_stroke_color())
            self.assertAlmostEqual(
                float(a.get_stroke_width()), float(b.get_stroke_width()), places=4
            )

    def test_svg_arc_and_subpath_path_points(self):
        from phanimlib.mobject.svg.svg_mobject import SVGMobject

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<path d="M 10 10 A 5 5 0 0 1 20 10 M 30 30 C 35 10, 45 10, 50 30 '
            'S 65 50, 70 30 Z"/></svg>'
        )
        _clear_import_caches()
        with _set_engine("rust"):
            rust = SVGMobject(svg_string=svg)
        _clear_import_caches()
        with _set_engine("python"):
            reference = SVGMobject(svg_string=svg)
        self.assertEqual(len(rust.submobjects), len(reference.submobjects))
        for a, b in zip(rust.submobjects, reference.submobjects):
            self.assertEqual(a.get_num_points(), b.get_num_points())
            np.testing.assert_allclose(a.get_points(), b.get_points(), atol=1e-4)

    def test_raw_path_cache_and_invalid_svg_error(self):
        with _set_engine("rust"):
            _phanim.import_clear_raw_path_cache()
            path_d = "M0 0 L10 0 L10 10 L0 10 Z"
            first = _phanim.import_raw_path_points(path_d)
            second = _phanim.import_raw_path_points(path_d)
            self.assertIsNotNone(first)
            np.testing.assert_allclose(first, second)
            self.assertGreaterEqual(_phanim.import_raw_path_cache_size(), 1)
            self.assertIsNone(_phanim.import_raw_path_points("not a path @@"))
            with self.assertRaises(Exception):
                _phanim.import_svg_records("<svg><not closed>")

    def test_svg_caches_are_bounded_and_clearable(self):
        from phanimlib.mobject.svg import svg_mobject as svg

        saved_limit = svg.SVG_CACHE_LIMIT
        svg.SVG_CACHE_LIMIT = 3
        try:
            for index in range(5):
                svg._cache_set(svg.PATH_TO_POINTS, f"path-{index}", index)
            self.assertEqual(
                list(svg.PATH_TO_POINTS), ["path-2", "path-3", "path-4"],
            )
            # Reading an entry makes it the most recently used.
            self.assertEqual(svg._cache_get(svg.PATH_TO_POINTS, "path-2"), 2)
            svg._cache_set(svg.PATH_TO_POINTS, "path-5", 5)
            self.assertEqual(
                list(svg.PATH_TO_POINTS), ["path-4", "path-2", "path-5"],
            )
        finally:
            svg.SVG_CACHE_LIMIT = saved_limit
            svg.clear_svg_caches()
        self.assertEqual(svg.PATH_TO_POINTS, {})

    def test_text_pango_simple_quadratic_approx_matches_reference(self):
        from phanimlib.mobject.svg.text_mobject import Text

        _clear_import_caches()
        with _set_engine("rust"):
            rust = Text("Golden text", font_size=56)
        _clear_import_caches()
        with _set_engine("python"):
            reference = Text("Golden text", font_size=56)
        rust_family = list(rust.family_members_with_points())
        reference_family = list(reference.family_members_with_points())
        self.assertEqual(len(rust_family), len(reference_family))
        for a, b in zip(rust_family, reference_family):
            self.assertEqual(a.get_num_points(), b.get_num_points())
            np.testing.assert_allclose(a.get_points(), b.get_points(), atol=1e-5)
            np.testing.assert_allclose(a.get_center(), b.get_center(), atol=1e-5)

    def test_bundled_text_fonts_are_registered(self):
        from phanimlib.mobject.svg.text_mobject import _FONTS_DIR, Text, _register_bundled_fonts

        self.assertTrue((_FONTS_DIR / "FiraSans-Regular.ttf").exists())
        _register_bundled_fonts()
        bundled = Text("Hello", font="Fira Sans")
        missing = Text("Hello", font="No Such Font 123")
        self.assertNotEqual(bundled.get_width(), missing.get_width())

    def test_number_character_cache_and_unhashable_config(self):
        from phanimlib.mobject.numbers import char_to_cached_mob

        first = char_to_cached_mob("1", font_size=24, weight="BOLD")
        second = char_to_cached_mob("1", weight="BOLD", font_size=24)
        self.assertIs(first, second)
        with self.assertRaisesRegex(
            TypeError,
            r"text_config\['t2c'\] must be hashable, got dict",
        ):
            char_to_cached_mob("1", t2c={"1": "red"})

    def test_latex_differential_and_error(self):
        if not HAS_LATEX:
            self.skipTest("latex or dvisvgm not found")
        from phanimlib.config import manim_config
        from phanimlib.utils.tex_file_writing import (
            LatexError,
            full_tex_to_svg,
            get_full_tex,
        )

        # Compile the same full document with both implementations directly.
        full_tex = get_full_tex(r"$x^2 + y^2 = r^2$", "")
        cache_dir = str(manim_config.directories.latex_cache)
        from phanimlib._engine import import_engine

        with _set_engine("python"):
            reference = full_tex_to_svg.__wrapped__(full_tex, "latex", "")
        _engine.RUST_CAPABILITIES["import"] = True
        with _set_engine("rust"):
            rust = import_engine.latex_to_svg(full_tex, "latex", cache_dir)
        self.assertEqual(rust, reference)

        with _set_engine("rust"):
            bad_tex = get_full_tex(r"\frac{1}{", "")
            with self.assertRaises(LatexError):
                full_tex_to_svg.__wrapped__(bad_tex, "latex", "")
            with self.assertRaises(NotImplementedError):
                full_tex_to_svg.__wrapped__(full_tex, "unknown", "")

    def test_tex_differential_with_labels(self):
        if not HAS_XELATEX:
            self.skipTest("latex, xelatex or dvisvgm not found")
        from phanimlib.mobject.svg.tex_mobject import Tex

        _clear_import_caches()
        with _set_engine("rust"):
            rust = Tex(r"e^{i\pi} + 1 = 0")
        _clear_import_caches()
        with _set_engine("python"):
            reference = Tex(r"e^{i\pi} + 1 = 0")
        self.assertEqual(len(rust.submobjects), len(reference.submobjects))
        self.assertAlmostEqual(rust.get_height(), reference.get_height(), places=4)
        self.assertAlmostEqual(rust.get_width(), reference.get_width(), places=4)
        for a, b in zip(rust.submobjects, reference.submobjects):
            self.assertEqual(a.get_num_points(), b.get_num_points())
            np.testing.assert_allclose(a.get_points(), b.get_points(), atol=1e-4)
            np.testing.assert_allclose(a.get_center(), b.get_center(), atol=1e-4)


if __name__ == "__main__":
    unittest.main()
