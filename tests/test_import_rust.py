import shutil
import threading
import unittest
from pathlib import Path

import numpy as np

from phanimlib import _phanim


HAS_LATEX = shutil.which("latex") is not None and shutil.which("dvisvgm") is not None
HAS_XELATEX = HAS_LATEX and shutil.which("xelatex") is not None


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

    def test_svg_shapes_styles_and_transforms(self):
        from phanimlib.mobject.svg.svg_mobject import SVGMobject, get_svg_content_height

        # At its content height, a mobject keeps the SVG's own units.
        mob = SVGMobject(
            svg_string=SVG_SAMPLE, height=get_svg_content_height(SVG_SAMPLE),
        )
        self.assertEqual(len(mob.submobjects), 7)
        rect, ellipse, line, *_, used, arc = mob.submobjects

        # Its own fill wins over the group's; the transform is inherited.
        self.assertEqual(rect.get_fill_color().lower(), "#00ff00")
        self.assertEqual(rect.get_stroke_color().lower(), "#0000ff")
        self.assertEqual(ellipse.get_fill_color().lower(), "#ff0000")
        self.assertEqual(arc.get_stroke_color().lower(), "#123456")
        self.assertEqual(arc.get_fill_opacity(), 0.0)

        # The 10x10 diagonal, scaled by 2 and rotated by 30 degrees.
        length = np.linalg.norm(line.get_end() - line.get_start())
        self.assertAlmostEqual(length, 2 * np.hypot(10, 10), places=1)
        # An ellipse with radii (20, 10) after scaling, rotated by 30 degrees.
        angle = np.pi / 6
        # The anchors do not land exactly on the extremes.
        self.assertAlmostEqual(
            np.ptp(ellipse.get_anchors()[:, 0]),
            2 * np.hypot(20 * np.cos(angle), 10 * np.sin(angle)),
            delta=0.5,
        )
        # <use> keeps the referenced triangle: legs of 10, scaled by 2.
        legs = np.linalg.norm(np.diff(used.get_anchors(), axis=0), axis=1)
        self.assertAlmostEqual(legs.max(), 20 * np.sqrt(2), places=1)

    def test_svg_style_sheet_reaches_the_root_once(self):
        from phanimlib.mobject.svg.svg_mobject import SVGMobject

        # Nothing the importer adds may be selected: neither by tag, nor twice
        svg = '''<svg xmlns="http://www.w3.org/2000/svg" class="all">
            <style>.all { opacity: 0.4 } svg { fill: red } g { fill: blue }</style>
            <path d="M0 0 L1 0 L1 1 Z"/></svg>'''
        (path,) = SVGMobject(svg_string=svg, svg_default=dict.fromkeys(
            ("color", "opacity", "fill_opacity", "stroke_width", "stroke_color", "stroke_opacity"),
        ) | {"fill_color": "#00FF00"}).submobjects
        self.assertEqual(path.get_fill_color().lower(), "#ff0000")
        self.assertAlmostEqual(path.get_fill_opacity(), 0.4, places=2)

    def test_svg_arc_and_subpath_path_points(self):
        from phanimlib.mobject.svg.svg_mobject import SVGMobject, get_svg_content_height

        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg">'
            '<path d="M 10 10 A 5 5 0 0 1 20 10 M 30 30 C 35 10, 45 10, 50 30 '
            'S 65 50, 70 30 Z"/></svg>'
        )
        # At its content height, a mobject keeps the SVG's own units.
        (path,) = SVGMobject(
            svg_string=svg, height=get_svg_content_height(svg),
        ).submobjects
        arc, curve = sorted(path.get_subpaths(), key=lambda points: np.ptp(points, axis=0).max())
        # A half circle of radius 5 between points 10 apart.
        center = 0.5 * (arc[0] + arc[-1])
        np.testing.assert_allclose(
            np.linalg.norm(arc[::2] - center, axis=1), 5.0, atol=1e-2,
        )
        np.testing.assert_allclose(np.abs(arc[-1] - arc[0]), [10, 0, 0], atol=1e-4)
        # Closed by Z, and S mirrors the first bump below the line.
        np.testing.assert_allclose(curve[0], curve[-1], atol=1e-4)
        heights = curve[:, 1] - curve[0, 1]
        self.assertAlmostEqual(heights.max(), -heights.min(), places=2)
        self.assertGreater(heights.max(), 10.0)

    def test_raw_path_cache_and_invalid_svg_error(self):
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

    def test_bundled_text_fonts_are_registered(self):
        from phanimlib.mobject.svg.text_mobject import _FONTS_DIR, Text

        self.assertTrue((_FONTS_DIR / "FiraSans-Regular.ttf").exists())
        bundled = Text("Hello", font="Fira Sans")
        missing = Text("Hello", font="No Such Font 123")
        self.assertNotEqual(bundled.get_width(), missing.get_width())

    def test_a_bundled_font_is_added_to_the_font_map_once(self):
        from unittest.mock import patch
        import manimpango
        from phanimlib.mobject.svg import text_mobject

        added = []

        def text2svg(file_name, **kwargs):
            added.append({Path(font.path).name for font in manimpango.registered_fonts})
            Path(file_name).write_text("<svg/>")

        draw = text_mobject.markup_to_svg.__wrapped__.__wrapped__
        text_mobject._register_bundled_family.cache_clear()
        self.addCleanup(text_mobject._register_bundled_family.cache_clear)
        with (
            patch.object(text_mobject, "_installed_families", return_value=frozenset()),
            patch.object(text_mobject, "_font_map", threading.local()),
            patch.object(manimpango, "MarkupUtils") as utils,
        ):
            utils.validate.return_value = ""
            utils.text2svg.side_effect = text2svg
            draw("<span font_family='Fira Sans'>a</span>")
            registered = set(manimpango.registered_fonts)
            for font in registered:
                self.addCleanup(manimpango.unregister_font, font.path)
            draw("<span font_family='Fira Sans'>b</span>")
        self.assertIn("FiraSans-Regular.ttf", added[0])
        self.assertEqual(added[1], set())
        self.assertEqual(manimpango.registered_fonts, registered)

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

    def test_tex_size_and_symbols(self):
        if not HAS_LATEX:
            self.skipTest("latex or dvisvgm not found")
        from phanimlib import Checkmark, Exmark, Tex

        self.assertAlmostEqual(Tex("x", height=2).get_height(), 2, places=4)
        for symbol in (Checkmark, Exmark):
            self.assertGreater(symbol().get_height(), 0)

    def test_the_latex_cache_does_not_depend_on_the_message(self):
        from unittest.mock import patch

        from phanimlib.utils import tex_file_writing

        calls = []
        with patch.object(
            tex_file_writing, "full_tex_to_svg", lambda *args: calls.append(args) or "",
        ):
            for show in (True, False):
                tex_file_writing.latex_to_svg.__wrapped__(
                    "x", show_message_during_execution=show,
                )
        self.assertEqual(calls[0], calls[1])

    def test_latex_errors(self):
        if not HAS_LATEX:
            self.skipTest("latex or dvisvgm not found")
        from phanimlib.utils.tex_file_writing import (
            LatexError,
            full_tex_to_svg,
            get_full_tex,
        )

        with self.assertRaises(LatexError):
            full_tex_to_svg.__wrapped__(get_full_tex(r"\frac{1}{", ""), "latex")
        with self.assertRaises(NotImplementedError):
            full_tex_to_svg.__wrapped__(get_full_tex("$x$", ""), "unknown")


if __name__ == "__main__":
    unittest.main()
