import unittest

from phanimlib.utils.typst_file_writing import typst_to_svg


class TypstTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from phanimlib.mobject.svg.typst_mobject import _document, _typst_layout

        cls._document = staticmethod(_document)
        cls._typst_layout = _typst_layout

    def test_svg_uses_default_namespace_and_drops_background(self):
        svg = typst_to_svg(self._document("Hello"))
        self.assertTrue(svg.startswith("<svg"))
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', svg)
        self.assertNotIn("ns0:", svg)
        self.assertIn("<path", svg)

    def test_typst_source_colors_are_kept_unless_color_is_given(self):
        from phanimlib.constants import BLUE
        from phanimlib.mobject.svg.typst_mobject import Typst

        mixed = Typst("#text(fill: red)[Red] blue")
        colors = [mob.get_fill_color() for mob in mixed.submobjects]
        self.assertGreater(len(set(colors)), 1)

        forced = Typst("#text(fill: red)[Red] blue", color=BLUE)
        forced_colors = {mob.get_fill_color() for mob in forced.submobjects}
        self.assertEqual(len(forced_colors), 1)

    def test_layout_cache_and_reference_height(self):
        from phanimlib.mobject.svg.typst_mobject import Typst

        self._typst_layout.cache_clear()
        first = Typst("cache check")
        misses = self._typst_layout.cache_info().misses
        second = Typst("cache check")
        info = self._typst_layout.cache_info()
        self.assertEqual(info.misses, misses)
        self.assertGreaterEqual(info.hits, 1)
        self.assertAlmostEqual(first.get_height(), second.get_height())
        self.assertAlmostEqual(Typst("0", font_size=144).get_height(), 1.0, places=3)

    def test_mathtypst_builds_glyphs(self):
        from phanimlib.mobject.svg.typst_mobject import MathTypst

        formula = MathTypst("x^2 + y^2 = 4")
        self.assertGreater(len(formula.submobjects), 0)
        self.assertEqual(formula.formula, "x^2 + y^2 = 4")

    def test_a_requested_size_is_kept(self):
        from phanimlib.mobject.svg.typst_mobject import MathTypst, Typst

        for config in (dict(height=2), dict(width=3)):
            mob = Typst("size", **config)
            for name, value in config.items():
                self.assertAlmostEqual(getattr(mob, f"get_{name}")(), value, places=4)
            # The font size is the one which gives that size, strokes included
            same = Typst("size", font_size=mob.font_size)
            self.assertAlmostEqual(same.get_height(), mob.get_height(), places=4)
        sized = MathTypst("1 / 2", height=2)
        same = MathTypst("1 / 2", font_size=sized.font_size)
        for one, other in zip(sized.get_family(), same.get_family()):
            if len(one.data):
                self.assertAlmostEqual(
                    float(one.get_stroke_width()), float(other.get_stroke_width()), places=3,
                )

    def test_stroke_widths_scale_with_font_size(self):
        from phanimlib.mobject.svg.typst_mobject import MathTypst

        def widest_stroke(mob):
            widths = []
            for node in mob.get_family():
                if len(node.data):
                    widths.extend(float(width) for width in node.get_stroke_widths())
            return max(widths, default=0.0)

        small = widest_stroke(MathTypst("frac(1, 2)", font_size=48))
        large = widest_stroke(MathTypst("frac(1, 2)", font_size=96))
        # The fraction bar is an SVG stroke, and stroke widths do not follow
        # the mobject scale on their own.
        self.assertGreater(small, 0.0)
        self.assertAlmostEqual(large, 2 * small, places=4)

    def test_text_and_typst_agree_on_font_size(self):
        from phanimlib import Text, Typst

        for content in ("0", "Hello"):
            text = Text(content, font_size=144)
            typst = Typst(content, font_size=144)
            self.assertAlmostEqual(text.get_height(), typst.get_height(), places=3)

    def test_defaults_resolve_to_the_bundled_fonts(self):
        from phanimlib.mobject.svg.typst_mobject import _typst_layout

        default_text = _typst_layout("Hello")
        missing_text = _typst_layout('#set text(font: "No Such Font 123")\nHello')
        self.assertNotEqual(default_text, missing_text)

        default_math = _typst_layout("$x + 1$")
        missing_math = _typst_layout(
            '#show math.equation: set text(font: "No Such Font 123")\n$x + 1$'
        )
        self.assertNotEqual(default_math, missing_math)


if __name__ == "__main__":
    unittest.main()
