"""Mobject behaviour which needs neither a scene nor a GPU."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from phanimlib import (
    BLUE, RED, RIGHT, BackgroundRectangle, Circle, Group, Line, Sphere, Square, ThreeDModel, VGroup,
    VMobject,
)
from phanimlib.event_handler import EVENT_DISPATCHER
from phanimlib.utils.color import color_to_rgba


class ColorTests(unittest.TestCase):
    def test_a_background_rectangle_keeps_its_color(self):
        rect = BackgroundRectangle(Square(), color=RED)
        rect.set_style(fill_color=BLUE, fill_opacity=0.5)
        np.testing.assert_allclose(rect.uniforms["fill_rgba"], color_to_rgba(RED, 0.5), atol=1e-6)

    def test_colors_from_a_function_of_the_points(self):
        def func(points):
            return np.clip(points * [0.1, 0, 0] + 0.5, 0, 1)

        line = Line([-2, 0, 0], [2, 0, 0])
        disk = Circle(fill_opacity=1).shift(2 * RIGHT)
        sphere = Sphere(resolution=(5, 5))
        Group(VGroup(line, disk), sphere).set_color_by_rgb_func(func, opacity=0.5)
        for mob, name in ((line, "stroke_rgba"), (disk, "stroke_rgba"), (sphere, "rgba")):
            np.testing.assert_allclose(
                mob.data[name][:], np.insert(func(mob.get_points()), 3, 0.5, axis=1), atol=1e-6,
            )
        np.testing.assert_allclose(disk.uniforms["fill_rgba"], [0.7, 0.5, 0.5, 0.5], atol=1e-6)
        # A curve which had no fill does not get one
        self.assertFalse(line.has_fill())


class PathTests(unittest.TestCase):
    def assert_same_data(self, mob, expected):
        for name in mob.data.dtype.names:
            np.testing.assert_array_equal(mob.data[name][:], expected.data[name][:], name)

    def test_corners_are_the_lines_to_each_point(self):
        points = np.random.default_rng(0).normal(size=(12, 3))
        for long_lines in (False, True):
            path, expected = (
                VMobject(long_lines=long_lines, stroke_width=7).start_new_path(points[0])
                for _ in range(2)
            )
            path.add_points_as_corners(iter(points[1:])).add_points_as_corners([])
            for point in points[1:]:
                expected.add_line_to(point)
            self.assert_same_data(path, expected)

    def test_changing_anchors_keeps_the_subpaths(self):
        square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=float)
        path, expected = VMobject(), VMobject()
        # The third starts where the second ends, so no null curve parts them
        for shift in (0, 3, 3):
            corners = square + [shift, 0, 0]
            piece = VMobject().set_points_as_corners(corners)
            expected.add_subpath(piece.get_points())
            path.add_subpath(piece.make_smooth().get_points())
        self.assertFalse(np.array_equal(path.get_points(), expected.get_points()))
        self.assert_same_data(path.change_anchor_mode("jagged"), expected)


class ListenerTests(unittest.TestCase):
    def test_a_copy_has_no_listeners_of_the_original(self):
        square = Square()
        square.add_mouse_press_listner(lambda mob, event: None)
        self.addCleanup(square.clear_event_listners)
        count = EVENT_DISPATCHER.get_listners_count()
        copy = square.copy()
        self.assertEqual(copy.get_event_listners(), [])
        copy.add_mouse_press_listner(lambda mob, event: None)
        copy.clear_event_listners()
        self.assertEqual(len(square.get_event_listners()), 1)
        self.assertEqual(EVENT_DISPATCHER.get_listners_count(), count)


class ObjModelTests(unittest.TestCase):
    def test_a_model_without_a_texture_is_white(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "triangle.obj")
            path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
            model = ThreeDModel(str(path))
        from PIL import Image

        with Image.open(model[0].textures["LightTexture"].path) as image:
            self.assertEqual(image.convert("RGB").getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
