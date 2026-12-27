"""Mobject behaviour which needs neither a scene nor a GPU."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from phanimlib import (
    BLUE, RED, RIGHT, UP, BackgroundRectangle, Circle, Cube, Group, ImplicitSurface, Line, Prism, Sphere, Square,
    SurfaceMesh, ThreeDModel, TriangularPrism, Transform, VGroup, VMobject,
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


class SolidTests(unittest.TestCase):
    @staticmethod
    def triangles(mob):
        return mob.get_points().reshape(-1, 3, 3).astype(float)

    def test_a_cube_is_one_closed_mesh_which_faces_outward(self):
        for cube, volume in (
            (Cube(side_length=3), 27), (Cube(square_resolution=(3, 5)).rotate(0.4, UP), 8),
            (Prism(4, 2, 0.5), 4),
        ):
            self.assertEqual(cube.get_family(), [cube])
            triangles = self.triangles(cube)
            corners = np.unique(triangles.reshape(-1, 3).round(4), axis=0, return_inverse=True)[1]
            a, b, c = corners.reshape(-1, 3).T
            # Each edge is passed once in either direction
            edges = [*zip(a, b), *zip(b, c), *zip(c, a)]
            self.assertEqual(len(set(edges)), len(edges))
            self.assertEqual(set(edges), {(end, start) for start, end in edges})
            # The signed volume, by the divergence theorem
            self.assertAlmostEqual(np.linalg.det(triangles).sum() / 6, volume, places=3)

    def test_the_mesh_of_a_solid_is_its_edges(self):
        ball = ImplicitSurface(lambda x, y, z: x**2 + y**2 + z**2 - 0.5, resolution=8)
        mirrored = Prism(4, 2, 0.5).shift(3 * RIGHT).stretch(-1, 0)
        for solid, count in (
            (Cube(), 12), (Cube(square_resolution=(4, 4)), 3 * 12), (mirrored, 12),
            (TriangularPrism(), 9), (ball, None),
        ):
            normals = solid.get_unit_normals()
            outward = solid.get_points() - solid.get_center()
            self.assertGreater((normals * outward).sum(axis=1).min(), 0)
            (path,) = SurfaceMesh(solid, normal_nudge=0.01)
            found = len(path.get_subpaths())
            if count is None:
                # Each triangle has three halves of an edge, and at most one in a flat pair
                self.assertGreaterEqual(found, len(solid.data) // 3)
                self.assertLessEqual(found, len(solid.data) // 2)
            else:
                self.assertEqual(found, count)
            # Lifted off the surface, or it would hide them
            self.assertGreater(path.get_width(), solid.get_width())
            self.assertAlmostEqual(path.get_width(), solid.get_width(), delta=0.021)
        with self.assertRaisesRegex(ValueError, "list of triangles"):
            Cube().uv_to_point(0.5, 0.5)

    def test_a_grid_and_triangles_morph_into_each_other(self):
        for start, end in (
            (Cube(), Sphere(resolution=(12, 7))), (Sphere(resolution=(12, 7)), Cube()),
            # As many points as a cube, but a grid of them
            (Cube(), Sphere(resolution=(6, 6))),
        ):
            firsts, middles = end.get_triangles()
            morph = Transform(start, end)
            morph.begin()
            morph.interpolate(1)
            self.assertEqual((start.get_resolution(), start.verts_per_record), ((0, 0), 1))
            # Every triangle of the target is there, in order, and nothing else
            got = self.triangles(start).mean(axis=1)
            if not end.has_grid():
                got = got[::len(got) // len(firsts)]
            order = np.lexsort(middles.round(3).T), np.lexsort(got.round(3).T)
            np.testing.assert_allclose(got[order[1]], middles[order[0]], atol=2e-3)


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
