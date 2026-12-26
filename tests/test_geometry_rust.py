import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from phanimlib.mobject.geometry import Circle, Square
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.style import ColoredPencilStyle
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.iterables import resize_with_interpolation
from phanimlib.utils.structured_array import StructuredArray


def box(points):
    """Lower corner, center and upper corner of the points."""
    lower, upper = points.min(0), points.max(0)
    return np.array([lower, (lower + upper) / 2, upper])


class GeometryKernelTests(unittest.TestCase):
    def test_transforms_match_numpy(self):
        rng = np.random.default_rng(7)
        points = rng.normal(size=(31, 3))
        angle = 0.73
        axis = np.array([0.2, -0.4, 0.9])
        matrix = np.array([[1.2, 0.3, -0.1], [0.0, 0.8, 0.4], [0.2, 0.0, 1.1]])
        vector = np.array([0.4, -1.1, 0.25])
        factors = np.array([1.7, 0.6, 2.1])
        target = np.array([-0.3, 0.9, 0.1])

        mob = Square()
        mob.set_points(points)
        mob.shift(vector)
        expected = points + vector
        mob.rotate(angle, axis)
        rotation = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix()
        expected = box(expected)[1] + (expected - box(expected)[1]) @ rotation.T
        mob.apply_matrix(matrix)
        expected = expected @ matrix.T
        mob.scale(factors)
        expected = box(expected)[1] + (expected - box(expected)[1]) * factors
        np.testing.assert_allclose(mob.get_points(), expected, atol=1e-5)
        mob.move_to(target)
        np.testing.assert_allclose(mob.get_center(), target, atol=1e-5)
        mob.center()
        expected -= box(expected)[1]
        np.testing.assert_allclose(mob.get_points(), expected, atol=1e-5)
        np.testing.assert_allclose(mob.get_bounding_box(), box(expected), atol=1e-5)

    def test_group_transform_and_bounds(self):
        rng = np.random.default_rng(19)
        children_points = [rng.normal(size=(13, 3)) for _ in range(4)]
        group = Mobject()
        for points in children_points:
            child = Circle()
            child.set_points(points)
            group.add(child)
        shift = np.array([1.0, 2.0, -0.5])
        group.shift(shift)
        expected = box(np.vstack(children_points) + shift)
        np.testing.assert_allclose(group.get_bounding_box(), expected, atol=1e-5)
        np.testing.assert_allclose(
            group.copy().scale(0.35).get_bounding_box(),
            expected[1] + 0.35 * (expected - expected[1]),
            atol=1e-5,
        )

    def test_looks_identical_and_structured_array_blend(self):
        left = Square()
        right = Square()
        right.set_fill("#ff0000", opacity=1)
        self.assertFalse(left.looks_identical(right))
        self.assertTrue(left.looks_identical(left.copy()))
        self.assertFalse(left.looks_identical(right.copy()))

        dtype = left.data.dtype
        a = StructuredArray(dtype, 5)
        b = StructuredArray(dtype, 5)
        out = StructuredArray(dtype, 5)
        a["point"] = np.arange(15, dtype=np.float32).reshape(5, 3)
        b["point"] = np.arange(15, dtype=np.float32).reshape(5, 3) * 2 + 1
        out.array[:] = 0
        out.prepare_interpolation(a, b)
        out.interpolate(a, b, 0.25)
        np.testing.assert_allclose(out["point"], 0.75 * a["point"] + 0.25 * b["point"], rtol=0, atol=1e-6)

    def test_resize_with_interpolation_matches_numpy(self):
        rng = np.random.default_rng(4)
        array = rng.normal(size=(7, 3))
        positions = np.linspace(0, 6, 17)
        expected = np.column_stack([np.interp(positions, np.arange(7), column) for column in array.T])
        np.testing.assert_allclose(resize_with_interpolation(array, 17), expected, atol=1e-12)
        constant = np.ones((4, 2)) * 3.0
        np.testing.assert_allclose(resize_with_interpolation(constant, 9), np.ones((9, 2)) * 3.0)

    def test_corners_and_partial_curve_paths(self):
        rng = np.random.default_rng(31)
        corners = rng.normal(size=(9, 3))

        def on_path(positions):
            return np.column_stack([np.interp(positions, np.arange(9), column) for column in corners.T])

        path = VMobject()
        path.set_points_as_corners(corners)
        # Eight straight curves, so each handle is halfway between its corners
        np.testing.assert_allclose(path.get_points(), on_path(np.arange(17) / 2), atol=1e-6)
        partial = VMobject()
        partial.pointwise_become_partial(path, 0.2, 0.77)
        anchors = np.clip(np.arange(9), 0.2 * 8, 0.77 * 8)
        positions = np.interp(np.arange(17) / 2, np.arange(9), anchors)
        np.testing.assert_allclose(partial.get_points(), on_path(positions), atol=1e-5)

    def test_colored_pencil_hatching_stays_inside_of_the_shape(self):
        for crosshatch, count in ((False, 1), (True, 2)):
            with self.subTest(crosshatch=crosshatch):
                circle = Circle(fill_opacity=1)
                ColoredPencilStyle(spacing=0.25, crosshatch=crosshatch).apply(circle)
                layers = circle.submobjects[0].submobjects
                self.assertEqual(len(layers), count)
                for layer in layers:
                    radii = np.linalg.norm(layer.get_points(), axis=1)
                    self.assertGreater(len(radii), 0)
                    self.assertLessEqual(radii.max(), 1.0 + 1e-3)


class GeometryDefaultsTests(unittest.TestCase):
    def test_deferred_refresh_updates_subpath_range_once(self):
        mob = VMobject()
        with patch.object(
            mob, "set_subpath_range", wraps=mob.set_subpath_range,
        ) as refresh:
            with mob.deferred_refresh():
                for index in range(20):
                    mob.start_new_path(np.array([index, 0.0, 0.0]))
                    mob.add_line_to(np.array([index, 1.0, 0.0]))
        self.assertEqual(refresh.call_count, 1)
        self.assertEqual(len(mob.get_subpaths()), 20)

    def test_circle_color_argument_reaches_the_stroke(self):
        from phanimlib.constants import BLUE, RED, YELLOW

        self.assertEqual(Circle(radius=1, color=YELLOW).get_stroke_color(), YELLOW)
        # Red stays the default look of a bare circle.
        self.assertEqual(Circle(radius=1).get_stroke_color(), RED)
        self.assertEqual(
            Circle(radius=1, stroke_color=BLUE).get_stroke_color(), BLUE
        )


if __name__ == "__main__":
    unittest.main()
