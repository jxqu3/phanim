import os
import unittest
from unittest.mock import patch

import numpy as np

from phanimlib import _engine
from phanimlib.mobject.geometry import Circle, Square
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.style import ColoredPencilStyle
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.iterables import resize_with_interpolation
from phanimlib.utils.structured_array import StructuredArray


def _engine_env(name):
    return patch.dict(os.environ, {"PHANIM_ENGINE": name}, clear=False)


class GeometryKernelTests(unittest.TestCase):
    def _assert_same_mobject(self, left, right, tol=1e-5):
        self.assertEqual(len(left.get_family()), len(right.get_family()))
        for a, b in zip(left.get_family(), right.get_family()):
            np.testing.assert_allclose(a.get_points(), b.get_points(), atol=tol)
            np.testing.assert_allclose(
                a.get_bounding_box(), b.get_bounding_box(), atol=tol
            )

    def test_transforms_match_python_reference(self):
        rng = np.random.default_rng(7)
        points = rng.normal(size=(31, 3))
        angle = 0.73
        axis = np.array([0.2, -0.4, 0.9])
        matrix = np.array([[1.2, 0.3, -0.1], [0.0, 0.8, 0.4], [0.2, 0.0, 1.1]])
        vector = np.array([0.4, -1.1, 0.25])

        with _engine_env("rust"):
            self.assertEqual(_engine.subsystem_engine("field_lines"), "rust")
            self.assertTrue(hasattr(_engine._extension(), "geometry_transform_points"))
            rust = Square()
            rust.set_points(points)
            rust.shift(vector)
            rust.rotate(angle, axis)
            rust.apply_matrix(matrix)
            rust.scale(np.array([1.7, 0.6, 2.1]))
            rust.move_to(np.array([-0.3, 0.9, 0.1]))
            rust.center()

        with _engine_env("python"):
            reference = Square()
            reference.set_points(points)
            reference.shift(vector)
            reference.rotate(angle, axis)
            reference.apply_matrix(matrix)
            reference.scale(np.array([1.7, 0.6, 2.1]))
            reference.move_to(np.array([-0.3, 0.9, 0.1]))
            reference.center()

        self._assert_same_mobject(rust, reference)
        np.testing.assert_allclose(rust.get_center(), reference.get_center(), atol=1e-5)

    def test_group_transform_and_bounds(self):
        rng = np.random.default_rng(19)
        children_points = [rng.normal(size=(13, 3)) for _ in range(4)]
        with _engine_env("rust"):
            group = Mobject()
            for points in children_points:
                child = Circle()
                child.set_points(points)
                group.add(child)
            group.shift(np.array([1.0, 2.0, -0.5]))
            rust_box = group.get_bounding_box().copy()
            rust_scale = group.copy().scale(0.35)

        with _engine_env("python"):
            group = Mobject()
            for points in children_points:
                child = Circle()
                child.set_points(points)
                group.add(child)
            group.shift(np.array([1.0, 2.0, -0.5]))
            py_box = group.get_bounding_box().copy()
            py_scale = group.copy().scale(0.35)

        np.testing.assert_allclose(rust_box, py_box, atol=1e-5)
        np.testing.assert_allclose(
            rust_scale.get_bounding_box(), py_scale.get_bounding_box(), atol=1e-5
        )

    def test_looks_identical_and_structured_array_blend(self):
        left = Square()
        right = Square()
        right.set_fill("#ff0000", opacity=1)
        with _engine_env("rust"):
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
        with _engine_env("rust"):
            out.interpolate(a, b, 0.25)
            rust_values = out["point"].copy()
        with _engine_env("python"):
            out.interpolate(a, b, 0.25)
            py_values = out["point"].copy()
        np.testing.assert_allclose(rust_values, py_values, rtol=0, atol=1e-6)

    def test_resize_with_interpolation_matches_reference(self):
        rng = np.random.default_rng(4)
        array = rng.normal(size=(7, 3))
        with _engine_env("rust"):
            rust = resize_with_interpolation(array, 17)
        with _engine_env("python"):
            reference = resize_with_interpolation(array, 17)
        np.testing.assert_allclose(rust, reference, atol=1e-12)
        constant = np.ones((4, 2)) * 3.0
        with _engine_env("rust"):
            np.testing.assert_allclose(resize_with_interpolation(constant, 9), np.ones((9, 2)) * 3.0)

    def test_corners_and_partial_curve_paths(self):
        rng = np.random.default_rng(31)
        corners = rng.normal(size=(9, 3))
        with _engine_env("rust"):
            rust = VMobject()
            rust.set_points_as_corners(corners)
            rust_path = rust.get_points().copy()
            rust_partial = VMobject()
            rust_partial.pointwise_become_partial(rust, 0.2, 0.77)
            rust_partial_points = rust_partial.get_points().copy()
        with _engine_env("python"):
            reference = VMobject()
            reference.set_points_as_corners(corners)
            py_path = reference.get_points().copy()
            py_partial = VMobject()
            py_partial.pointwise_become_partial(reference, 0.2, 0.77)
            py_partial_points = py_partial.get_points().copy()
        np.testing.assert_allclose(rust_path, py_path, atol=1e-6)
        np.testing.assert_allclose(rust_partial_points, py_partial_points, atol=1e-5)

    def test_colored_pencil_hatching_matches_reference(self):
        with _engine_env("rust"):
            rust = Circle(fill_opacity=1)
            ColoredPencilStyle(spacing=0.25, crosshatch=True).apply(rust)
            rust_layers = [layer.get_points().copy() for layer in rust.submobjects[0].submobjects]
        with _engine_env("python"):
            reference = Circle(fill_opacity=1)
            ColoredPencilStyle(spacing=0.25, crosshatch=True).apply(reference)
            py_layers = [layer.get_points().copy() for layer in reference.submobjects[0].submobjects]
        self.assertEqual(len(rust_layers), len(py_layers))
        for left, right in zip(rust_layers, py_layers):
            self.assertEqual(left.shape, right.shape)
            np.testing.assert_allclose(left, right, atol=1e-4)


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
