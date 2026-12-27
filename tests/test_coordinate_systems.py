import unittest

import numpy as np

from phanimlib.mobject.coordinate_systems import Axes, CoordinateSystem, ThreeDAxes
from phanimlib.mobject.number_line import NumberLine
from phanimlib.mobject.numbers import DecimalNumber
from phanimlib.mobject.vector_field import AnimatedStreamLines, StreamLines
from phanimlib.mobject.vector_field import TimeVaryingVectorField
from phanimlib.utils.simple_functions import binary_search


class StubCoordinateSystem(CoordinateSystem):
    def coords_to_point(self, *coords):
        return np.array([coords[0], coords[1], 0.0])

    def point_to_coords(self, point):
        return tuple(point[:2])

    def get_axes(self):
        return []

    def get_all_ranges(self):
        return []


class LineGraph:
    def quick_point_from_proportion(self, alpha):
        return np.array([2.0 + 4.0 * alpha, 3.0, 0.0])


class CoordinateSystemTests(unittest.TestCase):
    def test_binary_search_returns_input_at_endpoints(self):
        def function(value):
            return 2.0 + 4.0 * value

        self.assertEqual(binary_search(function, 2.0, 0.0, 1.0), 0.0)
        self.assertEqual(binary_search(function, 6.0, 0.0, 1.0), 1.0)

    def test_input_to_graph_point_searches_curve_proportion(self):
        axes = StubCoordinateSystem(x_range=(2.0, 6.0, 1.0), y_range=(0.0, 5.0, 1.0))
        graph = LineGraph()

        np.testing.assert_allclose(
            axes.input_to_graph_point(2.0, graph), [2.0, 3.0, 0.0]
        )
        np.testing.assert_allclose(
            axes.input_to_graph_point(4.0, graph), [4.0, 3.0, 0.0]
        )
        np.testing.assert_allclose(
            axes.input_to_graph_point(6.0, graph), [6.0, 3.0, 0.0]
        )


class SurfaceAndLabelTests(unittest.TestCase):
    def test_a_parametric_surface_follows_rotated_axes(self):
        axes = ThreeDAxes(unit_size=0.5).rotate(1.0, [1, 2, 3]).shift([1, 0, 2])
        surface = axes.get_parametric_surface(lambda u, v: [u, v, u * v], resolution=(5, 5))
        coords = np.array(axes.p2c(surface.get_points()))
        np.testing.assert_allclose(coords[2], coords[0] * coords[1], atol=1e-4)

    def test_number_labels_take_the_configured_size(self):
        for config, font_size, expected in (
            (dict(), None, 24), (dict(font_size=60), None, 60), (dict(font_size=60), 30, 30),
        ):
            line = NumberLine((0, 2), decimal_number_config=config)
            number = line.add_numbers(font_size=font_size)[0]
            self.assertEqual(number.get_font_size(), expected)

    def test_complex_numbers_without_decimals(self):
        number = DecimalNumber(1.2 - 2.7j, num_decimal_places=0)
        self.assertEqual(number.num_string, "1–3i")
        # An integer keeps every digit
        self.assertEqual(
            DecimalNumber(10**17 + 1, num_decimal_places=0, group_with_commas=False).num_string,
            str(10**17 + 1),
        )


class StreamLineTests(unittest.TestCase):
    def test_a_function_of_arrays_can_be_drawn_and_animated(self):
        def turn(coords):
            return np.stack([-coords[:, 1], coords[:, 0]], axis=1)

        axes = Axes((-1, 1), (-1, 1))
        lines = StreamLines(turn, axes, noise_factor=0, solution_time=1)
        for line in lines:
            radii = np.linalg.norm(line.get_points()[::2], axis=1)
            np.testing.assert_allclose(radii, radii[0], atol=0.02)
        animated = AnimatedStreamLines(lines, lag_range=0)
        animated.update(0.25, frame_rate=30)
        self.assertAlmostEqual(lines[0].time, 0.25)

    def test_a_copy_of_a_field_has_its_own_time(self):
        field = TimeVaryingVectorField(
            lambda coords, time: np.full(coords.shape, time), Axes((0, 1), (0, 1)),
            magnitude_range=(0, 5),
        )
        copy = field.copy()
        copy.update(1.0)
        self.assertEqual(field.time, 0)
        np.testing.assert_allclose(field.update_vectors().get_points()[6], field.sample_points[0])
        self.assertGreater(np.linalg.norm(copy.get_points()[6] - copy.sample_points[0]), 0.1)

if __name__ == "__main__":
    unittest.main()
