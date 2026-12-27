import colorsys
import copy
import math
import threading
import time
import unittest

import numpy as np
from colour import hex2rgb, rgb2hex
from scipy.spatial.transform import Rotation

from phanimlib import _phanim
from phanimlib.constants import OUT
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.three_dimensions import Square3D
from phanimlib.renderer.shader_source import (
    TEXTURE_KINDS,
    data_layout_code,
    resample_colors,
    texture_binding_code,
)
from phanimlib.renderer.uniform_block import (
    uniform_block_code,
    uniform_block_dtype,
)
from phanimlib.utils import bezier, color, space_ops
from phanimlib._engine import layout as engine_layout


def bernstein(points, t):
    """The point at t of the Bezier curve with these control points."""
    n = len(points) - 1
    return sum(
        ((1 - t) ** (n - k)) * (t ** k) * math.comb(n, k) * points[k]
        for k in range(n + 1)
    )


def all_pairs_disjoint(mins, maxs):
    """``boxes_are_disjoint``, asked of every pair; a flat box is given a little thickness."""
    thickness = 1e-6 * max((maxs.max(0) - mins.min(0)).max(), 1.0)
    maxs = np.where(maxs - mins < thickness, mins + thickness, maxs)
    return not any(
        np.all(np.minimum(maxs[i], maxs[j]) > np.maximum(mins[i], mins[j]))
        for i in range(len(mins)) for j in range(i)
    )


class CoreSpaceMathTests(unittest.TestCase):
    def test_norm_normalize_dist_and_cross(self):
        rng = np.random.default_rng(1234)
        for _ in range(25):
            a = rng.normal(size=int(rng.integers(1, 7)))
            b = rng.normal(size=a.shape)
            self.assertAlmostEqual(
                _phanim.space_norm(a), float(np.linalg.norm(a)), places=12
            )
            self.assertAlmostEqual(
                space_ops.get_norm(a), float(np.linalg.norm(a)), places=12
            )
            self.assertTrue(
                np.allclose(space_ops.normalize(a), a / np.linalg.norm(a), atol=1e-12)
            )
            if np.linalg.norm(a) > 1e-12:
                self.assertTrue(
                    np.allclose(_phanim.space_normalize(a), a / np.linalg.norm(a), atol=1e-12)
                )
            else:
                self.assertTrue(
                    np.allclose(_phanim.space_normalize(a, b), b, atol=1e-12)
                )
                self.assertTrue(
                    np.allclose(_phanim.space_normalize(a), np.zeros_like(a))
                )
            self.assertAlmostEqual(
                _phanim.space_get_dist(a, b),
                float(np.linalg.norm(b - a)),
                places=12,
            )
            self.assertTrue(
                np.allclose(_phanim.space_normalize(np.zeros_like(a), b), b)
            )

        v1 = rng.normal(size=3)
        v2 = rng.normal(size=3)
        self.assertTrue(np.allclose(_phanim.space_cross(v1, v2), np.cross(v1, v2), atol=1e-12))
        self.assertTrue(np.allclose(space_ops.cross(v1, v2), np.cross(v1, v2), atol=1e-12))
        batch_a = rng.normal(size=(6, 3))
        batch_b = rng.normal(size=(6, 3))
        self.assertTrue(np.allclose(_phanim.space_cross_batch(batch_a, batch_b).reshape(batch_a.shape), np.cross(batch_a, batch_b), atol=1e-12))
        self.assertTrue(np.allclose(space_ops.cross(batch_a, batch_b), np.cross(batch_a, batch_b), atol=1e-12))
        c2a = rng.normal(size=(5, 2))
        c2b = rng.normal(size=(5, 2))
        expected2 = c2a[:, 0] * c2b[:, 1] - c2a[:, 1] * c2b[:, 0]
        self.assertTrue(np.allclose(_phanim.space_cross2d_batch(c2a, c2b), expected2, atol=1e-12))

    def test_quaternions_and_rotations_match_scipy(self):
        rng = np.random.default_rng(99)
        for _ in range(25):
            q1 = rng.normal(size=4)
            q2 = rng.normal(size=4)
            q1 /= np.linalg.norm(q1)
            q2 /= np.linalg.norm(q2)
            x1, y1, z1, w1 = q1
            x2, y2, z2, w2 = q2
            expected_mult = np.array([
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2,
                w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ])
            self.assertTrue(
                np.allclose(_phanim.space_quaternion_mult(np.array([q1, q2])), expected_mult, atol=1e-12)
            )
            angle = float(rng.uniform(-math.pi, math.pi))
            axis = rng.normal(size=3)
            expected_q = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_quat()
            self.assertTrue(
                np.allclose(_phanim.space_quaternion_from_angle_axis(angle, axis), expected_q, atol=1e-12)
            )
            expected_matrix = Rotation.from_quat(q1).as_matrix()
            self.assertTrue(
                np.allclose(_phanim.space_rotation_matrix_from_quat(q1).reshape((3, 3)), expected_matrix, atol=1e-12)
            )
            rotvec = Rotation.from_quat(q1).as_rotvec()
            angle2 = float(np.linalg.norm(rotvec))
            axis2 = rotvec / angle2 if angle2 > 0 else np.full(3, np.nan)
            got_angle, got_axis = _phanim.space_angle_axis_from_quaternion(q1)
            self.assertAlmostEqual(got_angle, angle2, places=12)
            if angle2 > 0:
                self.assertTrue(np.allclose(got_axis, axis2, atol=1e-12))
            else:
                self.assertTrue(np.isnan(got_axis).all())
            self.assertTrue(
                np.allclose(_phanim.space_quaternion_conjugate(q1), [-q1[0], -q1[1], -q1[2], q1[3]])
            )
            vectors = rng.normal(size=(5, 3))
            rotated = _phanim.space_rotate_vectors(vectors, angle, axis).reshape(vectors.shape)
            expected_rot = vectors @ Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix().T
            self.assertTrue(np.allclose(rotated, expected_rot, atol=1e-12))
            vectors2 = rng.normal(size=(4, 2))
            rotated2 = _phanim.space_rotate_vectors(vectors2, angle, axis).reshape(vectors2.shape)
            c, s = math.cos(angle), math.sin(angle)
            expected2 = np.column_stack([
                vectors2[:, 0] * c - vectors2[:, 1] * s,
                vectors2[:, 0] * s + vectors2[:, 1] * c,
            ])
            self.assertTrue(np.allclose(rotated2, expected2, atol=1e-12))
            self.assertTrue(
                np.allclose(
                    _phanim.space_rotation_matrix_from_angle_axis(angle, axis).reshape((3, 3)),
                    Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix(),
                    atol=1e-12,
                )
            )

        angle = 0.7
        axis = np.array([0.3, -0.4, 0.5])
        self.assertTrue(
            np.allclose(
                space_ops.rotation_matrix(angle, axis),
                Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix(),
                atol=1e-12,
            )
        )
        self.assertTrue(
            np.allclose(
                space_ops.rotate_vector([1.0, 2.0, 3.0], angle, axis),
                np.dot([1.0, 2.0, 3.0], Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).as_matrix().T),
                atol=1e-12,
            )
        )
        q = np.array([0.1, 0.2, 0.3, 0.9])
        self.assertTrue(
            np.allclose(
                space_ops.rotation_matrix_transpose_from_quaternion(q),
                Rotation.from_quat(q).as_matrix(),
                atol=1e-12,
            )
        )
        self.assertTrue(
            np.allclose(
                space_ops.rotation_matrix_from_quaternion(q),
                Rotation.from_quat(q).as_matrix().T,
                atol=1e-12,
            )
        )
        v1 = np.array([0.2, 0.7, -0.3])
        v2 = np.array([-0.5, 0.1, 0.8])
        axis = np.cross(v1, v2)
        turn = math.acos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        expected_rot_between = Rotation.from_rotvec(turn * axis / np.linalg.norm(axis)).as_matrix()
        self.assertTrue(
            np.allclose(space_ops.rotation_between_vectors(v1, v2), expected_rot_between, atol=1e-12)
        )

    def test_angle_projection_normal_and_lines(self):
        rng = np.random.default_rng(7)
        for _ in range(15):
            v1 = rng.normal(size=3)
            v2 = rng.normal(size=3)
            p = rng.normal(size=3)
            self.assertAlmostEqual(space_ops.angle_of_vector(v1[:2]), math.atan2(v1[1], v1[0]), places=12)
            expected_angle = math.acos(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
            expected_project = p - np.dot(p, v2) * v2
            normal = np.cross(v1, v2)
            expected_normal = normal / np.linalg.norm(normal)
            self.assertAlmostEqual(space_ops.angle_between_vectors(v1, v2), expected_angle, places=12)
            self.assertTrue(np.allclose(space_ops.project_along_vector(p, v2), expected_project, atol=1e-12))
            self.assertTrue(np.allclose(space_ops.get_unit_normal(v1, v2, 1e-6), expected_normal, atol=1e-12))
            self.assertAlmostEqual(space_ops.get_norm(v1), float(np.linalg.norm(v1)), places=12)
            self.assertAlmostEqual(space_ops.get_dist(v1, v2), float(np.linalg.norm(v2 - v1)), places=12)
        arr = rng.normal(size=(4, 3))
        expected_norm = arr / np.where(
            np.sqrt((arr * arr).sum(1))[:, None] == 0, 1, np.sqrt((arr * arr).sum(1))[:, None]
        )
        self.assertTrue(np.allclose(space_ops.normalize_along_axis(arr, 1), expected_norm, atol=1e-12))
        self.assertTrue(np.allclose(_phanim.space_normalize_along_axis_rows(arr).reshape(arr.shape), expected_norm, atol=1e-12))
        pts = rng.normal(size=(6, 3))
        expected_len = float(np.sqrt((np.diff(pts, axis=0) ** 2).sum(1)).sum())
        self.assertAlmostEqual(space_ops.poly_line_length(pts), expected_len, places=12)

        line1 = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0]])
        line2 = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
        expected_inter = space_ops.line_intersection(line1, line2)
        self.assertTrue(np.allclose(expected_inter, [1.0, 1.0, 0.0], atol=1e-12))
        self.assertTrue(np.allclose(_phanim.space_line_intersection(line1, line2), [1.0, 1.0, 0.0]))
        self.assertTrue(
            np.allclose(
                _phanim.space_find_intersection(
                    np.array([0.0, 0.0]), np.array([1.0, 0.0]),
                    np.array([1.0, -1.0]), np.array([0.0, 1.0]), 1e-5,
                ),
                [1.0, 0.0],
                atol=1e-12,
            )
        )
        p0 = np.array([0.0, 0.0, 0.0])
        v0 = np.array([1.0, 0.0, 0.0])
        p1 = np.array([1.0, -1.0, 0.0])
        v1 = np.array([0.0, 1.0, 0.0])
        self.assertTrue(
            np.allclose(
                _phanim.space_find_intersection(p0, v0, p1, v1, 1e-5),
                [1.0, 0.0, 0.0],
                atol=1e-12,
            )
        )
        a = np.array([0.0, 0.0])
        b = np.array([2.0, 0.0])
        p = np.array([1.0, 1.5])
        self.assertTrue(
            np.allclose(_phanim.space_closest_point_on_line(a, b, p), [1.0, 0.0], atol=1e-12)
        )
        self.assertTrue(
            np.allclose(space_ops.get_closest_point_on_line(a, b, p), [1.0, 0.0], atol=1e-12)
        )
        path = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        self.assertTrue(
            space_ops.line_intersects_path(np.array([0.0, 0.0]), np.array([2.0, 0.0]), path)
        )
        self.assertFalse(
            space_ops.line_intersects_path(np.array([0.0, 3.0]), np.array([2.0, 3.0]), path)
        )

    def test_boxes_are_disjoint_including_flat_boxes(self):
        rng = np.random.default_rng(432)
        cases = [
            (np.array([[0.0, 0.0], [1.0, 0.0]], dtype=float), np.array([[1.0, 1.0], [2.0, 1.0]], dtype=float)),
            (np.array([[0.0, 0.0], [0.5, 0.0]], dtype=float), np.array([[1.0, 0.0], [1.5, 1.0]], dtype=float)),
            (np.array([[0.0, 0.0, 0.0], [0.2, 0.2, 0.0]], dtype=float), np.array([[1.0, 1.0, 0.0], [1.2, 1.2, 0.0]], dtype=float)),
            (np.array([[0.0, 0.0], [0.5, 0.5]], dtype=float), np.array([[1.0, 1.0], [1.5, 1.5]], dtype=float)),
        ]
        for _ in range(15):
            n = int(rng.integers(2, 8))
            mins = rng.normal(size=(n, 3))
            sizes = rng.uniform(0.0, 1.5, size=(n, 3))
            maxs = mins + sizes
            cases.append((mins, maxs))
        for mins, maxs in cases:
            expected = all_pairs_disjoint(mins, maxs)
            actual = space_ops.boxes_are_disjoint(mins, maxs)
            self.assertEqual(actual, expected)
            self.assertEqual(bool(_phanim.space_boxes_are_disjoint(mins, maxs)), expected)


class CoreBezierTests(unittest.TestCase):
    def assert_part_of_curve(self, part, points, a, b):
        """``part`` runs over the curve of ``points`` from a to b."""
        for t in np.linspace(0.0, 1.0, 7):
            np.testing.assert_allclose(
                bernstein(part, t), bernstein(points, a + (b - a) * t), atol=1e-10,
            )

    def test_interpolate_mid_inverse_parity(self):
        rng = np.random.default_rng(11)
        for _ in range(10):
            start = rng.normal(size=(4, 3))
            end = rng.normal(size=(4, 3))
            alpha = float(rng.uniform(-0.5, 1.5))
            expected = (1 - alpha) * start + alpha * end
            self.assertTrue(np.allclose(bezier.interpolate(start, end, alpha), expected, atol=1e-12))
            self.assertTrue(np.allclose(_phanim.bezier_interpolate_flat(start.ravel(), end.ravel(), alpha), expected.ravel(), atol=1e-12))
            alphas = rng.uniform(-0.5, 1.5, size=start.shape)
            expected = (1 - alphas) * start + alphas * end
            self.assertTrue(np.allclose(bezier.interpolate(start, end, alphas), expected, atol=1e-12))
            expected_mid = (start + end) / 2.0
            self.assertTrue(np.allclose(bezier.mid(start, end), expected_mid, atol=1e-12))
            self.assertTrue(np.allclose(bezier.inverse_interpolate(start, end + 1.0, end), np.true_divide(end - start, (end + 1.0) - start), atol=1e-12))
            scalar_inverse = bezier.inverse_interpolate(-2.0, 3.0, start)
            self.assertTrue(np.allclose(scalar_inverse, (start + 2.0) / 5.0, atol=1e-12))

    def test_bezier_eval_partial_and_handles(self):
        rng = np.random.default_rng(12)
        for dim in (2, 3):
            for rows in (2, 3, 5):
                points = rng.normal(size=(rows, dim))
                t = float(rng.uniform(-0.2, 1.2))
                expected = bernstein(points, t)
                self.assertTrue(np.allclose(_phanim.bezier_eval_flat(points, t), expected, atol=1e-12))
                self.assertTrue(np.allclose(bezier.bezier(points)(t), expected, atol=1e-12))
                a = float(rng.uniform(0.0, 0.6))
                b = float(rng.uniform(a + 0.01, 1.0))
                got_partial = _phanim.bezier_partial(points, a, b).reshape(rows, dim)
                self.assert_part_of_curve(got_partial, points, a, b)
                for given in (points, [row for row in points]):
                    self.assert_part_of_curve(np.array(bezier.partial_bezier_points(given, a, b)), points, a, b)

            points = rng.normal(size=(3, dim))
            a = float(rng.uniform(0.0, 0.7))
            b = float(rng.uniform(a + 0.01, 1.0))
            got_q = _phanim.bezier_partial_quadratic(points, a, b).reshape(3, dim)
            self.assert_part_of_curve(got_q, points, a, b)
            for given in (points, [row for row in points]):
                self.assert_part_of_curve(np.array(bezier.partial_quadratic_bezier_points(given, a, b)), points, a, b)

        arc = bezier.quadratic_bezier_points_for_arc(1.7, 6)
        self.assertEqual(arc.shape, (13, 3))
        angle = 1.7
        n = 6
        theta = angle / n
        angles = np.linspace(0, angle, 2 * n + 1)
        expected_arc = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(2 * n + 1)])
        expected_arc[1::2, :2] /= np.cos(theta / 2)
        self.assertTrue(np.allclose(arc, expected_arc, atol=1e-12))
        self.assertTrue(np.allclose(_phanim.bezier_arc(angle, n).reshape(13, 3), expected_arc, atol=1e-12))

        # Through evenly spaced points of a parabola the handles are where its tangents meet
        x = np.arange(6.0)
        parabola = np.column_stack([x, x ** 2])
        expected_handles = np.column_stack([x[:-1] + 0.5, x[:-1] * x[1:]])
        got_handles = bezier.approx_smooth_quadratic_bezier_handles(parabola)
        self.assertTrue(np.allclose(got_handles, expected_handles, atol=1e-12))
        self.assertTrue(np.allclose(_phanim.bezier_approx_handles(parabola).reshape(5, 2), expected_handles, atol=1e-12))


    def test_smooth_handles_of_open_and_closed_paths(self):
        points = np.random.default_rng(5).normal(size=(9, 3))
        for closed in (False, True):
            if closed:
                points[-1] = points[0]
            h1, h2 = bezier.get_smooth_cubic_bezier_handle_points(points)
            # First and second derivatives on both sides of each joint
            out1, in1 = h1 - points[:-1], points[1:] - h2
            out2, in2 = points[:-1] - 2 * h1 + h2, points[1:] - 2 * h2 + h1
            np.testing.assert_allclose(out1[1:], in1[:-1], atol=1e-12)
            np.testing.assert_allclose(out2[1:], in2[:-1], atol=1e-12)
            if closed:
                np.testing.assert_allclose(out1[0], in1[-1], atol=1e-12)
                np.testing.assert_allclose(out2[0], in2[-1], atol=1e-12)
            else:
                np.testing.assert_allclose([out2[0], in2[-1]], 0, atol=1e-12)


class CoreColorTests(unittest.TestCase):
    def test_hex_rgb_round_trip_and_errors(self):
        for text in ("#abc", "#ABC", "#123456", "#a1B2c3", "#000000", "#ffffff"):
            expected = np.array(hex2rgb(text))
            self.assertTrue(np.allclose(color.hex_to_rgb(text), expected, atol=1e-15))
            self.assertTrue(np.allclose(_phanim.color_hex_to_rgb(text), expected, atol=1e-15))
        for text in ("123456", "#12", "#1234", "#12345678", "#zzzzzz"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    color.hex_to_rgb(text)
        rng = np.random.default_rng(5)
        samples = list(rng.uniform(0.0, 1.0, size=(20, 3))) + [
            np.array([0.0, 0.5, 1.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.5, 0.5, 0.5]),
        ]
        for rgb in samples:
            expected = rgb2hex(tuple(rgb), force_long=True).upper()
            self.assertEqual(color.rgb_to_hex(rgb), expected)
            self.assertEqual(_phanim.color_rgb_to_hex(np.asarray(rgb)), expected)
            hsv = _phanim.color_rgb_to_hsv(np.asarray(rgb))
            self.assertTrue(np.allclose(hsv, colorsys.rgb_to_hsv(*rgb), atol=1e-12))
            self.assertTrue(np.allclose(_phanim.color_hsv_to_rgb(hsv), rgb, atol=1e-12))
        for hue in (0.0, 0.17, 0.5, 0.83, 1.0):
            hsv = np.array([hue, 0.64, 0.81])
            self.assertTrue(
                np.allclose(_phanim.color_hsv_to_rgb(hsv), colorsys.hsv_to_rgb(*hsv), atol=1e-12)
            )

    def test_colors_brighter_than_one(self):
        bright = color.rgb_to_color([3, 1, 1])
        self.assertTrue(np.allclose(color.color_to_rgb(bright), [3, 1, 1]))
        self.assertTrue(np.allclose(color.color_to_rgb(copy.deepcopy(bright)), [3, 1, 1]))
        self.assertNotEqual(bright, color.rgb_to_color([6, 2, 2]))
        # A hex code cannot be that bright, but keeps the hue
        self.assertEqual(color.color_to_hex(bright), "#FF5555")
        self.assertEqual(color.rgb_to_hex([3, 1, 1]), "#FF5555")
        self.assertTrue(np.allclose(color.color_to_rgb(color.invert_color(bright)), 0))
        middle = color.interpolate_color(bright, "#000000", 0.5)
        self.assertTrue(np.allclose(color.color_to_rgb(middle), np.array([3, 1, 1]) / 2 ** 0.5))
        # Mobjects hand it on
        for mob in (Square(fill_opacity=1), Square(), Square3D()):
            with self.subTest(mob=mob):
                mob.set_color(bright)
                self.assertTrue(np.allclose(
                    color.color_to_rgb(mob.copy().set_color("#000000").match_color(mob).get_color()),
                    [3, 1, 1],
                ))
        # Rounding does not count, and what is no color is still white
        self.assertEqual(color.rgb_to_color([1 + 1e-9, 0, 0]).get_hex_l(), "#ff0000")
        for rgb in ([np.nan, 0, 0], [np.inf, 0, 0], [2, -1, 0]):
            self.assertEqual(color.rgb_to_color(rgb).get_hex_l(), "#ffffff")

    def test_resample_and_colormap_lookup(self):
        rng = np.random.default_rng(6)
        colors = rng.uniform(0.0, 1.0, size=(5, 3))
        count = 9
        expected = []
        last = len(colors) - 1
        for index in range(count):
            position = index * last / (count - 1)
            low = min(int(position), last)
            high = min(low + 1, last)
            weight = position - low
            expected.append(tuple(colors[low] + (colors[high] - colors[low]) * weight))
        expected = np.array(expected)
        self.assertTrue(np.allclose(np.asarray(resample_colors(colors, count)), expected, atol=1e-12))
        self.assertTrue(np.allclose(_phanim.color_resample(colors, count).reshape(count, 3), expected, atol=1e-12))

        hexes = ["#ff0000", "#00ff00", "#0000ff", "#ffffff"]
        rgbas = np.array([
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ])
        values = np.array([-0.5, 0.0, 0.1, 0.33, 0.99, 1.0, 2.0])
        function = color.get_colormap_from_colors(hexes)
        mapped = function(values)
        clipped = np.clip(values, 0.0, 1.0)
        scaled = clipped * (len(rgbas) - 1)
        indices = scaled.astype(int)
        next_indices = np.clip(indices + 1, 0, len(rgbas) - 1)
        fraction = (scaled % 1)[:, None]
        expected_manual = rgbas[indices] * (1 - fraction) + rgbas[next_indices] * fraction
        self.assertTrue(np.allclose(mapped, expected_manual, atol=1e-12))
        self.assertTrue(np.allclose(_phanim.color_lookup(rgbas, values).reshape(len(values), 4), expected_manual, atol=1e-12))


class CoreLayoutAndBridgeTests(unittest.TestCase):
    def test_layout_descriptor_and_codes(self):
        dtypes = [
            uniform_block_dtype(("is_fixed_in_frame", 1), ("shading", 3), ("style_params", 4)),
            uniform_block_dtype(("is_fixed_in_frame", 1), ("colors", 4, 9), ("style_params_extra", 4, 3)),
        ]
        for dtype in dtypes:
            descriptor = engine_layout.describe_layout(dtype)
            self.assertEqual(descriptor["record_size"], dtype.itemsize)
            self.assertEqual([field["name"] for field in descriptor["fields"]], list(dtype.names))
            for field in descriptor["fields"]:
                self.assertEqual(field["offset"], dtype.fields[field["name"]][1])
                self.assertEqual(field["size"], dtype.fields[field["name"]][0].itemsize)
                self.assertEqual(field["kind"], "f32")
        self.assertEqual(data_layout_code(dtypes[1]), "\n".join([
            "const DATA_STRIDE: u32 = 52u;",
            "const DATA_OFFSET_is_fixed_in_frame: u32 = 0u;",
            "const DATA_OFFSET__pad1: u32 = 1u;",
            "const DATA_OFFSET_colors: u32 = 4u;",
            "const DATA_OFFSET_style_params_extra: u32 = 40u;",
        ]))
        self.assertEqual(uniform_block_code(dtypes[1]), "\n".join([
            "    is_fixed_in_frame: f32,",
            "    colors: array<vec4f, 9>,",
            "    style_params_extra: array<vec4f, 3>,",
        ]))
        self.assertIn("    shading: vec3f,", uniform_block_code(dtypes[0]))
        with self.assertRaises(ValueError):
            _phanim.layout_validate('{"record_size": 8, "fields": [{"name": "a", "offset": 4, "size": 8, "shape": [2], "kind": "f32"}]}')
        with self.assertRaises(ValueError):
            _phanim.layout_validate('{"record_size": 8, "fields": [{"name": "a", "offset": 0, "size": 4, "shape": [1], "kind": "f32"}, {"name": "a", "offset": 4, "size": 4, "shape": [1], "kind": "f32"}]}')

    def test_array_round_trip_in_place_and_output(self):
        source = np.arange(12.0, dtype=np.float64)
        view = source[::2]
        self.assertAlmostEqual(_phanim.array_sum_squares(view), float(np.sum(view * view)), places=12)
        before_ptr = source.__array_interface__["data"][0]
        _phanim.array_add_inplace(source, 1.5)
        self.assertEqual(source.__array_interface__["data"][0], before_ptr)
        self.assertTrue(np.allclose(source, np.arange(12.0) + 1.5))
        generated = _phanim.array_linspace(-1.0, 2.0, 7)
        self.assertTrue(np.allclose(generated, np.linspace(-1.0, 2.0, 7), atol=1e-12))

    def test_error_mapping_and_panic_guard(self):
        with self.assertRaises(ValueError):
            _phanim.color_hex_to_rgb("not-a-color")
        with self.assertRaises(ValueError):
            _phanim.color_rgb_to_hex(np.array([2.0, 0.0, 0.0]))
        with self.assertRaises(RuntimeError):
            _phanim.space_line_intersection(
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                np.array([[0.0, 1.0], [1.0, 2.0]]),
            )
        with self.assertRaises(ValueError):
            _phanim.space_cross(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            _phanim.ExprProgram("{not json")
        with self.assertRaises(RuntimeError) as ctx:
            _phanim.test_panic()
        self.assertIn("internal Rust panic", str(ctx.exception))
        self.assertEqual(_phanim.ping(), "pong")

    def test_texture_kind_table_is_shared_with_python(self):
        # The table lives in Rust (phanim_render::resources::TEXTURE_KINDS); Python
        # reads it through the extension instead of keeping a second copy.
        self.assertEqual(
            TEXTURE_KINDS,
            {
                "2d": ("texture_2d<f32>", "2d"),
                "2d-array": ("texture_2d_array<f32>", "2d-array"),
                "2d-light": ("texture_2d<f32>", "2d"),
            },
        )
        self.assertEqual(
            list(_phanim.texture_kinds()),
            [(name, *kinds) for name, kinds in TEXTURE_KINDS.items()],
        )
        code = texture_binding_code(("A", "B"), ("2d", "2d-array"))
        self.assertIn("var A: texture_2d<f32>;", code)
        self.assertIn("var B: texture_2d_array<f32>;", code)
        with self.assertRaises(ValueError):
            texture_binding_code(("C",), ("cube",))

    def test_rotate_vector_accepts_single_and_batched_vectors(self):
        cases = [
            ([1.0, 0.0], (), [0.0, 1.0]),
            ([[1.0, 0.0], [0.0, 1.0]], (), [[0.0, 1.0], [-1.0, 0.0]]),
            ([1.0, 0.0, 0.0], (OUT,), [0.0, 1.0, 0.0]),
            (
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], (OUT,),
                [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
            ),
        ]
        for vectors, axis, expected in cases:
            with self.subTest(vectors=vectors):
                result = space_ops.rotate_vector(np.array(vectors), math.pi / 2, *axis)
                np.testing.assert_allclose(result, expected, atol=1e-8)

    def test_gil_release_and_threaded_calls(self):
        stop = threading.Event()
        stamps = []

        def worker():
            while not stop.is_set():
                stamps.append(time.perf_counter())
                time.sleep(0.0005)

        thread = threading.Thread(target=worker)
        thread.start()
        while not stamps:
            time.sleep(0.001)
        start = time.perf_counter()
        _phanim.gil_check_spin(200_000_000)
        end = time.perf_counter()
        stop.set()
        thread.join(timeout=2.0)
        # Stamps next to the ends could be from just before or after the call
        quarter = (end - start) / 4
        self.assertTrue(
            any(start + quarter < stamp < end - quarter for stamp in stamps),
            f"no other thread ran during a call of {end - start:.3f} s",
        )

        errors = []

        def call_extension():
            try:
                for _ in range(100):
                    got = _phanim.space_rotate_vectors(
                        np.array([[1.0, 0.0, 0.0]]), math.pi / 2, np.array([0.0, 0.0, 1.0])
                    )
                    if not np.allclose(got, [0.0, 1.0, 0.0], atol=1e-12):
                        errors.append(got)
            except Exception as error:  # pragma: no cover - assertion reports it
                errors.append(error)

        threads = [threading.Thread(target=call_extension) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
