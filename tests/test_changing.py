import unittest

import numpy as np

from phanimlib.mobject.changing import TracedPath
from phanimlib.mobject.types.vectorized_mobject import VMobject


class TracedPathTests(unittest.TestCase):
    def test_anchors_follow_the_stride(self):
        index = [0]

        def point():
            index[0] += 1
            return np.array([index[0] * 0.01, 0.0, 0.0])

        path = TracedPath(point, time_per_anchor=1.0 / 15)
        for _ in range(240):
            path.update_path(1.0 / 60)

        # Four seconds at 15 anchors per second, not one per frame.
        self.assertGreaterEqual(len(path.traced_points), 55)
        self.assertLessEqual(len(path.traced_points), 65)

    def test_an_infinite_trace_tapers_over_its_whole_length(self):
        index = [0]

        def point():
            index[0] += 1
            return np.array([index[0], np.sin(index[0]), 0.0])

        path = TracedPath(point, time_per_anchor=1.0, stroke_width=(0, 10))
        for _ in range(30):
            path.update_path(1.0)
        widths = path.data["stroke_width"][:, 0]
        np.testing.assert_allclose(widths, np.linspace(0, 10, len(widths)), atol=1e-4)

    def test_infinite_trace_matches_a_full_smooth_rebuild(self):
        index = [0]

        def point():
            index[0] += 1
            angle = index[0] * 0.07
            return np.array([np.cos(angle), np.sin(angle), 0.0])

        path = TracedPath(point)
        for _ in range(300):
            path.update_path(1.0 / 60)

        # Appending re-solves only the tail; the frozen prefix has to be
        # identical to solving the whole history in one go.
        reference = VMobject().set_points_smoothly(path.traced_points)
        np.testing.assert_allclose(
            path.get_points(), reference.get_points(), atol=1e-6,
        )

    def test_finite_trace_keeps_a_bounded_window(self):
        index = [0]

        def point():
            index[0] += 1
            return np.array([index[0] * 0.01, 0.0, 0.0])

        path = TracedPath(point, time_traced=0.5)
        for _ in range(600):
            path.update_path(1.0 / 60)

        relevant = max(2, int(0.5 / (1.0 / 15) + 0.5))
        self.assertLessEqual(len(path.traced_points), 10 * relevant)


if __name__ == "__main__":
    unittest.main()
