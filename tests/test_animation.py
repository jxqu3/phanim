"""Animations built by ``Mobject.animate``."""

from __future__ import annotations

import unittest

import numpy as np

from phanimlib import PI, RIGHT, UP, Square, Succession, VGroup


def _edge_ratio(make_animation, alpha: float) -> np.ndarray:
    """Length of each edge during the blend, relative to its start length."""
    animation = make_animation()
    animation.begin()
    animation.interpolate(alpha)
    start = animation.starting_mobject.get_points().copy()
    now = animation.mobject.get_points().copy()
    start_edges = np.linalg.norm(np.diff(start, axis=0), axis=1)
    now_edges = np.linalg.norm(np.diff(now, axis=0), axis=1)
    keep = start_edges > 1e-6
    return now_edges[keep] / start_edges[keep]


class SuccessionTests(unittest.TestCase):
    def test_a_jump_plays_what_it_passes_over(self):
        squares = VGroup(*(Square() for _ in range(3)))
        succession = Succession(*(square.animate.shift(RIGHT) for square in squares))
        succession.begin()
        succession.interpolate(1)
        succession.finish()
        for square in squares:
            np.testing.assert_allclose(square.get_center(), RIGHT, atol=1e-6)


class AnimateRotationTests(unittest.TestCase):
    def test_rotation_follows_the_arc(self):
        # A straight-line blend between two rotated copies shrinks the shape
        # toward the chord (0.707 at the halfway point of a quarter turn).
        for alpha in (0.25, 0.5, 0.75):
            ratios = _edge_ratio(
                lambda: Square(side_length=2.0).animate.rotate(PI / 2, axis=UP).build(),
                alpha,
            )
            np.testing.assert_allclose(ratios, 1.0, atol=1e-3)

    def test_shift_and_rotation_keep_the_shape(self):
        ratios = _edge_ratio(
            lambda: Square(side_length=2.0)
            .shift(RIGHT)
            .animate.shift(UP * 0.5)
            .rotate(PI / 2, axis=UP)
            .build(),
            0.5,
        )
        np.testing.assert_allclose(ratios, 1.0, atol=1e-3)

    def test_half_turn_about_a_tilted_axis(self):
        ratios = _edge_ratio(
            lambda: Square(side_length=2.0)
            .animate.rotate(PI, axis=np.array([1.0, 2.0, 3.0]))
            .build(),
            0.5,
        )
        np.testing.assert_allclose(ratios, 1.0, atol=1e-3)

    def test_explicit_path_arc_is_respected(self):
        builder = Square(side_length=2.0).animate.rotate(PI / 2, axis=UP)
        builder.set_anim_args(path_arc=0.0)
        animation = builder.build()
        self.assertEqual(animation.path_arc, 0.0)


if __name__ == "__main__":
    unittest.main()
