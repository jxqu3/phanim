"""Animations built by ``Mobject.animate``."""

from __future__ import annotations

import unittest

import numpy as np

from phanimlib import (
    PI, RIGHT, UP, AnimationGroup, FadeTransform, Restore, Square, Succession, VGroup,
    linear, there_and_back,
)
from phanimlib.scene.scene import Scene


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

    def test_each_animation_takes_its_own_time(self):
        squares = VGroup(Square(), Square())
        succession = Succession(*(
            square.animate(run_time=time, rate_func=linear).shift(RIGHT)
            for square, time in zip(squares, (3, 1))
        ))
        self.assertEqual(succession.run_time, 4)
        succession.begin()
        for alpha, first, second in ((0.375, 0.5, 0), (0.75, 1, 0), (0.875, 1, 0.5)):
            succession.interpolate(alpha)
            shown = [square.get_x() for square in squares]
            np.testing.assert_allclose(shown, [first, second], atol=1e-6)

    def test_a_rate_function_may_lead_back(self):
        squares = VGroup(Square(), Square())
        succession = Succession(
            *(square.animate(rate_func=linear).shift(RIGHT) for square in squares),
            rate_func=lambda t: 1 - abs(2 * t - 1),
        )
        succession.begin()
        for alpha, shown in ((0.375, (1, 0.5)), (0.5, (1, 1)), (0.875, (0.5, 0))):
            succession.interpolate(alpha)
            np.testing.assert_allclose([s.get_x() for s in squares], shown, atol=1e-6)
        succession.finish()
        np.testing.assert_allclose([s.get_x() for s in squares], 0, atol=1e-6)


class AnimationGroupTests(unittest.TestCase):
    def test_the_rate_function_of_a_group_applies(self):
        square = Square()
        group = AnimationGroup(
            square.animate(rate_func=linear).shift(RIGHT), rate_func=there_and_back,
        )
        group.begin()
        group.interpolate(0.5)
        self.assertAlmostEqual(square.get_x(), 1, places=5)
        group.interpolate(1)
        group.finish()
        self.assertAlmostEqual(square.get_x(), 0, places=5)

    def test_a_lag_ratio_given_later_spreads_the_animations(self):
        def group(**kwargs):
            return AnimationGroup(*(Square().animate.shift(RIGHT) for _ in range(3)), **kwargs)

        self.assertEqual(group().update_rate_info(lag_ratio=0.5).run_time, 2)
        fixed = group(run_time=5).update_rate_info(lag_ratio=0.5)
        self.assertEqual((fixed.run_time, fixed.max_end_time), (5, 2))


class FadeTransformTests(unittest.TestCase):
    def test_the_saved_state_of_the_mobject_is_kept(self):
        scene = Scene(file_writer_config={"write_to_movie": False, "quiet": True})
        square = Square().save_state()
        square.shift(RIGHT)
        scene.play(FadeTransform(square, Square().shift(UP)), run_time=0.1)
        self.assertAlmostEqual(square.get_x(), 1, places=5)
        scene.play(Restore(square), run_time=0.1)
        self.assertAlmostEqual(square.get_x(), 0, places=5)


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
