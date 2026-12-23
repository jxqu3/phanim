import unittest

import numpy as np

from phanimlib.mobject.three_dimensions import Star


class StarTests(unittest.TestCase):
    def test_star_setters_update_uniforms(self):
        star = Star(resolution=(21, 11))
        self.assertIs(star.set_temperature(8000.0), star)
        self.assertAlmostEqual(float(star.uniforms["temperature"]), 8000.0)

        self.assertIs(star.set_forced_color("#00ff00"), star)
        np.testing.assert_allclose(star.uniforms["forced_color"], [0.0, 1.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(star.uniforms["use_forced_color"]), 1.0)

        star.clear_forced_color()
        self.assertIsNone(star.forced_color)
        self.assertAlmostEqual(float(star.uniforms["use_forced_color"]), 0.0)

        star.set_granulation(0.8)
        star.set_activity(0.5)
        star.set_rotation_speed(-0.1)
        star.set_glow(0.7)
        star.set_seed(3.0)
        self.assertAlmostEqual(float(star.uniforms["granulation"]), 0.8)
        self.assertAlmostEqual(float(star.uniforms["activity"]), 0.5)
        self.assertAlmostEqual(float(star.uniforms["rotation_speed"]), -0.1)
        self.assertAlmostEqual(float(star.uniforms["glow"]), 0.7)
        self.assertAlmostEqual(float(star.uniforms["seed"]), 3.0)

        forced = Star(forced_color=(0.2, 0.9, 0.3), resolution=(21, 11))
        np.testing.assert_allclose(forced.uniforms["forced_color"], [0.2, 0.9, 0.3])
        self.assertAlmostEqual(float(forced.uniforms["use_forced_color"]), 1.0)

    def test_star_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            Star(temperature=0.0)
        with self.assertRaises(ValueError):
            Star(temperature=float("nan"))
        with self.assertRaises(ValueError):
            Star(granulation=float("inf"))
        star = Star(resolution=(21, 11))
        with self.assertRaises(ValueError):
            star.set_temperature(-5.0)

    def test_star_animations_compose_without_clobbering(self):
        star = Star(resolution=(21, 11))
        temp_anim = star.animate.set_temperature(9000.0).build()
        temp_anim.begin()
        color_anim = star.animate.set_forced_color("#00ff00").set_granulation(0.9).build()
        color_anim.begin()
        temp_anim.interpolate(0.5)
        color_anim.interpolate(0.5)
        temp_anim.interpolate(0.8)
        self.assertAlmostEqual(
            float(star.uniforms["temperature"]),
            5778.0 + (9000.0 - 5778.0) * temp_anim.rate_func(0.8),
            places=2,
        )
        np.testing.assert_allclose(star.uniforms["forced_color"], [0.5, 1.0, 0.5], atol=1e-5)
        self.assertAlmostEqual(float(star.uniforms["use_forced_color"]), 0.5)
        self.assertAlmostEqual(
            float(star.uniforms["granulation"]),
            0.6 + 0.3 * color_anim.rate_func(0.5),
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
