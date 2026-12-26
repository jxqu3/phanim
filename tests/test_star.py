import unittest

import numpy as np

from phanimlib.mobject.three_dimensions import Star


class StarTests(unittest.TestCase):
    def test_star_forced_color(self):
        star = Star(resolution=(21, 11))
        self.assertIs(star.set_forced_color("#00ff00"), star)
        np.testing.assert_allclose(star.uniforms["forced_color"], [0.0, 1.0, 0.0], atol=1e-5)
        self.assertAlmostEqual(float(star.uniforms["use_forced_color"]), 1.0)

        star.clear_forced_color()
        self.assertIsNone(star.forced_color)
        self.assertAlmostEqual(float(star.uniforms["use_forced_color"]), 0.0)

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


if __name__ == "__main__":
    unittest.main()
