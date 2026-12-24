"""
Wave-optics patterns: argument checks, uniform handling, and the shader's formulas
against NumPy. The rendered tests need a GPU adapter and are skipped without one.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity  # noqa: E402
from phanimlib import (  # noqa: E402
    FRAME_WIDTH,
    PI,
    RED,
    WHITE,
    AiryPattern,
    Camera,
    SlitPattern,
    WaveSources,
)

RESOLUTION = (480, 270)


def scan_line(mobject) -> np.ndarray:
    """The middle row of a frame with the mobject in it, red channel"""
    camera = Camera(resolution=RESOLUTION)
    camera.capture(mobject)
    image = np.asarray(camera.get_image().convert("RGB"), dtype=np.float64)
    return image[RESOLUTION[1] // 2, :, 0]


def physical_offsets(width: float, screen_width: float) -> tuple[slice, np.ndarray]:
    """The columns the rectangle covers, and where each sits on its screen"""
    columns = (np.arange(RESOLUTION[0]) + 0.5) / RESOLUTION[0] * FRAME_WIDTH
    scene_x = columns - FRAME_WIDTH / 2
    # Stay off the edge pixels, which antialiasing blends with the background
    inside = np.flatnonzero(np.abs(scene_x) < width / 2 - 0.1)
    span = slice(inside[0], inside[-1] + 1)
    return span, scene_x[span] / width * screen_width


def displayed(intensity: np.ndarray) -> np.ndarray:
    intensity = np.clip(intensity, 0, 1)
    return 255 * np.where(
        intensity <= 0.0031308,
        12.92 * intensity,
        1.055 * intensity ** (1 / 2.4) - 0.055,
    )


def bessel_j1(x: np.ndarray) -> np.ndarray:
    """By its integral form, independent of the polynomials the shader uses"""
    steps = 2000
    tau = (np.arange(steps) + 0.5) * np.pi / steps
    return np.cos(tau - np.multiply.outer(x, np.sin(tau))).mean(axis=-1)


class WaveOpticsArgumentTests(unittest.TestCase):
    def test_invalid_arguments_raise(self):
        cases = (
            lambda: SlitPattern(wavelength=0),
            lambda: SlitPattern(n_slits=0),
            lambda: SlitPattern(n_slits=2.5),
            lambda: SlitPattern(separation=-1),
            lambda: AiryPattern(aperture=0),
            lambda: WaveSources(sources=[]),
            lambda: WaveSources(sources=[(0, 0)] * 17),
            lambda: WaveSources(sources=[(0,)]),
            lambda: WaveSources(display="amplitude"),
        )
        for index, build in enumerate(cases):
            with self.subTest(case=index), self.assertRaises(ValueError):
                build()

    def test_copy_and_animate_carry_uniforms(self):
        sources = WaveSources(sources=[(1, 2, 0.5, PI)])
        copy = sources.copy()
        np.testing.assert_allclose(copy.uniforms["sources"][0], [1, 2, 0.5, PI], rtol=1e-6)
        slits = SlitPattern(color=RED)
        target = slits.animate.set_wavelength(650).set_separation(60).build().mobject
        self.assertEqual(float(target.uniforms["wavelength"]), 550)
        self.assertEqual(float(target.target.uniforms["wavelength"]), 650)
        self.assertEqual(float(target.target.uniforms["separation"]), 60)
        self.assertEqual(float(target.target.uniforms["color"][3]), 1)

    def test_oscillation_advances_the_phase(self):
        sources = WaveSources().start_oscillating(frequency=0.25)
        sources.update(dt=1.0)
        self.assertAlmostEqual(sources.get_phase(), PI / 2, places=5)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter")
class WaveOpticsRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def assert_matches(self, rendered, expected):
        error = np.abs(rendered - expected)
        self.assertLess(error.mean(), 2.0)
        self.assertLess(error.max(), 8.0)

    def test_slit_screen_follows_the_fraunhofer_formula(self):
        for n_slits in (1, 2, 4):
            with self.subTest(n_slits=n_slits):
                pattern = SlitPattern(
                    n_slits=n_slits, separation=60, screen_width=0.08,
                    color=WHITE, width=10,
                )
                span, x = physical_offsets(10, 0.08)
                sine = x / np.hypot(x, 1.0)
                alpha = np.pi * 20e-6 * sine / 550e-9
                beta = np.pi * 60e-6 * sine / 550e-9
                intensity = np.sinc(alpha / np.pi) ** 2
                intensity *= (
                    np.sin(n_slits * beta) / (n_slits * np.sin(beta))
                ) ** 2
                self.assert_matches(scan_line(pattern)[span], displayed(intensity))

    def test_airy_rings_follow_the_bessel_formula(self):
        pattern = AiryPattern(color=WHITE, brightness=4, width=6, height=6)
        span, x = physical_offsets(6, 0.05)
        argument = np.pi * 100e-6 * np.abs(x) / np.hypot(x, 1.0) / 550e-9
        # The middle row sits half a pixel off the center, far too little to matter
        intensity = 4 * (2 * bessel_j1(argument) / argument) ** 2
        self.assert_matches(scan_line(pattern)[span], displayed(intensity))

    def test_opposite_sources_cancel_on_the_center_line(self):
        pattern = WaveSources(
            sources=[(-1, 0), (1, 0, 1, PI)], display="intensity", color=WHITE,
        )
        row = scan_line(pattern)
        middle = RESOLUTION[0] // 2
        self.assertLess(row[middle - 1:middle + 1].max(), 40)
        self.assertGreater(row.max(), 100)


if __name__ == "__main__":
    unittest.main()
