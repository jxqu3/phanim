import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.constants import DEG


def rotation_of(frame: CameraFrame) -> Rotation:
    return Rotation.from_quat(frame.uniforms["orientation"])


def blended(start: CameraFrame, end: CameraFrame, alpha: float) -> CameraFrame:
    frame = CameraFrame()
    frame.interpolate(start, end, alpha)
    return frame


class CameraFrameInterpolationTests(unittest.TestCase):
    def test_orientation_takes_the_shorter_way(self):
        start = CameraFrame()
        # 200 degrees about z is stored as the quaternion for -160 degrees,
        # so blending components naively would turn 200 degrees the other way.
        end = CameraFrame().reorient(theta_degrees=200)

        frame = blended(start, end, 0.5)

        np.testing.assert_allclose(
            rotation_of(frame).as_rotvec() / DEG, [0, 0, -80], atol=1e-4,
        )

    def test_orientation_turns_at_a_uniform_speed(self):
        start = CameraFrame()
        end = CameraFrame().reorient(theta_degrees=120)

        angles = [
            np.linalg.norm(rotation_of(blended(start, end, alpha)).as_rotvec())
            for alpha in np.linspace(0, 1, 11)
        ]

        np.testing.assert_allclose(angles, np.linspace(0, 120 * DEG, 11), atol=1e-4)

    def test_orientation_never_passes_through_zero(self):
        start = CameraFrame()
        end = CameraFrame()
        # The same rotation, written the other way round
        end.uniforms["orientation"] = -start.uniforms["orientation"]

        for alpha in np.linspace(0, 1, 21):
            frame = blended(start, end, alpha)
            self.assertAlmostEqual(
                float(np.linalg.norm(frame.uniforms["orientation"])), 1.0, places=5,
            )
            rotation_of(frame)  # would raise on a zero quaternion

    def test_orientation_ends_match_the_two_sides(self):
        start = CameraFrame().reorient(theta_degrees=30)
        end = CameraFrame().reorient(theta_degrees=150)

        np.testing.assert_allclose(
            rotation_of(blended(start, end, 0)).as_matrix(),
            rotation_of(start).as_matrix(),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            rotation_of(blended(start, end, 1)).as_matrix(),
            rotation_of(end).as_matrix(),
            atol=1e-5,
        )

    def test_animate_reorient_interpolates_the_orientation(self):
        frame = CameraFrame()
        animation = frame.animate.reorient(theta_degrees=200).build()
        animation.begin()

        animation.interpolate(0.5)

        np.testing.assert_allclose(
            rotation_of(frame).as_rotvec() / DEG, [0, 0, -80], atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
