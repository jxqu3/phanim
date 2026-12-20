import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from phanimlib.camera.camera import Camera
from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.constants import DEG
from phanimlib.scene.scene import Scene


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


class CameraAspectTests(unittest.TestCase):
    def test_resize_frame_shape_keeps_height_and_matches_pixel_aspect(self):
        camera = Camera(resolution=(1000, 800))
        height = camera.get_frame_height()

        camera.resize_frame_shape(fixed_dimension=True)

        self.assertAlmostEqual(camera.get_frame_height(), height, places=6)
        self.assertAlmostEqual(
            camera.get_frame_width() / camera.get_frame_height(), 1.25, places=6,
        )

    def test_x_rescale_maps_the_frame_edge_to_the_clip_edge(self):
        camera = Camera(resolution=(1000, 800))
        camera.resize_frame_shape(fixed_dimension=True)

        for height in (8.0, 16.0, 4.0):
            camera.frame.set_height(height)
            camera.refresh_uniforms()
            factors = camera.gpu.frame_uniforms["frame_rescale_factors"]
            scale = camera.frame.get_scale()
            view_x = (camera.frame.get_width() / 2) / scale
            view_y = (camera.frame.get_height() / 2) / scale
            self.assertAlmostEqual(float(factors[0]) * view_x, 1.0, places=6)
            self.assertAlmostEqual(float(factors[1]) * view_y, 1.0, places=6)

    def test_scene_resize_updates_the_frame_aspect(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        height = scene.frame.get_height()

        scene.on_resize(1000, 800)

        self.assertAlmostEqual(scene.frame.get_height(), height, places=6)
        self.assertAlmostEqual(
            scene.frame.get_width() / scene.frame.get_height(), 1.25, places=6,
        )
        # A minimized window reports zero and must not divide by zero.
        scene.on_resize(0, 0)
        self.assertAlmostEqual(
            scene.frame.get_width() / scene.frame.get_height(), 1.25, places=6,
        )


if __name__ == "__main__":
    unittest.main()
