import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from phanimlib.camera.camera import Camera
from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.constants import DEG, FRAME_HEIGHT
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.types.image_mobject import Skybox
from phanimlib.scene.scene import Scene
from phanimlib.window import Window
from tests.parity import shared_renderer


def rotation_of(frame: CameraFrame) -> Rotation:
    return Rotation.from_quat(frame.uniforms["orientation"])


def blended(start: CameraFrame, end: CameraFrame, alpha: float) -> CameraFrame:
    frame = CameraFrame()
    frame.interpolate(start, end, alpha)
    return frame


class CameraFrameInterpolationTests(unittest.TestCase):
    def test_a_turn_about_a_point_moves_the_frame(self):
        frame = CameraFrame().rotate(90 * DEG, about_point=[1.0, 0.0, 0.0])
        np.testing.assert_allclose(frame.get_center(), [1.0, -1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            rotation_of(frame).as_matrix(),
            rotation_of(CameraFrame().rotate(90 * DEG)).as_matrix(), atol=1e-6,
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

    def test_animate_reorient_interpolates_the_orientation(self):
        frame = CameraFrame()
        animation = frame.animate.reorient(theta_degrees=200).build()
        animation.begin()

        animation.interpolate(0.5)

        np.testing.assert_allclose(
            rotation_of(frame).as_rotvec() / DEG, [0, 0, -80], atol=1e-4,
        )


class CameraAspectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def test_frame_takes_the_resolution_aspect_at_creation(self):
        for resolution in ((800, 1000), (1000, 800), (480, 270)):
            with self.subTest(resolution=resolution):
                camera = Camera(resolution=resolution)
                aspect = resolution[0] / resolution[1]
                self.assertAlmostEqual(camera.frame.get_aspect_ratio(), aspect, places=5)
                self.assertAlmostEqual(camera.get_frame_height(), FRAME_HEIGHT, places=5)

                # A copy resets to the same shape as the frame it came from
                for frame in (camera.frame, camera.frame.copy()):
                    frame.set_shape(3.0, 5.0)
                    frame.to_default_state()
                    self.assertAlmostEqual(frame.get_aspect_ratio(), aspect, places=5)
                    self.assertAlmostEqual(frame.get_height(), FRAME_HEIGHT, places=5)

    def test_an_explicit_frame_shape_wins_over_the_resolution(self):
        camera = Camera(resolution=(800, 1000), frame_config={"frame_shape": (6.0, 4.0)})

        np.testing.assert_allclose(camera.get_frame_shape(), (6.0, 4.0), atol=1e-5)

    def test_resize_frame_shape_keeps_height_and_matches_pixel_aspect(self):
        camera = Camera(resolution=(1000, 800), frame_config={"frame_shape": (16.0, 8.0)})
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


class WindowAspectTests(unittest.TestCase):
    RESOLUTION = (480, 270)
    # Wide, tall, the output's own aspect, and minimized
    SIZES = ((700, 270), (300, 400), (960, 540), (0, 0))

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def setUp(self):
        self.scene = Scene(
            camera_config={"fps": 10, "resolution": self.RESOLUTION},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        self.camera = self.scene.camera
        self.camera.window = SimpleNamespace(get_size=lambda: self.size)
        self.camera.draw_at_window_size = True
        self.size = self.RESOLUTION

    def resize(self, size):
        self.size = size
        self.camera.resize_target()
        self.scene.on_resize(*size)

    def clip_corner(self):
        """Where the frame's upper right corner lands, from 0 to 1 at the window's edge."""
        self.camera.refresh_uniforms()
        frame = self.camera.frame
        factors = self.camera.gpu.frame_uniforms["frame_rescale_factors"]
        return 0.5 * np.array(frame.get_shape()) / frame.get_scale() * factors[:2]

    def check_view(self):
        corner = self.clip_corner()
        # All of the video's frame is visible, and it touches two sides of the window
        self.assertAlmostEqual(float(corner.max()), 1.0, places=5)
        # A square is drawn square
        drawn = corner * self.camera.get_pixel_shape()
        self.assertAlmostEqual(
            drawn[0] / drawn[1], self.RESOLUTION[0] / self.RESOLUTION[1], places=4,
        )
        self.assertAlmostEqual(
            self.camera.get_pixel_size() * drawn[0], self.camera.get_frame_width(), places=4,
        )

    def test_a_resize_expands_the_view_and_leaves_the_frame_alone(self):
        shape = self.scene.frame.get_shape()
        state = self.scene.get_state()
        for size in self.SIZES:
            with self.subTest(size=size):
                self.resize(size)
                self.assertEqual(self.scene.frame.get_shape(), shape)
                self.check_view()
                # A state from before the resize does not bring the old window back
                self.scene.restore_state(state)
                self.check_view()

    def test_the_outline_is_sent_for_the_size_being_drawn(self):
        states = []
        window = self.camera.window
        window.set_overlay_state = states.append
        window.poll_events = window.show = lambda *args: None
        window.has_undrawn_event = lambda: True
        window.is_closing = False
        self.scene.window = window
        self.scene.virtual_animation_start_time = self.scene.real_animation_start_time = 0.0
        for size, extent in (
            ((960, 270), (0.5, 1.0)), ((480, 540), (1.0, 0.5)), ((960, 540), (1.0, 1.0)),
        ):
            self.size = size
            self.scene.draw_frame()
            np.testing.assert_allclose(states[-1]["video_extent"], extent)

    def test_the_skybox_field_of_view_follows_a_tall_window(self):
        self.resize((300, 400))
        corner = self.clip_corner()
        half_angles = 0.5 * np.array([
            self.camera.gpu.frame_uniforms["fovy"].item(), self.camera.frame.get_field_of_view(),
        ])
        seen, frame = np.tan(half_angles)
        self.assertAlmostEqual(frame / seen, float(corner[1]), places=5)

    def test_written_frames_ignore_the_window(self):
        expected = self.clip_corner()
        fovy = self.camera.gpu.frame_uniforms["fovy"].item()
        self.resize((300, 400))
        with self.camera.at_output_resolution():
            np.testing.assert_array_equal(self.clip_corner(), expected)
            self.assertEqual(self.camera.gpu.frame_uniforms["fovy"].item(), fovy)

    def test_the_frame_inside_a_larger_view_is_the_written_picture(self):
        def draw(size):
            self.resize(size)
            self.camera.capture(sky, square)
            image = np.frombuffer(self.camera.get_frame_bytes(), np.uint8)
            return image.reshape(size[1], size[0], 4)[..., :3].astype(int)

        rows, columns = np.mgrid[0:128, 0:256]
        panorama = np.stack([columns, 2 * rows, 255 - columns], axis=2).astype(np.uint8)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = f"{folder}/panorama.png"
            Image.fromarray(panorama).save(path)
            sky = Skybox(path)
            square = Square(side_length=3, fill_color="#ffffff", fill_opacity=1)
            self.camera.window.show = lambda frame_view: None
            self.scene.frame.reorient(20, 70)
            width, height = self.RESOLUTION
            written = draw(self.RESOLUTION)
            wide = draw((2 * width, height))
            tall = draw((width, 2 * height))
        for name, view, inside in (
            ("wide", wide, wide[:, width // 2:-width // 2]),
            ("tall", tall, tall[height // 2:-height // 2]),
        ):
            with self.subTest(name=name):
                self.assertLessEqual(int(np.abs(inside - written).max()), 2)
                # The sky, which is black nowhere, reaches every corner of the window
                self.assertGreater(int(view[::view.shape[0] - 1, ::view.shape[1] - 1].max(2).min()), 40)

    def test_the_pointer_matches_what_is_drawn(self):
        window = object.__new__(Window)
        window.scene = self.scene
        # Half the physical size, as on a display scaled to 200%
        window._rust = SimpleNamespace(
            logical_size=lambda: (self.size[0] // 2, self.size[1] // 2)
        )
        self.scene.frame.set_height(5.0).move_to([1.0, 2.0, 0.0])
        for size in self.SIZES[:3]:
            with self.subTest(size=size):
                self.resize(size)
                logical = np.array(window._logical_size())
                corner = self.clip_corner()
                expected = self.scene.frame.get_corner([1, 1, 0])
                position = 0.5 * logical * (1 + corner)
                np.testing.assert_allclose(
                    window.pixel_coords_to_space_coords(*position), expected, atol=1e-4,
                )
                # A drag from the center to there covers the same distance
                np.testing.assert_allclose(
                    window.pixel_coords_to_space_coords(*(position - logical / 2), relative=True),
                    expected - self.scene.frame.get_center(),
                    atol=1e-4,
                )


if __name__ == "__main__":
    unittest.main()
