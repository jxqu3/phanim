"""Motion data and frame history of ray-traced previews, against CPU references."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import (
    Camera, Light, PBRGroup, PBRMaterial, RTDenoise, ShaderStyle, Sphere, Square3D,
)
from phanimlib.scene.scene import Scene

SIZE = (160, 120)


def view_of(camera):
    """The camera as NumPy: its view matrix and what it scales x, y and z by."""
    uniforms = camera.gpu.frame_uniforms
    view = np.asarray(uniforms["view"], dtype=float).reshape(4, 4).T
    return view, np.asarray(uniforms["frame_rescale_factors"], dtype=float)


def pixel_uvs():
    x, y = np.meshgrid(
        (np.arange(SIZE[0]) + 0.5) / SIZE[0], (np.arange(SIZE[1]) + 0.5) / SIZE[1],
    )
    return np.stack([x, y], axis=-1)


def world_points(view, depth):
    """Where each pixel's surface is, from its clip w."""
    matrix, factors = view
    ndc = (pixel_uvs() * 2 - 1) * [1, -1]
    scaled = np.concatenate([ndc * depth[..., None], 1 - depth[..., None]], axis=-1)
    points = np.concatenate([scaled / factors, np.ones((*depth.shape, 1))], axis=-1)
    return (points @ np.linalg.inv(matrix).T)[..., :3]


def project(view, points):
    """Screen uv and clip w of world points."""
    matrix, factors = view
    homogeneous = np.concatenate([points, np.ones((*points.shape[:-1], 1))], axis=-1)
    scaled = (homogeneous @ matrix.T)[..., :3] * factors
    w = 1 - scaled[..., 2]
    return 0.5 + 0.5 * scaled[..., :2] / w[..., None] * [1, -1], w


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class TemporalHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the newest camera may capture; see shared_renderer.
        cls.enterClassContext(parity.shared_renderer())

    def setUp(self):
        self.camera = self.make_camera()
        if not self.camera.renderer.ray_tracing_supported:
            self.skipTest("hardware ray queries are not supported")
        self.floor = Square3D(side_length=12, resolution=(3, 3), color="#999999")
        self.ball = Sphere(radius=1.0, resolution=(32, 20), color="#cc8844")
        self.ball.move_to([0.5, 0.0, 1.5])
        self.group = self.make_group(self.floor, self.ball)

    @staticmethod
    def make_camera(preview=True, history=True):
        window = SimpleNamespace(get_size=lambda: SIZE, show=lambda view: None)
        camera = Camera(window=window if preview else None, resolution=SIZE)
        camera.temporal_history = history
        camera.set_lighting(key=Light([-3, -2, 8], intensity=1.5, radius=0.8))
        camera.frame.increment_phi(0.6)
        return camera

    @staticmethod
    def make_group(*mobjects, ray_tracing="on"):
        group = PBRGroup(
            *mobjects,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing=ray_tracing,
        )
        group.set_pbr(rt_shadows=True, rt_ao=True)
        return group

    def capture(self, *mobjects):
        self.camera.capture(*(mobjects or (self.group,)))
        return view_of(self.camera)

    def buffer(self, name):
        return self.camera.renderer.temporal_buffer(name)

    def image(self):
        return np.asarray(self.camera.get_image().convert("RGB"), dtype=float)

    def assert_velocity(self, now, before, previous_points, mask=None):
        """Compare with projecting each pixel's surface point in both frames."""
        normal_depth, velocity = self.buffer("normal_depth"), self.buffer("velocity")
        drawn = normal_depth[..., 3] > 0
        if mask is not None:
            drawn &= mask
        self.assertGreater(int(drawn.sum()), 300)
        np.testing.assert_array_equal(velocity[drawn][:, 3], 1.0)
        points = world_points(now, normal_depth[..., 3])[drawn]
        uv, w = project(before, previous_points(points))
        pixels = (velocity[drawn][:, :2] - (pixel_uvs()[drawn] - uv)) * SIZE
        # Half floats hold the depth the reference starts from to about 0.1%
        self.assertLess(np.abs(pixels).max(), 0.05)
        np.testing.assert_allclose(velocity[drawn][:, 2], w, rtol=4e-3)
        # Make sure that there was something to measure
        self.assertGreater(np.abs(velocity[drawn][:, :2] * SIZE).max(), 1.0)

    def on_ball(self, view):
        points = world_points(view, self.buffer("normal_depth")[..., 3])
        return points[..., 2] > 0.2

    def test_camera_motion_matches_the_cpu(self):
        before = self.capture()
        self.camera.frame.increment_theta(0.05)
        self.camera.frame.shift([0.2, -0.1, 0.1])
        self.camera.frame.scale(0.95)
        now = self.capture()
        self.assert_velocity(now, before, lambda points: points)

        normal_depth = self.buffer("normal_depth")
        drawn = normal_depth[..., 3] > 0
        floor = drawn & ~self.on_ball(now)
        np.testing.assert_allclose(
            world_points(now, normal_depth[..., 3])[floor & (normal_depth[..., 2] > 0.999)][:, 2],
            0.0, atol=0.03,
        )
        # The ball's normals point away from its center
        ball = drawn & (normal_depth[..., 2] < 0.98) & self.on_ball(now)
        outward = world_points(now, normal_depth[..., 3])[ball] - self.ball.get_center()
        outward /= np.linalg.norm(outward, axis=1, keepdims=True)
        self.assertGreater((outward * normal_depth[ball][:, :3]).sum(axis=1).min(), 0.97)

    def test_moving_and_deforming_ball_matches_the_cpu(self):
        shift = np.array([0.3, 0.2, 0.1])
        for deform in (False, True):
            with self.subTest(deform=deform):
                before = self.capture()
                center = self.ball.get_center().copy()
                stretch = np.array([1.2 if deform else 1.0, 1.0, 1.0])
                self.ball.stretch(stretch[0], 0)
                self.ball.shift(shift)
                now = self.capture()
                self.assert_velocity(
                    now, before,
                    lambda points: (points - center - shift) / stretch + center,
                    mask=self.on_ball(now),
                )
                floor = (self.buffer("normal_depth")[..., 3] > 0) & ~self.on_ball(now)
                np.testing.assert_allclose(
                    self.buffer("velocity")[floor][:, :2], 0.0, atol=1e-6,
                )

    def test_history_is_the_previous_frame_until_a_reset(self):
        self.capture()
        self.assertIsNone(self.buffer("previous_color"))
        self.assertEqual(self.buffer("velocity")[..., 3].max(), 0.0)
        color, normal_depth = self.buffer("color"), self.buffer("normal_depth")
        self.ball.shift([0.4, 0.0, 0.0])
        self.capture()
        np.testing.assert_array_equal(self.buffer("previous_color"), color)
        np.testing.assert_array_equal(self.buffer("previous_normal_depth"), normal_depth)
        self.assertFalse(np.array_equal(self.buffer("color"), color))

        def check_dropped():
            self.capture()
            self.assertIsNone(self.buffer("previous_color"))
            self.assertEqual(self.buffer("velocity")[..., 3].max(), 0.0)
            self.capture()
            self.assertIsNotNone(self.buffer("previous_color"))

        self.camera.reset_history()
        check_dropped()
        self.camera.reset_preview_view()
        check_dropped()
        self.camera.enable_hdr()
        check_dropped()
        self.camera.disable_hdr()
        with self.camera.at_output_resolution():
            self.capture()
            self.assertIsNone(self.buffer("color"))
        check_dropped()

    def test_only_what_has_a_past_has_a_velocity(self):
        self.capture(self.make_group(self.floor))
        now = self.capture()
        known = self.buffer("velocity")[..., 3]
        drawn = self.buffer("normal_depth")[..., 3] > 0
        ball = self.on_ball(now)
        self.assertEqual(known[drawn & ball].max(), 0.0)
        self.assertEqual(known[drawn & ~ball].min(), 1.0)

    def test_a_vertex_style_reading_time_has_no_velocity_while_time_runs(self):
        ShaderStyle(
            "point += normal * 0.2 * sin(frame.time);", target="fill", stage="vertex",
        ).apply_to_vmobject(self.ball)
        self.capture()
        now = self.capture()
        ball = (self.buffer("normal_depth")[..., 3] > 0) & self.on_ball(now)
        self.assertEqual(self.buffer("velocity")[ball][:, 3].min(), 1.0)
        self.camera.animation_time = 0.5
        now = self.capture()
        ball = (self.buffer("normal_depth")[..., 3] > 0) & self.on_ball(now)
        self.assertEqual(self.buffer("velocity")[ball][:, 3].max(), 0.0)

    def test_timeline_playback_keeps_motion_and_a_seek_drops_it(self):
        case = self

        class Rolling(Scene):
            def construct(self):
                self.camera.temporal_history = True
                self.camera._is_interactive_preview = lambda: True
                self.camera.frame.increment_phi(0.6)
                self.add(case.group)
                self.play(case.ball.animate.shift([1.0, 0.0, 0.0]), run_time=1.0)

        scene = Rolling(
            camera_config={"fps": 10, "resolution": SIZE},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        self.camera = scene.camera

        scene.timeline.seek(0.4)
        before = self.capture(*scene.mobjects)
        self.assertIsNone(self.buffer("previous_color"))
        start = self.ball.get_center().copy()
        # As SceneTimeline._playback_step does
        scene.timeline.seek(0.6, sync_audio=False, reset_play_clock=False)
        now = self.capture(*scene.mobjects)
        shift = self.ball.get_center() - start
        self.assertGreater(shift[0], 0.1)
        self.assert_velocity(
            now, before, lambda points: points - shift, mask=self.on_ball(now),
        )
        scene.timeline.seek(0.8)
        self.capture(*scene.mobjects)
        self.assertIsNone(self.buffer("previous_color"))

    def test_varied_samples_average_out_and_replay_after_a_reset(self):
        self.camera.add_post_processing_effect(RTDenoise(enabled=False))
        frames = []
        for _ in range(48):
            self.capture()
            frames.append(self.image())
        self.assertFalse(np.array_equal(frames[0], frames[1]))
        reference = np.mean(frames[16:], axis=0)

        def error(image):
            return np.sqrt(np.mean((image - reference) ** 2))

        self.assertLess(error(np.mean(frames[:8], axis=0)), 0.5 * error(frames[0]))
        self.camera.reset_history()
        self.capture()
        np.testing.assert_array_equal(self.image(), frames[0])

    def test_written_frames_and_raster_scenes_ignore_it(self):
        for preview, mode in ((False, "on"), (True, "off")):
            images = []
            for history in (False, True):
                self.camera = self.make_camera(preview, history)
                group = self.make_group(self.floor, self.ball, ray_tracing=mode)
                self.capture(group)
                self.capture(group)
                images.append(self.image())
                self.assertIsNone(self.buffer("color"))
            np.testing.assert_array_equal(*images)


if __name__ == "__main__":
    unittest.main()
