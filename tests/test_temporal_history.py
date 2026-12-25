"""Motion data and frame history of ray-traced previews, against CPU references."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import (
    Camera, Light, PBRGroup, PBRMaterial, RTDenoise, ShaderStyle, Sphere, Square3D,
    TexturedSurface,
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


def soft_error(error):
    """RMS of an error averaged over 5x5 pixels, which leaves blotches but no grain."""
    areas = np.lib.stride_tricks.sliding_window_view(error, (5, 5), axis=(0, 1))
    return np.sqrt(np.mean(areas.mean(axis=(-2, -1)) ** 2))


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
        self.assertIsNone(self.buffer("previous_average"))
        self.assertEqual(self.buffer("velocity")[..., 3].max(), 0.0)
        average, normal_depth = self.buffer("average"), self.buffer("normal_depth")
        self.ball.shift([0.4, 0.0, 0.0])
        self.capture()
        np.testing.assert_array_equal(self.buffer("previous_average"), average)
        np.testing.assert_array_equal(self.buffer("previous_normal_depth"), normal_depth)
        self.assertFalse(np.array_equal(self.buffer("average"), average))

        def check_dropped():
            self.capture()
            self.assertIsNone(self.buffer("previous_average"))
            self.assertEqual(self.buffer("velocity")[..., 3].max(), 0.0)
            self.capture()
            self.assertIsNotNone(self.buffer("previous_average"))

        self.camera.reset_history()
        check_dropped()
        self.camera.reset_preview_view()
        check_dropped()
        with self.camera.at_output_resolution():
            self.capture()
            self.assertIsNone(self.buffer("average"))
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
        self.assertIsNone(self.buffer("previous_average"))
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
        self.assertIsNone(self.buffer("previous_average"))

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

    def converged(self, *mobjects):
        """The scene as it is now, from many unfiltered frames of many samples."""
        camera, self.camera = self.camera, self.make_camera(preview=False, history=False)
        self.camera.frame.become(camera.frame)
        self.camera.key_light = camera.key_light
        self.camera.add_post_processing_effect(RTDenoise(enabled=False))
        images = []
        for seed in range(24):
            self.group.set_pbr(
                sample_seed=1000.0 + seed, rt_shadow_samples=32, rt_ao_samples=32,
            )
            self.capture(*mobjects)
            images.append(self.image())
        self.group.set_pbr(sample_seed=0.0, rt_shadow_samples=16, rt_ao_samples=16)
        self.camera = camera
        return np.mean(images, axis=0)

    def denoised(self, history, frames=24, move=lambda index: None):
        """The last of some preview frames of the à-trous denoiser."""
        camera = self.camera
        self.camera = self.make_camera(history=history)
        self.camera.add_post_processing_effect(RTDenoise())
        for index in range(frames):
            move(index)
            self.capture()
        image, drawn = self.image(), self.camera
        self.camera = camera
        return image, drawn

    def test_averaged_frames_are_closer_to_a_converged_one(self):
        reference = self.converged()
        errors = [
            np.sqrt(np.mean((self.denoised(history)[0] - reference) ** 2))
            for history in (True, False)
        ]
        self.assertLess(errors[0], errors[1])

    def test_a_moving_camera_keeps_fine_texture_sharp(self):
        texture = np.random.default_rng(0).choice([50, 90, 130], size=(300, 300))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "grain.png"
            Image.fromarray(texture.astype(np.uint8)).convert("RGB").save(path)
            floor = TexturedSurface(self.floor, str(path))
            floor.pbr_eligible = True
            self.group = self.make_group(floor, self.ball)

            def pan(index):
                self.camera.frame.move_to([0.02 * index, 0.0, 0.0])

            averaged, _ = self.denoised(True, move=pan)
            single, _ = self.denoised(False, move=pan)
        self.assertGreater(np.std(single), 10.0)
        # 8.3 when the average held the texture too, and 0.5 without it
        self.assertLess(np.sqrt(np.mean((averaged - single) ** 2)), 2.0)

    def test_a_moving_shadow_leaves_no_trail(self):
        start = self.ball.get_center().copy()

        def move(index):
            self.ball.move_to(start + [0.08 * max(index - 14, 0), 0.0, 0.0])

        image, _ = self.denoised(True, move=move)
        lag = np.abs(image - self.converged()).max(axis=2)
        # The shadow is about 80 display steps darker than the floor around it
        self.assertLess(np.quantile(lag, 0.99), 12.0)

    def test_a_moving_lamp_leaves_no_outline(self):
        # Far brighter than the floor, whose average must not take part of it
        self.ball.set_pbr_material(PBRMaterial(emission="#ffd0a0", emission_strength=8.0))
        dark = Light([0, 0, 8], intensity=0.0)
        images = []
        for history in (True, False):
            self.camera = self.make_camera(history=history)
            self.camera.set_lighting(ambient_intensity=0.0, key=dark, fill=dark, rim=dark)
            self.ball.move_to([-0.5, 0.0, 1.5])
            for _ in range(10):
                self.ball.shift([0.1, 0.0, 0.0])
                self.capture()
            images.append(self.image())
        wrong = np.abs(images[0] - images[1]).max(axis=-1) > 40
        self.assertLess(int(wrong.sum()), 20)

    def test_lamps_of_many_colors_leave_no_ripples(self):
        dark = Light([0, 0, 8], intensity=0.0)
        colors = ("#ff0000", "#00ff00", "#0000ff", "#ffff00", "#00ffff", "#ff00ff") * 2
        lamps = []
        for index, color in enumerate(colors):
            lamp = Sphere(radius=0.25, resolution=(16, 10), color=color)
            angle = 2 * np.pi * index / len(colors)
            lamp.move_to([4.5 * np.cos(angle), 4.5 * np.sin(angle), 2.0])
            lamp.set_pbr_material(PBRMaterial(emission=color, emission_strength=6.0))
            lamps.append(lamp)
        self.group = self.make_group(self.floor, *lamps)

        def lit(preview):
            self.camera = self.make_camera(preview=preview)
            self.camera.set_lighting(ambient_intensity=0.0, key=dark, fill=dark, rim=dark)
            self.camera.add_post_processing_effect(RTDenoise())

        lit(preview=False)
        reference = []
        for seed in range(24):
            self.group.set_pbr(sample_seed=1000.0 + seed, rt_emissive_samples=32)
            self.capture()
            reference.append(self.image())
        self.group.set_pbr(sample_seed=0.0, rt_emissive_samples=16)
        lit(preview=True)
        for _ in range(24):
            self.capture()
        # The middle holds only floor
        error = (self.image() - np.mean(reference, axis=0))[40:80, 50:110]
        # 2.3 with two samples of the lamps per frame
        self.assertLess(soft_error(error), 1.9)

    def test_a_dark_scene_follows_a_dimmed_light(self):
        light = Light([-3, -2, 8], intensity=0.06, radius=0.8)

        def dim(index):
            self.camera.set_lighting(ambient_intensity=0.01, key=light)
            light.intensity = 0.06 * (1 - 0.05 * max(index - 13, 0))

        averaged, _ = self.denoised(True, move=dim)
        single, _ = self.denoised(False, move=dim)
        # A margin that is not relative to the light left the whole picture 1.4 steps too bright
        self.assertLess(abs(np.mean(averaged - single)), 0.6)

    def test_exposure_and_tone_mapping_do_not_restart_the_average(self):
        self.camera.add_post_processing_effect(RTDenoise())
        for _ in range(4):
            self.capture()
        self.camera.set_exposure(3.0)
        self.camera.set_tone_mapping("agx")
        before = self.buffer("average")
        self.capture()
        average = self.buffer("average")
        drawn = self.buffer("normal_depth")[..., 3] > 0
        self.assertEqual(np.median(average[drawn][:, 3]), 5.0)
        ratio = average[drawn][:, :3].mean() / before[drawn][:, :3].mean()
        self.assertAlmostEqual(ratio, 1.0, delta=0.02)

    def test_only_surfaces_that_reflect_or_refract_start_over(self):
        self.ball.set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.3))
        self.group.set_pbr(rt_reflections=True)
        averaged, camera = self.denoised(True)
        self.camera = camera
        ball = self.on_ball(view_of(camera))
        frames = self.buffer("average")[..., 3]
        drawn = self.buffer("normal_depth")[..., 3] > 0
        self.assertEqual(frames[drawn & ball].max(), 1.0)
        self.assertGreater(np.median(frames[drawn & ~ball]), 8.0)
        # Their noise must not flicker, so they are drawn as without a history.
        # The denoiser reaches two levels of two pixels past the edge.
        plain, _ = self.denoised(False)
        inner = ball & drawn
        for _ in range(9):
            inner[1:-1, 1:-1] &= (
                inner[:-2, 1:-1] & inner[2:, 1:-1] & inner[1:-1, :-2] & inner[1:-1, 2:]
            )
        self.assertGreater(int(inner.sum()), 100)
        np.testing.assert_array_equal(averaged[inner], plain[inner])

    def test_written_frames_and_raster_scenes_ignore_it(self):
        for preview, mode in ((False, "on"), (True, "off")):
            images = []
            for history in (False, True):
                self.camera = self.make_camera(preview, history)
                group = self.make_group(self.floor, self.ball, ray_tracing=mode)
                self.capture(group)
                self.capture(group)
                images.append(self.image())
                self.assertIsNone(self.buffer("velocity"))
            np.testing.assert_array_equal(*images)


if __name__ == "__main__":
    unittest.main()
