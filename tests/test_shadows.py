import sys
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import Camera, Light, Sphere, Square3D, WHITE
from phanimlib.scene.scene import Scene
from phanimlib import _phanim
from phanimlib.camera.camera import FRAME_DTYPE
from phanimlib.renderer.lighting import shadow_view_projection


class LightShadowTests(unittest.TestCase):
    def test_shadow_defaults(self):
        light = Light([0, 0, 5])
        self.assertTrue(light.shadow)
        self.assertEqual(light.shadow_angle, 60.0)
        self.assertEqual(light.shadow_distance, 100.0)
        self.assertEqual(light.shadow_bias, 0.0)
        self.assertEqual(light.radius, 0.0)
        np.testing.assert_array_equal(light.shadow_target, [0.0, 0.0, 0.0])

    def test_invalid_shadow_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            Light([0, 0, 5], shadow_angle=0.0)
        with self.assertRaises(ValueError):
            Light([0, 0, 5], shadow_angle=90.0)
        with self.assertRaises(ValueError):
            Light([0, 0, 5], shadow_distance=0.0)
        with self.assertRaises(ValueError):
            Light([0, 0, 5], shadow_bias=float("nan"))
        with self.assertRaises(ValueError):
            Light([0, 0, 5], shadow_target=[0.0, float("inf"), 0.0])
        with self.assertRaises(ValueError):
            Light([0, 0, 5], radius=-0.1)
        with self.assertRaises(ValueError):
            Light([0, 0, 5], radius=float("nan"))

    def test_matrix_centers_the_target_and_increases_depth_with_distance(self):
        light = Light([-3, -2, 8])
        matrix = shadow_view_projection(
            light.position,
            light.shadow_target,
            light.shadow_angle,
            light.shadow_distance,
        )

        def ndc(point):
            clip = matrix @ np.array([*point, 1.0])
            return clip[:3] / clip[3]

        center = ndc([0.0, 0.0, 0.0])
        self.assertAlmostEqual(center[0], 0.0, places=6)
        self.assertAlmostEqual(center[1], 0.0, places=6)
        self.assertGreater(center[2], 0.0)
        self.assertLess(center[2], 1.0)
        nearer = ndc(np.asarray(light.position) * 0.5)
        self.assertLess(nearer[2], center[2])
        beyond_far = ndc(np.asarray(light.position) * 2.0)
        self.assertGreater(beyond_far[2], 1.0)

    def test_matrix_matches_frame_upload_shape(self):
        matrix = shadow_view_projection([0, 0, 5])
        self.assertEqual(matrix.shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(matrix)))
        self.assertEqual(matrix.T.flatten().shape, (16,))


class CameraShadowTests(unittest.TestCase):
    def test_shadows_are_off_by_default(self):
        camera = Camera(resolution=(32, 32))
        self.assertFalse(camera.shadows_enabled)
        camera.refresh_uniforms()
        self.assertEqual(camera.gpu.frame_uniforms["shadow_enabled"], 0.0)
        self.assertFalse(camera._shadows_active())

    def test_enable_shadows_sets_state_and_uniforms(self):
        camera = Camera(resolution=(32, 32))
        camera.enable_shadows(resolution=512, softness=0.75)
        self.assertTrue(camera.shadows_enabled)
        self.assertEqual(camera.shadow_resolution, 512)
        self.assertAlmostEqual(camera.shadow_softness, 0.75)
        camera.refresh_uniforms()
        self.assertEqual(camera.gpu.frame_uniforms["shadow_enabled"], 1.0)
        self.assertAlmostEqual(camera.gpu.frame_uniforms["shadow_softness"], 0.75)
        camera.enable_shadows(False)
        camera.refresh_uniforms()
        self.assertEqual(camera.gpu.frame_uniforms["shadow_enabled"], 0.0)

    def test_key_light_flag_can_disable_its_shadow(self):
        camera = Camera(resolution=(32, 32))
        camera.set_lighting(key=Light([-3, -2, 8], shadow=False))
        camera.enable_shadows()
        self.assertFalse(camera._shadows_active())

    def test_invalid_shadow_settings_are_rejected(self):
        camera = Camera(resolution=(32, 32))
        with self.assertRaises(ValueError):
            camera.enable_shadows(resolution=0)
        with self.assertRaises(ValueError):
            camera.enable_shadows(softness=-1.0)

    def test_frame_uniform_size_matches_the_rust_const(self):
        self.assertEqual(FRAME_DTYPE.itemsize, _phanim.frame_uniform_size())

    def test_light_radii_are_uploaded_as_frame_uniforms(self):
        camera = Camera(resolution=(32, 32))
        camera.set_lighting(
            key=Light([-3, -2, 8], radius=0.25),
            fill=Light([2, 1, 5], radius=0.5),
            rim=Light([0, -4, 6], radius=0.75),
        )
        camera.refresh_uniforms()
        np.testing.assert_allclose(
            camera.gpu.frame_uniforms["light_radii"],
            [0.25, 0.5, 0.75, 0.0],
        )

    def test_preview_frames_set_the_light_radii_quality_flag(self):
        class Presenter:
            def get_size(self):
                return (64, 48)

            def show(self, frame_view):
                pass

        headless = Camera(resolution=(32, 32))
        headless.refresh_uniforms()
        self.assertEqual(headless.gpu.frame_uniforms["light_radii"][3], 0.0)
        preview = Camera(window=Presenter(), resolution=(32, 32))
        preview.refresh_uniforms()
        self.assertEqual(preview.gpu.frame_uniforms["light_radii"][3], 1.0)
        with preview.at_output_resolution():
            preview.refresh_uniforms()
            self.assertEqual(preview.gpu.frame_uniforms["light_radii"][3], 0.0)

    def test_close_light_does_not_clip_a_near_surface(self):
        matrix = shadow_view_projection(
            [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 60.0, 100.0,
        )
        clip = matrix @ np.array([0.0, 0.0, -0.05, 1.0])
        depth = clip[2] / clip[3]
        self.assertGreater(depth, 0.0)
        self.assertLess(depth, 1.0)


class ShadowSeekScene(Scene):
    def construct(self):
        self.camera.enable_shadows(True, resolution=256, softness=0.0)
        self.wait(0.5)
        self.camera.enable_shadows(False)
        self.wait(0.5)


class ShadowTimelineTests(unittest.TestCase):
    def test_timeline_seek_restores_shadow_settings(self):
        scene = ShadowSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        scene.seek(0.25)
        self.assertTrue(scene.camera.shadows_enabled)
        self.assertEqual(scene.camera.shadow_resolution, 256)
        self.assertAlmostEqual(scene.camera.shadow_softness, 0.0)
        scene.seek(0.75)
        self.assertFalse(scene.camera.shadows_enabled)

    def test_timeline_seek_restores_light_radii(self):
        scene = ShadowSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.camera.key_light.radius = 0.4
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        scene.camera.key_light.radius = 1.5
        scene.seek(0.25)
        self.assertAlmostEqual(scene.camera.key_light.radius, 0.4)


def _shadow_scene(shadows, key_shadow=True, from_below=False):
    camera = Camera(resolution=(128, 128))
    camera.set_lighting(
        ambient_intensity=0.1,
        key=Light([-3, -2, 8], color=WHITE, intensity=1.5, shadow=key_shadow),
    )
    if shadows is not None:
        camera.enable_shadows(shadows, resolution=512, softness=0.5)
    floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
    floor.set_pbr(metallic=0.0, roughness=0.9)
    sphere = Sphere(radius=1.0, resolution=(24, 16), color="#cccccc").move_to([0, 0, 1.2])
    sphere.set_pbr(metallic=0.0, roughness=0.5)
    if from_below:
        camera.frame.reorient(20, 110)
    camera.capture(floor, sphere)
    return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class ShadowRenderTests(unittest.TestCase):
    def test_shadows_darken_the_floor_under_the_sphere(self):
        plain = _shadow_scene(None)
        shadowed = _shadow_scene(True)
        difference = np.abs(plain - shadowed).max(axis=2)
        changed = difference > 10
        self.assertGreater(int(changed.sum()), 50)
        # The shadowed pixels are darker, not brighter.
        self.assertLess(float(shadowed[changed].mean()), float(plain[changed].mean()))
        # The lit corners of the frame do not change.
        self.assertEqual(plain[0, 0].tolist(), shadowed[0, 0].tolist())

    def test_shadows_off_matches_default_render(self):
        default = _shadow_scene(None)
        disabled = _shadow_scene(False)
        np.testing.assert_array_equal(default, disabled)

    def test_key_light_shadow_false_leaves_scene_unchanged(self):
        default = _shadow_scene(None)
        excluded = _shadow_scene(True, key_shadow=False)
        np.testing.assert_array_equal(default, excluded)

    def test_shadows_do_not_show_on_the_back_of_an_opaque_surface(self):
        # From below the floor, the floor hides everything on its lit side, so
        # neither its shadows nor the light behind it can be seen.
        plain = _shadow_scene(None, from_below=True)
        shadowed = _shadow_scene(True, from_below=True)
        np.testing.assert_array_equal(plain, shadowed)
        # The underside is still drawn, not a blank frame.
        self.assertGreater(float(plain.mean()), 5.0)

    def test_turning_shadows_off_and_on_redraws_the_map(self):
        camera = Camera(resolution=(96, 96))
        camera.set_lighting(
            ambient_intensity=0.1,
            key=Light([-3, -2, 8], color=WHITE, intensity=1.5),
        )
        camera.enable_shadows(True, resolution=256, softness=0.5)
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=1.0, resolution=(24, 16), color="#cccccc")
        sphere.move_to([0, 0, 1.2])
        sphere.set_pbr(metallic=0.0, roughness=0.5)

        def render() -> np.ndarray:
            camera.capture(floor, sphere)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)

        first = render()
        camera.enable_shadows(False)
        render()
        camera.enable_shadows(True, resolution=256, softness=0.5)
        np.testing.assert_array_equal(first, render())

    def test_last_caster_leaving_clears_its_shadow(self):
        camera = Camera(resolution=(96, 96))
        camera.set_lighting(
            ambient_intensity=0.1,
            key=Light([-3, -2, 8], color=WHITE, intensity=1.5),
        )
        camera.enable_shadows(True, resolution=256, softness=0.5)
        # Receives but never casts: depth_test False keeps it out of the
        # shadow pass.
        floor = Square3D(
            side_length=8, resolution=(4, 4), color="#999999", depth_test=False
        )
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=1.0, resolution=(24, 16), color="#cccccc")
        sphere.move_to([0, 0, 1.2])
        sphere.set_pbr(metallic=0.0, roughness=0.5)

        camera.capture(floor, sphere)
        camera.get_image()
        # The only caster leaves; the floor must not keep its shadow.
        camera.capture(floor)
        without = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        camera.enable_shadows(False)
        camera.capture(floor)
        no_shadows = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)
        np.testing.assert_array_equal(without, no_shadows)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class ShadowCacheTests(unittest.TestCase):
    """A reused shadow map must be redrawn whenever its inputs change."""

    @staticmethod
    def build(light_position):
        camera = Camera(resolution=(128, 128))
        camera.set_lighting(
            ambient_intensity=0.1,
            key=Light(light_position, color=WHITE, intensity=1.5),
        )
        camera.enable_shadows(True, resolution=512, softness=0.5)
        floor = Square3D(side_length=8, resolution=(4, 4), color="#999999")
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=1.0, resolution=(24, 16), color="#cccccc").move_to([0, 0, 1.2])
        sphere.set_pbr(metallic=0.0, roughness=0.5)
        return camera, floor, sphere

    @staticmethod
    def render(camera, floor, sphere):
        camera.capture(floor, sphere)
        return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16)

    def test_cached_shadow_map_matches_a_fresh_render(self):
        camera, floor, sphere = self.build([-3, -2, 8])
        first = self.render(camera, floor, sphere)
        np.testing.assert_array_equal(first, self.render(camera, floor, sphere))

        # Moving the light must redraw the cached map.
        camera.set_lighting(
            ambient_intensity=0.1, key=Light([3, 2, 8], color=WHITE, intensity=1.5)
        )
        moved = self.render(camera, floor, sphere)
        fresh_camera, fresh_floor, fresh_sphere = self.build([3, 2, 8])
        np.testing.assert_array_equal(moved, self.render(fresh_camera, fresh_floor, fresh_sphere))

        # Moving a caster must redraw it too.
        sphere.shift([0.5, 0.0, 0.0])
        shifted = self.render(camera, floor, sphere)
        fresh_camera, fresh_floor, fresh_sphere = self.build([3, 2, 8])
        fresh_sphere.shift([0.5, 0.0, 0.0])
        np.testing.assert_array_equal(
            shifted, self.render(fresh_camera, fresh_floor, fresh_sphere)
        )


if __name__ == "__main__":
    unittest.main()
