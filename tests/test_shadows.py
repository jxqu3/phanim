import sys
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import (
    BLUE, GREEN, RED, WHITE, Camera, Light, ShaderStyle, Sphere, Square3D, StudioSkybox,
)
from phanimlib.scene.scene import Scene
from phanimlib import _phanim
from phanimlib.camera.camera import FRAME_DTYPE
from phanimlib.mobject.types.three_d_model import TriangleMeshSurface, neutral_texture_path
from phanimlib.renderer.lighting import (
    _fitted_shadow_cone, _narrowest_cone, shadow_view_projection,
)
from phanimlib.renderer.pbr_quality import PBR_QUALITIES
from phanimlib.renderer.shader_source import TONE_MAPPINGS
from phanimlib.renderer.texture import ImageFile


class LightShadowTests(unittest.TestCase):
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

    def test_an_untouched_cone_is_fitted_in_steps(self):
        rng = np.random.default_rng(3)
        light = Light([-4, -3, 9])
        cones = set()
        for _ in range(60):
            # A box that jitters by little
            low = np.array([-2.0, -2.0, 0.0]) + rng.uniform(-0.02, 0.02, 3)
            corners = np.array([
                low + np.array([x, y, z]) for x in (0, 4) for y in (0, 4) for z in (0, 2)
            ])
            target, angle = _fitted_shadow_cone(light, light.position, corners)
            matrix = shadow_view_projection(light.position, target, angle, 100.0)
            clip = np.c_[corners, np.ones(8)] @ matrix.T
            self.assertLessEqual(np.abs(clip[:, :2] / clip[:, 3:]).max(), 1.0)
            self.assertLess(angle, 30.0)
            cones.add((round(angle, 6), *np.round(np.asarray(target) - light.position, 1)))
        self.assertLessEqual(len(cones), 2)

        # The light's own cone stays: one that was set, or one the casters surround
        around = corners * 100
        for own, points in (
            (Light([-4, -3, 9], shadow_angle=50.0), corners),
            (Light([-4, -3, 9], shadow_target=[1, 0, 0]), corners),
            (light, around - around.mean(axis=0)), (light, corners[:0]),
        ):
            target, angle = _fitted_shadow_cone(own, own.position, points)
            np.testing.assert_array_equal(target, own.shadow_target)
            self.assertEqual(angle, own.shadow_angle)

    def test_a_cone_is_fitted_again_only_after_a_change(self):
        corners = np.random.default_rng(4).uniform(-1, 1, (8, 3))
        light = Light([-4, -3, 9])
        _narrowest_cone.cache_clear()
        first = _fitted_shadow_cone(light, light.position, corners)
        _fitted_shadow_cone(light, light.position, corners.copy())
        self.assertEqual(_narrowest_cone.cache_info().misses, 1)
        # Both are changed in place, as an array of a scene may be
        corners *= 3
        wider = _fitted_shadow_cone(light, light.position, corners)
        self.assertGreater(wider[1], first[1])
        light.position *= 4
        self.assertLess(_fitted_shadow_cone(light, light.position, corners)[1], wider[1])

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


class CameraShadowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def test_enable_shadows_sets_state_and_uniforms(self):
        camera = Camera(resolution=(32, 32))
        uniforms = camera.gpu.frame_uniforms
        camera.refresh_uniforms()
        self.assertFalse(camera._shadows_active())
        self.assertEqual(uniforms["shadow_enabled"], 0.0)

        camera.enable_shadows(resolution=512, softness=0.75)
        camera.refresh_uniforms()
        self.assertEqual(camera.shadow_resolution, 512)
        self.assertEqual(uniforms["shadow_enabled"], 1.0)
        self.assertAlmostEqual(uniforms["shadow_softness"], 0.75)
        with self.assertRaises(ValueError):
            camera.enable_shadows(resolution=0)
        with self.assertRaises(ValueError):
            camera.enable_shadows(softness=-1.0)

        # Each light can opt out while shadows stay enabled.
        camera.set_lighting(key=Light([-3, -2, 8], shadow=False))
        camera.refresh_uniforms()
        self.assertEqual(uniforms["shadow_enabled"], 0.0)
        self.assertEqual([layer for layer, *_ in camera.render_state.shadow_lights()], [1, 2])
        camera.fill_light.shadow = False
        camera.rim_light.set_intensity(0.0)
        self.assertFalse(camera._shadows_active())

    def test_frame_uniform_size_matches_the_rust_const(self):
        self.assertEqual(FRAME_DTYPE.itemsize, _phanim.frame_uniform_size())

    def test_light_radii_and_preview_quality_flag(self):
        class Presenter:
            def get_size(self):
                return (64, 48)

            def show(self, frame_view):
                pass

        def light_radii(camera):
            camera.refresh_uniforms()
            return camera.gpu.frame_uniforms["light_radii"]

        lights = dict(
            key=Light([-3, -2, 8], radius=0.25),
            fill=Light([2, 1, 5], radius=0.5),
            rim=Light([0, -4, 6], radius=0.75),
        )
        headless = Camera(resolution=(32, 32))
        headless.set_lighting(**lights)
        np.testing.assert_allclose(light_radii(headless), [0.25, 0.5, 0.75, 0.0])
        preview = Camera(window=Presenter(), resolution=(32, 32))
        preview.set_lighting(**lights)
        np.testing.assert_allclose(light_radii(preview), [0.25, 0.5, 0.75, 1.0])
        with preview.at_output_resolution():
            self.assertEqual(light_radii(preview)[3], 0.0)

    def test_close_light_does_not_clip_a_near_surface(self):
        matrix = shadow_view_projection(
            [0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 60.0, 100.0,
        )
        clip = matrix @ np.array([0.0, 0.0, -0.05, 1.0])
        depth = clip[2] / clip[3]
        self.assertGreater(depth, 0.0)
        self.assertLess(depth, 1.0)


class LightingSeekScene(Scene):
    def construct(self):
        camera = self.camera
        self.first_key = camera.key_light
        self.first_background = list(camera.background_rgba)
        camera.set_pbr_quality("low")
        self.wait(0.5)

        # In place, as a script holding the light would
        camera.key_light.position[0] = 3.0
        camera.key_light.set_color(RED).set_intensity(0.3).set_radius(1.5)
        camera.key_light.shadow_target[1] = 2.0
        camera.light_source.move_to([1.0, 2.0, 3.0])
        camera.enable_shadows(False, resolution=256, softness=0.0)
        camera.set_tone_mapping("agx").set_exposure(2.0)
        self.set_background_color(BLUE, 0.5)
        self.sky = StudioSkybox(light_strength=0.5)
        camera.set_environment(self.sky)
        camera.set_pbr_quality(
            "high", ao=0.5, ao_radius=2.0, gi=False, gi_intensity=0.7, gi_bounds=((1, 2, 3), 4.0)
        )
        self.wait(0.5)

        self.sky.set_light_strength(2.0)
        self.second_key = Light([4, 5, 6], color=GREEN)
        camera.set_lighting(
            ambient_intensity=0.7, ambient_color=RED, key=self.second_key,
            fill=Light([7, 8, 9], color=RED), rim=Light([1, 0, 0], intensity=0.9),
        )
        self.wait(0.5)


class KeyLightTests(unittest.TestCase):
    def test_the_light_and_its_mobject_share_one_position(self):
        state = Camera(resolution=(32, 32)).render_state

        def check(position):
            for place in (
                state.key_position(), state.key_light.position, state.light_source.get_location(),
            ):
                np.testing.assert_allclose(place, position)

        check([-10, 10, 10])
        state.key_light.position = np.array([1.0, 2.0, 3.0])
        check([1, 2, 3])
        state.key_light.position[0] = 4.0
        check([4, 2, 3])
        state.light_source.move_to([0, 0, 5])
        check([0, 0, 5])
        before = state.snapshot()
        state.key_light = Light([7, 8, 9])
        check([7, 8, 9])
        state.light_source.move_to([6, 6, 6])
        state.restore(before)
        check([0, 0, 5])
        self.assertIs(state.snapshot(), before)


class LightingTimelineTests(unittest.TestCase):
    def test_timeline_seek_restores_every_render_setting(self):
        scene = LightingSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        camera = scene.camera

        def frame():
            camera.refresh_uniforms()
            uniforms = camera.gpu.frame_uniforms
            values = {
                name: np.array(uniforms[name]) for name in camera.render_state.get_uniforms()
            }
            values["light_radii"] = np.array(uniforms["light_radii"])
            values["target"] = camera.key_light.shadow_target.copy()
            values["automatic radius"] = np.array(camera.key_light.radius is None)
            sky = camera.environment
            values["other"] = np.array([
                0.0 if sky is None else sky.get_light_strength(),
                camera.render_state.use_default_ambient,
                camera.render_state.use_default_shadows,
                camera.shadow_resolution,
                list(PBR_QUALITIES).index(camera.pbr_quality),
                camera.render_state.ao, camera.render_state.ao_radius or 0.0,
                TONE_MAPPINGS[camera.tone_mapping], camera.exposure,
                *camera.background_rgba,
                camera.render_state.gi, camera.render_state.gi_intensity,
                *([0.0] * 4 if camera.render_state.gi_bounds is None else camera.render_state.gi_bounds),
            ])
            return values

        live = []
        wait = scene.wait

        def recording_wait(*args, **kwargs):
            live.append(frame())
            return wait(*args, **kwargs)

        scene.wait = recording_wait
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        camera.key_light.set_intensity(5.0)

        for part in (0, 2, 1, 0):
            with self.subTest(part=part):
                scene.seek(0.25 + 0.5 * part)
                restored = frame()
                for name, value in live[part].items():
                    np.testing.assert_array_equal(restored[name], value, err_msg=name)
                self.assertIs(
                    camera.key_light, scene.second_key if part == 2 else scene.first_key
                )
        self.assertEqual(camera.background_rgba, scene.first_background)

        states = [item.state.render_state for item in scene.timeline.frames]
        self.assertLessEqual(len({id(state) for state in states}), 4)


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
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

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
class ShadowShapeTests(unittest.TestCase):
    """What a light above a white floor leaves dark, seen from straight above."""

    SIZE = 200  # pixels, for a frame 8 units high

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(self, light="key", scale=1.0, **settings):
        dark = Light([0, 0, 5], intensity=0.0)
        settings = {"position": np.array([-6.0, 0.0, 6.0]) * scale, **settings}
        camera = Camera(resolution=(self.SIZE, self.SIZE), samples=1)
        camera.set_lighting(ambient_intensity=0.1, **{
            "key": dark, "fill": dark, "rim": dark, light: Light(intensity=2.0, **settings),
        })
        camera.frame.set_shape(8 * scale, 8 * scale)
        camera.enable_shadows(resolution=1024, softness=0.0)
        return camera

    def floor(self, scale=1.0):
        floor = Square3D(side_length=16 * scale, resolution=(2, 2), color=WHITE)
        return floor.set_pbr(metallic=0.0, roughness=1.0, specular=0.0)

    def blocker(self, height=1.0, scale=1.0):
        square = Square3D(side_length=scale, resolution=(8, 8), color=WHITE)
        square.set_pbr(metallic=0.0, roughness=1.0)
        return square.move_to(np.array([-2.0, 0.0, height]) * scale)

    @staticmethod
    def picture(camera, *mobs):
        camera.capture(*mobs)
        return np.asarray(camera.get_image().convert("L"), dtype=float)

    def darkness(self, camera, *mobs):
        """1 where a light is blocked and 0 where it is not, of the floor alone."""
        picture = self.picture(camera, *mobs)
        camera.enable_shadows(False)
        lit = self.picture(camera, *mobs)
        camera.enable_shadows(True, resolution=1024, softness=0.0)
        return (lit - picture) / (lit - 90)

    def test_every_light_casts_a_shadow(self):
        shadows = [
            self.darkness(self.camera(light), self.floor(), self.blocker())
            for light in ("key", "fill", "rim")
        ]
        self.assertGreater(shadows[0].max(), 0.5)
        for other in shadows[1:]:
            np.testing.assert_allclose(shadows[0], other, atol=0.02)

    def test_a_flat_floor_has_no_shadow_at_any_scale(self):
        for scale in (1e-3, 1.0, 1e3):
            for radius in (None, 0.0, 0.5 * scale):
                for height in (6.0, 0.6):
                    with self.subTest(scale=scale, radius=radius, height=height):
                        camera = self.camera(
                            scale=scale, radius=radius, shadow_distance=100 * scale,
                            position=np.array([-6.0, 0.0, height]) * scale,
                        )
                        dark = self.darkness(camera, self.floor(scale))
                        np.testing.assert_allclose(dark, 0.0, atol=1e-9)

    def test_soft_shadows_widen_with_the_distance_from_the_blocker(self):
        def half_shadow(height, radius):
            """How wide the edge of the shadow is, in pixels."""
            camera = self.camera(radius=radius, position=[0.0, 0.0, 8.0])
            blocker = self.blocker(height).set_x(1.5)
            # Only the right edge of the shadow is not hidden by the blocker
            across = self.darkness(camera, self.floor(), blocker)[self.SIZE // 2]
            return int(((across > 0.03) & (across < 0.97)).sum())

        hard = half_shadow(2.0, 0.0)
        self.assertLessEqual(hard, 3)
        self.assertEqual(hard, half_shadow(2.0, None))
        near, far = half_shadow(0.5, 0.5), half_shadow(2.0, 0.5)
        # Twice the radius * height / (light - height)
        expected = 2 * 0.5 * 2.0 / 6.0 * self.SIZE / 8
        self.assertGreater(far, 2 * near)
        self.assertAlmostEqual(far, expected, delta=0.35 * expected)

    def test_a_cut_out_casts_no_shadow(self):
        def leaf(alpha, cutoff, texture=None):
            square = Square3D(side_length=1.0, resolution=(2, 2)).move_to([-2.0, 0.0, 1.0])
            points = square.get_points()[[0, 2, 1, 1, 2, 3]]
            slots = ("BaseColor", "MetallicRoughness", "Normal", "Emissive", "Occlusion")
            textures = {
                f"{slot}Texture": ImageFile(neutral_texture_path(f"{slot}Texture"))
                for slot in slots
            }
            return TriangleMeshSurface(
                points, np.tile([0.0, 0.0, 1.0], (6, 1)), np.zeros((6, 2)),
                np.array([1.0, 1.0, 1.0, alpha]), alpha_cutoff=cutoff, double_sided=True,
                textures=textures,
            )

        camera, floor = self.camera(), self.floor()
        solid = self.darkness(camera, floor, leaf(0.2, 0.0))
        self.assertGreater(solid.max(), 0.5)
        cut = self.darkness(camera, floor, leaf(0.2, 0.5))
        np.testing.assert_allclose(cut, 0.0, atol=1e-9)
        kept = self.darkness(camera, floor, leaf(0.8, 0.5))
        np.testing.assert_allclose(kept, solid, atol=0.02)

    def test_a_displaced_surface_casts_the_shadow_that_is_seen(self):
        camera, floor = self.camera(shadow_angle=40.0), self.floor()
        still = self.blocker()
        moved = self.picture(camera, floor, still.copy().shift([0.0, 1.5, 0.0]))
        styled = still.copy()
        ShaderStyle(
            "point += vec3f(0.0, mob.style_params.x, 0.0);", stage="vertex",
            params=(1.5, 0.0, 0.0, 0.0),
        ).apply_to_vmobject(styled)
        np.testing.assert_allclose(self.picture(camera, floor, styled), moved, atol=1.0)

        # One that reads the time is drawn again although nothing else changed
        timed = still.copy()
        ShaderStyle(
            "point += vec3f(0.0, frame.time, 0.0);", stage="vertex"
        ).apply_to_vmobject(timed)
        self.picture(camera, floor, timed)
        camera.animation_time = 1.5
        np.testing.assert_allclose(self.picture(camera, floor, timed), moved, atol=1.0)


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

        # So must a caster that stops casting, and one that starts again.
        sphere.set_pbr(cast_shadows=False)
        unshadowed = self.render(camera, floor, sphere)
        self.assertGreater(int((np.abs(unshadowed - shifted) > 10).sum()), 50)
        self.assertTrue((unshadowed >= shifted).all())
        sphere.set_pbr(cast_shadows=True)
        np.testing.assert_array_equal(shifted, self.render(camera, floor, sphere))


if __name__ == "__main__":
    unittest.main()
