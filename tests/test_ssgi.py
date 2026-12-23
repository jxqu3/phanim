"""Screen-space global illumination and ambient occlusion tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
for entry in (TESTS, TESTS / "tools"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import parity  # noqa: E402
from phanimlib import (  # noqa: E402
    BLUE,
    RED,
    WHITE,
    Camera,
    Circle,
    ImageMobject,
    Light,
    Scene,
    Sphere,
    Square,
    Square3D,
)
from phanimlib.renderer.postprocess import (  # noqa: E402
    Bloom,
    Posterize,
    RTDenoise,
    SSAO,
    SSGI,
)

HAS_GPU = parity.gpu_available()


class ScreenSpaceGIStateTests(unittest.TestCase):
    def test_defaults_and_setters(self):
        ssgi = SSGI()
        self.assertGreater(ssgi.radius, 0.0)
        self.assertEqual(ssgi.sample_count, 8)
        self.assertTrue(ssgi.half_resolution)
        self.assertGreaterEqual(ssgi.denoise_steps, 0)
        self.assertGreater(ssgi.ao_intensity, 0.0)
        self.assertIs(ssgi.set_radius(0.25), ssgi)
        ssgi.set_intensity(1.5).set_sample_count(4).set_half_resolution(False)
        ssgi.set_denoise_steps(0).set_ao_intensity(2.0)
        self.assertEqual(ssgi.radius, 0.25)
        self.assertEqual(ssgi.intensity, 1.5)
        self.assertEqual(ssgi.sample_count, 4)
        self.assertFalse(ssgi.half_resolution)
        self.assertEqual(ssgi.denoise_steps, 0)
        self.assertEqual(ssgi.ao_intensity, 1.0)
        params = ssgi.get_params()
        self.assertEqual(params["sample_count"], 4)
        self.assertEqual(params["ao_intensity"], 1.0)
        ssgi.set_params(radius=0.9, half_resolution=True, ao_intensity=0.3)
        self.assertEqual(ssgi.radius, 0.9)
        self.assertTrue(ssgi.half_resolution)
        self.assertEqual(ssgi.ao_intensity, 0.3)

    def test_ssao_defaults_and_setters(self):
        ssao = SSAO()
        self.assertEqual(ssao.sample_count, 8)
        self.assertTrue(ssao.half_resolution)
        ssao.set_params(radius=0.4, intensity=0.5, sample_count=12, denoise_steps=3)
        self.assertEqual(ssao.radius, 0.4)
        self.assertEqual(ssao.intensity, 0.5)
        self.assertEqual(ssao.sample_count, 12)
        self.assertEqual(ssao.denoise_steps, 3)

    def test_effect_tuple_and_bloom_ordering(self):
        from phanimlib.renderer.rust_backend import RustEngineRenderer

        renderer = object.__new__(RustEngineRenderer)
        renderer.camera = SimpleNamespace(
            post_processing_effects=[
                Bloom(intensity=1.0),
                Posterize(levels=4),
                SSGI(radius=0.75, intensity=2.0, sample_count=6),
                SSAO(radius=0.5, intensity=0.7, sample_count=4),
            ]
        )
        effects = renderer._effects()
        kinds = [effect[0] for effect in effects]
        self.assertEqual(kinds.count("ssgi"), 1)
        self.assertEqual(kinds.count("ssao"), 1)
        self.assertLess(kinds.index("ssgi"), kinds.index("bloom"))
        self.assertLess(kinds.index("ssao"), kinds.index("bloom"))
        ssgi = next(effect for effect in effects if effect[0] == "ssgi")
        self.assertEqual(ssgi[1:], (0.75, 2.0, 0.65, 6, True, 2))
        ssao = next(effect for effect in effects if effect[0] == "ssao")
        self.assertEqual(ssao[1:], (0.5, 0.7, 0.0, 4, True, 1))

    def test_rt_denoise_defaults_setters_tuple_and_timeline(self):
        from phanimlib.renderer.rust_backend import RustEngineRenderer

        effect = RTDenoise()
        self.assertTrue(effect.enabled)
        self.assertEqual(effect.passes, 1)
        self.assertEqual(effect.radius, 2)
        self.assertEqual(effect.strength, 1.0)
        self.assertEqual(effect.color_sigma, 0.15)
        self.assertEqual(effect.spatial_sigma, 1.3)
        self.assertEqual(effect.color_floor, 0.0)
        self.assertIs(effect.set_passes(9), effect)
        effect.set_radius(0).set_color_sigma(0.0).set_spatial_sigma(100.0)
        effect.set_color_floor(2.0).set_strength(-1.0).set_enabled(False)
        self.assertEqual(effect.passes, 4)
        self.assertEqual(effect.radius, 1)
        self.assertEqual(effect.color_sigma, 0.005)
        self.assertEqual(effect.spatial_sigma, 8.0)
        self.assertEqual(effect.color_floor, 1.0)
        self.assertEqual(effect.strength, 0.0)
        self.assertFalse(effect.enabled)
        with self.assertRaises(ValueError):
            effect.set_passes(float("nan"))
        with self.assertRaises(ValueError):
            effect.set_color_sigma(float("inf"))

        tuned = RTDenoise(
            passes=3,
            radius=2,
            color_sigma=0.2,
            spatial_sigma=1.5,
            color_floor=0.1,
            strength=0.8,
        )
        renderer = object.__new__(RustEngineRenderer)
        renderer.camera = SimpleNamespace(
            post_processing_effects=[Bloom(intensity=1.0), tuned]
        )
        effects = renderer._effects()
        denoise = next(effect for effect in effects if effect[0] == "rt_denoise")
        self.assertEqual(denoise[1:], (0.8, 3, 2, 0.2, 1.5, 0.1))
        tuned.set_params(
            method="atrous", levels=9, noise_sigma=1.5, firefly_clamp=False
        )
        self.assertIn(("rt_atrous", 0.8, 5, 1.5, False), renderer._effects())
        # Only that filter averages frames, so a preview that does always uses it
        averaging = renderer._effects(average_frames=True)
        self.assertIn(("rt_atrous", 0.8, 5, 1.5, False), averaging)
        tuned.set_method("bilateral")
        self.assertEqual(renderer._effects(average_frames=True), averaging)
        renderer.camera.post_processing_effects = []
        self.assertEqual(
            [effect[0] for effect in renderer._effects(average_frames=True)], ["rt_atrous"],
        )
        with self.assertRaises(ValueError):
            tuned.set_method("median")
        state = tuned._timeline_state()
        tuned.set_params(passes=1, radius=4, enabled=False)
        tuned.set_params(
            method="bilateral", levels=1, noise_sigma=3.0, firefly_clamp=True
        )
        tuned._restore_timeline_state(state)
        self.assertEqual(tuned.get_params(), state)

        renderer.camera = SimpleNamespace(post_processing_effects=[effect])
        disabled = renderer._effects()[0]
        self.assertEqual(disabled[1], 0.0)

    def test_timeline_state_round_trip(self):
        for effect, changes in (
            (
                SSGI(radius=0.75, intensity=1.0, sample_count=8, denoise_steps=2, ao_intensity=0.6),
                {"radius": 0.3, "intensity": 2.0, "sample_count": 4, "denoise_steps": 0, "ao_intensity": 0.2},
            ),
            (
                SSAO(radius=0.75, intensity=0.8, sample_count=8, denoise_steps=1),
                {"radius": 0.2, "intensity": 0.4, "sample_count": 4, "denoise_steps": 3},
            ),
        ):
            state = effect._timeline_state()
            effect.set_params(**changes)
            effect._restore_timeline_state(state)
            self.assertAlmostEqual(effect.radius, 0.75)
            self.assertAlmostEqual(effect.intensity, state["intensity"])
            self.assertEqual(effect.sample_count, 8)
            self.assertEqual(effect.denoise_steps, state["denoise_steps"])


class _SSGITimelineScene(Scene):
    def construct(self):
        self.effect = SSGI(
            radius=0.75,
            intensity=1.0,
            sample_count=8,
            half_resolution=True,
            denoise_steps=2,
            ao_intensity=0.6,
        )
        self.camera.add_post_processing_effect(self.effect)
        self.wait(0.1)


@unittest.skipUnless(HAS_GPU, "no GPU adapter available")
class SSGIRenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the newest camera may capture; see shared_renderer.
        cls.enterClassContext(parity.shared_renderer())

    def build_scene(self, size=(160, 120), samples=1):
        camera = Camera(resolution=size, samples=samples)
        camera.frame.reorient(20, 65)
        camera.set_lighting(
            ambient_intensity=0.12,
            key=Light([-3, -2, 8], color=WHITE, intensity=1.2),
        )
        floor = Square3D(side_length=5.0, resolution=(4, 4), color=RED)
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=0.8, resolution=(28, 18)).set_color("#f2f2f2")
        sphere.move_to([0.0, 0.0, 0.8])
        sphere.set_pbr(metallic=0.0, roughness=0.7)
        return camera, floor, sphere

    def render(self, camera, *mobjects):
        camera.capture(*mobjects)
        return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()

    def test_off_by_default_and_removal_is_bit_identical(self):
        camera, floor, sphere = self.build_scene()
        self.assertEqual(camera.post_processing_effects, [])
        base = self.render(camera, floor, sphere)
        effect = SSGI(radius=1.0, intensity=2.0, sample_count=8, denoise_steps=2)
        camera.add_post_processing_effect(effect)
        changed = self.render(camera, floor, sphere)
        self.assertGreater(int(np.abs(changed - base).max()), 8)
        camera.remove_post_processing_effect(effect)
        restored = self.render(camera, floor, sphere)
        self.assertTrue(np.array_equal(base, restored))

    def test_ssgi_color_bleed_and_ssao_contact_darkening(self):
        camera, floor, sphere = self.build_scene()
        base = self.render(camera, floor, sphere)
        # Install the effect on a fresh camera so the base frame is untouched.
        gi_camera, gi_floor, gi_sphere = self.build_scene()
        gi_camera.add_post_processing_effect(
            SSGI(
                radius=1.0,
                intensity=2.0,
                sample_count=8,
                half_resolution=True,
                denoise_steps=2,
            )
        )
        gi = self.render(gi_camera, gi_floor, gi_sphere)
        ao_camera, ao_floor, ao_sphere = self.build_scene()
        ao_camera.add_post_processing_effect(
            SSAO(radius=1.0, intensity=1.0, sample_count=8, half_resolution=True, denoise_steps=1)
        )
        ao = self.render(ao_camera, ao_floor, ao_sphere)
        self.assertTrue(np.isfinite(gi).all())
        self.assertTrue(np.isfinite(ao).all())

        # Neutral sphere pixels get warmer from the red floor's bounce light.
        sphere_mask = (
            (base.max(axis=2) > 90)
            & (base.max(axis=2) - base.min(axis=2) < 25)
        )
        self.assertGreater(int(sphere_mask.sum()), 50)
        red_gain = (gi[sphere_mask][:, 0] - base[sphere_mask][:, 0]).mean()
        self.assertGreater(float(red_gain), 2.0)

        # The AO effect darkens the sphere near the floor contact.
        ao_luma = ao.astype(np.float64).mean(axis=2)
        base_luma = base.astype(np.float64).mean(axis=2)
        self.assertLess(float(ao_luma[sphere_mask].mean()), float(base_luma[sphere_mask].mean()) - 2.0)

        # The colored floor next to the sphere picks up bounce light as well.
        floor_mask = (base[:, :, 0] > 120) & (base[:, :, 0] > base[:, :, 1] + 40)
        self.assertGreater(int(floor_mask.sum()), 100)
        self.assertGreater(
            float(gi[floor_mask].astype(np.float64).mean()),
            float(base[floor_mask].astype(np.float64).mean()),
        )
        self.assertLess(
            float(ao[floor_mask].astype(np.float64).mean()),
            float(base[floor_mask].astype(np.float64).mean()),
        )

    def test_vector_and_image_overlays_are_not_tinted(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "overlay.png"
            pixels = np.zeros((16, 16, 3), dtype=np.uint8)
            pixels[..., 1] = 220
            Image.fromarray(pixels).save(path)
            camera, floor, sphere = self.build_scene()
            badge = Circle(
                radius=0.25, fill_color=BLUE, fill_opacity=1, stroke_width=0
            ).move_to([0.45, 0.2, 0.0])
            picture = ImageMobject(str(path), height=0.6)
            picture.shift([-1.0, 0.8, 0.0])
            base = self.render(camera, floor, sphere, badge, picture)
            camera.add_post_processing_effect(
                SSGI(radius=1.0, intensity=2.0, sample_count=8, denoise_steps=1)
            )
            gi = self.render(camera, floor, sphere, badge, picture)
            picture.image.close()
        blue_mask = (base[:, :, 2] > base[:, :, 0] + 30) & (base[:, :, 2] > 60)
        green_mask = (base[:, :, 1] > base[:, :, 0] + 80) & (base[:, :, 1] > 120)
        self.assertGreater(int(blue_mask.sum()), 5)
        self.assertGreater(int(green_mask.sum()), 20)
        self.assertTrue(np.array_equal(gi[blue_mask], base[blue_mask]))
        self.assertTrue(np.array_equal(gi[green_mask], base[green_mask]))

    def test_hidden_vector_fill_does_not_clear_gi_mask(self):
        """A depth-hidden vector fill must not erase the GI stencil bit."""

        def render(with_square, with_ssgi):
            camera = Camera(resolution=(320, 240), samples=1)
            camera.frame.reorient(20, 65)
            camera.set_lighting(
                ambient_intensity=0.12,
                key=Light([-3, -2, 8], color=WHITE, intensity=1.2),
            )
            wall = Square3D(side_length=40.0, resolution=(4, 4), color=RED)
            wall.set_pbr(metallic=0.0, roughness=0.9)
            wall.move_to([0.0, 0.0, -2.0])
            sphere = Sphere(radius=1.0, resolution=(36, 24)).set_color("#f2f2f2")
            sphere.set_pbr(metallic=0.0, roughness=0.7)
            mobjects = [wall, sphere]
            if with_square:
                # Drawn after the PBR surfaces and far behind the wall, so
                # depth hides it completely.
                square = Square(
                    side_length=20.0, fill_color=RED, fill_opacity=1.0, stroke_width=0
                )
                square.move_to([0.0, 0.0, -9.0])
                square.apply_depth_test()
                mobjects.append(square)
            if with_ssgi:
                camera.add_post_processing_effect(
                    SSGI(radius=1.5, intensity=2.0, sample_count=8, denoise_steps=0)
                )
            camera.capture(*mobjects)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()

        # Precondition: the square is completely hidden by the wall.
        self.assertTrue(np.array_equal(render(False, False), render(True, False)))
        self.assertTrue(np.array_equal(render(False, True), render(True, True)))

    def test_fixed_in_frame_overlay_does_not_cast_gi_shadow(self):
        """A HUD overlay at the frame plane must not block GI rays."""

        def render(with_overlay, with_ssgi):
            camera = Camera(resolution=(320, 240), samples=1)
            camera.frame.reorient(0, 0)
            camera.set_lighting(
                ambient_intensity=0.12,
                key=Light([-3, -2, 8], color=WHITE, intensity=1.2),
            )
            wall = Square3D(side_length=12.0, resolution=(4, 4), color=RED)
            wall.set_pbr(metallic=0.0, roughness=0.9)
            wall.move_to([0.0, 0.0, -2.0])
            mobjects = [wall]
            if with_overlay:
                overlay = Square(
                    side_length=1.0, fill_color=WHITE, fill_opacity=1.0, stroke_width=0
                )
                overlay.fix_in_frame()
                mobjects.append(overlay)
            if with_ssgi:
                camera.add_post_processing_effect(
                    SSGI(radius=1.5, intensity=2.0, sample_count=16, denoise_steps=2)
                )
            camera.capture(*mobjects)
            return np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()

        base_a = render(False, False)
        base_b = render(True, False)
        gi_a = render(False, True)
        gi_b = render(True, True)
        outside = np.all(base_a == base_b, axis=2)
        self.assertTrue(np.array_equal(gi_a[outside], gi_b[outside]))

    def test_ssgi_and_ssao_modes_are_finite_and_deterministic(self):
        def render_combo(half_resolution, denoise_steps):
            camera, floor, sphere = self.build_scene(size=(128, 96), samples=4)
            camera.add_post_processing_effect(
                SSGI(
                    radius=1.0,
                    intensity=1.5,
                    sample_count=8,
                    half_resolution=half_resolution,
                    denoise_steps=denoise_steps,
                )
            )
            camera.add_post_processing_effect(
                SSAO(
                    radius=0.8,
                    intensity=0.7,
                    sample_count=8,
                    half_resolution=half_resolution,
                    denoise_steps=denoise_steps,
                )
            )
            camera.add_post_processing_effect(Bloom(intensity=0.6, threshold=0.5, radius=3.0))
            camera.capture(floor, sphere)
            image = np.asarray(camera.get_image().convert("RGB"), dtype=np.int16).copy()
            self.assertTrue(np.isfinite(image).all())
            return image

        first = render_combo(True, 2)
        second = render_combo(True, 2)
        ok, report = parity.frames_close(
            first,
            second,
            mean_tolerance=4 / 255.0,
            max_tolerance=24 / 255.0,
            bad_fraction=0.01,
        )
        self.assertTrue(ok, f"SSGI render is not deterministic: {report}")
        full = render_combo(False, 0)
        self.assertGreater(int(np.abs(full - first).max()), 0)

    def test_bundled_gi_frames_match_direct_recording(self):
        """Render-bundle reuse on GI frames must not change the image."""
        camera, floor, sphere = self.build_scene()
        camera.add_post_processing_effect(
            SSGI(radius=1.0, intensity=2.0, sample_count=8, denoise_steps=1)
        )
        # The bundle is recorded after a couple of frames and executed after.
        frames = [self.render(camera, floor, sphere) for _ in range(5)]
        for frame in frames[1:]:
            self.assertTrue(np.array_equal(frames[0], frame))

    def test_timeline_restores_ssgi_settings(self):
        scene = _SSGITimelineScene(
            camera_config={"fps": 10, "resolution": (32, 32)},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        effect = scene.effect
        state = scene.timeline.frames[0].state
        self.assertTrue(any(effect is item[0] for item in state.effect_states))
        effect.set_params(
            radius=0.2,
            intensity=2.0,
            sample_count=4,
            denoise_steps=0,
            ao_intensity=0.1,
        )
        state.restore_scene(scene)
        self.assertAlmostEqual(effect.radius, 0.75)
        self.assertAlmostEqual(effect.intensity, 1.0)
        self.assertEqual(effect.sample_count, 8)
        self.assertEqual(effect.denoise_steps, 2)
        self.assertAlmostEqual(effect.ao_intensity, 0.6)


if __name__ == "__main__":
    unittest.main()
