import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import WHITE, Camera, Light, ShaderStyle, Sphere, Square3D
from phanimlib.mobject.types.three_d_model import TriangleMeshSurface, neutral_texture_path
from phanimlib.renderer.texture import ImageFile

LEVELS = ("low", "medium", "high")


def pbr(mob, **settings):
    return mob.set_pbr(**{"metallic": 0.0, "roughness": 1.0, "specular": 0.0, **settings})


class QualitySettingTests(unittest.TestCase):
    def test_invalid_settings_change_nothing(self):
        camera = Camera(resolution=(16, 16))
        camera.set_pbr_quality("low", ao=0.5, ao_radius=2.0)
        for level, settings in (
            ("ultra", {}), ("high", {"ao": 1.5}), ("high", {"ao": -0.1}),
            ("high", {"ao_radius": 0.0}), ("high", {"ao_radius": float("nan")}),
        ):
            with self.subTest(level=level, **settings), self.assertRaises(ValueError):
                camera.set_pbr_quality(level, **settings)
        state = camera.render_state
        self.assertEqual((state.pbr_quality, state.ao, state.ao_radius), ("low", 0.5, 2.0))

    def test_enable_shadows_takes_precedence_in_any_order(self):
        for shadows_first in (False, True):
            for enabled in (False, True):
                camera = Camera(resolution=(16, 16))
                steps = [
                    lambda: camera.set_pbr_quality("low"),
                    lambda: camera.enable_shadows(enabled, resolution=300),
                ]
                for step in reversed(steps) if shadows_first else steps:
                    step()
                camera.set_pbr_quality("off")
                camera.set_pbr_quality("high")
                self.assertEqual(camera._shadows_active(), enabled)
                self.assertEqual(camera.shadow_resolution, 300)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class QualityRenderTests(unittest.TestCase):
    """A white floor seen from straight above, 8 units high, with a small box wall on it."""

    SIZE = 160

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(self, level="medium", key=0.0, radius=None, **settings):
        dark = Light([0, 0, 5], intensity=0.0)
        camera = Camera(resolution=(self.SIZE, self.SIZE), samples=1)
        camera.set_lighting(
            ambient_intensity=0.5, ambient_color=WHITE, fill=dark, rim=dark,
            key=Light([-6, 0, 6], intensity=key, radius=radius),
        )
        camera.frame.set_shape(8, 8)
        # Light that bounces would brighten what is measured
        return camera.set_pbr_quality(level, **{"gi": False, **settings})

    @staticmethod
    def floor():
        return pbr(Square3D(side_length=16, resolution=(2, 2), color=WHITE))

    @staticmethod
    def wall(**settings):
        """Stands on the floor along x = 0."""
        wall = Square3D(side_length=2, resolution=(2, 2), color=WHITE, **settings)
        return pbr(wall.rotate(np.pi / 2, axis=[0, 1, 0]).move_to([0, 0, 1]))

    @staticmethod
    def picture(camera, *mobs):
        camera.capture(*mobs)
        return np.asarray(camera.get_image().convert("L"), dtype=float)

    @staticmethod
    def visibility(camera, *mobs):
        camera.capture(*mobs)
        return camera.renderer.temporal_buffer("visibility")

    def test_an_open_floor_is_not_darkened(self):
        for level in LEVELS:
            for angle in (0, 45, 80):
                with self.subTest(level=level, angle=angle):
                    camera = self.camera(level)
                    camera.frame.reorient(30, angle)
                    visible = self.visibility(camera, self.floor())
                    self.assertEqual(
                        visible.shape, (self.SIZE,) * 2 if level == "high" else (self.SIZE // 2,) * 2
                    )
                    np.testing.assert_allclose(visible, 1.0, atol=2e-3)

    def test_places_near_a_wall_are_darkened(self):
        for level in LEVELS:
            with self.subTest(level=level):
                camera, lit = self.camera(level), self.camera(level, ao=False)
                camera.frame.reorient(90, 20)
                mobs = self.floor(), self.wall()
                shown = self.picture(camera, *mobs)
                weaker = self.picture(camera.set_pbr_quality(level, ao=0.5, gi=False), *mobs)
                lit.frame.reorient(90, 20)
                open_ = self.picture(lit, *mobs)
                self.assertIsNone(lit.renderer.temporal_buffer("visibility"))
                middle = self.SIZE // 2
                beside, away = (middle + 6, middle), (self.SIZE - 5, middle)
                self.assertLess(shown[beside], weaker[beside])
                self.assertLess(weaker[beside], open_[beside])
                self.assertAlmostEqual(shown[away], open_[away], delta=1.0)

    def test_things_far_in_front_leave_no_halo(self):
        for level in LEVELS:
            with self.subTest(level=level):
                front = pbr(Sphere(radius=1.0, resolution=(48, 24), color=WHITE))
                front.move_to([0, 0, 4])
                open_ = self.picture(self.camera(level, ao=False), self.floor(), front)
                camera = self.camera(level, ao_radius=0.5)
                shown = self.picture(camera, self.floor(), front)
                np.testing.assert_allclose(shown, open_, atol=2.0)

    def test_a_radius_is_in_scene_units(self):
        def reach(scale, radius):
            camera = self.camera("high", ao_radius=radius)
            camera.frame.set_shape(8 * scale, 8 * scale)
            mobs = [mob.scale(scale, about_point=np.zeros(3)) for mob in (self.floor(), self.wall())]
            camera.frame.reorient(90, 20)
            return int((self.visibility(camera, *mobs)[:, self.SIZE // 2] < 0.98).sum())

        self.assertAlmostEqual(reach(1.0, 1.0), reach(10.0, 10.0), delta=2)
        self.assertGreater(reach(1.0, 1.0), 1.5 * reach(1.0, 0.4))

    def test_only_opaque_places_that_are_seen_block_light(self):
        def leaf(alpha, cutoff, double_sided=True):
            points = self.wall().get_points()[[0, 2, 1, 1, 2, 3]]
            textures = {
                f"{slot}Texture": ImageFile(neutral_texture_path(f"{slot}Texture"))
                for slot in ("BaseColor", "MetallicRoughness", "Normal", "Emissive", "Occlusion")
            }
            return TriangleMeshSurface(
                points, np.tile([1.0, 0.0, 0.0], (6, 1)), np.zeros((6, 2)),
                np.array([1.0, 1.0, 1.0, alpha]), alpha_cutoff=cutoff,
                double_sided=double_sided, textures=textures,
            )

        def darkest(mob):
            camera = self.camera()
            camera.frame.reorient(90, 20)
            return float(self.visibility(camera, self.floor(), mob).min())

        self.assertLess(darkest(self.wall()), 0.8)
        self.assertLess(darkest(leaf(1.0, 0.0)), 0.8)
        self.assertLess(darkest(leaf(0.8, 0.5)), 0.8)
        self.assertGreater(darkest(leaf(0.2, 0.5)), 0.99)
        self.assertGreater(darkest(self.wall().set_opacity(0.5)), 0.99)

    def test_a_displaced_surface_blocks_light_where_it_is_seen(self):
        camera = self.camera()
        camera.frame.reorient(90, 20)
        moved = self.visibility(camera, self.floor(), self.wall().shift([1.0, 0.0, 0.0]))
        styled = self.wall()
        ShaderStyle(
            "point += vec3f(mob.style_params.x, 0.0, 0.0);", stage="vertex",
            params=(1.0, 0.0, 0.0, 0.0),
        ).apply_to_vmobject(styled)
        np.testing.assert_allclose(
            self.visibility(camera, self.floor(), styled), moved, atol=0.02
        )

    def test_a_frame_does_not_depend_on_the_ones_before(self):
        def turned():
            camera = self.camera(key=1.0)
            camera.frame.reorient(60, 40)
            return camera

        def frame(camera, x):
            return self.picture(camera, self.floor(), self.wall().shift([x, 0.0, 0.0]))

        alone = frame(turned(), 1.0)
        camera = turned()
        for x in (0.0, 0.5):
            frame(camera, x)
        np.testing.assert_array_equal(frame(camera, 1.0), alone)

    def test_quality_softens_only_lights_without_a_radius(self):
        blocker = pbr(Square3D(side_length=1, resolution=(2, 2), color=WHITE))
        blocker.move_to([-3, 0, 3])
        mobs = self.floor(), blocker

        def edge(level, radius):
            picture = self.picture(self.camera(level, key=2.0, radius=radius, ao=False), *mobs)
            across = picture[self.SIZE // 2, self.SIZE // 2:]
            dark, lit = across.min(), across.max()
            self.assertGreater(lit - dark, 20)
            return int(((across > dark + 3) & (across < lit - 12)).sum())

        for level in LEVELS:
            with self.subTest(level=level):
                self.assertGreater(edge(level, None), edge(level, 0.0))

    def test_the_effects_toggle_of_a_preview_turns_quality_off(self):
        window = SimpleNamespace(
            get_size=lambda: (self.SIZE, self.SIZE), show=lambda view: None,
            effects_enabled=True,
        )
        camera = Camera(window=window, resolution=(self.SIZE, self.SIZE), samples=1)
        camera.set_pbr_quality("medium")

        def works():
            camera.capture(self.floor(), self.wall())
            settings = camera.gpu.lighting_uniforms["shadow_settings"]
            return (
                camera.renderer.temporal_buffer("visibility") is not None,
                bool(np.any(np.asarray(settings).reshape(3, 4)[:, 0] > 0)),
            )

        self.assertEqual(works(), (True, True))
        window.effects_enabled = False
        self.assertEqual(works(), (False, False))
        self.assertEqual(camera.pbr_quality, "medium")
        with camera.at_output_resolution():
            self.assertEqual(works(), (True, True))


if __name__ == "__main__":
    unittest.main()
