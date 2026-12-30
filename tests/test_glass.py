import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import (
    BLACK, GREEN, RED, WHITE, Camera, Light, Sphere, Square, Square3D, TriangularPrism,
)
from phanimlib.mobject.types.three_d_model import TriangleMeshSurface, neutral_texture_path
from phanimlib.renderer.texture import ImageFile

DARK = Light([0, 0, 5], intensity=0.0)
PURE_RED, PURE_GREEN = "#ff0000", "#00ff00"


def board(color, x=0.0, z=-2.0, side=4.0):
    """Glows evenly and faces the camera."""
    shape = Square3D(side_length=side, resolution=(2, 2), color=BLACK).move_to([x, 0, z])
    return shape.set_pbr(
        metallic=0.0, roughness=1.0, specular=0.0, emission=color, emission_strength=0.5,
    )


def clear(mob, **settings):
    return mob.set_pbr(**{"metallic": 0.0, "roughness": 0.0, "transmission": 1.0, **settings})


def pane(color=WHITE, z=0.0, side=2.0, **settings):
    return clear(Square3D(side_length=side, resolution=(2, 2), color=color).move_to([0, 0, z]), **settings)


def ball(color=WHITE, **settings):
    return clear(Sphere(radius=1.0, resolution=(64, 32), color=color), **settings)


def leaf(color, z, alpha=0.5):
    """As a glTF model with the alpha mode BLEND has it."""
    points = Square3D(side_length=2, resolution=(2, 2)).move_to([0, 0, z]).get_points()
    slots = ("BaseColor", "MetallicRoughness", "Normal", "Emissive", "Occlusion")
    return TriangleMeshSurface(
        points[[0, 2, 1, 1, 2, 3]], np.tile([0.0, 0.0, 1.0], (6, 1)), np.zeros((6, 2)),
        np.array([*color, alpha]), alpha_cutoff=-1.0, double_sided=True, metallic=0.0,
        textures={
            f"{slot}Texture": ImageFile(neutral_texture_path(f"{slot}Texture")) for slot in slots
        },
    )


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class GlassTests(unittest.TestCase):
    """Glass at the origin, seen from straight above."""

    SIZE = 160

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(self, level="medium", samples=1, **lighting):
        camera = Camera(resolution=(self.SIZE, self.SIZE), samples=samples)
        camera.set_lighting(**{
            "ambient_intensity": 0.0, "key": DARK, "fill": DARK, "rim": DARK, **lighting,
        })
        camera.frame.set_shape(4, 4)
        return camera.set_pbr_quality(level)

    @staticmethod
    def picture(camera, *mobs):
        camera.capture(*mobs)
        return np.asarray(camera.get_image().convert("RGB"), dtype=float)

    @classmethod
    def middle(cls, picture, x=0.0):
        column = int(cls.SIZE * (0.5 + x / 4))
        half = cls.SIZE // 2
        return picture[half - 3:half + 3, column - 3:column + 3].mean((0, 1))

    def test_a_ball_shows_what_is_behind_it_upside_down(self):
        sides = [
            board(color, x, z=-6.0, side=12.0) for color, x in ((PURE_RED, -6.0), (PURE_GREEN, 6.0))
        ]
        for level in ("off", "low", "medium", "high"):
            for samples in (1, 4):
                with self.subTest(level=level, samples=samples):
                    shown = self.picture(self.camera(level, samples), *sides, ball())
                    left, right = self.middle(shown, -0.4), self.middle(shown, 0.4)
                    self.assertGreater(left[1], 100)
                    self.assertLess(left[0], 0.3 * left[1])
                    self.assertGreater(right[0], 100)
                    self.assertLess(right[1], 0.3 * right[0])

    def test_a_thin_pane_shows_what_is_behind_it_in_place(self):
        sides = board(PURE_RED, -2.0), board(PURE_GREEN, 2.0)
        for samples in (1, 4):
            camera = self.camera(samples=samples)
            camera.frame.reorient(20, 30)
            without = self.picture(camera, *sides)
            behind = self.picture(camera, *sides, pane())
            # Only 4% are reflected, of which little is seen where something bright is behind it
            bright = without.max(-1) > 100
            self.assertGreater(bright.mean(), 0.3)
            strongest = without.argmax(-1)[bright]
            kept, light = (
                np.take_along_axis(shown[bright], strongest[:, None], -1)
                for shown in (behind, without)
            )
            np.testing.assert_allclose(kept, light, atol=8)
            self.assertGreater(np.abs(kept - light).max(), 0.5)

    def test_glass_shows_the_glass_behind_it(self):
        for level, shows in (("medium", True), ("high", True), ("off", False)):
            with self.subTest(level=level):
                shown = self.middle(self.picture(
                    self.camera(level), board(WHITE), pane(PURE_RED, -1.0), pane(PURE_GREEN),
                ))
                if shows:
                    self.assertLess(shown.max(), 60)
                else:
                    self.assertGreater(shown[1], 100)

    def test_glass_beside_other_glass_needs_no_layer(self):
        left, right = (
            pane(color, z, side=1.0).shift([x, 0, 0])
            for color, z, x in ((PURE_RED, -0.5, -0.8), (PURE_GREEN, 0.0, 0.8))
        )
        shown = self.picture(self.camera("off"), board(WHITE), left, right)
        self.assertGreater(self.middle(shown, -0.8)[0], 100)
        self.assertGreater(self.middle(shown, 0.8)[1], 100)

    def test_flat_shapes_are_in_front_of_glass_or_behind_it(self):
        def label(z):
            return Square(
                side_length=1.0, fill_color=WHITE, fill_opacity=1, stroke_width=0,
            ).move_to([0, 0, z]).apply_depth_test()

        for samples in (1, 4):
            for in_order in (True, False):
                with self.subTest(samples=samples, in_order=in_order):
                    def shown(z):
                        mobs = [pane(PURE_RED), label(z)][::-1 if in_order else 1]
                        return self.middle(self.picture(
                            self.camera(samples=samples), board(BLACK), *mobs,
                        ))
                    self.assertGreater(shown(0.5).min(), 250)
                    behind = shown(-0.5)
                    self.assertGreater(behind[0], 200)
                    self.assertLess(behind[1], 60)

    def test_glass_colors_its_shadow(self):
        light = Light([0, 0, 6], intensity=2.0, shadow_angle=60)
        floor = Square3D(side_length=6, resolution=(2, 2), color=WHITE).move_to([0, 0, -2])
        floor.set_pbr(metallic=0.0, roughness=1.0, specular=0.0)

        def shown(*mobs):
            camera = self.camera("low", key=light).set_pbr_quality("low", gi=False)
            camera.enable_shadows(True)
            # From the side, so that the glass is not in the way
            camera.frame.reorient(0, 60).move_to([0, 0, -2])
            return self.middle(self.picture(camera, floor, *mobs))

        lit = shown()
        self.assertGreater(lit.min(), 100)
        above = pane(PURE_RED, 2.5, side=1.0)
        shadow = shown(above)
        self.assertGreater(shadow[0], 0.95 * lit[0])
        self.assertLess(shadow[1], 0.3 * lit[1])
        self.assertLess(shown(above.copy().set_pbr(transmission=0.0)).max(), 0.3 * lit.min())
        self.assertGreater(shown(above.copy().set_pbr(cast_shadows=False)).min(), 0.95 * lit.min())

    def test_glass_fades_in(self):
        camera = self.camera()
        # Not both sides, of which one would show through the other
        shades = [
            self.middle(self.picture(camera, board(WHITE), pane(PURE_RED).set_opacity(opacity)))[1]
            for opacity in (0.01, 0.3, 0.6, 1.0)
        ]
        self.assertTrue(np.all(np.diff(shades) < -10), shades)
        without = self.middle(self.picture(camera, board(WHITE)))[1]
        self.assertAlmostEqual(shades[0], without, delta=4)

    def test_surfaces_that_blend_share_an_image_with_solid_ones(self):
        # The first to name an image brings its pixels, and is here drawn after the other
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "shared.png")
            Image.new("RGBA", (2, 2), "white").save(path)
            blends, solid = leaf([1, 0, 0], 1), leaf([0, 1, 0], 0, alpha=1.0)
            solid.uniforms["gltf_options"][1] = 0.0
            for surface in (blends, solid):
                surface.textures["BaseColorTexture"] = ImageFile(path)
            Camera(resolution=(64, 36)).capture(blends, solid)

    def test_surfaces_that_blend_are_drawn_from_far_to_near(self):
        for order in (1, -1):
            for level in ("off", "medium"):
                with self.subTest(order=order, level=level):
                    leaves = [leaf([1, 0, 0], -0.5), leaf([0, 1, 0], 0.5)][::order]
                    shown = self.middle(
                        self.picture(self.camera(level, ambient_intensity=1.0), *leaves, board(BLACK))
                    )
                    self.assertGreater(shown[0], 60)
                    self.assertGreater(shown[1], 1.2 * shown[0])

    def test_a_frame_with_a_moving_camera_is_the_same_alone(self):
        def scene():
            return board(PURE_RED, -2.0), board(PURE_GREEN, 2.0), pane(z=-1.2), ball(absorption=0.2)

        camera = self.camera(samples=4)
        for angle in np.linspace(0, 20, 5):
            camera.frame.reorient(angle, 30)
            last = self.picture(camera, *scene())
        alone = self.camera(samples=4)
        alone.frame = camera.frame.copy()
        np.testing.assert_array_equal(self.picture(alone, *scene()), last)

    def test_glass_shows_no_dots_where_it_stands_on_something(self):
        # The floor is closer to its lower side than depths can tell apart
        floor = Square3D(side_length=12, resolution=(2, 2), color=WHITE).move_to([0, 0, -1.001])
        floor.set_pbr(metallic=0.0, roughness=1.0, specular=0.0)
        wall = board(PURE_GREEN, z=0.0, side=8.0).rotate(np.pi / 2, axis=[0, 1, 0], about_point=[0, 0, 0])
        camera = self.camera(ambient_intensity=1.0)
        camera.frame.set_shape(3, 3).reorient(15, 62)
        prism = clear(TriangularPrism(width=2.0, height=2.0, depth=1.8), ior=1.8, roughness=0.03)
        shown = self.picture(camera, floor, wall.shift([-3, 0, 0]), prism)
        beside = np.stack([
            np.abs(shown - np.roll(shown, shift, axis)).max(-1)
            for shift in (1, -1) for axis in (0, 1)
        ])
        dots = beside.min(0) > 25
        # A few are corners of the prism
        self.assertLess(dots[2:-2, 2:-2].sum(), 40)

    def test_glass_that_leaves_changes_nothing_after_it(self):
        camera = self.camera(samples=4)
        before = self.picture(camera, board(RED), board(GREEN, 2.0))
        self.picture(camera, board(RED), board(GREEN, 2.0), ball())
        np.testing.assert_array_equal(
            self.picture(camera, board(RED), board(GREEN, 2.0)), before,
        )


if __name__ == "__main__":
    unittest.main()
