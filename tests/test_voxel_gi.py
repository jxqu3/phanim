import sys
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import BLACK, WHITE, Camera, Light, Planet, ShaderStyle, Sphere, Square3D, Star
from phanimlib.mobject.types.surface import TexturedSurface
from phanimlib.mobject.types.three_d_model import TriangleMeshSurface, neutral_texture_path
from phanimlib.renderer.pbr_quality import VoxelVolume
from phanimlib.renderer.texture import ImageFile

DARK = Light([0, 0, 5], intensity=0.0)


def pbr(mob, **settings):
    return mob.set_pbr(**{"metallic": 0.0, "roughness": 1.0, "specular": 0.0, **settings})


def quad(center, u, v, color=WHITE, **settings):
    """A flat surface around a center, half as long and wide as u and v."""
    mob = Square3D(resolution=(2, 2), color=color)
    places = mob.get_points()
    mob.set_points(np.array(center) + places[:, :1] * u + places[:, 1:2] * v)
    return pbr(mob, **settings)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class VoxelLightTests(unittest.TestCase):
    """What the cones find at half of the picture's size, in a cube around the origin."""

    SIZE = 160

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(self, key=DARK, level="medium", center=(0, 0, 0), height=4.0, **volume):
        camera = Camera(resolution=(self.SIZE, self.SIZE), samples=1)
        camera.set_lighting(ambient_intensity=0.0, key=key, fill=DARK, rim=DARK)
        camera.frame.set_shape(height, height)
        camera.frame.move_to(center)
        camera.set_pbr_quality(level)
        camera._voxel_volume = VoxelVolume(**{"center": (0, 0, 0), "size": 8.5, **volume})
        return camera

    @staticmethod
    def bounced(camera, *mobs):
        camera.capture(*mobs)
        return camera.renderer.temporal_buffer("bounced")

    def test_a_surface_neither_lights_nor_hides_itself(self):
        for level in ("low", "medium"):
            for u, v in (([4, 0, 0], [0, 4, 0]), ([3, 0, 1.5], [0, 4, 0]), ([3, 0, 0.8], [0, 3, 2])):
                with self.subTest(level=level, u=u, v=v):
                    floor = quad([0, 0, 0], u, v, emission=WHITE, emission_strength=1.0)
                    found = self.bounced(self.camera(level=level), floor)
                    self.assertLess(found[..., :3].mean(), 0.02)
                    self.assertGreater(found[..., 3].mean(), 0.98)

    def test_inside_a_glowing_box_light_comes_from_everywhere(self):
        axes = 2.0 * np.eye(3)
        walls = [
            quad(side * axes[i], axes[i - 2], axes[i - 1], emission=WHITE, emission_strength=1.0)
            for i in range(3) for side in (-1, 1)
        ]
        for level in ("low", "medium"):
            with self.subTest(level=level):
                camera = self.camera(level=level, height=1.0, size=4.3)
                found = self.bounced(camera, *walls)
                self.assertGreater(found[..., :3].min(), 0.8)
                self.assertLess(found[..., :3].max(), 1.05)

    def rooms(self, turn):
        """Two rooms with a wall without thickness between them, a lamp in the first, and a
        camera that sees the floor of one of them."""
        cosine, sine = np.cos(turn), np.sin(turn)
        x, y, z = 1.5 * np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])
        walls = [quad([0, 0, 0], y, z)]
        for room in (-x, x):
            walls += [quad(2 * room, y, z)]
            walls += [quad(room + side * z, x, y) for side in (-1, 1)]
            walls += [quad(room + side * y, x, z) for side in (-1, 1)]
        # Its shadow map has to hold the other room, since places outside of it are lit
        lamp = Light(-x + 0.6 * z, intensity=2.0, shadow_target=-z, shadow_angle=80)

        def light(room, **volume):
            camera = self.camera(key=lamp, center=room - z, height=0.8, **volume)
            return float(self.bounced(camera, *walls)[..., :3].mean())

        return light, -x, x

    def test_a_dark_room_behind_a_thin_wall_stays_dark(self):
        # The most that may leak, as a share of the light in the other room
        for turn, most in ((0.0, 0.03), (np.pi / 6, 0.05)):
            with self.subTest(turn=turn):
                light, lit, dark = self.rooms(turn)
                bright = light(lit)
                self.assertGreater(bright, 0.05)
                self.assertLess(light(dark), most * bright)

    def scene(self, x=0.0):
        """A lit red wall next to a floor that the lamp does not reach."""
        wall = quad([-1, 0, 1], [0, 2, 0], [0, 0, 1], "#ff0000")
        floor = quad([1, 0, 0], [2, 0, 0], [0, 2, 0])
        return [wall, floor, pbr(Sphere(radius=0.4, resolution=(24, 12))).move_to([x, 1, 0.5])]

    LAMP = Light([3, 0, 2], intensity=2.0, shadow_target=[0, 0, 0], shadow_angle=60)

    def test_colors_bounce_and_a_frame_does_not_depend_on_the_ones_before(self):
        camera = self.camera(self.LAMP)
        for x in (0.0, 0.5, 1.0):
            last = self.bounced(camera, *self.scene(x))
        self.assertGreater(last[..., 0].mean(), 0.01)
        self.assertGreater(last[..., 0].mean(), 5 * last[..., 1].mean())
        # Its picture is all that the scene pass makes of it
        shown = np.asarray(camera.get_image())
        alone = self.camera(self.LAMP)
        np.testing.assert_array_equal(self.bounced(alone, *self.scene(1.0)), last)
        np.testing.assert_array_equal(np.asarray(alone.get_image()), shown)

    def test_the_volume_is_filled_again_only_when_its_light_changes(self):
        camera, mobs = self.camera(self.LAMP), self.scene()
        if not camera.renderer.set_gpu_timing(True):
            self.skipTest("the GPU cannot time its work")
        self.addCleanup(camera.renderer.set_gpu_timing, False)

        def fills():
            camera.capture(*mobs)
            return "voxels" in camera.renderer.gpu_timings()

        self.assertTrue(fills())
        self.assertFalse(fills())
        camera.frame.reorient(20, 30)
        camera.animation_time = 1.0
        self.assertFalse(fills())
        camera.set_lighting(key=Light([3, 0, 2.5], intensity=1.0))
        self.assertTrue(fills())
        mobs[-1].shift([0.1, 0, 0])
        self.assertTrue(fills())
        # Clouds move by themselves
        mobs.append(Planet(radius=0.5, resolution=(24, 12)).move_to([0, -1, 1]))
        self.assertTrue(fills())
        camera.animation_time = 2.0
        self.assertTrue(fills())

    def test_all_surfaces_bounce_light(self):
        def leaf():
            points = quad([0, 0, 0], [1, 0, 0], [0, 1, 0]).get_points()[[0, 2, 1, 1, 2, 3]]
            textures = {
                f"{slot}Texture": ImageFile(neutral_texture_path(f"{slot}Texture"))
                for slot in ("BaseColor", "MetallicRoughness", "Normal", "Emissive", "Occlusion")
            }
            return TriangleMeshSurface(
                points, np.tile([0.0, 0.0, 1.0], (6, 1)), np.zeros((6, 2)), np.ones(4),
                double_sided=True, textures=textures,
            )

        def styled():
            # Moved into the volume by its style alone
            mob = pbr(Sphere(radius=0.8, resolution=(24, 12), color=WHITE)).shift([0, 0, -9])
            ShaderStyle("point.z += 9.0;", stage="vertex").apply_to_vmobject(mob)
            return mob

        def painted():
            return Sphere(radius=0.8, resolution=(24, 12), color=BLACK).set_color_by_code(
                "color = vec4f(1.0, 1.0, 1.0, 1.0);"
            )

        def odd():
            return pbr(Sphere(radius=0.8, resolution=(24, 12), color=WHITE)).replace_shader_code(
                "    in: VertexOutput,", "    in: VertexOutput, @builtin(sample_index) i: u32,"
            )

        white = neutral_texture_path("BaseColorTexture")
        makers = {
            "surface": lambda: pbr(Sphere(radius=0.8, resolution=(24, 12), color=WHITE)),
            "textured": lambda: TexturedSurface(Sphere(radius=0.8, resolution=(24, 12)), white),
            "gltf": leaf,
            "planet": lambda: Planet(radius=0.8, resolution=(24, 12)),
            "star": lambda: Star(radius=0.8, resolution=(24, 12)),
            "styled": styled,
            "painted": painted,
            "odd": odd,
        }
        floor = quad([0, 0, -1], [4, 0, 0], [0, 4, 0], BLACK)
        lamp = Light([1, 0, -0.9], intensity=2.0, shadow_target=[0, 0, 0], shadow_angle=80)
        for name, make in makers.items():
            with self.subTest(name=name):
                camera = self.camera(lamp, height=6.0)
                if name == "odd":
                    with self.assertLogs("phanimlib.renderer.rust_backend", "WARNING") as logs:
                        found = self.bounced(camera, floor, make())
                        camera.capture(floor, make())
                    self.assertEqual(len(logs.output), 1)
                else:
                    found = self.bounced(camera, floor, make())
                # Around it, on the floor
                rim = found[self.SIZE // 4, self.SIZE // 4 + 14: self.SIZE // 4 + 20, :3]
                self.assertGreater(rim.mean(), 0.005)

    def test_only_a_quality_with_a_volume_keeps_voxels(self):
        camera = self.camera(self.LAMP)
        self.assertIsNotNone(self.bounced(camera, *self.scene()))
        self.assertGreater(camera.renderer.native.voxel_bytes(), 0)
        camera.set_pbr_quality("off")
        self.assertIsNone(self.bounced(camera, *self.scene()))
        self.assertEqual(camera.renderer.native.voxel_bytes(), 0)
        self.assertEqual(float(camera.gpu.lighting_uniforms["gi_strength"]), 0.0)


if __name__ == "__main__":
    unittest.main()
