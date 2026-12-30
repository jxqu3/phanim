import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import (
    BLACK, WHITE, Camera, Light, Planet, ShaderStyle, Skybox, Sphere, Square3D, Star,
)
from phanimlib.mobject.types.surface import TexturedSurface
from phanimlib.mobject.types.three_d_model import TriangleMeshSurface, neutral_texture_path
from phanimlib.renderer.pbr_quality import (
    BOUNDS_MARGIN, CUBE_STEPS, PBR_QUALITIES, place_voxels,
)
from phanimlib.renderer.shader_source import read_shader_file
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


class VoxelPlacementTests(unittest.TestCase):
    def test_cubes_move_in_steps_of_the_widest_sample(self):
        """Or the levels of a cube would be made of other voxels wherever the camera goes."""
        trace = read_shader_file("inserts/voxel_trace.wgsl")
        self.assertIn(f"const VOXEL_WIDEST_PARTS: u32 = {CUBE_STEPS}u;", trace)
        for x in np.linspace(-3, 3, 50):
            for cube in place_voxels((x, 2 * x, -x), 8.0, 3, 128).cubes:
                steps = np.array(cube.low) / (cube.size / CUBE_STEPS)
                np.testing.assert_array_equal(steps, np.round(steps))

    def test_cones_stay_within_cubes_which_hold_the_frame(self):
        for height in np.geomspace(1e-3, 1e5, 200):
            center = height * np.array([0.3, -7.1, 2.2])
            grid = place_voxels(center, height, 2, 128)
            for cube in grid.cubes:
                offset = np.abs(np.array(cube.low) + cube.size / 2 - center)
                self.assertLessEqual(offset.max() + cube.reach, cube.size / 2 * (1 + 1e-9))
            widest = max(cube.reach for cube in grid.cubes if cube.share >= 1)
            self.assertGreater(2 * widest, 16 / 9 * height * 0.98)

    def test_zooming_fades_from_one_size_to_the_next(self):
        """Every size keeps nearly its share of the cones from one height to the next."""
        def shares(height):
            grid = place_voxels((0, 0, 0), height, 3, 128)
            return {cube.size: cube.share for cube in grid.cubes}

        heights = np.geomspace(1, 64, 3000)
        for before, after in zip(map(shares, heights), map(shares, heights[1:])):
            for size in before.keys() | after.keys():
                self.assertAlmostEqual(before.get(size, 0), after.get(size, 0), delta=0.02)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class VoxelLightTests(unittest.TestCase):
    """What the cones find at half of the picture's size, in a cube around the origin."""

    SIZE = 160

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(
        self, key=DARK, level="medium", center=(0, 0, 0), height=4.0, size_in_pixels=SIZE,
        bounds=((0, 0, 0), 8.5), **settings,
    ):
        camera = Camera(resolution=(size_in_pixels, size_in_pixels), samples=1)
        camera.set_lighting(ambient_intensity=0.0, key=key, fill=DARK, rim=DARK)
        camera.frame.set_shape(height, height)
        camera.frame.move_to(center)
        camera.set_pbr_quality(level, gi_bounds=bounds, **settings)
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
        def found(level, color):
            axes = 2.0 * np.eye(3)
            walls = [
                quad(
                    side * axes[i], axes[i - 2], axes[i - 1], color,
                    emission=WHITE, emission_strength=1.0,
                )
                for i in range(3) for side in (-1, 1)
            ]
            camera = self.camera(level=level, height=1.0, bounds=((0, 0, 0), 4.3))
            return self.bounced(camera, *walls)[..., :3]

        # White walls send all of it on, so each bounce adds as much as they emit
        for level, bounces in (("low", 1), ("medium", 2), ("high", 3)):
            with self.subTest(level=level):
                black = found(level, BLACK)
                # Lowest where walls meet whose normals point to different sides
                self.assertGreater(black.min(), 0.78)
                self.assertLess(black.max(), 1.05)
                self.assertAlmostEqual(found(level, WHITE).mean(), bounces, delta=0.12 * bounces)

    def test_a_small_lamp_lights_a_floor_without_a_pattern(self):
        """The light of a small lamp falls off evenly, whatever voxels and cones it is found with."""
        floor = quad([0, 0, 0], [4, 0, 0], [0, 4, 0])
        lamp = pbr(
            Sphere(radius=0.12, resolution=(24, 12), color=BLACK),
            emission=WHITE, emission_strength=30.0,
        ).move_to([2.6, 0.3, 1.8])
        # Voxels are 5 texels wide here
        camera = self.camera(center=(-0.5, 0, 0), height=3.0, size_in_pixels=480)
        light = self.bounced(camera, floor, lamp)[24:-24, 24:-24, 0].astype(float)
        y, x = np.mgrid[-1:1:light.shape[0] * 1j, -1:1:light.shape[1] * 1j]
        terms = np.stack([x**i * y**j for i in range(5) for j in range(5 - i)], axis=-1)
        terms = terms.reshape(-1, terms.shape[-1])
        even = terms @ np.linalg.lstsq(terms, light.ravel(), rcond=None)[0]
        self.assertGreater(light.mean(), 0.01)
        self.assertLess((light.ravel() - even).std() / light.mean(), 0.03)

    @staticmethod
    def room_axes(turn):
        cosine, sine = np.cos(turn), np.sin(turn)
        return 1.5 * np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]])

    def room_walls(self, turn):
        x, y, z = self.room_axes(turn)
        walls = [quad([0, 0, 0], y, z)]
        for room in (-x, x):
            walls += [quad(2 * room, y, z)]
            walls += [quad(room + side * z, x, y) for side in (-1, 1)]
            walls += [quad(room + side * y, x, z) for side in (-1, 1)]
        return walls

    def rooms(self, turn):
        """Two rooms with a wall without thickness between them, a lamp in the first, and a
        camera that sees the floor of one of them."""
        x, _, z = self.room_axes(turn)
        walls = self.room_walls(turn)
        # Its shadow map has to hold the other room, since places outside of it are lit
        lamp = Light(-x + 0.6 * z, intensity=2.0, shadow_target=-z, shadow_angle=80)

        def light(room, **settings):
            camera = self.camera(key=lamp, center=room - z, height=0.8, **settings)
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

    def test_it_stays_dark_with_cubes_that_follow_the_camera(self):
        # As large as if the frame, which has to be within a room, was 4 units high
        self.enterContext(patch("phanimlib.renderer.pbr_quality.FINEST_CUBE", 10.0))
        for turn, most in ((0.0, 0.03), (np.pi / 6, 0.06)):
            for level in ("low", "medium"):
                with self.subTest(turn=turn, level=level):
                    light, lit, dark = self.rooms(turn)
                    bright = light(lit, level=level, bounds=None)
                    self.assertGreater(bright, 0.05)
                    self.assertLess(light(dark, level=level, bounds=None), most * bright)

    def test_light_does_not_pop_where_cubes_move_or_change_their_size(self):
        camera = self.camera(self.LAMP, bounds=None, size_in_pixels=240)
        mobs = self.scene()

        def light(height, x):
            camera.frame.set_shape(height, height)
            camera.frame.move_to([x, 0, 0])
            found = self.bounced(camera, *mobs)[..., 0]
            # The same part of the floor, from 1 to 2 along x and -1 to 0 along y
            size = found.shape[0]
            x_places = size / 2 + (np.linspace(1.05, 1.95, 40) - x) * size / height - 0.5
            y_places = size / 2 + np.linspace(0.05, 0.95, 40) * size / height - 0.5
            places = np.meshgrid(y_places, x_places, indexing="ij")
            return map_coordinates(found.astype(float), places, order=1).mean()

        paths = {
            "zoom": [(height, 0.0) for height in np.geomspace(5.0, 11.5, 60)],
            "pan": [(6.0, x) for x in np.linspace(-0.7, 0.7, 60)],
        }
        for name, path in paths.items():
            with self.subTest(name):
                found = np.array([light(*place) for place in path])
                self.assertGreater(found.min(), 0.005)
                self.assertLess(np.abs(np.diff(found)).max() / found.mean(), 0.02)

    def test_lamps_enter_and_leave_the_list_without_a_trace(self):
        """With more lamps than are listed, none pops while the camera passes them, and no frame
        depends on the ones before or on what was kept."""
        def mobs():
            lamps = [
                pbr(
                    Sphere(radius=0.08, resolution=(16, 8), color=BLACK),
                    emission=WHITE, emission_strength=20.0,
                ).move_to([x, y, 0.6])
                for x in np.arange(-6, 6.1, 0.8) for y in (-0.7, 0.8)
            ]
            return [quad([0, 0, 0], [8, 0, 0], [0, 4, 0]), *lamps]

        places = np.linspace(-0.6, 0.6, 49)
        for level in ("medium", "high"):
            with self.subTest(level):
                scene = mobs()
                camera = self.camera(level=level, bounds=((0, 0, 0), 17.0))
                views, frames = [], []
                for x in places:
                    camera.frame.move_to([x, 0, 0])
                    views.append(camera.frame.copy())
                    frames.append(self.bounced(camera, *scene))
                # The floor in view repeats, so what is found stays nearly the same
                light = np.array([found[..., 0].mean() for found in frames])
                self.assertLess(np.abs(np.diff(light)).max() / light.mean(), 0.01)
                alone = self.camera(level=level, bounds=((0, 0, 0), 17.0))
                alone.renderer.native.keep_voxels(False)
                self.addCleanup(alone.renderer.native.keep_voxels, True)
                for index in (len(places) - 1, 7):
                    # Moving there from elsewhere would round differently
                    alone.frame = views[index]
                    np.testing.assert_array_equal(self.bounced(alone, *scene), frames[index])

    def test_a_lamp_does_not_shine_through_a_thin_wall(self):
        for turn, most in ((0.0, 0.03), (np.pi / 6, 0.05)):
            for level in ("medium", "high"):
                with self.subTest(turn=turn, level=level):
                    _, lit, dark = self.rooms(turn)
                    lamp = pbr(
                        Sphere(radius=0.15, resolution=(24, 12), color=BLACK),
                        emission=WHITE, emission_strength=20.0,
                    ).move_to(lit)

                    def light(room):
                        camera = self.camera(level=level, center=room - [0, 0, 1.5], height=0.8)
                        return self.bounced(camera, *self.room_walls(turn), lamp)[..., :3].mean()

                    bright = light(lit)
                    self.assertGreater(bright, 0.05)
                    self.assertLess(light(dark), most * bright)

    def test_lamps_shine_on_glossy_surfaces_unless_something_is_between(self):
        def shown(strength, *between):
            floor = quad([0, 0, 0], [4, 0, 0], [0, 4, 0], BLACK, roughness=0.3, specular=0.5)
            lamp = quad(
                [0, 0, 7], [0.4, 0, 0], [0, -0.4, 0], emission=WHITE, emission_strength=strength,
            )
            camera = self.camera(bounds=((0, 0, 3.5), 8.5))
            camera.capture(floor, lamp, *between)
            return np.asarray(camera.get_image(), dtype=float)[76:84, 76:84, 0].mean()

        dark = shown(0.0)
        # Behind the camera
        screen = quad([0, 0, 5.2], [1.5, 0, 0], [0, 1.5, 0], BLACK)
        self.assertGreater(shown(9.0) - dark, 20)
        self.assertLess(shown(9.0, screen) - dark, 0.1 * (shown(9.0) - dark))

    def test_a_frame_with_a_moving_camera_is_the_same_alone(self):
        for level in ("medium", "high"):
            with self.subTest(level):
                camera = self.camera(self.LAMP, level, bounds=None)
                for x in np.linspace(0, 1.3, 6):
                    camera.frame.move_to([x, 0, 0]).set_shape(4 + 3 * x, 4 + 3 * x)
                    last = self.bounced(camera, *self.scene())
                shown = np.asarray(camera.get_image())
                alone = self.camera(self.LAMP, level, bounds=None)
                alone.frame = camera.frame.copy()
                np.testing.assert_array_equal(self.bounced(alone, *self.scene()), last)
                np.testing.assert_array_equal(np.asarray(alone.get_image()), shown)

    def test_walls_block_the_light_of_the_sky_and_ambient_light(self):
        """A white surface in even light is as bright as it, and dark in a closed box."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "white.png"
            Image.new("RGB", (64, 32), (255, 255, 255)).save(path)
            sky = Skybox(str(path))
            floor = quad([0, 0, 0], [3, 0, 0], [0, 3, 0])
            for level in ("low", "medium", "high"):
                for source in ("sky", "ambient"):
                    with self.subTest(level=level, source=source):
                        camera = self.camera(level=level, height=0.8)
                        if source == "sky":
                            camera.set_environment(sky)
                        else:
                            camera.set_lighting(ambient_intensity=1.0, ambient_color=WHITE)
                        found = self.bounced(camera, floor)
                        np.testing.assert_allclose(found[..., :3], 1.0, atol=0.03)
                        axes = 2.0 * np.eye(3)
                        box = [
                            quad(side * axes[i], axes[i - 2], axes[i - 1], BLACK)
                            for i in range(3) for side in (-1, 1)
                        ]
                        self.assertLess(self.bounced(camera, floor, *box)[..., :3].mean(), 0.03)
            sky.image.close()

    def test_walls_on_the_sides_of_the_bounds_block_light(self):
        """Bounds that are exactly those of a room are what anyone would try first."""
        axes = 2.0 * np.eye(3)
        for middle in np.array([[0, 0, 0], [0.3, -1.7, 0.9]]):
            walls = [
                quad(middle + side * axes[i], axes[i - 2], axes[i - 1], BLACK)
                for i in range(3) for side in (-1, 1)
            ]
            for level in ("low", "medium", "high"):
                with self.subTest(level=level, middle=middle):
                    # Close to the floor, which is on a side itself
                    camera = self.camera(
                        level=level, center=middle - axes[2], height=0.8, bounds=(middle, 4.0)
                    )
                    camera.set_lighting(ambient_intensity=1.0, ambient_color=WHITE)
                    self.assertLess(self.bounced(camera, *walls)[..., :3].mean(), 0.03)

    def test_light_that_bounced_twice_gets_behind_a_screen(self):
        def light(**changes):
            quality = PBR_QUALITIES["medium"]._replace(**changes)
            wall = quad([-1.5, 0, 1], [0, 2, 0], [0, 0, 1])
            floor = quad([0, 0, 0], [1.5, 0, 0], [0, 2, 0])
            shade = quad([0.5, 0, 0.6], [0.001, 0, 0], [0, 2, 0])
            roof = quad([1.0, 0, 0.6], [0.5, 0, 0], [0, 2, 0])
            lamp = Light([4, 0, 6], intensity=2.0, shadow_target=[0, 0, 0], shadow_angle=40)
            camera = self.camera(lamp, center=(1.1, 0, 0), height=0.4)
            with patch.dict(PBR_QUALITIES, medium=quality):
                return self.bounced(camera, wall, floor, shade, roof)[..., :3].mean()

        self.assertGreater(light(), 1.15 * light(bounces=1))

    def test_see_through_surfaces_find_bounced_light_themselves(self):
        # The cube is 8.5 wide with its margin. How close the two get depends on the voxels.
        bounds = ((0, 0, 0), 8.5 * (1 - 2 * BOUNDS_MARGIN / PBR_QUALITIES["medium"].voxels))

        def shown(opacity, **settings):
            wall = quad([-1, 0, 1], [0, 2, 0], [0, 0, 1], "#ff0000")
            ball = pbr(Sphere(radius=0.4, resolution=(48, 24), color=WHITE)).move_to([0, 0, 0.8])
            camera = self.camera(self.LAMP, bounds=bounds, **settings)
            camera.capture(wall, ball.set_opacity(opacity))
            pixels = np.asarray(camera.get_image(), dtype=float)
            # The side of the ball that faces the wall
            return pixels[76:84, 66:71, 0].mean()

        solid = shown(0.999) - shown(0.999, gi=False)
        self.assertGreater(solid, 5)
        self.assertAlmostEqual(solid, shown(1.0) - shown(1.0, gi=False), delta=0.35 * solid)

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

    def test_what_stays_still_is_kept_without_a_difference(self):
        """A frame is the same, byte for byte, whether still surfaces are drawn again or not."""
        axes = 3.0 * np.eye(3)
        # Too much for the first list, which then has to grow
        walls = [
            quad(side * axes[i], axes[i - 2], axes[i - 1], "#808080")
            for i in range(3) for side in (-1, 1)
        ]

        def frames(level, keeps):
            camera = self.camera(self.LAMP, level, bounds=None)
            native = camera.renderer.native
            native.keep_voxels(keeps)
            self.addCleanup(native.keep_voxels, True)
            glowing = pbr(
                Sphere(radius=0.3, resolution=(24, 12)), emission=WHITE, emission_strength=5.0,
            )
            mobs = [*walls, *self.scene(), glowing.move_to([0, -1, 1])]
            pictures, restored = [], []
            for index in range(36):
                if index < 12 or index >= 24:
                    mobs[-1].shift([0.03, 0, 0])
                if 14 <= index < 18:
                    # So does something else that was still, in the same voxels as the floor
                    mobs[-2].shift([0, 0, -0.1])
                if index == 26:
                    camera.frame.shift([2.0, 0, 0])
                if index >= 18:
                    lamp = Light([3, 0, 2 + 0.02 * index], intensity=2.0, shadow_angle=60)
                    camera.set_lighting(key=lamp)
                pictures.append(self.bounced(camera, *mobs))
                restored.append(native.restored_cubes())
            return pictures, restored

        for level, cubes in (("low", 2), ("medium", 2), ("high", 3)):
            with self.subTest(level):
                pictures, restored = frames(level, True)
                # While one thing moves, while only the light does, and after the cubes moved
                for index in (11, 23, 35):
                    self.assertEqual(restored[index], cubes, restored)
                self.assertEqual(restored[15], 0)
                drawn, restored = frames(level, False)
                self.assertEqual(set(restored), {0})
                for index, (first, second) in enumerate(zip(pictures, drawn)):
                    np.testing.assert_array_equal(first, second, err_msg=f"frame {index}")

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
        self.assertEqual(float(camera.gpu.lighting_uniforms["has_gi"]), 0.0)


if __name__ == "__main__":
    unittest.main()
