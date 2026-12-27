"""Where surfaces are in the world while they move, however that is stored.

``fixtures/moving_surfaces.npz`` holds the world points and normals of every body of
``MovingSurfacesGolden``, as recorded when all motion was still written into the points.
Record it again (``tools/make_moving_fixture.py``) only if the scene itself changes.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import golden_scenes
import parity

from phanimlib import BLACK, Camera, FadeTransform, GLTFModel, Group, IN, LEFT, Light, ORIGIN
from phanimlib import OUT, PBRGroup, PI, RIGHT, UP, WHITE
from phanimlib import Sphere, Square3D, Torus, Transform
from phanimlib.utils.space_ops import rotation_matrix

FIXTURE = TESTS / "fixtures" / "moving_surfaces.npz"
CUBE = str(TESTS / "fixtures" / "gltf_cube.glb")
TRIANGLE = str(TESTS / "fixtures" / "gltf_triangle.gltf")


class MovingBodiesScene(golden_scenes.MovingSurfacesGolden):
    """With a glTF model, which the golden leaves out: it was lit wrongly when recorded."""

    def make_bodies(self):
        return {**super().make_bodies(), "model": GLTFModel(CUBE, height=1).move_to(3 * OUT)}

    def construct(self):
        super().construct()
        self.play(self.bodies["model"].animate.rotate(PI / 3, axis=UP).shift(RIGHT), run_time=0.5)


def world_geometry() -> dict[str, np.ndarray]:
    """The points and normals of the bodies in every third frame, by frame, name and kind."""
    scene, _ = parity.record_with_truth(MovingBodiesScene)
    found = {}
    for index in range(0, len(scene.timeline.frames), 3):
        scene.timeline.seek_frame(index)
        shown = {member for mob in scene.mobjects for member in mob.get_family()}
        for name, body in scene.bodies.items():
            if body not in shown:
                continue
            members = body.family_members_with_points()
            found[f"{index}/{name}/points"] = np.concatenate(
                [member.get_points() for member in members]
            ).astype(np.float32)
            if name != "model":
                found[f"{index}/{name}/normals"] = body.get_unit_normals().astype(np.float32)
    return found


class MovingSurfaceTests(unittest.TestCase):
    def test_recorded_frames_keep_their_world_geometry(self):
        found = world_geometry()
        with np.load(FIXTURE) as expected:
            self.assertEqual(sorted(found), sorted(expected))
            for key in expected:
                tolerance = 2e-5 if key.endswith("points") else 2e-4
                with self.subTest(key):
                    np.testing.assert_allclose(found[key], expected[key], rtol=0, atol=tolerance)


# Nothing in it is symmetric, so rows taken for columns would show
MATRIX = np.array([
    [0.9, -0.5, 0.2, 0.4],
    [0.3, 1.1, 0.0, -0.3],
    [0.0, 0.4, 0.8, 0.2],
])


def world(points):
    return points @ MATRIX[:, :3].T + MATRIX[:, 3]


class SurfaceTransformTests(unittest.TestCase):
    def test_points_and_bounds_follow_the_matrix(self):
        surface = Torus(resolution=(21, 11))
        mesh = surface.get_points().copy()
        surface.set_transform(MATRIX)
        np.testing.assert_array_equal(surface.data["mesh_point"], mesh)
        np.testing.assert_allclose(surface.get_points(), world(mesh), atol=1e-6)
        box = surface.get_bounding_box()
        np.testing.assert_allclose(box[0], world(mesh).min(0), atol=1e-6)
        np.testing.assert_allclose(box[2], world(mesh).max(0), atol=1e-6)
        with self.assertRaises(ValueError):
            surface.get_points()[0] = 0
        surface.set_points(surface.get_points())
        np.testing.assert_array_equal(surface.get_transform(), np.eye(3, 4))

    def test_transforms_leave_the_mesh_alone(self):
        surface = Torus(resolution=(21, 11))
        mesh = surface.data["mesh_point"].copy()
        expected = surface.copy()
        surface.shift(RIGHT).rotate(1.0, UP).stretch(2.0, 0).scale(0.5)
        np.testing.assert_array_equal(surface.data["mesh_point"], mesh)
        expected.apply_points_function(lambda points: points + RIGHT, about_edge=None)
        expected.apply_points_function(
            lambda points: points @ rotation_matrix(1.0, UP).T, about_edge=ORIGIN,
        )
        expected.apply_points_function(lambda points: points * [2.0, 1, 1])
        expected.apply_points_function(lambda points: points * 0.5)
        np.testing.assert_allclose(surface.get_points(), expected.get_points(), atol=1e-5)

    def test_a_morph_between_placed_surfaces_blends_their_world_points(self):
        start = Sphere(resolution=(11, 11)).rotate(1.0, RIGHT).shift(LEFT)
        end = Torus(resolution=(11, 11)).stretch(2.0, 1).shift(RIGHT)
        halfway = (start.get_points() + end.get_points()) / 2
        for animated in (True, False):
            moving, target = start.copy(), end.copy()
            if animated:
                animation = Transform(moving, target, rate_func=lambda t: t)
                animation.begin()
                animation.interpolate(0.5)
            else:
                moving.interpolate(start.copy(), target, 0.5)
            np.testing.assert_allclose(moving.get_points(), halfway, atol=1e-5)

    def test_a_fade_between_surfaces_puts_each_in_the_place_of_the_other(self):
        """Its ghosts take the uniforms of the other, but not its matrix or grid."""
        source = Group(
            Sphere(resolution=(11, 11)).shift(3 * LEFT), Torus(resolution=(9, 7)).shift(LEFT),
        )
        target = Sphere(resolution=(21, 15)).rotate(1.0, RIGHT).stretch(2.0, 1).shift(3 * RIGHT)
        animation = FadeTransform(source, target)
        animation.begin()
        for end, ghost, shown in (
            (animation.starting_mobject, 1, 0), (animation.ending_mobject, 0, 1),
        ):
            for member in end[ghost].family_members_with_points():
                self.assertTrue(member.has_grid())
            np.testing.assert_allclose(
                end[ghost].get_all_points().min(0), end[shown].get_bounding_box()[0], atol=1e-5,
            )
            np.testing.assert_allclose(
                end[ghost].get_all_points().max(0), end[shown].get_bounding_box()[2], atol=1e-5,
            )


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class PlacedDrawingTests(unittest.TestCase):
    def test_a_moved_surface_looks_like_one_built_in_its_place(self):
        """In the shaders, in triangle order, in shadows and in ray tracing alike."""
        def bodies():
            floor = Square3D(side_length=6, resolution=(2, 2)).shift(1.5 * IN)
            body = Torus(resolution=(31, 21)).set_opacity(0.7)
            return floor, body

        def picture(camera, *mobjects):
            camera.capture(*mobjects)
            return np.asarray(camera.get_image().convert("RGB"), int)

        for ray_tracing in ("off", "on"):
            with self.subTest(ray_tracing=ray_tracing), parity.shared_renderer():
                camera = Camera(resolution=(160, 90)).enable_shadows()
                floor, body = bodies()
                group = PBRGroup(floor, body, ray_tracing=ray_tracing)
                before = picture(camera, group)
                # The same camera, so that nothing it has kept of the body goes unnoticed
                body.set_transform(MATRIX)
                moved = picture(camera, group)
                body.set_points(body.get_points())
                baked = picture(camera, group)
                self.assertGreater(np.abs(moved - before).max(), 40)
                self.assertLessEqual(np.abs(moved - baked).max(), 2)

    def test_a_mirrored_body_keeps_its_front_and_its_inside(self):
        """A cube mirrored in one of its own planes is the same cube, whatever it is made of."""
        mirror = np.diag([-1.0, 1.0, 1.0])

        def picture(matrix, ray_tracing, **material):
            cube = GLTFModel(CUBE, height=2).center().apply_matrix(matrix)
            cube.rotate(0.5, UP).rotate(0.4, RIGHT).set_color(WHITE)
            wall = Square3D(side_length=8, resolution=(9, 9)).shift(2 * IN)
            wall.set_color_by_rgb_func(lambda points: 0.5 + 0.5 * np.sin(3 * points))
            group = PBRGroup(wall, cube, ray_tracing=ray_tracing)
            cube.set_pbr(**material)
            camera = Camera(resolution=(160, 90))
            camera.capture(group)
            return np.asarray(camera.get_image().convert("RGB"), int)

        solid = dict(metallic=0.0, roughness=0.5)
        glass = dict(metallic=0.0, roughness=0.02, transmission=1.0, ior=1.5)
        with parity.shared_renderer():
            for ray_tracing, material in (("off", solid), ("on", solid), ("on", glass)):
                with self.subTest(ray_tracing=ray_tracing, material=material):
                    plain = picture(np.eye(3), ray_tracing, **material)
                    mirrored = picture(mirror, ray_tracing, **material)
                    # Only the edges its triangles share run the other way
                    differs = np.abs(plain - mirrored).max(axis=2) > 6
                    self.assertLess(differs.mean(), 0.005)

    def test_a_moved_lamp_shines_from_where_it_is(self):
        dark = Light(ORIGIN, intensity=0)
        with parity.shared_renderer():
            camera = Camera(resolution=(160, 90))
            if not camera.renderer.ray_tracing_supported:
                self.skipTest("hardware ray queries are not supported")
            camera.set_lighting(ambient_intensity=0, key=dark, fill=dark, rim=dark)
            floor = Square3D(side_length=8, resolution=(2, 2), color=WHITE).shift(1.5 * IN)
            lamps = {
                "ball": Sphere(radius=0.4, resolution=(25, 13), color=BLACK),
                "ring": Torus(r1=0.8, r2=0.1, resolution=(25, 9), color=BLACK),
            }

            def picture(lamp):
                group = PBRGroup(floor, lamp, ray_tracing="on")
                lamp.set_pbr(emission=WHITE, emission_strength=4.0)
                camera.capture(group)
                return np.asarray(camera.get_image().convert("RGB"), int)

            for name, lamp in lamps.items():
                before = picture(lamp)
                for change in (
                    lambda: lamp.shift(2 * RIGHT).rotate(0.7, UP).scale(0.8),
                    lambda: lamp.stretch(-1.0, 0),
                    lambda: lamp.stretch(2.5, 1),
                ):
                    change()
                    moved = picture(lamp)
                    baked = picture(lamp.copy().set_points(lamp.get_points()))
                    with self.subTest(name):
                        self.assertGreater(np.abs(moved - before).mean(), 2)
                        # Another choice of triangles is other noise
                        self.assertLess(abs(moved.mean() - baked.mean()), 0.5)
                        self.assertLess(np.abs(moved - baked).mean(), 1.0)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class ModelLightingTests(unittest.TestCase):
    def test_lighting_of_a_model_follows_its_transform(self):
        turn = rotation_matrix(-PI / 3, RIGHT)
        cases = {"rotate": turn, "rotate and stretch": np.diag([1.0, 2.5, 1.0]) @ turn}
        with parity.shared_renderer():
            for name, matrix in cases.items():
                moved = GLTFModel(TRIANGLE, height=2).center()
                expected = moved.copy()
                moved.apply_matrix(matrix)
                for surface in expected.submobjects:
                    # Built in its place, so that nothing is left to transform
                    normals = surface.data["normal"] @ np.linalg.inv(matrix)
                    surface.set_points(surface.get_points() @ matrix.T)
                    surface.data["normal"] = (
                        normals / np.linalg.norm(normals, axis=1, keepdims=True)
                    )
                with self.subTest(name):
                    pictures = []
                    for model in (moved, expected):
                        camera = Camera(resolution=(64, 64))
                        camera.capture(model)
                        pictures.append(np.asarray(camera.get_image().convert("RGB"), int))
                    self.assertGreater(np.ptp(pictures[1]), 0)
                    self.assertLessEqual(np.abs(pictures[0] - pictures[1]).max(), 2)


if __name__ == "__main__":
    unittest.main()
