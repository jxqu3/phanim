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

from phanimlib import Camera, GLTFModel, OUT, PI, RIGHT, UP
from phanimlib.utils.space_ops import rotation_matrix

FIXTURE = TESTS / "fixtures" / "moving_surfaces.npz"
CUBE = str(TESTS / "fixtures" / "gltf_cube.glb")
TRIANGLE = str(TESTS / "fixtures" / "gltf_triangle.gltf")


class MovingBodiesScene(golden_scenes.MovingSurfacesGolden):
    """With a glTF model, which the golden leaves out since it is lit wrongly (B-104)."""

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


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class ModelLightingTests(unittest.TestCase):
    # B-104. The stored normals stay as they were loaded.
    @unittest.expectedFailure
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
