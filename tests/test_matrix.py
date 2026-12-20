import gc
import unittest

from phanimlib import _phanim
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.matrix import Matrix
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.scene.scene import Scene, SceneState


class BracketlessMatrix(Matrix):
    """A Matrix whose brackets need no LaTeX, so the test runs everywhere."""

    def create_brackets(self, rows, v_buff, h_buff):
        return VGroup(Square(), Square())


def shell_members(container):
    if isinstance(container, Mobject):
        yield container
    elif isinstance(container, (list, tuple)):
        for item in container:
            yield from shell_members(item)


class MatrixContainerTests(unittest.TestCase):
    def setUp(self):
        _phanim.snapshot_clear()

    def tearDown(self):
        gc.collect()
        _phanim.snapshot_clear()

    def make_matrix(self):
        return BracketlessMatrix([[1.0, 2.0], [3.0, 4.0]])

    def test_copy_remaps_every_container(self):
        matrix = self.make_matrix()
        copied = matrix.copy()
        copied_family = copied.get_family()
        original_family = matrix.get_family()

        self.assertIsNot(copied.mob_matrix, matrix.mob_matrix)
        self.assertIsNot(copied.rows, matrix.rows)
        self.assertIsNot(copied.columns, matrix.columns)
        self.assertIsNot(copied.brackets, matrix.brackets)

        for row in copied.mob_matrix:
            for mob in row:
                self.assertIn(mob, copied_family)
                self.assertNotIn(mob, original_family)
        for group in (*copied.rows, *copied.columns, *copied.brackets):
            for mob in group:
                self.assertIn(mob, copied_family)
                self.assertNotIn(mob, original_family)
        for mob in (*copied.elements, *copied.ellipses):
            self.assertIn(mob, copied_family)
            self.assertNotIn(mob, original_family)

        # Accessors read the copy's own tree, not the original's
        self.assertIs(copied.get_row(0)[0], copied.mob_matrix[0][0])
        self.assertIs(copied.get_column(1)[1], copied.mob_matrix[1][1])

    def test_snapshot_shell_holds_only_shell_mobjects(self):
        matrix = self.make_matrix()
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.add(matrix)
        state = SceneState(scene)
        shell = state.mobjects_to_copies[matrix]
        self.assertIsNot(shell, matrix)

        live_ids = {id(mob) for mob in matrix.get_family()}
        containers = (
            shell.mob_matrix, shell.rows, shell.columns, shell.brackets,
            shell.elements, shell.ellipses,
        )
        members = [mob for container in containers for mob in shell_members(container)]
        self.assertTrue(members)
        for mob in members:
            self.assertNotIn(id(mob), live_ids)


if __name__ == "__main__":
    unittest.main()
