import unittest

import numpy as np

from phanimlib.mobject.implicit_surface import ImplicitSurface


def sphere_field(x, y, z):
    return x * x + y * y + z * z - 1.0


def gyroid_field(x, y, z):
    return (
        np.sin(x) * np.cos(y)
        + np.sin(y) * np.cos(z)
        + np.sin(z) * np.cos(x)
    )


def make_sphere(resolution=24):
    return ImplicitSurface(
        sphere_field,
        x_range=(-1.3, 1.3),
        y_range=(-1.3, 1.3),
        z_range=(-1.3, 1.3),
        resolution=resolution,
    )


def gyroid_callback_field(x, y, z):
    return gyroid_field(x, y, z)


def make_surface(func, resolution=16, level=0.0):
    ImplicitSurface.clear_cache()
    return ImplicitSurface(
        func,
        x_range=(-1.3, 1.3),
        y_range=(-1.3, 1.3),
        z_range=(-1.3, 1.3),
        resolution=resolution,
        level=level,
    )


class ImplicitSurfaceTests(unittest.TestCase):
    def setUp(self):
        ImplicitSurface.clear_cache()

    def test_sphere_vertices_sit_on_the_level(self):
        surface = make_sphere()
        points = surface.get_points()
        self.assertGreater(surface.get_num_triangles(), 0)
        radii = np.linalg.norm(points, axis=1)
        np.testing.assert_allclose(radii, 1.0, atol=0.03)

    def test_sphere_triangles_face_outward(self):
        surface = make_sphere()
        triangles = surface.get_points().reshape(-1, 3, 3).astype(float)
        signed_volume = np.einsum(
            "ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2]),
        ).sum() / 6.0
        self.assertAlmostEqual(signed_volume, 4 / 3 * np.pi, delta=0.5)

    def test_sphere_mesh_is_watertight(self):
        surface = make_sphere(resolution=20)
        triangles = np.round(surface.get_points().reshape(-1, 3, 3), 6)
        _, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        edge_counts = {}
        for a, b, c in faces:
            for u, v in ((a, b), (b, c), (c, a)):
                edge = (min(u, v), max(u, v))
                edge_counts[edge] = edge_counts.get(edge, 0) + 1
        self.assertGreater(len(edge_counts), 0)
        self.assertTrue(all(count == 2 for count in edge_counts.values()))

    def test_set_level_moves_the_surface(self):
        plane = ImplicitSurface(
            lambda x, y, z: z,
            x_range=(-1, 1),
            y_range=(-1, 1),
            z_range=(-1, 1),
            resolution=10,
        )
        np.testing.assert_allclose(plane.get_points()[:, 2], 0.0, atol=1e-5)
        plane.set_level(0.5)
        self.assertEqual(plane.get_level(), 0.5)
        np.testing.assert_allclose(plane.get_points()[:, 2], 0.5, atol=1e-5)
        # A new mesh stays where the old one was moved to
        plane.shift((0, 0, 2)).set_level(0.0)
        np.testing.assert_allclose(plane.get_points()[:, 2], 2.0, atol=1e-5)

    def test_undefined_field_gives_finite_points(self):
        surface = make_surface(lambda x, y, z: np.sqrt(x) - y, 16, 0.0)
        self.assertGreater(surface.get_num_points(), 0)
        self.assertTrue(np.isfinite(surface.get_points()).all())

    def test_field_away_from_level_gives_empty_mesh(self):
        surface = ImplicitSurface(
            lambda x, y, z: x * x + y * y + z * z + 1.0,
            x_range=(-1, 1),
            y_range=(-1, 1),
            z_range=(-1, 1),
            resolution=12,
        )
        self.assertEqual(surface.get_num_points(), 0)
        self.assertEqual(surface.get_num_triangles(), 0)

    def test_gyroid_level_set_vertices_sit_on_the_level(self):
        surface = ImplicitSurface(
            gyroid_field,
            x_range=(-np.pi, np.pi),
            y_range=(-np.pi, np.pi),
            z_range=(-np.pi, np.pi),
            resolution=20,
            level=0.4,
        )
        points = surface.get_points()
        self.assertGreater(len(points), 0)
        values = gyroid_field(points[:, 0], points[:, 1], points[:, 2])
        np.testing.assert_allclose(values, 0.4, atol=0.05)

    def test_cache_reuses_and_separates_meshes(self):
        ImplicitSurface.clear_cache()
        first = make_sphere(resolution=16)
        self.assertEqual(ImplicitSurface.cache_info()["misses"], 1)
        second = make_sphere(resolution=16)
        info = ImplicitSurface.cache_info()
        self.assertEqual(info["hits"], 1)
        self.assertEqual(info["size"], 1)
        np.testing.assert_allclose(first.get_points(), second.get_points())
        second.set_level(0.2)
        self.assertEqual(ImplicitSurface.cache_info()["misses"], 2)

    def test_compiled_and_callback_meshes_match(self):
        compiled = make_surface(gyroid_field, 16, 0.4)
        self.assertIsNotNone(compiled._lowered_program)
        callback = make_surface(gyroid_callback_field, 16, 0.4)
        self.assertIsNone(callback._lowered_program)
        np.testing.assert_allclose(
            callback.get_points(), compiled.get_points(), atol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
