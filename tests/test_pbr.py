import unittest

import numpy as np

from phanimlib.constants import RED
from phanimlib.mobject.geometry import Circle
from phanimlib.mobject.mobject import Group, PBRGroup, PBRMaterial
from phanimlib.mobject.three_dimensions import Sphere
from phanimlib.utils.color import color_to_rgb


class PBRUniformTests(unittest.TestCase):
    def test_defaults_keep_the_legacy_path(self):
        mob = Circle()
        metallic, roughness, specular, model = mob.get_pbr()
        self.assertEqual(metallic, 0.0)
        self.assertEqual(roughness, 0.5)
        self.assertEqual(specular, 0.5)
        self.assertEqual(model, 0.0)
        np.testing.assert_array_equal(mob.uniforms["pbr_emission"], np.zeros(4))

    def test_setting_a_material_field_enables_pbr(self):
        mob = Circle()
        mob.set_pbr(metallic=1.0, roughness=0.2)
        np.testing.assert_allclose(mob.get_pbr(), [1.0, 0.2, 0.5, 1.0])

    def test_values_are_clamped(self):
        mob = Circle()
        mob.set_pbr(metallic=3.0, roughness=-2.0, specular=2.0)
        np.testing.assert_allclose(mob.get_pbr(), [1.0, 0.0, 1.0, 1.0])

    def test_explicit_disable_returns_to_legacy(self):
        mob = Circle()
        mob.set_pbr(metallic=1.0)
        mob.set_pbr(enabled=False)
        self.assertEqual(mob.get_pbr()[3], 0.0)

    def test_zero_emission_strength_alone_does_not_enable(self):
        mob = Circle()
        mob.set_pbr(emission_strength=0.0)
        self.assertEqual(mob.get_pbr()[3], 0.0)

    def test_emission_color_and_strength(self):
        mob = Circle()
        mob.set_pbr(emission=RED, emission_strength=2.0)
        emission = mob.uniforms["pbr_emission"]
        np.testing.assert_allclose(emission[:3], color_to_rgb(RED))
        self.assertEqual(emission[3], 2.0)

    def test_recurse_sets_the_whole_family(self):
        first = Circle()
        second = Circle()
        group = Group(first, second)
        group.set_pbr(metallic=0.75)
        for member in (first, second):
            self.assertEqual(member.get_pbr()[0], 0.75)
            self.assertEqual(member.get_pbr()[3], 1.0)

    def test_copy_keeps_the_material(self):
        mob = Circle()
        mob.set_pbr(metallic=0.3, roughness=0.7, emission=RED, emission_strength=1.5)
        clone = mob.copy()
        np.testing.assert_allclose(clone.get_pbr(), mob.get_pbr())
        np.testing.assert_allclose(
            clone.uniforms["pbr_emission"], mob.uniforms["pbr_emission"]
        )

    def test_negative_emission_strength_is_rejected(self):
        with self.assertRaises(ValueError):
            Circle().set_pbr(emission_strength=-1.0)


def small_sphere() -> Sphere:
    return Sphere(radius=0.5, resolution=(8, 6))


class PBRGroupTests(unittest.TestCase):
    def test_group_applies_to_3d_members_only(self):
        sphere = small_sphere()
        vector = Circle()
        PBRGroup(sphere, vector, material=PBRMaterial(metallic=0.7))
        self.assertEqual(sphere.get_pbr()[0], 0.7)
        self.assertEqual(sphere.get_pbr()[3], 1.0)
        self.assertEqual(vector.get_pbr()[3], 0.0)

    def test_group_restores_on_remove(self):
        sphere = small_sphere()
        group = PBRGroup(material=PBRMaterial(metallic=0.7))
        group.add(sphere)
        group.remove(sphere)
        np.testing.assert_allclose(sphere.get_pbr(), [0.0, 0.5, 0.5, 0.0])

    def test_per_object_material_wins(self):
        sphere = small_sphere()
        sphere.set_pbr_material(PBRMaterial(metallic=0.2))
        PBRGroup(sphere, material=PBRMaterial(metallic=0.9))
        self.assertEqual(sphere.get_pbr()[0], 0.2)

    def test_overlapping_groups_unwind_in_order(self):
        sphere = small_sphere()
        first = PBRGroup(sphere, material=PBRMaterial(metallic=0.2))
        second = PBRGroup(material=PBRMaterial(metallic=0.8))
        second.add(sphere)
        self.assertEqual(sphere.get_pbr()[0], 0.8)
        second.remove(sphere)
        self.assertEqual(sphere.get_pbr()[0], 0.2)
        first.remove(sphere)
        self.assertEqual(sphere.get_pbr()[3], 0.0)

    def test_fixed_in_frame_is_skipped(self):
        sphere = small_sphere()
        sphere.fix_in_frame()
        PBRGroup(sphere, material=PBRMaterial(metallic=0.9))
        self.assertEqual(sphere.get_pbr()[3], 0.0)

    def test_copy_keeps_material_and_members(self):
        group = PBRGroup(small_sphere(), material=PBRMaterial(metallic=0.4))
        clone = group.copy()
        self.assertEqual(clone.material.metallic, 0.4)
        self.assertEqual(clone.submobjects[0].get_pbr()[0], 0.4)

    def test_set_material_updates_members(self):
        sphere = small_sphere()
        group = PBRGroup(sphere, material=PBRMaterial(metallic=0.1))
        group.set_material(PBRMaterial(metallic=0.6))
        self.assertEqual(sphere.get_pbr()[0], 0.6)

    def test_clear_override_returns_to_group(self):
        sphere = small_sphere()
        PBRGroup(sphere, material=PBRMaterial(metallic=0.3))
        sphere.set_pbr_material(PBRMaterial(metallic=0.9))
        self.assertEqual(sphere.get_pbr()[0], 0.9)
        sphere.clear_pbr_material()
        self.assertEqual(sphere.get_pbr()[0], 0.3)

    def test_ray_tracing_mode_is_validated(self):
        self.assertEqual(PBRGroup(ray_tracing="on").ray_tracing, "on")
        with self.assertRaises(ValueError):
            PBRGroup(ray_tracing="sometimes")


if __name__ == "__main__":
    unittest.main()
