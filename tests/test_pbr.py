import unittest

import numpy as np

from phanimlib.constants import BLUE, RED
from phanimlib.mobject.geometry import Circle
from phanimlib.mobject.mobject import (
    DispersionMaterial,
    GratingMaterial,
    Group,
    PBRGroup,
    PBRMaterial,
    RayTracingSettings,
    ThinFilmMaterial,
)
from phanimlib.mobject.three_dimensions import Sphere
from phanimlib.scene.scene import Scene
from phanimlib.utils.color import _written_to_linear, color_to_rgb


class PBRUniformTests(unittest.TestCase):
    def test_defaults_keep_the_legacy_path(self):
        mob = Circle()
        metallic, roughness, specular, model = mob.get_pbr()
        self.assertEqual(metallic, 0.0)
        self.assertEqual(roughness, 0.5)
        self.assertEqual(specular, 0.5)
        self.assertEqual(model, 0.0)
        np.testing.assert_array_equal(mob.uniforms["pbr_emission"], np.zeros(4))
        np.testing.assert_allclose(
            mob.uniforms["pbr_transmission"], [0.0, 1.5, 16.0, 0.0]
        )
        np.testing.assert_allclose(
            mob.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(mob.uniforms["pbr_optics"], np.zeros(4))
        np.testing.assert_allclose(
            mob.uniforms["pbr_optics_extra"], [1.5, 1.0, 0.0, 0.0]
        )

    def test_material_fields_enable_pbr_and_are_clamped(self):
        first, second = Circle(), Circle()
        Group(first, second).set_pbr(
            metallic=3.0, roughness=-2.0, specular=2.0,
            transmission=2.0, ior=1.33,
            emission=RED, emission_strength=2.0,
        )
        for mob in (first, second, first.copy()):
            np.testing.assert_allclose(mob.get_pbr(), [1.0, 0.0, 1.0, 1.0])
            np.testing.assert_allclose(
                mob.uniforms["pbr_transmission"], [1.0, 1.33, 16.0, 0.0]
            )
            np.testing.assert_allclose(
                mob.uniforms["pbr_emission"], [*_written_to_linear(color_to_rgb(RED)), 2.0],
                rtol=1e-6,
            )
        first.set_pbr(enabled=False)
        self.assertEqual(first.get_pbr()[3], 0.0)

    def test_optional_fields_are_clamped_and_do_not_enable_pbr(self):
        cases = [
            # keywords, uniform, index, stored value
            (dict(emission_strength=0.0), "pbr_emission", 3, 0.0),
            (dict(rt_ao=True), "pbr_options", 1, 1.0),
            (dict(rt_reflection_samples=0), "pbr_transmission", 2, 1.0),
            (dict(rt_reflection_samples=100), "pbr_transmission", 2, 32.0),
            (dict(rt_shadow_samples=0), "pbr_rt_samples", 0, 1.0),
            (dict(rt_ao_samples=100), "pbr_rt_samples", 1, 32.0),
            (dict(abbe=60), "pbr_transmission", 3, 60.0),
            (dict(abbe=60), "pbr_rt_samples", 2, 8.0),
            (dict(spectral_samples=0), "pbr_rt_samples", 2, 1.0),
            (dict(spectral_samples=100), "pbr_rt_samples", 2, 16.0),
            (dict(absorption=0.25), "pbr_rt_samples", 3, 0.25),
            (dict(grating_spacing=1200.0), "pbr_optics", 0, 1200.0),
            (dict(grating_orders=9), "pbr_optics", 1, 3.0),
            (dict(grating_orders=-2), "pbr_optics", 1, 0.0),
            (dict(grating_efficiency=2.0), "pbr_optics", 2, 1.0),
            (dict(thin_film_thickness=300.0), "pbr_optics", 3, 300.0),
            (dict(thin_film_ior=1.375), "pbr_optics_extra", 0, 1.375),
            (dict(grating_direction=(0, 0, 2)), "pbr_optics_extra", 3, 1.0),
            (dict(cast_light=False), "pbr_light_options", 0, 0.0),
            (dict(cast_shadows=False), "pbr_light_options", 1, 0.0),
            (dict(rt_emissive_samples=0), "pbr_light_options", 2, 0.0),
            (dict(rt_emissive_samples=100), "pbr_light_options", 2, 32.0),
        ]
        for keywords, uniform, index, expected in cases:
            with self.subTest(keywords=keywords, uniform=uniform):
                mob = Circle().set_pbr(**keywords)
                self.assertEqual(mob.uniforms[uniform][index], expected)
                self.assertEqual(mob.get_pbr()[3], 0.0)

    def test_invalid_values_are_rejected(self):
        nan, inf = float("nan"), float("inf")
        for keywords in (
            dict(ior=0.5), dict(ior=inf), dict(emission_strength=-1.0),
            dict(sample_seed=inf), dict(rt_reflection_samples=nan),
            dict(rt_shadow_samples=nan), dict(rt_ao_samples=inf),
            dict(rt_emissive_samples=nan),
            dict(abbe=-1.0), dict(absorption=nan), dict(spectral_samples=inf),
            dict(grating_spacing=nan), dict(thin_film_thickness=-1.0),
            dict(thin_film_ior=0.9), dict(grating_direction=(0, 0, 0)),
        ):
            with self.subTest(keywords=keywords), self.assertRaises(ValueError):
                Circle().set_pbr(**keywords)

    def test_material_carries_transmission_and_ior(self):
        material = PBRMaterial(
            metallic=0.1,
            roughness=0.05,
            transmission=0.9,
            ior=1.33,
        )
        duplicate = material.copy()
        self.assertEqual(material, duplicate)
        self.assertEqual(duplicate.transmission, 0.9)
        self.assertEqual(duplicate.ior, 1.33)
        blend = material.interpolate(PBRMaterial(transmission=0.1, ior=1.5), 0.5)
        self.assertAlmostEqual(blend.transmission, 0.5)
        self.assertAlmostEqual(blend.ior, 1.415)
        self.assertIn("transmission=0.9", repr(material))
        with self.assertRaises(ValueError):
            PBRMaterial(ior=0.9)

    def test_ray_traced_options_are_set_without_changing_the_model(self):
        mob = Sphere(radius=0.5, resolution=(4, 3))
        mob.set_pbr(metallic=0.4, roughness=0.2)
        mob.set_pbr(
            rt_shadows=False,
            rt_ao=True,
            rt_reflections=True,
            sample_seed=3.5,
        )
        np.testing.assert_allclose(mob.get_pbr(), [0.4, 0.2, 0.5, 1.0])
        np.testing.assert_allclose(mob.uniforms["pbr_options"], [0.0, 1.0, 1.0, 3.5])

    def test_optical_materials_set_their_fields(self):
        mob = Sphere(radius=0.5, resolution=(4, 3))
        dispersion = DispersionMaterial(ior=1.55, abbe=25, absorption=0.05)
        self.assertEqual(dispersion.transmission, 1.0)
        mob.set_pbr_material(dispersion)
        np.testing.assert_allclose(
            mob.uniforms["pbr_transmission"], [1.0, 1.55, 16.0, 25.0]
        )
        self.assertEqual(mob.uniforms["pbr_rt_samples"][2], 8.0)
        self.assertEqual(mob.uniforms["pbr_rt_samples"][3], 0.05)

        ThinFilmMaterial(thickness=420, ior=1.33).apply(mob)
        self.assertEqual(mob.uniforms["pbr_optics"][3], 420.0)
        self.assertEqual(mob.uniforms["pbr_optics_extra"][0], 1.33)

        GratingMaterial(spacing=900, orders=2, efficiency=0.4).apply(mob)
        np.testing.assert_allclose(
            mob.uniforms["pbr_optics"][:3], [900.0, 2.0, 0.4]
        )

    def test_grating_material_default_spacing_propagates_orders(self):
        material = GratingMaterial()
        spacing = material.grating_spacing
        wavelengths = [
            380.0 + (780.0 - 380.0) * (index + 0.5) / 8
            for index in range(8)
        ]
        # Straight-on incidence: a non-zero order propagates when
        # |order * lambda / spacing| < 0.999.
        propagates = any(
            abs(order * wavelength / spacing) < 0.999
            for wavelength in wavelengths
            for order in range(1, material.grating_orders + 1)
        )
        self.assertTrue(propagates)

    def test_optical_materials_validate_copy_and_compare(self):
        material = DispersionMaterial(ior=1.6, abbe=20, absorption=0.1)
        duplicate = material.copy()
        self.assertIsInstance(duplicate, DispersionMaterial)
        self.assertEqual(material, duplicate)
        self.assertNotEqual(material, DispersionMaterial(ior=1.6, abbe=21))
        blend = material.interpolate(DispersionMaterial(abbe=40), 0.5)
        self.assertAlmostEqual(blend.abbe, 30.0)
        self.assertAlmostEqual(blend.absorption, 0.05)
        self.assertEqual(GratingMaterial(orders=9).grating_orders, 3)
        self.assertEqual(GratingMaterial(efficiency=2.0).grating_efficiency, 1.0)
        with self.assertRaises(ValueError):
            ThinFilmMaterial(thickness=-5)
        with self.assertRaises(ValueError):
            GratingMaterial(spacing=float("inf"))

    def test_failed_set_pbr_does_not_change_the_mobject(self):
        mob = Circle().set_pbr(transmission=0.5, ior=1.4, rt_ao_samples=4)
        before = {name: mob.uniforms[name].copy() for name in (
            "pbr_params", "pbr_emission", "pbr_transmission", "pbr_rt_samples",
        )}
        with self.assertRaises(ValueError):
            mob.set_pbr(emission=RED, emission_strength=-1.0)
        with self.assertRaises(ValueError):
            mob.set_pbr(transmission=0.9, ior=0.5)
        with self.assertRaises(ValueError):
            mob.set_pbr(rt_shadow_samples=float("nan"), rt_ao_samples=8)
        for name, value in before.items():
            np.testing.assert_array_equal(mob.uniforms[name], value)


def small_sphere() -> Sphere:
    return Sphere(radius=0.5, resolution=(8, 6))


class RayTracingSettingsTests(unittest.TestCase):
    def test_values_are_validated_and_clamped(self):
        settings = RayTracingSettings(
            shadow_samples=0, ao_samples=100, reflection_samples=12.6
        )
        self.assertEqual(settings.shadow_samples, 1)
        self.assertEqual(settings.ao_samples, 32)
        self.assertEqual(settings.reflection_samples, 13)
        with self.assertRaises(ValueError):
            RayTracingSettings(ao_samples=float("nan"))
        with self.assertRaises(ValueError):
            RayTracingSettings(sample_seed=float("inf"))

    def test_apply_writes_the_options_without_enabling_pbr(self):
        sphere = small_sphere()
        RayTracingSettings(
            shadows=False,
            ao=True,
            reflections=True,
            sample_seed=2.0,
            shadow_samples=16,
            ao_samples=12,
            reflection_samples=24,
        ).apply(sphere)
        self.assertEqual(sphere.get_pbr()[3], 0.0)
        np.testing.assert_allclose(
            sphere.uniforms["pbr_options"], [0.0, 1.0, 1.0, 2.0]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_rt_samples"], [16.0, 12.0, 0.0, 0.0]
        )
        self.assertEqual(sphere.uniforms["pbr_transmission"][2], 24.0)


class PBRGroupTests(unittest.TestCase):
    def test_group_applies_to_3d_members_only(self):
        sphere = small_sphere()
        vector = Circle()
        fixed = small_sphere().fix_in_frame()
        material = PBRMaterial(metallic=0.7, transmission=0.6, ior=1.33)
        PBRGroup(sphere, vector, fixed, default_material=material)
        self.assertEqual(sphere.get_pbr()[0], 0.7)
        self.assertEqual(sphere.get_pbr()[3], 1.0)
        np.testing.assert_allclose(
            sphere.uniforms["pbr_transmission"], [0.6, 1.33, 16.0, 0.0]
        )
        fixed.set_pbr(metallic=1.0)
        for member in (vector, fixed):
            self.assertEqual(member.get_pbr()[3], 0.0)
            np.testing.assert_allclose(
                member.uniforms["pbr_transmission"], [0.0, 1.5, 16.0, 0.0]
            )

    def test_clear_override_restores_the_state_before_it(self):
        sphere = small_sphere().set_color(BLUE)
        sphere.set_pbr(
            transmission=0.2, ior=1.2, rt_reflection_samples=5,
            rt_ao=True, sample_seed=2.0,
        )
        sphere.set_pbr_material(
            PBRMaterial(transmission=0.9, ior=1.7, base_color=RED)
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_transmission"], [0.9, 1.7, 5.0, 0.0]
        )
        sphere.set_pbr(rt_reflections=True, rt_shadow_samples=4)
        sphere.clear_pbr_material()
        np.testing.assert_allclose(
            sphere.uniforms["pbr_transmission"], [0.2, 1.2, 5.0, 0.0]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_options"], [1.0, 1.0, 0.0, 2.0]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            sphere.data["rgba"][0, :3], color_to_rgb(BLUE), atol=1e-2
        )

    def test_light_options_split_into_material_and_ray_tracing_state(self):
        def options(mob):
            return mob.uniforms["pbr_light_options"].tolist()

        # A material without the switches keeps what the object chose
        sphere = small_sphere().set_pbr(cast_shadows=False)
        group = PBRGroup(sphere, ray_tracing="on")
        self.assertEqual(options(sphere), [1.0, 0.0, 16.0, 0.0])
        group.set_pbr(rt_emissive_samples=0)
        self.assertEqual(group.ray_tracing_settings.emissive_samples, 0)
        self.assertEqual(options(sphere), [1.0, 0.0, 0.0, 0.0])
        sphere.set_pbr(rt_emissive_samples=5)
        group.set_pbr(rt_emissive_samples=9)
        self.assertEqual(options(sphere), [1.0, 0.0, 5.0, 0.0])
        sphere.clear_ray_tracing_settings("emissive_samples")
        self.assertEqual(options(sphere), [1.0, 0.0, 9.0, 0.0])

        # An override brings its own switches, not a sample count
        sphere.set_pbr_material(PBRMaterial(cast_light=False, cast_shadows=True))
        self.assertEqual(options(sphere), [0.0, 1.0, 9.0, 0.0])
        self.assertEqual(options(sphere.copy()), [0.0, 1.0, 9.0, 0.0])
        sphere.clear_pbr_material()
        self.assertEqual(options(sphere), [1.0, 0.0, 9.0, 0.0])
        group.remove(sphere)
        self.assertEqual(options(sphere), [1.0, 0.0, 16.0, 0.0])

    def test_ray_tracing_settings_apply_to_current_and_later_members(self):
        sphere = small_sphere()
        group = PBRGroup(
            sphere,
            ray_tracing="on",
            ray_tracing_settings={"ao": True, "shadow_samples": 16},
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_options"], [1.0, 1.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )
        later = small_sphere()
        group.add(later)
        np.testing.assert_allclose(
            later.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )
        group.set_ray_tracing_settings(reflections=True, reflection_samples=24)
        np.testing.assert_allclose(
            sphere.uniforms["pbr_options"], [1.0, 1.0, 1.0, 0.0]
        )
        self.assertEqual(sphere.uniforms["pbr_transmission"][2], 24.0)
        np.testing.assert_allclose(
            later.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )

    def test_group_set_pbr_rt_options_are_defaults_not_member_overrides(self):
        group = PBRGroup()
        group.set_pbr(rt_ao=True, rt_shadow_samples=16)
        self.assertEqual(group.ray_tracing_settings.ao, True)
        sphere = small_sphere()
        group.add(sphere)
        np.testing.assert_allclose(
            sphere.uniforms["pbr_options"], [1.0, 1.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_rt_samples"], [16.0, 16.0, 0.0, 0.0]
        )
        # A member field still wins over a later group change.
        sphere.set_pbr(rt_ao_samples=3)
        group.set_pbr(rt_ao_samples=12)
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][1], 3.0)

    def test_ray_tracing_settings_restore_on_remove(self):
        sphere = small_sphere()
        sphere.set_pbr(
            rt_shadows=False, rt_ao=True, sample_seed=1.5, rt_ao_samples=4
        )
        original = (
            sphere.uniforms["pbr_options"].copy(),
            sphere.uniforms["pbr_rt_samples"].copy(),
            sphere.uniforms["pbr_transmission"].copy(),
        )
        group = PBRGroup(
            sphere,
            ray_tracing="on",
            ray_tracing_settings=RayTracingSettings(
                shadows=True, ao=False, sample_seed=0.0, shadow_samples=12
            ),
        )
        # Every pbr_options field was set explicitly, so the group cannot win
        # there; the sample count it did not set changes.
        np.testing.assert_allclose(sphere.uniforms["pbr_options"], original[0])
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][0], 12.0)
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][1], original[1][1])
        group.remove(sphere)
        np.testing.assert_allclose(sphere.uniforms["pbr_options"], original[0])
        np.testing.assert_allclose(
            sphere.uniforms["pbr_rt_samples"], original[1]
        )
        np.testing.assert_allclose(
            sphere.uniforms["pbr_transmission"], original[2]
        )

    def test_member_field_overrides_group_default_and_can_be_cleared(self):
        sphere = small_sphere()
        sphere.set_pbr_material(PBRMaterial(metallic=0.9))
        sphere.set_pbr(rt_ao_samples=3)
        group = PBRGroup(
            sphere,
            ray_tracing_settings=RayTracingSettings(
                ao_samples=20, reflections=True
            ),
        )
        # The explicit field wins; the ones the member did not set come from
        # the group, even around a material override.
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][1], 3.0)
        self.assertEqual(sphere.uniforms["pbr_options"][2], 1.0)
        group.set_ray_tracing_settings(ao_samples=24)
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][1], 3.0)
        sphere.clear_ray_tracing_settings("ao_samples")
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][1], 24.0)
        group.remove(sphere)

    def test_ray_tracing_settings_copy_and_become(self):
        group = PBRGroup(
            small_sphere(),
            ray_tracing_settings=RayTracingSettings(ao=True, shadow_samples=5),
        )
        clone = group.copy()
        self.assertEqual(clone.ray_tracing_settings, group.ray_tracing_settings)
        self.assertIsNot(clone.ray_tracing_settings, group.ray_tracing_settings)
        target = PBRGroup()
        target.become(group)
        self.assertEqual(target.ray_tracing_settings, group.ray_tracing_settings)
        sphere = small_sphere()
        target.add(sphere)
        self.assertEqual(sphere.uniforms["pbr_rt_samples"][0], 5.0)
        with self.assertRaises(TypeError):
            group.set_ray_tracing_settings(not_a_setting=1)

    def test_ray_tracing_mode_is_validated(self):
        self.assertEqual(PBRGroup(ray_tracing="on").ray_tracing, "on")
        with self.assertRaises(ValueError):
            PBRGroup(ray_tracing="sometimes")

    def test_ray_tracing_group_leaves_non_eligible_members_alone(self):
        from types import SimpleNamespace

        from phanimlib._engine import hardware_capability, set_hardware_capability
        from phanimlib.renderer.display_list import LiveItems
        from phanimlib.renderer.rust_backend import RustEngineRenderer

        sphere = small_sphere()
        vector = Circle()
        fixed = small_sphere().fix_in_frame()
        vector.set_pbr(rt_shadows=False, rt_ao=True, sample_seed=2.0)
        group = PBRGroup(
            sphere,
            vector,
            fixed,
            default_material=PBRMaterial(metallic=0.7),
            ray_tracing="on",
        )
        self.assertEqual(sphere.get_pbr()[3], 1.0)
        self.assertEqual(vector.get_pbr()[3], 0.0)
        self.assertEqual(fixed.get_pbr()[3], 0.0)
        np.testing.assert_allclose(
            vector.uniforms["pbr_options"], [0.0, 1.0, 0.0, 2.0]
        )
        np.testing.assert_allclose(
            fixed.uniforms["pbr_options"], [1.0, 0.0, 0.0, 0.0]
        )

        previous = hardware_capability("ray_tracing")
        set_hardware_capability("ray_tracing", True)
        try:
            renderer = RustEngineRenderer.__new__(RustEngineRenderer)
            renderer._rt_warned = set()
            renderer._resolved_cache = renderer._pbr_groups_revision = None
            renderer._pbr_groups, renderer._pbr_states = {}, {}
            renderer._pbr_group_handles, renderer._live = set(), LiveItems()

            def traced(*mobjects):
                return [item.ray_traced for item in renderer._collect(mobjects)]

            self.assertEqual(traced(sphere, vector, fixed), [True, False, False])
            # What the renderer remembers must follow each of these
            fixed.unfix_from_frame()
            self.assertEqual(traced(sphere, vector, fixed), [True, False, True])
            group.ray_tracing = "off"
            self.assertEqual(traced(sphere, vector, fixed), [False, False, False])
            group.ray_tracing = "on"
            inner = PBRGroup(sphere, ray_tracing="off")
            outer = Group(inner)
            group.remove(sphere)
            self.assertEqual(traced(sphere), [False])
            inner.remove(sphere)
            outer.remove(inner)
            outer.add(sphere)
            group.add(outer)
            self.assertEqual(traced(sphere), [True])
            # Two groups at the same distance: the one bound last wins
            other = PBRGroup(sphere, ray_tracing="off")
            group.remove(outer)
            group.add(sphere)
            self.assertEqual(traced(sphere), [True])
            other._bind([sphere])
            self.assertEqual(traced(sphere), [False])
            sphere.pbr_eligible = False
            self.assertFalse(renderer._collect((sphere,))[0].is_3d)
        finally:
            if previous is None:
                from phanimlib._engine import _HARDWARE_CAPABILITIES

                _HARDWARE_CAPABILITIES.pop("ray_tracing", None)
            else:
                set_hardware_capability("ray_tracing", bool(previous))

    def test_ray_tracing_resolves_from_the_group_and_support(self):
        from phanimlib.mobject.mobject import _pbr_ray_tracing_group

        sphere = small_sphere()
        group = PBRGroup(sphere, ray_tracing="on")
        self.assertIs(_pbr_ray_tracing_group(sphere), group)
        self.assertTrue(group._wants_ray_tracing(True))
        self.assertFalse(group._wants_ray_tracing(False))
        group.ray_tracing = "auto"
        self.assertTrue(group._wants_ray_tracing(True))
        self.assertFalse(group._wants_ray_tracing(False))
        group.ray_tracing = "off"
        self.assertFalse(group._wants_ray_tracing(True))
        group.remove(sphere)
        # The innermost group wins, following the tree.
        inner = PBRGroup(sphere, ray_tracing="on")
        outer = PBRGroup(inner, ray_tracing="off")
        self.assertIs(_pbr_ray_tracing_group(sphere), inner)
        self.assertTrue(inner._wants_ray_tracing(True))
        outer.remove(inner)
        inner.remove(sphere)
        self.assertIsNone(_pbr_ray_tracing_group(sphere))

    def test_overlapping_groups_unwind_to_the_original_state(self):
        sphere = small_sphere().set_color(BLUE)
        original = sphere.uniforms["pbr_transmission"].copy()
        outer = PBRGroup(sphere, default_material=PBRMaterial(metallic=0.2))
        inner = PBRGroup(default_material=PBRMaterial(
            metallic=0.8, transmission=0.6, ior=1.33, base_color=RED,
        ))
        inner.add(sphere)
        sphere.set_pbr(rt_reflection_samples=12)
        self.assertEqual(sphere.get_pbr()[0], 0.8)
        np.testing.assert_allclose(
            sphere.uniforms["pbr_transmission"], [0.6, 1.33, 12.0, 0.0]
        )
        np.testing.assert_allclose(
            sphere.data["rgba"][0, :3], color_to_rgb(RED), atol=1e-2
        )
        inner.remove(sphere)
        self.assertEqual(sphere.get_pbr()[0], 0.2)
        np.testing.assert_allclose(
            sphere.data["rgba"][0, :3], color_to_rgb(BLUE), atol=1e-2
        )
        outer.remove(sphere)
        np.testing.assert_allclose(sphere.get_pbr(), [0.0, 0.5, 0.5, 0.0])
        np.testing.assert_allclose(sphere.uniforms["pbr_transmission"], original)

    def test_set_material_updates_members_of_copies(self):
        group = PBRGroup(
            small_sphere(), default_material=PBRMaterial(metallic=0.4)
        )
        for clone in (group.copy(), group.copy(deep=True)):
            self.assertEqual(clone.default_material.metallic, 0.4)
            self.assertEqual(clone.submobjects[0].get_pbr()[0], 0.4)
            clone.set_material(PBRMaterial(metallic=0.9))
            self.assertEqual(clone.submobjects[0].get_pbr()[0], 0.9)
        self.assertEqual(group.submobjects[0].get_pbr()[0], 0.4)

    def test_become_restores_override_state(self):
        live = small_sphere()
        live.set_pbr_material(PBRMaterial(metallic=0.9))
        saved = small_sphere()
        live.become(saved)
        self.assertFalse(hasattr(live, "_pbr_override"))
        self.assertEqual(live.get_pbr()[3], 0.0)

    def test_member_override_wins_until_it_is_cleared(self):
        for override_first in (True, False):
            with self.subTest(override_first=override_first):
                sphere = small_sphere()
                group = PBRGroup(default_material=PBRMaterial(metallic=0.3))
                override = PBRMaterial(metallic=0.9)
                if override_first:
                    sphere.set_pbr_material(override)
                    group.add(sphere)
                else:
                    group.add(sphere)
                    sphere.set_pbr_material(override)
                self.assertEqual(sphere.get_pbr()[0], 0.9)
                sphere.clear_pbr_material()
                self.assertEqual(sphere.get_pbr()[0], 0.3)
                group.remove(sphere)
                self.assertEqual(sphere.get_pbr()[3], 0.0)

    def test_descendant_added_inside_group_is_bound(self):
        inner = Group()
        group = PBRGroup(inner, default_material=PBRMaterial(metallic=0.6))
        sphere = small_sphere()
        inner.add(sphere)
        self.assertEqual(sphere.get_pbr()[0], 0.6)
        inner.remove(sphere)
        self.assertEqual(sphere.get_pbr()[3], 0.0)

    def test_material_emission_is_copied_and_interpolated(self):
        source = np.array([1.0, 0.0, 0.0])
        first = PBRMaterial(metallic=0.0, base_color=BLUE, name="a")
        material = PBRMaterial(emission=source)
        source[0] = 0.0
        self.assertEqual(material.emission[0], 1.0)
        second = PBRMaterial(metallic=1.0, base_color=RED, name="b")
        middle = first.interpolate(second, 0.5)
        self.assertAlmostEqual(middle.metallic, 0.5)
        np.testing.assert_allclose(
            middle.base_color,
            (color_to_rgb(BLUE) + color_to_rgb(RED)) * 0.5,
        )
        self.assertEqual(first.interpolate(second, 0.25).name, "a")
        self.assertEqual(first.interpolate(second, 0.75).name, "b")


class PBRSeekScene(Scene):
    def construct(self):
        self.sphere, self.other = small_sphere(), small_sphere()
        self.group = PBRGroup(
            self.sphere, self.other, default_material=PBRMaterial(metallic=0.2)
        )
        self.add(self.group)
        self.wait(0.5)
        self.group.set_material(PBRMaterial(metallic=0.9))
        self.group.set_ray_tracing_settings(ao_samples=24)
        self.wait(0.5)
        self.group.set_ray_tracing_settings(ao_samples=4)
        self.group.remove(self.other)
        self.wait(0.5)


class PBRSnapshotTests(unittest.TestCase):
    def test_timeline_seek_restores_material_state(self):
        scene = PBRSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        scene.seek(0.25)
        self.assertAlmostEqual(scene.sphere.get_pbr()[0], 0.2, places=5)
        self.assertEqual(scene.sphere.uniforms["pbr_rt_samples"][1], 16.0)
        scene.seek(0.75)
        self.assertAlmostEqual(scene.sphere.get_pbr()[0], 0.9, places=5)
        self.assertEqual(scene.sphere.uniforms["pbr_rt_samples"][1], 24.0)
        self.assertEqual(scene.group.ray_tracing_settings.ao_samples, 24)
        self.assertAlmostEqual(scene.group.default_material.metallic, 0.9)
        self.assertEqual(len(scene.group.submobjects), 2)
        scene.seek(1.25)
        self.assertEqual(len(scene.group.submobjects), 1)
        scene.seek(0.25)
        self.assertEqual(len(scene.group.submobjects), 2)
        self.assertAlmostEqual(scene.sphere.get_pbr()[0], 0.2, places=5)
        self.assertEqual(scene.sphere.uniforms["pbr_rt_samples"][1], 16.0)


if __name__ == "__main__":
    unittest.main()
