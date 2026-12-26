import unittest

import numpy as np

from phanimlib.constants import BLUE, RED
from phanimlib.mobject.geometry import Circle
from phanimlib.mobject.physics import BohrAtom
from phanimlib.mobject.physics import Particle
from phanimlib.mobject.physics import ThreeDAtom
from phanimlib.mobject.physics import ThreeDParticle
from phanimlib.mobject.three_dimensions import Sphere
from phanimlib.mobject.three_dimensions import SurfaceMesh


class PhysicsMobjectTests(unittest.TestCase):
    def test_particle_circle_and_label(self):
        particle = Particle("+", color=RED, radius=0.4)
        self.assertEqual(particle.label, "+")
        self.assertIsInstance(particle.circle, Circle)
        self.assertAlmostEqual(particle.circle.get_radius(), 0.4, places=5)
        self.assertIsNotNone(particle.label_mobject)
        np.testing.assert_allclose(
            particle.label_mobject.get_center(), [0.0, 0.0, 0.0], atol=1e-6,
        )
        self.assertLessEqual(
            particle.label_mobject.get_height(), particle.circle.get_height(),
        )

        blank = Particle(None, color=BLUE, radius=0.2)
        self.assertEqual(blank.label, "")
        self.assertIsNone(blank.label_mobject)
        self.assertEqual(len(blank.submobjects), 1)

    def test_three_d_particle_sphere_and_label(self):
        particle = ThreeDParticle("-", color=BLUE, radius=0.5)
        self.assertEqual(particle.label, "-")
        self.assertIsInstance(particle.sphere, Sphere)
        self.assertIsNotNone(particle.label_mobject)
        self.assertGreater(particle.label_mobject.get_center()[2], 0.0)

        blank = ThreeDParticle("", color=RED, radius=0.3)
        self.assertIsNone(blank.label_mobject)
        self.assertEqual(len(blank.submobjects), 1)

    def test_atom_parts(self):
        for atom_class in (BohrAtom, ThreeDAtom):
            with self.subTest(atom_class.__name__):
                atom = atom_class(protons=3, neutrons=4, orbitals=[2, 1])
                self.assertEqual(len(atom.nucleus), 7)
                self.assertEqual(len(atom.shells), 2)
                self.assertEqual(len(atom.electrons), 3)
                self.assertLess(atom.shell_radii[0], atom.shell_radii[1])
                self.assertEqual(sum(particle.label == "+" for particle in atom.nucleus), 3)
                if atom_class is ThreeDAtom:
                    for particle in (*atom.nucleus, *atom.electrons):
                        self.assertIsInstance(particle, ThreeDParticle)
                    for shell in atom.shells:
                        self.assertIsInstance(shell, SurfaceMesh)

    def test_atom_default_orbitals_and_validation(self):
        invalid = [
            {"protons": 0, "neutrons": 0},
            {"protons": 1, "orbitals": [-1]},
            {"protons": 1, "nucleon_radius": 0.0},
        ]
        invalid_3d = [
            {"protons": 1, "particle_resolution": (0, 4)},
            {"protons": 1, "shell_resolution": (8, 0)},
        ]
        for atom_class, cases in ((BohrAtom, invalid), (ThreeDAtom, invalid + invalid_3d)):
            with self.subTest(atom_class.__name__):
                atom = atom_class(protons=3)
                self.assertEqual(atom.orbitals, [2, 1])
                self.assertEqual(len(atom.electrons), 3)
                self.assertIsNotNone(atom_class(protons=1).electrons[0].label_mobject)
                for arguments in cases:
                    with self.subTest(**arguments), self.assertRaises(ValueError):
                        atom_class(**arguments)

    def test_three_d_atom_nucleus_and_electrons_are_three_dimensional(self):
        atom = ThreeDAtom(protons=6, neutrons=6, orbitals=[2, 4])
        centers = np.array([particle.get_center() for particle in atom.nucleus])
        self.assertGreater(np.ptp(centers[:, 2]), 0.0)
        for electron in atom.electrons:
            distance = float(np.linalg.norm(electron.get_center()))
            self.assertTrue(
                any(abs(distance - radius) < 1e-4 for radius in atom.shell_radii),
                f"electron at {distance} is not on a shell {atom.shell_radii}",
            )


if __name__ == "__main__":
    unittest.main()
