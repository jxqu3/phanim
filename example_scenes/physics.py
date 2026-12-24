import numpy as np

from phanimlib import *


class FieldLinesExample(ThreeDScene):
    """Show animated electrostatic and gravitational field lines."""

    def construct(self):
        self.add_bloom()
        self.add(SpaceSkybox())
        self.camera_face([0, 0, 0], direction=OUT, animate=False)
        axes = Axes(x_range=(-6, 6, 1), y_range=(-4, 4, 1))

        # Electric dipole: red + charge on the right, blue - charge on the left
        offset = ValueTracker(1.6)
        electric = ElectrostaticFieldLines(
            [((-1.6, 0), -1.0), ((1.6, 0), 1.0)],
            axes,
            softening=0.05,
            seeds_per_source=16,
            color_by_magnitude=True,
            arrow_spacing=1.4,
            arrow_size=0.16,
            arrow_thickness=2.0,
            stroke_width=2.0,
            max_points_per_line=240,
        )
        positive = Particle("+", color=RED).move_to(axes.c2p(offset.get_value(), 0))
        negative = Particle("−", color=BLUE).move_to(axes.c2p(-offset.get_value(), 0))
        charges = VGroup(positive, negative)
        electric.add_updater(
            lambda mob: mob.set_source_positions(
                [(-offset.get_value(), 0), (offset.get_value(), 0)]
            ).refresh()
        )
        positive.add_updater(
            lambda mob: mob.move_to(axes.c2p(offset.get_value(), 0))
        )
        negative.add_updater(
            lambda mob: mob.move_to(axes.c2p(-offset.get_value(), 0))
        )

        # Gravitational field of two masses that orbit their common center
        orbit = ValueTracker(0.0)
        heavy_orbit = 1.6
        light_orbit = 2.2

        def mass_points():
            angle = orbit.get_value()
            return [
                (-heavy_orbit * np.cos(angle), -heavy_orbit * np.sin(angle)),
                (light_orbit * np.cos(angle), light_orbit * np.sin(angle)),
            ]

        gravity = GravitationalFieldLines(
            [(mass_points()[0], 1.0), (mass_points()[1], 0.7)],
            axes,
            softening=0.05,
            seeds_per_source=16,
            color_by_magnitude=True,
            arrow_spacing=1.4,
            arrow_size=0.16,
            arrow_thickness=2.0,
            stroke_width=2.0,
            max_points_per_line=240,
        )
        heavy = Particle("m", color=YELLOW, radius=0.34).move_to(
            axes.c2p(*mass_points()[0])
        )
        light = Particle("m", color=ORANGE, radius=0.27).move_to(
            axes.c2p(*mass_points()[1])
        )
        masses = VGroup(heavy, light)
        heavy.add_updater(lambda mob: mob.move_to(axes.c2p(*mass_points()[0])))
        light.add_updater(lambda mob: mob.move_to(axes.c2p(*mass_points()[1])))
        gravity.add_updater(
            lambda mob: mob.set_source_positions(mass_points()).refresh()
        )

        self.add(axes)
        self.play(ShowCreation(electric), FadeIn(charges), run_time=1.2)
        self.play(offset.animate.set_value(3.0), run_time=4)
        self.wait(1.5)
        self.play(FadeOut(electric), FadeOut(charges), run_time=1.0)
        self.wait(0.2)
        self.play(ShowCreation(gravity), FadeIn(masses), run_time=1.2)
        self.play(orbit.animate.set_value(TAU), run_time=5)
        self.wait(1.5)


class PhysicsMobjectsShowcase(ThreeDScene):
    """Show the physics mobjects on a still screen, each with a label."""

    def construct(self):
        self.camera_face([0, 0, 0], direction=OUT, animate=False)

        particle = Particle("+", color=RED, radius=0.42).move_to(
            LEFT * 4.2 + UP * 1.7
        )
        three_particle = ThreeDParticle("−", color=BLUE, radius=0.52).move_to(
            UP * 1.7
        )
        atom = BohrAtom(
            protons=6,
            neutrons=6,
            orbitals=[2, 4],
            nucleon_radius=0.1,
            electron_radius=0.075,
            shell_radius=0.58,
            shell_spacing=0.3,
        ).move_to(RIGHT * 4.2 + UP * 1.7)

        planet = Planet(radius=0.58, seed=0.0).move_to(LEFT * 4.2 + DOWN * 1.55)
        star = Star(radius=0.5, temperature=5200.0, seed=0.4).move_to(
            DOWN * 1.55
        )

        field_axes = Axes(
            x_range=(-1.6, 1.6, 1),
            y_range=(-1.6, 1.6, 1),
            width=3.2,
            height=3.2,
        )
        field_lines = ElectrostaticFieldLines(
            [((0.0, 0.0), 1.0)],
            field_axes,
            softening=0.06,
            seeds_per_source=8,
            seed_radius=0.22,
            max_length=0.78,
            step_size=0.02,
            max_steps=120,
            max_points_per_line=140,
            stroke_width=1.8,
            arrow_spacing=0.55,
            arrow_size=0.11,
            arrow_thickness=1.5,
        )
        field_group = VGroup(
            field_lines,
            Particle("+", color=RED, radius=0.2).move_to(field_axes.c2p(0, 0)),
        ).shift(RIGHT * 4.2 + DOWN * 1.55)

        labels = VGroup(
            *[
                Text(name, font_size=24, color=WHITE).move_to(point)
                for name, point in (
                    ("Particle", LEFT * 4.2 + UP * 0.2),
                    ("ThreeDParticle", UP * 0.2),
                    ("BohrAtom", RIGHT * 4.2 + UP * 0.2),
                    ("Planet", LEFT * 4.2 + DOWN * 3.15),
                    ("Star", DOWN * 3.15),
                    ("FieldLines", RIGHT * 4.2 + DOWN * 3.15),
                )
            ]
        )

        self.add(
            particle,
            atom,
            field_group,
            labels,
            set_depth_test=False,
            perp_stroke=False,
        )
        self.add(three_particle, planet, star)
        self.wait(3)
