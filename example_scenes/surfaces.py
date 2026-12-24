from phanimlib import *


class SurfaceExample(ThreeDScene):
    def construct(self):
        surface_text = Text("For 3d scenes, try using surfaces")
        surface_text.fix_in_frame()
        surface_text.to_edge(UP)
        self.add(surface_text)
        self.wait(0.1)

        torus1 = Torus(r1=1, r2=1)
        torus2 = Torus(r1=3, r2=1)
        sphere = Sphere(radius=3, resolution=torus1.get_resolution())
        # You can texture a surface with up to two images, which will
        # be interpreted as the side towards the light, and away from
        # the light.  These can be either urls, or paths to a local file
        # in whatever you've set as the image directory in
        # the custom_config.yml file
        day_texture = (
            "https://www.solarsystemscope.com/textures/download/2k_earth_daymap.jpg"
        )
        night_texture = (
            "https://www.solarsystemscope.com/textures/download/2k_earth_nightmap.jpg"
        )

        surfaces = [
            TexturedSurface(surface, day_texture, night_texture)
            for surface in [sphere, torus1, torus2]
        ]

        for mob in surfaces:
            mob.shift(IN)
            mob.mesh = SurfaceMesh(mob)
            mob.mesh.set_stroke(WHITE, 1, opacity=0.5)

        surface = surfaces[0]
        self.play(
            FadeIn(surface),
            ShowCreation(surface.mesh, lag_ratio=0.01, run_time=3),
        )
        for mob in surfaces:
            mob.add(mob.mesh)
        surface.save_state()
        self.play(Rotate(surface, PI / 2), run_time=2)
        for mob in surfaces[1:]:
            mob.rotate(PI / 2)

        self.play(Transform(surface, surfaces[1]), run_time=3)

        self.play(
            Transform(surface, surfaces[2]),
            # Move camera frame during the transition
            self.frame.animate.increment_phi(-10 * DEG),
            self.frame.animate.increment_theta(-20 * DEG),
            run_time=3,
        )
        # Add ambient rotation
        self.frame.add_updater(lambda m, dt: m.increment_theta(-0.1 * dt))

        # Play around with where the light is
        light_text = Text("You can move around the light source")
        light_text.move_to(surface_text)
        light_text.fix_in_frame()

        self.play(FadeTransform(surface_text, light_text))
        light = self.camera.light_source
        light_dot = GlowDot(color=WHITE, radius=0.5)
        light_dot.always.move_to(light)
        self.add(light, light_dot)
        light.save_state()
        self.play(light.animate.move_to(3 * IN), run_time=5)
        self.play(light.animate.shift(10 * OUT), run_time=5)

        drag_text = Text("Try moving the mouse while pressing d or f")
        drag_text.move_to(light_text)
        drag_text.fix_in_frame()

        self.play(FadeTransform(light_text, drag_text))
        self.wait()


class SpaceShowcase(ThreeDScene):
    """Show a procedural planet orbiting in a procedural space skybox."""

    def construct(self):
        self.add(SpaceSkybox(star_density=2.0, nebula_strength=1.9, twinkle=0.5))
        self.add_bloom(threshold=0.07, intensity=1.5, radius=8)
        self.camera_face([0, 0, 0], direction=OUT + UP)
        planet = Planet(radius=0.3, seed=0.0).shift(OUT * 2.5)
        planet.rotate(20 * DEG, RIGHT)

        star = Star(radius=0.85, temperature=3400.0, seed=0.4)

        title = Text("SpaceShowcase", font_size=48, color=WHITE).to_edge(UP)
        self.play(FadeIn(title), ShowCreation(planet), ShowCreation(star), run_time=1.5)
        self.play_bg(
            Rotating(
                planet,
                angle=TAU,
                axis=UP,
                about_point=ORIGIN,
                run_time=12,
                rate_func=linear,
            ),
            planet.animate.set_seed(0.2),
            run_time=12,
        )
        self.camera_follow(
            planet, distance=2.5, run_time=1.0, animate=True, direction=None
        )
        self.play(
            planet.animate.set_colors(
                ocean_color="#1b2a6b",
                land_color="#a8642d",
                ice_color="#fff2d8",
                atmosphere_color="#ff9a4d",
            ).set_sun_direction((0.6, 0.4, 1.0)),
            run_time=2,
        )
        self.play(
            planet.animate.set_cloud_amount(0.75)
            .set_atmosphere(0.6)
            .set_night_lights(0.7),
            run_time=2,
        )
        self.play(
            planet.animate.set_colors(
                ocean_color="#1b4f9c",
                land_color="#3f7a3a",
                ice_color="#e8f1f8",
                atmosphere_color="#6fa8ff",
            )
            .set_cloud_amount(0.45)
            .set_atmosphere(0.35)
            .set_night_lights(0.35),
            run_time=2,
        )

        self.camera_follow(
            star, distance=3.2, run_time=1.5, animate=True, direction=None
        )
        self.play(
            star.animate.set_temperature(12000.0).set_activity(0.45),
            run_time=3,
        )
        self.play(
            star.animate.set_forced_color("#3dff6e").set_granulation(0.85),
            run_time=2,
        )
        self.play(
            star.animate.clear_forced_color().set_temperature(5000.0), run_time=2
        )
        self.wait(2.0)


class PosterizeExample(ThreeDScene):
    """Show a full-frame color quantization effect in the post-processing chain."""

    def construct(self):
        self.add(SpaceSkybox())
        self.camera_face([0, 0, 0], direction=OUT)
        posterize = self.add_post_processing_effect(Posterize(levels=4))
        warm = Circle(radius=1.6, fill_color=Color("#ff754a"), fill_opacity=1)
        cool = Square(side_length=2.4, fill_color=Color("#28c5bd"), fill_opacity=1)
        warm.shift(LEFT * 2.2)
        cool.shift(RIGHT * 2.2)
        title = Text("POSTERIZE", font_size=54, color=WHITE).to_edge(UP)
        self.add(warm, cool, title)
        levels = ValueTracker(4.0)
        levels.add_updater(
            lambda t: posterize.set_levels(max(2, round(t.get_value()))),
        )
        self.add(levels)
        self.play(
            warm.animate.scale(1.15),
            cool.animate.rotate(PI / 6),
            levels.animate.set_value(2.0),
            run_time=2,
        )
        self.play(levels.animate.set_value(8.0), run_time=2)
        self.play(levels.animate.set_value(4.0), run_time=1)
        self.wait(1.5)
