import numpy as np

from phanimlib import *


class PhanimLogo(Scene):
    def construct(self) -> None:
        self.add(SpaceSkybox(star_density=2.0, nebula_strength=1.9, twinkle=0.5))
        self.add_bloom()
        cartoon = CartoonStyle(width=8, color=RED)
        pencil = ColoredPencilStyle()
        P = MathTypst("P").shift(LEFT * 1.10).scale(5)
        h = MathTypst("h").shift(RIGHT * 1.15).scale(5)
        anim = Typst("an $arrow(i)$m").shift(RIGHT * 4.6).shift(UP * 0.32).scale(5)
        cartoon.apply(P)
        pencil.apply(h)
        self.frame.shift(RIGHT * 2.6)
        self.play(DrawBorderThenFill(P))
        self.play(
            ShowCreation(
                FunctionGraph(
                    function=lambda x: (np.sin(15 * x) ** 2 - 0.5) * 0.5 - 0.2 * x,
                    x_range=(-0.48, 0.77, 0.01),
                )
            )
        )

        self.play(DrawBorderThenFill(h))
        self.play(DrawBorderThenFill(anim))


class StylesExample(Scene):
    """Compare style fills and animate their parameters."""

    def construct(self):
        self.set_background_color(BLACK)
        coloredPencil = Theme(ColoredPencilStyle(outline_width=1.6))
        half = Square(
            side_length=10,
            fill_color=WHITE,
            stroke_color=WHITE,
            fill_opacity=1,
            z_index=-1,
        ).shift(RIGHT * 5)

        shapes = VGroup(
            Square(
                side_length=1, color=RED, stroke_color=WHITE, fill_opacity=1
            ).shift(LEFT * 5),
            Circle(
                radius=0.5, color=BLUE, stroke_color=ORANGE, fill_opacity=1
            ).shift(LEFT * 2.6),
        )
        self.set_theme(coloredPencil)

        labels = VGroup(
            Text("Crosshatch", font_size=26).next_to(shapes[0], DOWN, buff=0.45),
            Text("Single hatch", font_size=26).next_to(shapes[1], DOWN, buff=0.45),
        )
        self.add(labels)
        title = Text(
            "Colored pencil hatching",
            fill_color=BLACK,
            stroke_color=BLACK,
            font_size=30,
        ).next_to(shapes, UP)
        self.add(title)
        self.set_theme(None)
        self.play(ShowCreation(half), run_time=1.5)
        self.wait(0.5)
        self.set_theme(coloredPencil)

        crosshatch = ColoredPencilStyle(
            outline_width=2.6, crosshatch=True, crosshatch_opacity=0.4
        )
        crosshatch.apply(shapes[0])
        noncross = ColoredPencilStyle(outline_width=2.6, crosshatch=False)
        noncross.apply(shapes[1])

        cartoon = CartoonStyle(width=10.6, color=BLACK)
        shapes2 = VGroup(
            Square(
                side_length=1, color=RED, stroke_color=WHITE, fill_opacity=1
            ).shift(RIGHT * 2.6),
            Circle(
                radius=0.5, color=BLUE, stroke_color=ORANGE, fill_opacity=1
            ).shift(RIGHT * 5),
        )
        cartoon.apply(shapes2[0])
        cartoon.apply(shapes2[1])

        self.set_theme(Theme(cartoon))
        title2 = Text(
            "Cartoon style", font_size=30, fill_color=WHITE, stroke_color=BLACK
        ).next_to(shapes2, UP)
        self.add(title2)

        self.set_theme(None)
        self.play(ShowCreation(shapes), ShowCreation(shapes2), run_time=2.5)

        text = Text(
            "They can be animated!",
            fill_color=WHITE,
            stroke_color=WHITE,
            font_size=30,
        ).to_edge(UP)
        self.play(
            ShowCreation(BackgroundRectangle(text, buff=0.1)),
            DrawBorderThenFill(text),
            run_time=1.5,
        )

        spacing = ValueTracker(0.08)
        spacing.add_updater(lambda t: crosshatch.set_spacing(t.get_value()))
        angle = ValueTracker(48.0)
        angle.add_updater(lambda t: crosshatch.set_params(angle=t.get_value()))
        outline = ValueTracker(2.6)
        outline.add_updater(lambda t: noncross.set_params(outline_width=t.get_value()))
        width = ValueTracker(10.6)
        width.add_updater(lambda t: cartoon.set_params(width=t.get_value()))
        self.add(spacing, angle, outline, width)
        self.play(
            spacing.animate.set_value(0.045),
            angle.animate.set_value(75.0),
            outline.animate.set_value(6.0),
            width.animate.set_value(3.0),
            run_time=3,
        )
        self.play(
            spacing.animate.set_value(0.08),
            angle.animate.set_value(48.0),
            outline.animate.set_value(2.6),
            width.animate.set_value(10.6),
            run_time=2,
        )
        self.wait(0.5)


class FireShader(ShaderStyle):
    """A small animated fire fill shader for the shader example."""

    def __init__(
        self,
        frequency: float = 4.5,
        speed: float = 1.4,
        foam: float = 0.12,
    ):
        wgsl_code = """
        let frequency = max(mob.style_params.x, 0.1);
        let speed = mob.style_params.y;
        let wave_a = sin(point.x * frequency + frame.time * speed);
        let wave_b = cos(point.y * frequency * 1.7 - frame.time * speed * 0.73);
        let depth = clamp(0.52 + 0.24 * wave_a + 0.18 * wave_b, 0.0, 1.0);
        let foam_wave = max(
            0.0,
            sin((point.x + point.y * 0.7) * frequency * 1.5 + frame.time * speed * 1.8)
        );
        let red = vec3f(0.8, 0.38, 0.05);
        let orange = vec3f(0.35, 0.20, 0.02);
        let fire_color = mix(red, orange, depth);
        color = vec4f(srgb_to_linear(fire_color), color.a);
        """
        super().__init__(
            wgsl_code,
            target="fill",
            params=(frequency, speed, foam, 0.0),
        )


class FragmentShaderStyleExample(Scene):
    def construct(self):
        self.add(SpaceSkybox(nebula_strength=0.0))
        shader = WaterShader(frequency=4.2, speed=1.3, foam=0.16)
        shader2 = FireShader(frequency=4.2, speed=1.3, foam=0.16)
        water = Circle(
            fill_color=BLUE,
            fill_opacity=1,
            stroke_color=WHITE,
            stroke_width=2,
        )
        water.shift(DOWN * 0.3 + LEFT * 3)

        threeD = Sphere(radius=1.35, color=BLUE, resolution=(48, 48)).to_edge(
            RIGHT * 3
        )

        title = Text("Water shader", font_size=72, stroke_width=1.5).next_to(
            water, DOWN
        )
        titlef = Text("Fire shader", font_size=72, stroke_width=1.5).next_to(
            threeD, DOWN
        )
        title2 = Text(
            "The shader works on complex vector fills and 3D surfaces", font_size=30
        ).to_edge(UP)
        shader.apply(water)
        shader.apply(title)
        shader2.apply(threeD)
        shader2.apply(titlef)
        self.add(water, title, title2, titlef, threeD)
        self.wait(1)
        self.play(self.frame.animate.rotate(PI / 4, RIGHT))
        self.wait(10)


class VertexShaderStyleExample(ThreeDScene):
    """Animate a surface by displacing its vertices in a style shader."""

    def construct(self):
        self.add(SpaceSkybox())
        self.add_bloom()
        self.camera.set_lighting(
            ambient_intensity=0.16,
            fill=Light([8, 2, 5], color=BLUE_A, intensity=0.2),
            rim=Light([-4, -8, 6], color=WHITE, intensity=0.35),
        )
        sphere = Sphere(
            radius=2,
            color=PURPLE,
            resolution=(64, 48),
        ).shift(LEFT * 2.5)
        sphere2 = Sphere(
            radius=2,
            color=RED,
            resolution=(64, 48),
        ).shift(RIGHT * 2.5)
        shader_style = ShaderStyle(
            "point += normal * (0.22 * sin(point.x * 10.0 + frame.time * 2.0));",
            stage="vertex",
            target="fill",
        )
        shader_style.apply(sphere)
        shader_style.apply(sphere2)
        fire_shader = WaterShader()
        fire_shader.apply(sphere2)

        self.add(
            Text("Vertex only").next_to(sphere, DOWN),
            Text("Vertex+Fragment").next_to(sphere2, DOWN),
            sphere,
            sphere2,
        )
        self.frame.add_ambient_rotation(0.2)
        self.wait(8)
