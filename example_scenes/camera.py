from phanimlib import *


class CameraKeyframeExample(ThreeDScene):
    """Move the camera around a small 3D scene on a fixed schedule."""

    def construct(self):
        self.add(SpaceSkybox())
        title = Text("Camera keyframes", font_size=36).to_corner(UL)
        title.fix_in_frame()

        bodies = Group(
            Sphere(radius=0.6, color=RED, resolution=(32, 32)).move_to(LEFT * 2.2),
            Sphere(radius=0.8, color=GREEN, resolution=(32, 32)),
            Sphere(radius=0.5, color=BLUE, resolution=(32, 32)).move_to(
                RIGHT * 2.2 + UP
            ),
        )
        height = self.frame.get_height()

        # Times are on the scene clock, so a seek shows the same camera
        self.camera_keyframe(0.0, theta=-30, phi=70, height=height)
        self.camera_keyframe(3.0, theta=60, phi=45, height=height * 0.7)
        self.camera_keyframe(6.0, theta=150, phi=100, gamma=20, height=height * 0.7)
        self.camera_keyframe(9.0, theta=330, phi=70, center=[0.6, 0, 0], height=height)

        self.add(bodies, title)
        self.wait(9)


class SlidesExample(Scene):
    """Showcase of slides (and their integration with zones).
    Preview with: uv run phanim --slides example_scenes.py SlidesExample
    """

    def construct(self):
        intro = self.add_zone("intro", move_camera=False)
        self.add_slide("intro")
        title = Text("Slides", font_size=72, color=WHITE)
        subtitle = Text(
            "Mark each slide with self.add_slide()",
            font_size=28,
            color=GREY_A,
        )
        VGroup(title, subtitle).arrange(DOWN, buff=0.4)
        intro.add(title, subtitle)
        self.play(Write(title), FadeIn(subtitle, shift=UP * 0.3), run_time=1.2)
        self.wait(0.6)

        second = self.add_zone("second", move_camera=False)
        self.add_slide("second", camera_direction=OUT, run_time=0.8)
        shapes = VGroup(
            Square(side_length=1.2, color=GREEN_C, fill_opacity=0.35).shift(LEFT * 2),
            Circle(radius=0.8, color=BLUE_C, fill_opacity=0.35),
            Triangle(color=YELLOW_C, fill_opacity=0.35).shift(RIGHT * 2),
        )
        label = Text(
            'self.add_slide("second", camera_direction=OUT)',
            font_size=30,
            color=WHITE,
        ).shift(DOWN * 2.2)
        second.add(shapes, label)
        self.play(
            *(ShowCreation(shape) for shape in shapes),
            FadeIn(label, shift=UP * 0.2),
            run_time=1.0,
        )
        self.play(Rotate(shapes, PI / 2), run_time=0.8)
        self.wait(0.4)

        third = self.add_zone("third", move_camera=False)
        self.add_slide(
            "third",
            camera_direction=OUT,
            run_time=0.8,
            label="Camera direction",
        )
        frame = VGroup(
            Square(side_length=2.4, color=RED_C, fill_opacity=0.25),
            Circle(radius=1.0, color=WHITE, fill_opacity=0.35),
        )
        third_label = Text(
            "Each zone is its own slide",
            font_size=32,
            color=WHITE,
        ).shift(UP * 2.3)
        third.add(frame, third_label)
        self.play(FadeIn(frame, scale=0.7), Write(third_label), run_time=1.0)
        self.play(frame.animate.rotate(PI / 3), run_time=1.0)
        self.wait(0.4)
        self.play(FadeOut(frame), FadeOut(third_label), run_time=0.5)

        # A slide without a zone keeps the camera where it is.
        self.add_slide(label="Finale")
        finale = Text(
            "Use --slides to present\nArrow keys move between slides",
            font_size=34,
            color=WHITE,
        )
        third.add(finale)
        self.play(Write(finale), run_time=1.0)
        self.wait(1.0)


class ZonesAndSubzones(ThreeDScene):
    def construct(self):
        self.add(SpaceSkybox())
        self.add_bloom(threshold=0.75, intensity=0.7, radius=4)
        self.camera.set_lighting(
            ambient_intensity=0.16,
            fill=Light([8, 2, 5], color=BLUE_A, intensity=0.2),
            rim=Light([-4, -8, 6], color=WHITE, intensity=0.35),
        )
        zone1 = self.add_zone("zone1")
        zone1.play(
            ShowCreation(
                Sphere(radius=1, color=BLUE, resolution=(32, 32)).shift(DOWN * 2.2)
            )
        )
        zone1.play(DrawBorderThenFill(Text("zone 1")))
        self.wait(1)
        zone2 = self.add_zone("zone2")
        zone2.play(DrawBorderThenFill(Text("zone 2")))
        self.wait(1)
        subzone1 = zone2.add_subzone(scale=2, offset=LEFT + DOWN)
        subzone1.play(DrawBorderThenFill(Text("subzone 1")))
        subzone2 = zone2.add_subzone(scale=2, offset=RIGHT + DOWN)
        subzone2.play(DrawBorderThenFill(Text("subzone 2").to_edge(UP)))

        self.go_to_zone("zone1")
        self.wait(2)
