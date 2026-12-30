"""Small deterministic scenes used for golden-image comparison.

Each scene covers one feature group. The harness records one PNG per scene in
``tests/goldens/`` and compares later renders against it. Optional scenes skip
cleanly when their external tool is missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from phanimlib import *

ASSETS = Path(__file__).parent / "assets"


def checker_image(size: int = 32) -> str:
    ASSETS.mkdir(exist_ok=True)
    path = ASSETS / f"golden_checker{size}.png"
    if not path.exists():
        rows, cols = np.indices((size, size))
        squares = ((rows // max(1, size // 8) + cols // max(1, size // 8)) % 2).astype(np.uint8)
        Image.fromarray(
            np.stack(
                [
                    255 * squares,
                    (255 * rows / size).astype(np.uint8),
                    (255 * cols / size).astype(np.uint8),
                ],
                axis=2,
            )
        ).save(path)
    return str(path)


GOLDEN_SCENES = (
    {"name": "VectorFillStrokeGolden", "requires": ()},
    {"name": "SurfacesTransparencyGolden", "requires": ()},
    {"name": "PlanetStarGolden", "requires": ()},
    {"name": "SkyboxGolden", "requires": ()},
    {"name": "SkyLightGolden", "requires": ()},
    {"name": "TexturesGolden", "requires": ()},
    {"name": "BloomStylesGolden", "requires": ()},
    {"name": "BloomTextGolden", "requires": ()},
    {"name": "TextGolden", "requires": ()},
    {"name": "TexGolden", "requires": ("latex", "xelatex", "dvisvgm")},
    {"name": "TypstGolden", "requires": ()},
    {"name": "FieldLinesGolden", "requires": ()},
    {"name": "ImplicitSurfaceGolden", "requires": ()},
    {"name": "PBRMaterialGolden", "requires": ()},
    {
        "name": "HDRGolden",
        "requires": (),
        "tolerances": {
            "mean_tolerance": 6 / 255.0,
            "max_tolerance": 40 / 255.0,
            "bad_fraction": 0.03,
        },
    },
    {"name": "ShadowGolden", "requires": ()},
    {"name": "PBRQualityGolden", "requires": ()},
    {"name": "BouncedLightGolden", "requires": ()},
    {"name": "ManyLampsGolden", "requires": ()},
    {"name": "ReflectionGolden", "requires": ()},
    {"name": "GlassGolden", "requires": ()},
    {"name": "WaveOpticsGolden", "requires": ()},
    {
        "name": "RayTracingGolden",
        "requires": ("ray_tracing",),
        "tolerances": {
            "mean_tolerance": 8 / 255.0,
            "max_tolerance": 48 / 255.0,
            "bad_fraction": 0.04,
        },
    },
    {
        "name": "GlassPathGolden",
        "requires": ("ray_tracing",),
        "tolerances": {
            "mean_tolerance": 10 / 255.0,
            "max_tolerance": 64 / 255.0,
            "bad_fraction": 0.06,
        },
    },
    {
        "name": "EmissiveLightGolden",
        "requires": ("ray_tracing",),
        "tolerances": {
            "mean_tolerance": 8 / 255.0,
            "max_tolerance": 48 / 255.0,
            "bad_fraction": 0.04,
        },
    },
    {
        "name": "RTAtrousGolden",
        "requires": ("ray_tracing",),
        "tolerances": {
            "mean_tolerance": 8 / 255.0,
            "max_tolerance": 48 / 255.0,
            "bad_fraction": 0.04,
        },
    },
    {
        "name": "TimelineSeekGolden",
        "requires": (),
        "kind": "seek",
        "seek_time": 0.5,
    },
    {
        "name": "MovingSurfacesGolden",
        "requires": (),
        "kind": "seek",
        "seek_time": 0.8,
    },
    {
        "name": "MovingSurfacesRTGolden",
        "requires": ("ray_tracing",),
        "kind": "seek",
        "seek_time": 0.8,
        "tolerances": {
            "mean_tolerance": 8 / 255.0,
            "max_tolerance": 48 / 255.0,
            "bad_fraction": 0.04,
        },
    },
)


class VectorFillStrokeGolden(Scene):
    def construct(self):
        circle = Circle(radius=1.0).set_fill(BLUE, 1).set_stroke(WHITE, 6)
        square = Square(side_length=1.6).set_fill(RED, 0.6).set_stroke(YELLOW, 8)
        square.shift(0.5 * RIGHT + 0.4 * UP)
        line = Line(2 * LEFT, 2 * RIGHT).set_stroke(GREEN, 10)
        group = Group(circle, square).arrange(RIGHT, buff=0.5)
        group.shift(0.7 * UP)
        line.to_edge(DOWN, buff=0.6)
        self.add(group, line)


class SurfacesTransparencyGolden(ThreeDScene):
    def construct(self):
        sphere = Sphere(radius=1.0, resolution=(24, 16)).set_color(BLUE, 0.5)
        surface = ParametricSurface(
            lambda u, v: [u, v, 0.6 * np.sin(2 * u) * np.cos(2 * v)],
            u_range=(-1, 1),
            v_range=(-1, 1),
            resolution=(21, 21),
        ).set_color(YELLOW, 0.5)
        surface.set_sort_to_camera(True)
        group = Group(sphere, surface).arrange(RIGHT, buff=0.6)
        self.add(group)
        self.frame.reorient(25, 70)


class PlanetStarGolden(ThreeDScene):
    def construct(self):
        planet = Planet(radius=0.8, seed=0.0).shift(LEFT * 1.4)
        star = Star(radius=0.6, temperature=5200.0, seed=0.4).shift(RIGHT * 1.4)
        self.add(planet, star)
        self.frame.reorient(15, 70)


class SkyLightGolden(ThreeDScene):
    """Metals and plastics of growing roughness, lit by a studio which is not shown."""

    def construct(self):
        self.camera.set_environment(StudioSkybox())
        for row, (metallic, color) in enumerate(((1.0, "#e8c070"), (0.0, "#b04040"))):
            for column, roughness in enumerate((0.0, 0.2, 0.45, 1.0)):
                ball = Sphere(radius=0.85, resolution=(48, 24), color=color)
                ball.move_to([2 * column - 3, 0, 1 - 2 * row])
                self.add(ball.set_pbr(metallic=metallic, roughness=roughness))
        self.frame.reorient(0, 80)


class SkyboxGolden(ThreeDScene):
    def construct(self):
        self.add(SpaceSkybox(star_density=1.0, nebula_strength=0.8, twinkle=0.2))
        self.add(Sphere(radius=1.0, color=TEAL))
        self.frame.reorient(20, 70)


class TexturesGolden(ThreeDScene):
    def construct(self):
        path = checker_image()
        surface = TexturedSurface(Sphere(radius=1.0, resolution=(24, 16)), path)
        image = ImageMobject(path, height=1.8)
        group = Group(surface, image).arrange(RIGHT, buff=0.7)
        self.add(group)
        self.frame.reorient(10, 70)


class BloomStylesGolden(Scene):
    def construct(self):
        self.add_bloom(threshold=0.2, intensity=0.5, radius=3)
        circle = Circle(radius=1.2, fill_color=BLUE, fill_opacity=1, stroke_color=WHITE, stroke_width=3)
        style = ShaderStyle(
            "color = vec4f(color.rgb * vec3f(0.6 + 0.4 * sin(point.x * 4.0), 1.0, 1.0), color.a);",
            stage="fragment",
            target="fill",
        )
        style.apply(circle)
        self.add(circle)


class BloomTextGolden(Scene):
    def construct(self):
        # A wide radius on thin glyph strokes is where a sparse blur kernel
        # shows as a weave in the glow.
        self.add_bloom(threshold=0.2, intensity=2.5, radius=8)
        self.add(MathTypst("E_p^2 + E_m^2", font_size=96))


class TextGolden(Scene):
    def construct(self):
        self.add(Text("Golden text", font_size=56))


class TexGolden(Scene):
    def construct(self):
        self.add(Tex(r"e^{i\pi} + 1 = 0", font_size=56))


class TypstGolden(Scene):
    def construct(self):
        self.add(MathTypst("sum_(k=1)^n k = (n(n+1))/2", font_size=48))


class FieldLinesGolden(Scene):
    def construct(self):
        axes = Axes(x_range=(-3, 3, 1), y_range=(-2, 2, 1))

        def dipole(coords):
            x = coords[:, 0] - 1.0
            y = coords[:, 1]
            x2 = coords[:, 0] + 1.0
            r1 = np.hypot(x, y) ** 3 + 1e-6
            r2 = np.hypot(x2, y) ** 3 + 1e-6
            return np.stack([x / r1 - x2 / r2, y / r1 - y / r2], axis=-1)

        field = FieldLines(
            dipole,
            axes,
            density=0.5,
            step_size=0.1,
            color_by_magnitude=True,
            arrow_spacing=1.5,
            stroke_width=2.0,
            quality="accurate",
        )
        self.add(axes, field)


class ImplicitSurfaceGolden(ThreeDScene):
    def construct(self):
        def gyroid(x, y, z):
            return (
                np.sin(x) * np.cos(y)
                + np.sin(y) * np.cos(z)
                + np.sin(z) * np.cos(x)
            )

        surface = ImplicitSurface(
            gyroid,
            x_range=(-PI, PI),
            y_range=(-PI, PI),
            z_range=(-PI, PI),
            resolution=16,
            level=0.0,
            color=TEAL,
        )
        self.add(surface)
        self.frame.reorient(20, 70)


class PBRMaterialGolden(ThreeDScene):
    tone_mapping = "agx"

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.18,
            key=Light([-4, -3, 6], color=WHITE, intensity=1.0),
            fill=Light([5, -2, 3], color=BLUE_A, intensity=0.4),
            rim=Light([0, 5, 4], color=RED_A, intensity=0.5),
        )
        rough = Sphere(radius=1.0, resolution=(24, 16)).set_color("#d8d8d8")
        rough.set_pbr(metallic=0.0, roughness=0.8)
        metal = Sphere(radius=1.0, resolution=(24, 16)).set_color("#ffcf6b")
        metal.set_pbr(metallic=1.0, roughness=0.2)
        self.add(Group(rough, metal).arrange(RIGHT, buff=1.2))
        self.frame.reorient(15, 70)


class HDRGolden(ThreeDScene):
    def construct(self):
        self.camera.set_exposure(1.6)
        self.add_bloom(threshold=0.27, intensity=1.1, radius=4)
        self.camera.set_lighting(
            ambient_intensity=0.18,
            key=Light([-4, -3, 7], color=WHITE, intensity=1.2),
            fill=Light([5, -2, 3], color=BLUE_A, intensity=0.35),
            rim=Light([0, 4, 5], color=RED_A, intensity=0.4),
        )
        floor = Square3D(side_length=6, resolution=(4, 4), color="#8a8a8a")
        floor.set_pbr(metallic=0.0, roughness=0.6)
        mirror = Sphere(radius=0.8, resolution=(24, 16), color="#ffffff")
        mirror.move_to([-1.1, 0, 0.9])
        mirror.set_pbr(metallic=1.0, roughness=0.08)
        lamp = Sphere(radius=0.35, resolution=(16, 12), color=ORANGE)
        lamp.move_to([1.2, 0.2, 1.0])
        lamp.set_pbr(emission=ORANGE, emission_strength=5.0, roughness=0.4)
        self.add(floor, mirror, lamp)
        self.frame.reorient(18, 65)


class ShadowGolden(ThreeDScene):
    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.15,
            key=Light([-3, -2, 9], color=WHITE, intensity=1.4),
        )
        self.camera.enable_shadows(resolution=1024, softness=0.6)
        floor = Square3D(side_length=8, resolution=(4, 4), color="#9a9a9a")
        floor.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=1.0, resolution=(32, 20), color="#e0e0e0")
        sphere.move_to([0, 0, 1.2])
        sphere.set_pbr(metallic=0.0, roughness=0.5)
        self.add(floor, sphere)
        self.frame.reorient(20, 65)


class PBRQualityGolden(ThreeDScene):
    pbr_quality = "medium"

    def construct(self):
        self.camera.set_lighting(ambient_intensity=0.6)
        floor = Square3D(side_length=8, resolution=(4, 4), color="#9a9a9a")
        floor.set_pbr(metallic=0.0, roughness=0.9)
        wall = Square3D(side_length=4, resolution=(4, 4), color="#c0c0c0")
        wall.rotate(np.pi / 2, axis=RIGHT).move_to([0, 2, 2])
        wall.set_pbr(metallic=0.0, roughness=0.9)
        sphere = Sphere(radius=1.0, resolution=(32, 20), color="#e0e0e0").move_to([0.8, 0, 1])
        sphere.set_pbr(metallic=0.0, roughness=0.5)
        self.add(floor, wall, sphere)
        self.frame.reorient(20, 65)


class BouncedLightGolden(ThreeDScene):
    """A red wall and a lamp light what is next to them, also a see-through ball."""

    pbr_quality = "medium"

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.0,
            key=Light([3, -3, 5], color=WHITE, intensity=1.5),
            fill=Light([0, 0, 5], intensity=0.0),
            rim=Light([0, 0, 5], intensity=0.0),
        )
        matte = dict(metallic=0.0, roughness=0.9)
        floor = Square3D(side_length=6, resolution=(4, 4), color="#c0c0c0").set_pbr(**matte)
        wall = Square3D(side_length=6, resolution=(4, 4), color=RED).set_pbr(**matte)
        wall.rotate(np.pi / 2, axis=UP).move_to([-2.5, 0, 3])
        ball = Sphere(radius=0.9, resolution=(48, 24), color="#f0f0f0").set_pbr(**matte)
        glass = ball.copy().set_opacity(0.6).move_to([1.6, -0.8, 0.9])
        lamp = Sphere(radius=0.35, resolution=(32, 16), color=BLACK).move_to([0.4, 1.8, 0.35])
        lamp.set_pbr(emission="#60a0ff", emission_strength=8.0, **matte)
        self.add(floor, wall, ball.move_to([-1.2, 0.4, 0.9]), lamp, glass)
        self.frame.reorient(20, 65)


class ManyLampsGolden(ThreeDScene):
    """More lamps than the list has room for, of all its shapes, above a glossy floor."""

    pbr_quality = "medium"

    def construct(self):
        dark = Light([0, 0, 5], intensity=0.0)
        self.camera.set_lighting(ambient_intensity=0.0, key=dark, fill=dark, rim=dark)
        floor = Square3D(side_length=10, resolution=(4, 4), color="#808080")
        floor.set_pbr(metallic=0.0, roughness=0.35)
        ball = Sphere(radius=0.7, resolution=(48, 24), color="#f0f0f0").move_to([0, -0.6, 0.7])
        ball.set_pbr(metallic=0.0, roughness=0.6)
        self.add(floor, ball)
        for index, color in enumerate([RED, YELLOW, GREEN, BLUE_A] * 2):
            bulb = Sphere(radius=0.1, resolution=(24, 12), color=BLACK)
            bulb.move_to([index - 3.5, 1.2, 0.5])
            self.add(bulb.set_pbr(emission=color, emission_strength=12.0))
        tube = Cylinder(height=3.0, radius=0.06, resolution=(24, 4), color=BLACK)
        tube.rotate(np.pi / 2, axis=RIGHT).move_to([-2.6, -0.5, 0.8])
        sign = Square3D(side_length=1.2, resolution=(2, 2), color=BLACK)
        sign.rotate(-np.pi / 2, axis=UP).move_to([2.8, -0.5, 0.9])
        self.add(tube.set_pbr(emission="#ff40a0", emission_strength=10.0))
        self.add(sign.set_pbr(emission="#40c0ff", emission_strength=5.0))
        self.frame.reorient(10, 65)


class ReflectionGolden(ThreeDScene):
    """A polished floor and metal balls in a room, with a label in front of them."""

    pbr_quality = "medium"

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.4,
            key=Light([-3, -5, 6], color=WHITE, intensity=1.5),
            fill=Light([0, 0, 5], intensity=0.0),
            rim=Light([0, 0, 5], intensity=0.0),
        )
        floor = Square3D(side_length=8, resolution=(4, 4), color="#707070")
        floor.set_pbr(metallic=0.8, roughness=0.08)
        wall = Square3D(side_length=8, resolution=(4, 4), color=RED)
        wall.rotate(np.pi / 2, axis=UP).move_to([-3, 0, 4]).set_pbr(metallic=0.0, roughness=0.9)
        box = Cube(side_length=1.4, color=YELLOW).move_to([0, 1.8, 0.7])
        box.set_pbr(metallic=0.0, roughness=0.9)
        self.add(floor, wall, box)
        for x, roughness in ((-1.5, 0.05), (1.6, 0.4)):
            ball = Sphere(radius=0.8, resolution=(64, 32), color="#f0f0f0").move_to([x, -0.2, 0.8])
            self.add(ball.set_pbr(metallic=1.0, roughness=roughness))
        label = Text("mirror", font_size=60, fill_color=WHITE).to_edge(DOWN)
        self.add(label.fix_in_frame())
        self.frame.reorient(15, 65)


class GlassGolden(ThreeDScene):
    """A clear ball, a colored prism behind a frosted pane, and labels on both sides of it."""

    pbr_quality = "medium"

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.4,
            key=Light([-4, -3, 7], color=WHITE, intensity=1.8, shadow_angle=50),
            fill=Light([0, 0, 5], intensity=0.0),
            rim=Light([0, 0, 5], intensity=0.0),
        )
        self.camera.enable_shadows()
        for index in range(48):
            row, column = divmod(index, 8)
            tile = Square3D(resolution=(2, 2), color=WHITE if (row + column) % 2 else BLUE)
            tile.set_width(1.5).move_to([1.5 * column - 5.25, 1.5 * row - 3.75, 0])
            self.add(tile.set_pbr(metallic=0.0, roughness=0.9))
        ball = Sphere(radius=1.0, resolution=(64, 32), color=WHITE).move_to([-2.2, 0, 1])
        prism = TriangularPrism(width=1.6, height=1.8, depth=1.4, color="#ff9040")
        pane = Square3D(resolution=(2, 2), color="#c0ffd0").rotate(np.pi / 2, axis=RIGHT)
        # Not in the order they are drawn in
        self.add(pane.set_width(2.4).move_to([1.6, -1.2, 1.3]).set_pbr(
            metallic=0.0, roughness=0.3, transmission=1.0,
        ))
        self.add(ball.set_pbr(metallic=0.0, roughness=0.0, transmission=1.0))
        self.add(prism.move_to([1.6, 0.6, 0.95]).set_pbr(
            metallic=0.0, roughness=0.05, transmission=0.9, absorption=0.1,
        ))
        for word, y, z in (("near", -1.5, 0.6), ("far", -0.6, 2.0)):
            label = Text(word, font_size=60, fill_color=RED).rotate(np.pi / 2, axis=RIGHT)
            self.add(label.move_to([1.6, y, z]))
        self.frame.reorient(10, 65)


class WaveOpticsGolden(Scene):
    def construct(self):
        slits = SlitPattern(n_slits=5, wavelength=650).shift(2.6 * UP)
        airy = AiryPattern(brightness=8, width=3.4, height=3.4)
        airy.shift(3.5 * LEFT + 0.9 * DOWN)
        field = WaveSources(width=6.0, height=3.6).set_phase(1.0)
        field.shift(2.6 * RIGHT + 0.9 * DOWN)
        self.add(slits, airy, field)


class RayTracingGolden(ThreeDScene):
    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.15,
            key=Light([-3, -2, 9], color=WHITE, intensity=1.4, radius=0.35),
            fill=Light([4, 1, 5], color=BLUE_A, intensity=0.45, radius=0.3),
            rim=Light([0, 4, 5], color=RED_A, intensity=0.5, radius=0.3),
        )
        # The raster map stays on so the RT variant has to replace it.
        self.camera.enable_shadows(resolution=512, softness=0.0)
        floor = Square3D(side_length=8, resolution=(4, 4), color="#9a9a9a")
        sphere = Sphere(radius=1.0, resolution=(32, 20), color="#e0e0e0")
        sphere.move_to([0, 0, 1.2])
        group = PBRGroup(
            floor,
            sphere,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7, specular=0.5),
            ray_tracing="on",
        )
        group.set_pbr(rt_ao=True)
        self.add(group)
        self.frame.reorient(20, 65)


class GlassPathGolden(ThreeDScene):
    """Refraction through stacked panes, a glass sphere and a mirror."""

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.16,
            key=Light([-4, -3, 8], color=WHITE, intensity=1.35, radius=0.3),
            fill=Light([4, -2, 5], color=BLUE_A, intensity=0.4, radius=0.3),
            rim=Light([0, 4, 6], color=RED_A, intensity=0.45, radius=0.3),
        )
        floor = Square3D(side_length=10, resolution=(5, 5), color="#8c8c8c")
        wall = Square3D(side_length=1, resolution=(5, 5), color="#5577bb")
        wall.set_width(10, stretch=True)
        wall.set_height(8, stretch=True)
        wall.rotate(np.pi / 2, axis=RIGHT)
        wall.move_to([0, 4, 2])
        target = Sphere(radius=1.0, resolution=(28, 18), color="#e23c3c")
        target.move_to([0, 0, 1.1])
        target.set_pbr(metallic=0.0, roughness=0.8)

        def glass(ior=1.5):
            return PBRMaterial(
                metallic=0.0,
                roughness=0.04,
                transmission=1.0,
                ior=ior,
                base_color="#f4fbff",
            )

        panes = []
        for index in range(2):
            pane = Square3D(side_length=4.0, resolution=(2, 2), color="#f4fbff")
            pane.move_to([0, 0, 3.0 + index * 0.45])
            pane.set_pbr_material(glass())
            panes.append(pane)
        bubble = Sphere(radius=0.7, resolution=(28, 18), color="#f4fbff")
        bubble.move_to([1.6, 0.2, 1.0])
        bubble.set_pbr_material(glass(1.7))
        mirror = Sphere(radius=0.8, resolution=(28, 18), color="#fff7e8")
        mirror.move_to([-1.7, 0.2, 1.0])
        mirror.set_pbr_material(
            PBRMaterial(metallic=1.0, roughness=0.02, base_color="#fff7e8")
        )
        group = PBRGroup(
            floor,
            wall,
            target,
            *panes,
            bubble,
            mirror,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=True,
            rt_ao=False,
            rt_reflections=True,
            sample_seed=0.0,
            rt_reflection_samples=1,
        )
        self.add(group)


class EmissiveLightGolden(ThreeDScene):
    """A ball and a panel light a floor, a blocker and a mirror. No other light."""

    def construct(self):
        dark = Light(ORIGIN, intensity=0)
        self.camera.set_lighting(ambient_intensity=0, key=dark, fill=dark, rim=dark)
        floor = Square3D(side_length=10, resolution=(5, 5), color="#b0b0b0")
        lamp = Sphere(radius=0.4, resolution=(32, 20))
        lamp.move_to([-1.5, -1.2, 0.9])
        lamp.set_pbr_material(PBRMaterial(emission="#ff8030", emission_strength=6))
        panel = Square3D(side_length=2.0, resolution=(2, 2))
        panel.rotate(np.pi / 2, axis=UP).move_to([2.8, 0.2, 1.2])
        panel.set_pbr_material(PBRMaterial(emission="#3070ff", emission_strength=3))
        blocker = Square3D(side_length=1.2, resolution=(2, 2), color=WHITE)
        blocker.rotate(np.pi / 2, axis=UP).move_to([0.6, -1.6, 0.6])
        mirror = Sphere(radius=1.1, resolution=(32, 20), color=WHITE)
        mirror.move_to([0.2, 1.6, 1.1])
        mirror.set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.02))
        group = PBRGroup(
            floor,
            lamp,
            panel,
            blocker,
            mirror,
            default_material=PBRMaterial(metallic=0.0, roughness=0.8),
            ray_tracing="on",
        )
        group.set_pbr(rt_shadows=True, rt_reflections=True)
        self.add(group)
        self.frame.reorient(15, 60)


class RTAtrousGolden(ThreeDScene):
    """The à-trous denoiser on a rough mirror, AO and soft shadows at 4 samples."""

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.18,
            key=Light([-4, -3, 8], color=WHITE, intensity=1.3, radius=0.6),
            fill=Light([4, -2, 5], color=BLUE_A, intensity=0.4, radius=0.6),
        )
        floor = Square3D(side_length=10, resolution=(5, 5), color="#8c8c8c")
        mirror = Sphere(radius=1.0, resolution=(32, 20), color="#e0a060")
        mirror.move_to([-1.1, 0, 1.0])
        mirror.set_pbr_material(
            PBRMaterial(metallic=1.0, roughness=0.35, base_color="#e0a060")
        )
        ball = Sphere(radius=0.8, resolution=(32, 20), color="#cc4455")
        ball.move_to([1.0, -0.4, 0.8])
        group = PBRGroup(
            floor,
            mirror,
            ball,
            default_material=PBRMaterial(metallic=0.0, roughness=0.7),
            ray_tracing="on",
        )
        group.set_pbr(
            rt_shadows=True,
            rt_ao=True,
            rt_reflections=True,
            rt_shadow_samples=4,
            rt_ao_samples=4,
            rt_reflection_samples=4,
        )
        self.add(group)
        self.frame.reorient(15, 65)
        self.camera.add_post_processing_effect(RTDenoise())


class TimelineSeekGolden(Scene):
    """Seek frame is captured at ``seek_time``, not at the end of construct."""

    default_camera_config = {"resolution": (480, 270)}

    def construct(self):
        square = Square(side_length=2.0, fill_color=BLUE, fill_opacity=1)
        square.set_stroke(WHITE, 4)
        dot = Dot(color=YELLOW).shift(LEFT * 2)
        self.square_golden = square
        self.add(square, dot)
        self.play(
            square.animate.shift(RIGHT * 4),
            dot.animate.shift(RIGHT * 4),
            run_time=1.0,
            rate_func=linear,
        )


class MovingSurfacesGolden(ThreeDScene):
    """
    Every way to move a surface. ``bodies`` names them, and ``test_moving_surfaces.py``
    compares their points with recorded ones.
    """

    ray_tracing = "off"

    def make_bodies(self) -> dict:
        def patch(resolution=(9, 7)):
            # Without any symmetry which could hide a wrong transform
            return ParametricSurface(
                lambda u, v: [1.3 * u, v, 0.35 * np.sin(3 * u) + 0.25 * v * v],
                resolution=resolution,
            )

        names = (
            "shift", "rotate", "stretch", "mirror",
            "straight", "arc", "to_mirror", "updater", "fade",
        )
        bodies = {name: patch() for name in names}
        bodies["rotating"] = Torus(r1=0.5, r2=0.2, resolution=(17, 9))
        bodies["morph"] = patch((7, 11))
        bodies["textured"] = TexturedSurface(patch(), checker_image())
        colors = color_gradient([RED, YELLOW, GREEN, BLUE], len(bodies))
        for index, (name, body) in enumerate(bodies.items()):
            body.move_to([2.1 * (index % 4 - 1.5), 1.9 * (1 - index // 4), 0.8])
            if name != "textured":
                body.set_color(colors[index])
        return bodies

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.2,
            key=Light([-4, -3, 8], color=WHITE, intensity=1.3, radius=0.3),
        )
        self.camera.enable_shadows(resolution=512, softness=0.0)
        self.frame.reorient(15, 40).set_height(6.2)
        self.bodies = bodies = self.make_bodies()
        self.add(PBRGroup(
            Square3D(side_length=14, resolution=(4, 4), color="#8c8c8c"),
            *bodies.values(),
            default_material=PBRMaterial(metallic=0.0, roughness=0.6),
            ray_tracing=self.ray_tracing,
        ))
        self.wait(0.2)

        mirror = [[-1.0, 0.3, 0.0], [0.0, 0.9, 0.0], [0.0, 0.0, 1.1]]
        axis = np.array([1.0, 2.0, 0.5])
        bodies["shift"].shift([0.2, -0.1, 0.3])
        bodies["rotate"].rotate(0.8, axis=axis)
        bodies["stretch"].stretch(1.3, 0).stretch(0.6, 1).stretch(1.8, 2)
        bodies["mirror"].apply_matrix(mirror, about_point=bodies["mirror"].get_center())
        bodies["updater"].add_updater(
            lambda mob, dt: mob.rotate(1.5 * dt, axis=axis).shift(0.3 * dt * OUT)
        )
        target = Torus(r1=0.45, r2=0.2, resolution=(11, 9)).set_color(PURPLE)
        target.move_to(bodies["morph"])
        self.play(
            bodies["straight"].animate.shift([0.3, 0.2, 0.4]),
            bodies["arc"].animate.rotate(PI / 2, axis=UP).shift(0.2 * OUT),
            # Flat at one moment on the way
            bodies["to_mirror"].animate.apply_matrix(
                mirror, about_point=bodies["to_mirror"].get_center(),
            ),
            bodies["textured"].animate.scale(0.8).rotate(PI / 3),
            Rotating(bodies["rotating"], angle=PI, axis=axis, about_edge=ORIGIN),
            Transform(bodies["morph"], target),
            FadeOut(bodies["fade"], shift=0.5 * OUT),
            run_time=1.0,
            rate_func=linear,
        )
        self.wait(0.2)


class MovingSurfacesRTGolden(MovingSurfacesGolden):
    ray_tracing = "on"


# Pinned so a changed Scene.samples default does not alter every golden. Change
# it only together with a full `make_goldens.py` run.
GOLDEN_SAMPLES = 4
for _spec in GOLDEN_SCENES:
    globals()[_spec["name"]].samples = GOLDEN_SAMPLES
