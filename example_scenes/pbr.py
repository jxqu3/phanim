import numpy as np

from phanimlib import *

GALLERY_MATERIALS = (
    {
        "name": "Rough dielectric",
        "color": "#e6e2dc",
        "metallic": 0.0,
        "roughness": 0.85,
    },
    {
        "name": "Polished dielectric",
        "color": "#f4f2ee",
        "metallic": 0.0,
        "roughness": 0.08,
    },
    {
        "name": "Brushed metal",
        "color": "#b9c2cc",
        "metallic": 1.0,
        "roughness": 0.35,
    },
    {
        "name": "Mirror metal",
        "color": "#dde6ef",
        "metallic": 1.0,
        "roughness": 0.02,
    },
    {
        "name": "Gold",
        "color": "#ffcf6b",
        "metallic": 1.0,
        "roughness": 0.18,
    },
    {
        "name": "Emissive",
        "color": "#FF00FF",
        "metallic": 0.0,
        "roughness": 1.0,
    },
)

GALLERY_GLASS = (
    {"name": "Clear glass", "color": "#ffffff", "x": -7.5},
    {"name": "Tinted glass", "color": "#ffb347", "x": -3.0},
)


def _pbr_sphere(radius, resolution, position, color, **material):
    sphere = Sphere(radius=radius, resolution=resolution, color=color).move_to(position)
    sphere.set_pbr_material(PBRMaterial(specular=0.5, **material))
    return sphere


class PBRGallery(ThreeDScene):
    """Showcase of physically based rendering (PBR) materials in a small
    gallery without ray tracing. This is meant to showcase set_pbr_quality mainly:
    soft shadows, bounced light, a lamp, reflections in the polished floor, and glass."""

    def construct(self):
        # The size of the room, so the grid of the bounced light fits it.
        self.camera.set_pbr_quality("medium", gi_bounds=([-5, 0, 4], 20))
        self.add(SpaceSkybox(star_density=1.2, nebula_strength=1.5, twinkle=0.3))
        self.add_bloom(threshold=0.39, intensity=0.9, radius=5)
        self.camera.set_lighting(
            ambient_intensity=0.18,
            ambient_color="#fff4e6",
            key=Light([-5, -2, 7], color="#ffd9b0", intensity=1.3, radius=0.35),
            fill=Light([6, -4, 3], color="#8fb8ff", intensity=0.5, radius=0.6),
            rim=Light([0, 4.5, 6], color="#ff8fd0", intensity=0.8, radius=0.5),
        )
        # Look into the room from the front-right, above the floor.
        self.frame.set_height(8.5)
        self.camera_face(
            LEFT*5+UP*6,
            direction=np.array([1, -10.0, 5.0]),
            animate=False,
        )

        helmet = GLTFModel("tests/assets/DamagedHelmet.glb").shift(UP * 8+LEFT*6)
        animated_sphere = Sphere(radius=0.7, resolution=(48, 24)).shift(LEFT*3+UP * 4)
        animated_sphere.set_pbr_material(
            PBRMaterial(metallic=1, roughness=0, specular=1.0, base_color=WHITE)
        )

        gallery = PBRGroup(
            self._make_floor(),
            self._make_back_wall(),
            self._make_side_wall(),
            self._make_side_wall(color=RED,offset=0),
            *self._make_material_spheres(),
            *self._make_glass_spheres(),
            self._make_frosted_pane(),
            self._make_prism(),
            helmet,
            animated_sphere,
            ray_tracing="off",
            default_material=PBRMaterial(
                metallic=0.0, roughness=0.88, specular=0.35
            ),
        )
        self.add(gallery)
        self.add(Square(color=BLUE).shift(UP * 4 + LEFT * 3).rotate(PI / 4))
        title = Text("PBR Gallery", font_size=36, color=WHITE)
        title.fix_in_frame()
        title.to_edge(UP)
        self.add(title)

        # A slow orbit shows the material changes under moving highlights.
        self.frame.add_ambient_rotation(0.6 * DEG)
        self.play_bg(helmet.animate.shift(UP * 0.5).rotate(PI / 2, axis=UP), run_time=6)
        self.play_bg(
            animated_sphere.animate.shift(OUT * 4 + UP * 0.5).rotate(
                PI / 2, axis=UP
            ),
            run_time=6,
        )
        self.wait(6)

    def _make_floor(self) -> Square3D:
        floor = Square3D(side_length=24, resolution=(8, 8), color=WHITE)
        floor.set_shading(0.15, 0.05, 0.20)
        floor.set_pbr_material(
            PBRMaterial(metallic=0.0, roughness=0.08, specular=0.5)
        )
        return floor.move_to([0, 0, -2.001])

    def _make_back_wall(self) -> Square3D:
        wall = Square3D(side_length=1, resolution=(8, 8), color=WHITE)
        wall.set_width(24, stretch=True)
        wall.set_height(12, stretch=True)
        wall.rotate(PI / 2, axis=RIGHT)
        wall.set_shading(0.20, 0.08, 0.30)
        return wall.move_to([0, 10, 4])

    def _make_side_wall(self, offset=-10, color=GREEN) -> Square3D:
        wall = Square3D(side_length=1, resolution=(8, 8), color=color)
        # After the 90 degree turn about UP, local x is world z (height) and
        # local y is world y (depth), so the rectangle is built the other way
        # round from the back wall.
        wall.set_width(12, stretch=True)
        wall.set_height(20, stretch=True)
        wall.rotate(PI / 2, axis=UP)
        wall.set_shading(0.20, 0.08, 0.30)
        return wall.move_to([offset, 0, 4])

    def _make_prism(self) -> TriangularPrism:
        """A glass prism, standing on the floor behind the spheres."""
        prism = TriangularPrism(
            width=1.6,
            height=2.2,
            depth=1.5,
            color="#e8f4ff",
        )
        prism.move_to([-9, 8.4, -0.9])
        prism.set_pbr_material(
            PBRMaterial(
                metallic=0.0,
                roughness=0.03,
                specular=0.5,
                transmission=1.0,
                ior=1.8,
                base_color="#e8f4ff",
            )
        )
        return prism

    def _make_material_spheres(self) -> list[Sphere]:
        spheres = []
        spacing = 1.5
        start = -1.2 * spacing * (len(GALLERY_MATERIALS) - 1)
        for index, material in enumerate(GALLERY_MATERIALS):
            sphere = Sphere(radius=0.7, resolution=(48, 24)).move_to(
                [start + index * spacing, 6, -1.3]
            )
            self._apply_gallery_material(sphere, material)
            spheres.append(sphere)
        return spheres

    def _make_glass_spheres(self) -> list[Sphere]:
        """Glass balls in front of the others, which show through them."""
        return [
            _pbr_sphere(
                0.6,
                (48, 24),
                [glass["x"], 3.8, -1.4],
                glass["color"],
                roughness=0.0,
                transmission=1.0,
                ior=1.5,
            )
            for glass in GALLERY_GLASS
        ]

    def _make_frosted_pane(self) -> Square3D:
        """A thin pane, which blurs the metal balls behind it."""
        pane = Square3D(side_length=2.0, resolution=(8, 8), color="#cfe6ff")
        pane.rotate(PI / 2, axis=RIGHT)
        pane.set_pbr_material(
            PBRMaterial(roughness=0.5, specular=0.5, transmission=1.0, ior=1.5)
        )
        return pane.move_to([-5.5, 4.9, -0.98])

    @staticmethod
    def _apply_gallery_material(mob: Mobject, material: dict) -> None:
        """Apply one gallery material as a per-object PBR override.

        The override wins over the PBRGroup default, which is what gives each
        sphere its own material inside one group.
        """
        if material["name"] == "Emissive":
            # An emitter has no meaningful albedo: keep it dark and let the
            # emission color (plus bloom) carry the look.
            mob.set_pbr_material(
                PBRMaterial(
                    metallic=0.0,
                    roughness=1.0,
                    specular=0.0,
                    emission=material["color"],
                    emission_strength=2.0,
                    base_color="#2a0f06",
                )
            )
            return
        mob.set_pbr_material(
            PBRMaterial(
                metallic=material["metallic"],
                roughness=material["roughness"],
                specular=0.5,
                base_color=material["color"],
            )
        )


class OpticsShowcase(ThreeDScene):
    """Showcase of optical effects: dispersion, diffraction grating, and thin
    film interference.

    The prism and the grating each look at a thin bright bar in front of a dark
    wall, which is what makes the color split and the diffraction orders
    visible."""

    def construct(self):
        self.camera.set_lighting(
            ambient_intensity=0.2,
            ambient_color="#fff4e6",
            key=Light([-5, -6, 7], color="#ffd9b0", intensity=1.3, radius=0.35),
            fill=Light([6, -4, 3], color="#8fb8ff", intensity=0.5, radius=0.6),
            rim=Light([0, 4.5, 6], color="#ff8fd0", intensity=0.8, radius=0.5),
        )
        self.camera.enable_shadows(resolution=1024, softness=1.0)
        self.frame.set_height(8.0)
        self.camera_face(
            ORIGIN, direction=np.array([0.0, -12.0, 0.8]), animate=False
        )

        def panel(width, height, position, color):
            card = Square3D(side_length=1, resolution=(2, 2), color=color)
            card.set_width(width, stretch=True)
            card.set_height(height, stretch=True)
            card.rotate(PI / 2, axis=RIGHT)
            return card.move_to(position)

        floor = Square3D(side_length=30, resolution=(8, 8), color="#161412")
        floor.set_shading(0.2, 0.08, 0.3).move_to([0, 0, -7.0])
        wall = panel(30, 18, [0, 6, 1], "#060608")

        # Out of view behind the camera, for the bubble to reflect
        softbox = panel(14, 3, [6, -16, 5], WHITE)
        # Materials of their own, which the group's default material does not replace
        softbox.set_pbr_material(
            PBRMaterial(roughness=0.85, emission=WHITE, emission_strength=1.0)
        )

        # A ray through the prism bends toward its base, so its bar sits low
        prism_bar = panel(3.0, 0.12, [-5.3, 5.9, -2.2], WHITE)
        grating_bar = panel(0.12, 4.6, [0.0, 5.9, 0.0], WHITE)
        for bar in (prism_bar, grating_bar):
            bar.set_pbr_material(
                PBRMaterial(roughness=0.85, emission=WHITE, emission_strength=3.0)
            )

        prism = TriangularPrism(width=1.4, height=2.6, depth=3.0)
        prism.rotate(PI / 2, axis=OUT).move_to([-3.8, 0.0, 0.0])
        prism.set_pbr_material(
            DispersionMaterial(ior=1.5, abbe=8, spectral_samples=16)
        )

        grating = panel(2.6, 2.6, [0.0, 0.0, 0.0], WHITE)
        grating.set_pbr_material(
            GratingMaterial(
                spacing=3000, orders=1, efficiency=0.7, spectral_samples=16
            )
        )

        bubble = Sphere(radius=1.3, resolution=(48, 24), color="#cfd8ff")
        bubble.move_to([3.9, 0.5, 0.0])
        bubble.set_pbr_material(
            ThinFilmMaterial(
                thickness=450,
                ior=1.33,
                metallic=1.0,
                roughness=0.06,
                base_color="#cfd8ff",
            )
        )

        group = PBRGroup(
            floor,
            wall,
            softbox,
            prism_bar,
            grating_bar,
            prism,
            grating,
            bubble,
            ray_tracing_settings=RayTracingSettings(
                ao=True,
                reflections=True,
                shadows=True,
            ),
            default_material=PBRMaterial(metallic=0.0, roughness=0.85),
        )
        self.add(group)

        title = Text(
            "Optics: dispersion, grating, thin film", font_size=30, color=WHITE
        )
        title.fix_in_frame()
        title.to_edge(UP)
        self.add(title)

        self.frame.add_ambient_rotation(0.4 * DEG)
        self.wait(6)


class WaveOpticsShowcase(Scene):
    """Showcase of the illustrative wave-optics patterns: two interfering
    sources, a double-slit screen, more slits and an Airy disk. These are
    analytic formulas, not ray-tracing output or a wave simulation."""

    def construct(self):
        title = Text("Wave optics (illustrative)", font_size=36).to_edge(UP)
        sources = WaveSources(
            sources=[(-0.9, 0), (0.9, 0)], wavelength=0.6, width=6.4, height=3.8
        ).shift(3.4 * LEFT + 0.8 * UP)
        airy = AiryPattern(brightness=8, width=3.8, height=3.8)
        airy.shift(3.4 * RIGHT + 0.8 * UP)
        slits = SlitPattern(width=12, height=1.0).shift(2.6 * DOWN)
        labels = VGroup(
            Text("Two coherent sources", font_size=24).next_to(sources, DOWN, 0.15),
            Text("Airy disk", font_size=24).next_to(airy, DOWN, 0.15),
            Text("Slit screen", font_size=24).next_to(slits, DOWN, 0.15),
        )
        self.add(title, sources, airy, slits, labels)

        sources.start_oscillating(frequency=0.8)
        self.wait(3)
        self.play(slits.animate.set_separation(160), run_time=2)
        self.play(slits.animate.set_wavelength(650), run_time=2)
        self.play(airy.animate.set_aperture(60), run_time=2)
        self.wait(2)


class RayTracingShowcase(ThreeDScene):
    """Showcase of ray tracing features: shadows, reflections, and refractions."""

    def construct(self):
        self.add(SpaceSkybox(star_density=0.8, nebula_strength=0.8, twinkle=0.2))

        self.add_post_processing_effect(RTDenoise())
        self.camera.temporal_history = True
        self.camera.set_lighting(
            ambient_intensity=0.16,
            ambient_color="#eef4ff",
            key=Light([-5, -3, 8], color="#fff1dc", intensity=1.35, radius=0.45),
            fill=Light([5, -2, 4], color="#9ec4ff", intensity=0.45, radius=0.45),
            rim=Light([0, 4, 6], color="#ffb8d8", intensity=0.55, radius=0.4),
        )
        self.camera.enable_shadows(resolution=1024, softness=1.0)
        self.frame.set_height(7.0)
        self.camera_face(
            np.array([0.0, 0.0, 0.0]),
            direction=np.array([15.5, -40.0, 6.4]),
            animate=False,
        )

        helmet = GLTFModel("tests/assets/DamagedHelmet.glb").shift(
            UP * 3 + LEFT + OUT
        )

        prism = TriangularPrism(
            width=1.6,
            height=2.2,
            depth=1.5,
            color="#e8f4ff",
        )
        prism.move_to([1.4, -2.4, 0])
        prism.set_pbr_material(
            PBRMaterial(
                metallic=0.0,
                roughness=0.03,
                specular=0.5,
                transmission=1.0,
                ior=1.8,
                base_color="#e8f4ff",
            )
        )
        # Abbe number drives the per-band IOR, so the prism splits light.
        prism.set_pbr(abbe=28, spectral_samples=8, absorption=0.03)

        # A checkered floor of separate tiles, so the edges stay sharp and show
        # up in the mirror and through the glass.
        tiles = []
        for i in range(10):
            for j in range(10):
                color = "#e4ded4" if (i + j) % 2 else "#111111"
                tile = Square3D(side_length=1.4, resolution=(2, 2), color=color)
                tile.set_shading(0.15, 0.05, 0.2)
                tile.move_to([-6.3 + 1.4 * i, -6.3 + 1.4 * j, -1.6001])
                tiles.append(tile)

        back_wall = Square3D(side_length=1, resolution=(8, 8), color="#6f8fb5")
        back_wall.set_width(14, stretch=True)
        back_wall.set_height(8, stretch=True)
        back_wall.rotate(PI / 2, axis=RIGHT)
        back_wall.set_shading(0.2, 0.08, 0.3).move_to([0, 5.0, 2.4])

        side_wall = Square3D(side_length=1, resolution=(8, 8), color="#b08a5a")
        side_wall.set_width(10, stretch=True)
        side_wall.set_height(8, stretch=True)
        side_wall.rotate(PI / 2, axis=UP)
        side_wall.set_shading(0.2, 0.08, 0.3).move_to([-6.5, 0, 2.4])

        mirror = _pbr_sphere(
            1.1,
            (48, 28),
            [-2.1, 0.0, -0.35],
            "#f5f7fa",
            metallic=1.0,
            roughness=0.025,
            base_color="#f5f7fa",
        )
        glass = _pbr_sphere(
            1.1,
            (48, 28),
            [0.35, 0.0, 0.7],
            "#eaf6ff",
            metallic=0.0,
            roughness=0.03,
            transmission=1.0,
            ior=1.5,
            base_color="#eaf6ff",
            abbe=28,
        )
        red = _pbr_sphere(
            0.8,
            (32, 20),
            [2.6, 0.5, -0.7],
            "#e04b3c",
            metallic=0.0,
            roughness=0.55,
            base_color="#e04b3c",
        )
        gold = _pbr_sphere(
            0.55,
            (28, 18),
            [1.3, 1.7, -0.9],
            "#ffcf6b",
            metallic=1.0,
            roughness=0.3,
            base_color="#ffcf6b",
        )
        emissive = _pbr_sphere(
            0.6,
            (32, 20),
            [-3.9, 1.6, -1.0],
            RED,
            metallic=0.0,
            roughness=0.4,
            base_color="#2a0f06",
            emission=RED,
            emission_strength=1.4,
        )

        room = PBRGroup(
            *tiles,
            back_wall,
            side_wall,
            mirror,
            glass,
            red,
            gold,
            emissive,
            helmet,
            prism,
            default_material=PBRMaterial(metallic=0.0, roughness=0.8),
            ray_tracing="on",
        )
        room.set_pbr(rt_shadows=True, rt_ao=True, rt_reflections=True)
        self.add(room)

        self.frame.add_ambient_rotation(14 * DEG)
        self.wait(5)


class EmissiveLightsShowcase(ThreeDScene):
    """A closed room lit only by the colored emissive balls and LED strips inside
    it, with a small mirror ball in the middle."""

    def construct(self):
        # Walls block the scene lights and nothing blocks ambient light, so all
        # of them are off: whatever is lit here is lit by an emissive object.
        dark = Light(ORIGIN, intensity=0)
        self.camera.set_lighting(ambient_intensity=0, key=dark, fill=dark, rim=dark)
        # The camera has to stay inside the room while it turns
        size, height = 9.0, 4.5
        self.frame.set_height(4.2)
        self.frame.set_field_of_view(60 * DEG)
        self.camera_face(
            np.array([0.0, 0.0, 1.2]),
            direction=np.array([1.2, -4.0, 1.4]),
            animate=False,
        )

        self.add_bloom()

        # Separate tiles keep the edges of the checker pattern sharp
        count = 10
        side = size / count
        tiles = []
        for i in range(count):
            for j in range(count):
                color = "#e8e8e8" if (i + j) % 2 else "#202020"
                tile = Square3D(side_length=side, resolution=(2, 2), color=color)
                tile.move_to([
                    (i + 0.5) * side - size / 2, (j + 0.5) * side - size / 2, 0
                ])
                tiles.append(tile)

        ceiling = Square3D(side_length=size, resolution=(2, 2), color=WHITE)
        ceiling.move_to([0, 0, height])
        walls = []
        for index in range(4):
            wall = Square3D(side_length=size, resolution=(2, 2), color=WHITE)
            wall.set_height(height, stretch=True)
            wall.rotate(PI / 2, axis=RIGHT).move_to([0, size / 2, height / 2])
            walls.append(wall.rotate(index * PI / 2, axis=OUT, about_point=ORIGIN))

        # Thin glowing lines just in front of the walls, like LED strips
        strips = []
        for index, color, length, level in (
            (0, "#ff0060", 7.0, 3.1),
            (0, "#00ffff", 4.5, 2.7),
            (1, "#2800ff", 7.0, 2.9),
            (2, "#ff1800", 7.0, 3.1),
            (2, "#ff0060", 4.5, 2.7),
            (3, "#00ffff", 7.0, 2.9),
        ):
            strip = Square3D(side_length=length, resolution=(2, 2), color=color)
            strip.set_height(0.06, stretch=True)
            strip.rotate(PI / 2, axis=RIGHT)
            strip.move_to([0, size / 2 - 0.03, level])
            strip.rotate(index * PI / 2, axis=OUT, about_point=ORIGIN)
            strip.set_pbr_material(
                PBRMaterial(base_color=color, emission=color, emission_strength=4.0)
            )
            strips.append(strip)

        mirror = _pbr_sphere(
            0.6,
            (64, 32),
            [0, 0, 0.6],
            WHITE,
            metallic=1.0,
            roughness=0.02,
            base_color=WHITE,
        )
        balls = [
            _pbr_sphere(
                radius,
                (32, 20),
                position,
                color,
                metallic=0.0,
                roughness=0.6,
                base_color=color,
                emission=color,
                emission_strength=strength,
            )
            for color, strength, radius, position in (
                # Nearly pure colors, since tone mapping pales bright mixed ones
                ("#ff0000", 3.0, 0.45, [-1.9, -0.6, 0.45]),
                ("#ff2000", 3.0, 0.30, [-0.7, -1.2, 0.30]),
                ("#ffff00", 3.0, 0.35, [2.9, 2.8, 0.35]),
                # Green looks brightest, so it takes less to keep up
                (rgb_to_color([1,3,0.2]), 1.5, 0.40, [1.7, -0.5, 0.40]),
                ("#00a0ff", 3.0, 0.30, [-3.1, 2.9, 2.60]),
                ("#0004ff", 3.0, 0.50, [0.9, 2.2, 0.50]),
                ("#c000ff", 3.0, 0.40, [-1.5, 2.0, 0.40]),
            )
        ]

        room = PBRGroup(
            *tiles,
            ceiling,
            *walls,
            *strips,
            mirror,
            *balls,
            default_material=PBRMaterial(metallic=0.0, roughness=0.9),
            ray_tracing="on",
        )
        room.set_pbr(rt_shadows=True, rt_ao=True, rt_reflections=True)
        self.add(room)

        self.frame.add_ambient_rotation(12 * DEG)
        self.wait(6)
