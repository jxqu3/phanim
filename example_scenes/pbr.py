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


def _pbr_sphere(radius, resolution, position, color, **material):
    sphere = Sphere(radius=radius, resolution=resolution, color=color).move_to(position)
    sphere.set_pbr_material(PBRMaterial(specular=0.5, **material))
    return sphere


class PBRGallery(ThreeDScene):
    """Showcase of physically based rendering (PBR) materials in a small
    gallery without ray tracing. This is meant to showcase SSGI and SSAO."""

    def construct(self):
        self.add(SpaceSkybox(star_density=1.2, nebula_strength=1.5, twinkle=0.3))
        self.add_bloom(threshold=0.65, intensity=0.9, radius=5)
        self.camera.set_lighting(
            ambient_intensity=0.18,
            ambient_color="#fff4e6",
            key=Light([-5, -2, 7], color="#ffd9b0", intensity=1.3, radius=0.35),
            fill=Light([6, -4, 3], color="#8fb8ff", intensity=0.5, radius=0.6),
            rim=Light([0, 4.5, 6], color="#ff8fd0", intensity=0.8, radius=0.5),
        )
        self.camera.enable_shadows(resolution=2048, softness=1.0)
        self.add_post_processing_effect(
            SSGI(
                sample_count=16,
                radius=0.8,
                intensity=1.0,
                half_resolution=False,
                denoise_steps=3,
            )
        )
        self.add_post_processing_effect(
            SSAO(
                sample_count=16,
                radius=0.8,
                intensity=1.0,
                half_resolution=False,
                denoise_steps=3,
            )
        )

        # Look into the room from the front-right, above the floor.
        self.frame.set_height(8.5)
        self.camera_face(
            ORIGIN,
            direction=np.array([5.0, -12.0, 5.0]),
            animate=False,
        )

        helmet = GLTFModel("tests/assets/DamagedHelmet.glb").shift(UP * 5)
        animated_sphere = Sphere(radius=0.7, resolution=(48, 24)).shift(DOWN * 4)
        animated_sphere.set_pbr_material(
            PBRMaterial(metallic=1, roughness=0, specular=1.0, base_color=WHITE)
        )

        gallery = PBRGroup(
            self._make_floor(),
            self._make_ceiling(),
            self._make_back_wall(),
            self._make_side_wall(),
            *self._make_material_spheres(),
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
        floor = Square3D(side_length=24, resolution=(8, 8), color=RED)
        floor.set_shading(0.15, 0.05, 0.20)
        return floor.move_to([0, 0, -2.001])

    def _make_ceiling(self) -> Square3D:
        ceiling = Square3D(side_length=24, resolution=(8, 8), color=BLUE)
        ceiling.rotate(PI, axis=RIGHT)
        ceiling.set_shading(0.10, 0.03, 0.15)
        return ceiling.move_to([0, 0, 10])

    def _make_back_wall(self) -> Square3D:
        wall = Square3D(side_length=1, resolution=(8, 8), color="#b9b1a5")
        wall.set_width(24, stretch=True)
        wall.set_height(12, stretch=True)
        wall.rotate(PI / 2, axis=RIGHT)
        wall.set_shading(0.20, 0.08, 0.30)
        return wall.move_to([0, 10, 4])

    def _make_side_wall(self) -> Square3D:
        wall = Square3D(side_length=1, resolution=(8, 8), color=GREEN)
        # After the 90 degree turn about UP, local x is world z (height) and
        # local y is world y (depth), so the rectangle is built the other way
        # round from the back wall.
        wall.set_width(12, stretch=True)
        wall.set_height(20, stretch=True)
        wall.rotate(PI / 2, axis=UP)
        wall.set_shading(0.20, 0.08, 0.30)
        return wall.move_to([-9, 0, 4])

    def _make_prism(self) -> TriangularPrism:
        """A dispersive glass prism, standing on the floor behind the spheres."""
        prism = TriangularPrism(
            width=1.6,
            height=2.2,
            depth=1.5,
            color="#e8f4ff",
        )
        prism.move_to([0.4, 2.4, -0.9])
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
        spacing = 1.8
        start = -0.5 * spacing * (len(GALLERY_MATERIALS) - 1)
        for index, material in enumerate(GALLERY_MATERIALS):
            sphere = Sphere(radius=0.7, resolution=(48, 24)).move_to(
                [start + index * spacing, 0, -1.3]
            )
            self._apply_gallery_material(sphere, material)
            spheres.append(sphere)
        return spheres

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
                    emission_strength=0.6,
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
    film interference."""

    def construct(self):
        self.add(SpaceSkybox(star_density=0.6, nebula_strength=0.8, twinkle=0.2))
        self.camera.set_lighting(
            ambient_intensity=0.2,
            ambient_color="#fff4e6",
            key=Light([-5, -2, 7], color="#ffd9b0", intensity=1.3, radius=0.35),
            fill=Light([6, -4, 3], color="#8fb8ff", intensity=0.5, radius=0.6),
            rim=Light([0, 4.5, 6], color="#ff8fd0", intensity=0.8, radius=0.5),
        )
        self.camera.enable_shadows(resolution=1024, softness=1.0)
        self.frame.set_height(8.0)
        self.camera_face(
            np.array([0.0, 1.5, 0.0]),
            direction=np.array([4.0, -12.0, 1.5]),
            animate=False,
        )
        self.camera.enable_hdr(exposure=1.0)

        floor = Square3D(side_length=30, resolution=(8, 8), color="#6f6a63")
        floor.set_shading(0.2, 0.08, 0.3).move_to([0, 0, -2.001])

        wall = Square3D(side_length=1, resolution=(8, 8), color="#b9b1a5")
        wall.set_width(30, stretch=True)
        wall.set_height(14, stretch=True)
        wall.rotate(PI / 2, axis=RIGHT)
        wall.set_shading(0.2, 0.08, 0.3).move_to([0, 8, 4])

        # A striped card behind the optical elements so the color split and the
        # diffraction orders have edges to show against.
        stripe_colors = ["#f2f2f2", "#0a0a0a"] * 8
        stripes = []
        for index, color in enumerate(stripe_colors):
            stripe = Square3D(side_length=1, resolution=(2, 2), color=color)
            stripe.set_width(1.0, stretch=True)
            stripe.set_height(6.0, stretch=True)
            stripe.rotate(PI / 2, axis=RIGHT)
            # In front of the wall (y=8) and above the floor (z=-2), so no
            # faces are coplanar or intersecting.
            stripe.move_to([-7.5 + index * 1.0, 7.5, 1.1])
            stripes.append(stripe)

        prism = TriangularPrism(width=1.6, height=2.2, depth=1.5)
        prism.move_to([-2.0, 2.0, -0.9])
        prism.set_pbr_material(
            DispersionMaterial(ior=1.5, abbe=8, spectral_samples=16)
        )

        grating = Square3D(side_length=2.4, resolution=(2, 2))
        grating.rotate(PI / 2, axis=RIGHT)
        grating.move_to([0.0, 3.5, 1.0])
        grating.set_pbr_material(
            GratingMaterial(spacing=900, orders=2, efficiency=0.7)
        )

        bubble = Sphere(radius=1.2, resolution=(48, 24), color="#cfd8ff")
        bubble.move_to([2.8, 1.5, 0.1])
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
            *stripes,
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


class RayTracingShowcase(ThreeDScene):
    """Showcase of ray tracing features: shadows, reflections, and refractions."""

    def construct(self):
        self.add(SpaceSkybox(star_density=0.8, nebula_strength=0.8, twinkle=0.2))
        self.add_bloom(threshold=0.75, intensity=0.5, radius=4)
        self.add_post_processing_effect(RTDenoise(method="atrous"))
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
        prism.move_to([1.4, -2.4, -0.9])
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
                color = "#e4ded4" if (i + j) % 2 else "#4a4640"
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
            "#ffb347",
            metallic=0.0,
            roughness=0.4,
            base_color="#2a0f06",
            emission="#ffb347",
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
