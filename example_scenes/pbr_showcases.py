"""Larger demo scenes for the PBR renderer without ray tracing."""

import numpy as np

from phanimlib import *

# Linear light of the smog in a direction, shared by the sky and by everything that fades
# into it, so that far buildings dissolve without an edge. Below the horizon it is mirrored,
# which is what the wet road shows.
SMOG_WGSL = """
    let smog_up = abs(smog_ray.z);
    let smog_ahead = pow(max(smog_ray.y, 0.0), 6.0);
    var smog = mix(vec3f(0.075, 0.012, 0.085), vec3f(0.003, 0.007, 0.022),
        smoothstep(0.0, 0.65, smog_up));
    smog += vec3f(0.30, 0.035, 0.16) * smog_ahead * exp(-smog_up * 5.0);
    smog += vec3f(0.0, 0.05, 0.075) * exp(-smog_up * 9.0);
"""

SKY_WGSL = (
    "fn procedural_skybox_color(direction: vec3f, time: f32, params: vec4f) -> vec4f {\n"
    "    let smog_ray = normalize(direction);\n"
    + SMOG_WGSL
    + "    return vec4f(smog, 1.0);\n}"
)

# style_params.x is how much smog there is per unit of distance, from a few units away
HAZE_WGSL = (
    "{\n"
    "    let smog_way = point - frame.camera_position;\n"
    "    let smog_ray = normalize(smog_way);\n"
    + SMOG_WGSL
    + """
    let smog_share = 1.0 - exp(-max(length(smog_way) - 7.0, 0.0) * mob.style_params.x);
    color = vec4f(mix(color.rgb, smog, smog_share), color.a);
}
"""
)

# Lets the mirrored city below the road show through its puddles, more so at a flat angle.
# style_params.y is how wet the road is.
WET_ROAD_WGSL = """
{
    let place = point.xy;
    let warped = place + 0.6 * vec2f(sin(place.y * 0.9 + 1.3), sin(place.x * 1.1));
    let pools = sin(warped.x * 0.83 + 0.4) * sin(warped.y * 0.47 + 1.1)
        + 0.5 * sin(warped.x * 1.9 - warped.y * 0.8)
        + 0.25 * sin(warped.x * 3.7 + warped.y * 2.9);
    let puddle = smoothstep(-0.15, 0.35, pools);

    // Rings of rain drops, one per cell of a grid at a time of its own
    let cell = floor(place * 1.6);
    let chance = fract(sin(dot(cell, vec2f(12.9898, 78.233))) * 43758.5453);
    let age = fract(frame.time * 0.9 + chance);
    let middle = 0.3 + 0.4 * vec2f(fract(chance * 17.0), fract(chance * 91.0));
    let away = distance(fract(place * 1.6), middle) - age * 0.28;
    let ring = exp(-away * away * 1800.0) * (1.0 - age) * puddle;

    let view = normalize(frame.camera_position - point);
    let grazing = pow(1.0 - clamp(view.z, 0.0, 1.0), 3.0);
    let mirror = mob.style_params.y * mix(0.12, 1.0, puddle) * mix(0.25, 0.95, grazing);
    color = vec4f(color.rgb + vec3f(0.10, 0.16, 0.22) * ring, 1.0 - clamp(mirror, 0.0, 0.92));
}
"""

# Paper around a lamp: brightest in the middle, with ribs
LANTERN_WGSL = """
{
    let facing = abs(dot(normal, normalize(frame.camera_position - point)));
    let rib = 0.72 + 0.28 * smoothstep(0.0, 0.5, abs(sin(point.z * 42.0)));
    let glow = pow(facing, 1.6) * rib;
    color = vec4f(color.rgb * (0.12 + glow) + vec3f(0.5, 0.22, 0.03) * pow(glow, 5.0), color.a);
}
"""

# Drops right in front of the camera would be wide bars
RAIN_WGSL = """
color.a *= smoothstep(1.5, 9.0, distance(point, frame.camera_position));
"""

# Colors of the neon tubes, nearly pure, since the tone curve pales bright mixed ones
NEON_PINK = "#ff0552"
NEON_CYAN = "#00bfff"
NEON_VIOLET = "#5908ff"
NEON_AMBER = "#ff5405"
NEON_ACID = "#40ff14"

# The first of these which is installed
SIGN_FONT = """#set text(weight: "bold", font: (
    "Yu Gothic", "Hiragino Sans", "Noto Sans CJK JP", "Microsoft YaHei"
))"""

ROAD_HALF_WIDTH = 4.2
FACADE = 6.0


class Boxes(Surface):
    """Many boxes as one surface, which draws a whole district at the cost of one object.

    ``boxes`` holds (center, size) or (center, size, color) for each.
    """

    verts_per_record = 1

    def __init__(self, boxes, color=GREY, **kwargs):
        self.boxes = list(boxes)
        super().__init__(
            color=color, resolution=(0, 0), closed_axes=(False, False), **kwargs
        )
        if self.boxes and len(self.boxes[0]) > 2:
            colors = np.array([color_to_rgb(box[2]) for box in self.boxes])
            self.data["rgba"][:, :3] = np.repeat(colors, 36, axis=0)

    def init_points(self):
        cube = Cube(side_length=1).get_points()
        centers = np.array([box[0] for box in self.boxes], dtype=float)
        sizes = np.array([box[1] for box in self.boxes], dtype=float)
        points = centers[:, np.newaxis] + cube[np.newaxis] * sizes[:, np.newaxis]
        self.set_points(points.reshape(-1, 3))


def _neon(color, strength):
    return PBRMaterial(
        roughness=0.5, base_color=BLACK, emission=color, emission_strength=strength
    )


def _mirrored(mob):
    """What the wet road shows of a mobject."""
    image = mob.copy()
    image.stretch(-1, 2, about_point=ORIGIN)
    # Shadows of the real one already fall where they should
    image.set_pbr(cast_shadows=False)
    return image


class CyberpunkStreet(ThreeDScene):
    """A neon street in the rain, lit almost only by its own signs through bounced light.

    Nothing here is ray traced. The road is see-through where it is wet, and what it
    reflects is a second, upside down city below it."""

    pbr_quality = "high"

    def construct(self):
        self.random = np.random.default_rng(2077)
        self.haze = ShaderStyle(HAZE_WGSL, params=(0.013, 0, 0, 0))

        self.add(ProceduralSkybox(SKY_WGSL, light_strength=1.4))
        self.camera.set_pbr_quality(self.pbr_quality, gi_intensity=2.2)
        self.camera.set_tone_mapping("agx_punchy")
        self.camera.set_exposure(1.5)
        self.camera.set_lighting(
            ambient_intensity=0.0,
            key=Light([-14, 8, 34], color="#6f8cff", intensity=0.6, radius=1.5),
            fill=Light([3, 15, 14], color="#58d6ff", intensity=2.6, radius=1.0),
            rim=Light([-7, 47, 17], color="#ff2d86", intensity=2.6, radius=1.5),
        )
        self.add_bloom(threshold=0.8, intensity=1.0, radius=8)

        still = [
            *self.make_city(), *self.make_signs(), *self.make_walkers(),
        ]
        idol, ring = self.make_idol()
        traffic = self.make_traffic()
        moving = [idol, ring, *(car for car, _ in traffic)]
        for mob in (*still, *moving):
            self.haze.apply(mob)
        # A mobject holds one fragment style, so these bring the haze in their own
        still.extend(self.make_lanterns())

        # Pairs of a moving object and its image, to be moved together
        images = [_mirrored(mob) for mob in moving]
        road = self.make_road()
        # What shows through the road has to be drawn before it
        self.add(PBRGroup(
            *(_mirrored(mob) for mob in still),
            *images,
            road,
            *still,
            *moving,
            ray_tracing="off",
            default_material=PBRMaterial(roughness=0.8, specular=0.4),
        ))
        self.add(self.make_rain())

        idol_image, ring_image, *car_images = images
        for mob, turn in ((idol, 1), (idol_image, 1), (ring, -3), (ring_image, -3)):
            mob.add_updater(lambda m, dt, turn=turn: m.rotate(turn * 8 * DEG * dt, axis=OUT))
        for (car, speed), image in zip(traffic, car_images):
            for mob in (car, image):
                mob.add_updater(lambda m, dt, speed=speed: self.drive(m, speed * dt))

        self.shot(0.0, eye=[2.3, -7.0, 0.75], target=[-0.6, 8.0, 3.0])
        self.shot(5.0, eye=[-1.6, 3.0, 1.5], target=[0.6, 22.0, 5.4])
        self.shot(10.0, eye=[0.4, 14.0, 4.2], target=[0.0, 34.0, 8.4])
        self.wait(10)

    def shot(self, time, eye, target):
        """A camera keyframe given by where the camera is and what it looks at."""
        eye, target = np.array(eye, dtype=float), np.array(target, dtype=float)
        back = normalize(eye - target)
        self.camera_keyframe(
            time,
            theta=np.arctan2(back[1], back[0]) / DEG + 90,
            phi=np.arccos(back[2]) / DEG,
            center=eye - back * self.frame.get_focal_distance(),
        )

    @staticmethod
    def drive(car, distance):
        """Move along the street, and come back at its other end."""
        car.shift(distance * UP)
        y = car.get_y()
        if y > 85:
            car.shift(97 * DOWN)
        elif y < -12:
            car.shift(97 * UP)

    def make_road(self):
        road = Square3D(side_length=1, resolution=(2, 2), color="#15161c")
        road.set_width(40, stretch=True)
        road.set_height(130, stretch=True)
        road.move_to([0, 45, 0])
        # Anything below 1 makes it see-through, how much is up to the style
        road.set_opacity(0.99)
        road.set_pbr_material(PBRMaterial(roughness=0.3, specular=0.6))
        ShaderStyle(WET_ROAD_WGSL + HAZE_WGSL, params=(0.013, 0.95, 0, 0)).apply(road)
        return road

    def make_city(self):
        random = self.random
        walls, glass, metal = [], [], []
        # Those of a room with the lamp on, and of one with only a screen or a door open
        lit = {
            (color, strength): []
            for color in ("#ffa14d", "#3fc4ff", "#ff3d94") for strength in (1.3, 0.3)
        }
        shops = {"#ffc48a": [], "#7fdcff": [], "#ff7ab8": []}
        for side in (-1, 1):
            y = -10.0
            while y < 78:
                length = random.uniform(5.5, 9.5)
                depth = random.uniform(6, 9)
                height = random.uniform(11, 21) + 0.22 * max(y, 0)
                # Every building stands back a little differently
                face = FACADE + random.choice([0, 0, 0.5, 1.0])
                middle = y + length / 2
                tint = random.choice(["#3b3f4c", "#4a434d", "#2f3a45", "#50484a"])
                x = side * (face + depth / 2)
                walls.append(([x, middle, height / 2], [depth, length - 0.25, height], tint))
                # A narrower crown, ledges between the floors and pillars
                crown = random.uniform(2, 6)
                walls.append((
                    [x + side, middle, height + crown / 2],
                    [depth * 0.6, length * 0.6, crown], tint,
                ))
                metal.append((
                    [x, middle, height + crown + 1.5], [0.08, 0.08, 3.0], "#8b93a0"
                ))
                floor = 1.45
                for z in np.arange(3.4, height, 2 * floor):
                    walls.append((
                        [side * (face - 0.08), middle, z], [0.36, length - 0.25, 0.16], tint
                    ))
                for end in (y + 0.3, y + length - 0.3):
                    walls.append((
                        [side * (face - 0.05), end, height / 2], [0.4, 0.35, height], tint
                    ))
                self.add_windows(glass, lit, side, face, y, length, height, floor)
                self.add_front_windows(glass, lit, side, face, depth, y, height, floor)
                # Air conditioners, pipes and shop awnings
                for _ in range(random.integers(3, 7)):
                    metal.append((
                        [side * (face - 0.3), random.uniform(y + 1, y + length - 1),
                         random.uniform(3.8, 10)],
                        [0.55, 0.85, 0.6], "#7c828c",
                    ))
                metal.append((
                    [side * (face - 0.15), y + 0.75, height / 2], [0.14, 0.14, height],
                    "#7a6a5c",
                ))
                metal.append((
                    [side * (face - 0.6), middle, 2.75], [1.3, length * 0.7, 0.1], "#59606c"
                ))
                # Shop windows with their frames, and now and then a shutter
                for place in np.arange(y + 1.3, y + length - 1.0, 1.7):
                    if random.random() < 0.3:
                        metal.append(([side * face, place, 1.3], [0.12, 1.5, 2.2], "#6b7280"))
                        continue
                    kind = random.choice(list(shops), p=[0.5, 0.3, 0.2])
                    shops[kind].append(([side * face, place, 1.35], [0.1, 1.45, 1.9]))
                    for dy, dz, size in (
                        (0, 0, [0.12, 0.05, 1.9]), (0, 0.45, [0.12, 1.45, 0.05]),
                        (0, -0.75, [0.3, 1.45, 0.4]),
                    ):
                        walls.append((
                            [side * (face - 0.03), place + dy, 1.35 + dz], size, "#15161c"
                        ))
                y += length

        # Pavements with their curbs, and towers where the street ends
        for side in (-1, 1):
            walls.append((
                [side * (ROAD_HALF_WIDTH + 5), 45, 0.09], [10, 130, 0.18], "#30323a"
            ))
        for x, y, width, height in (
            (-15, 88, 13, 58), (0, 104, 12, 80), (14, 92, 12, 48), (-30, 96, 13, 70),
            (31, 100, 14, 74),
        ):
            walls.append(([x, y, height / 2], [width, 10, height], "#2d3340"))
            for z in np.arange(4, height, 1.6):
                for dx in np.arange(-width / 2 + 0.8, width / 2, 1.3):
                    if random.random() < 0.3:
                        self.pick_light(lit).append(([x + dx, y - 5.03, z], [0.8, 0.06, 0.8]))

        parts = [Boxes(walls), Boxes(glass, color="#0b1118"), Boxes(metal)]
        parts[0].set_pbr_material(PBRMaterial(roughness=0.75, specular=0.4))
        parts[1].set_pbr_material(PBRMaterial(roughness=0.15, specular=0.9))
        parts[2].set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.38))
        lamps = [*lit.items(), *(((color, 0.55), boxes) for color, boxes in shops.items())]
        for (color, strength), boxes in lamps:
            windows = Boxes(boxes)
            windows.set_pbr_material(_neon(color, strength))
            parts.append(windows)
        return parts

    def add_windows(self, glass, lit, side, face, start, length, height, floor):
        """The windows toward the street, of which some are lit."""
        count = int((length - 1.6) / 1.05)
        first = start + length / 2 - (count - 1) * 1.05 / 2
        for z in np.arange(4.1, height - 0.8, floor):
            for index in range(count):
                box = ([side * face, first + index * 1.05, z], [0.08, 0.78, 0.9])
                self.add_window(box, glass, lit, 0.24)

    def add_front_windows(self, glass, lit, side, face, depth, start, height, floor):
        """The windows of the wall that looks back down the street."""
        for z in np.arange(4.1, height - 0.8, floor):
            for x in np.arange(face + 0.9, face + depth - 0.5, 1.05):
                box = ([side * x, start + 0.12, z], [0.78, 0.08, 0.9])
                self.add_window(box, glass, lit, 0.2)

    def add_window(self, box, glass, lit, share):
        if self.random.random() > share:
            glass.append(box)
        else:
            self.pick_light(lit).append(box)

    def pick_light(self, lit):
        kinds = list(lit)
        return lit[kinds[self.random.choice(len(kinds), p=[0.2, 0.35, 0.11, 0.2, 0.05, 0.09])]]

    def make_signs(self):
        """Blade signs across the pavement, and tubes along the buildings."""
        tubes = {color: [] for color in (NEON_PINK, NEON_CYAN, NEON_VIOLET, NEON_AMBER, NEON_ACID)}
        boards, texts = [], []

        def blade(side, y, bottom, text, color, size=1.5):
            """A sign with one letter above the other, facing down the street."""
            letters = VGroup(*(Typst(letter, typst_preamble=SIGN_FONT) for letter in text))
            for index, letter in enumerate(letters):
                letter.scale(1.5 * size).move_to(index * size * 0.85 * DOWN)
                if text[index] == "ー":
                    # This one stands upright in vertical text
                    letter.rotate(PI / 2)
            height = len(text) * size * 0.85 + 0.35
            center = np.array([side * (FACADE - 0.35 - size / 2), y, bottom + height / 2])
            letters.move_to(ORIGIN).rotate(PI / 2, axis=RIGHT).move_to(center + 0.16 * DOWN)
            letters.set_fill(rgb_to_color(3.2 * color_to_rgb(color) + 0.35), 1)
            letters.set_stroke(width=0)
            letters.apply_depth_test()
            texts.append(letters)
            boards.append((center, [size, 0.2, height], "#10111a"))
            for dx in (-1, 1):
                tubes[color].append((
                    center + [dx * size / 2, -0.1, 0], [0.07, 0.07, height + 0.07]
                ))
            for dz in (-1, 1):
                tubes[color].append((
                    center + [0, -0.1, dz * height / 2], [size + 0.07, 0.07, 0.07]
                ))
                # The arms which hold it
                boards.append((
                    center + [side * (size / 2 + 0.3), 0, dz * height * 0.35],
                    [0.8, 0.07, 0.07], "#606873",
                ))

        blade(-1, 5.5, 3.4, "ラーメン", NEON_PINK)
        blade(1, 8.5, 4.2, "電脳街", NEON_CYAN, 1.8)
        blade(-1, 13.5, 5.6, "HOTEL", NEON_AMBER, 1.4)
        blade(1, 16.5, 3.4, "薬局", NEON_ACID, 1.5)
        blade(-1, 21.5, 4.0, "未来", NEON_CYAN, 2.0)
        blade(1, 25.0, 5.4, "PHANIM", NEON_PINK, 1.6)
        blade(-1, 30.0, 6.0, "酒場", NEON_VIOLET, 1.9)
        blade(1, 36.0, 4.4, "カラオケ", NEON_AMBER, 1.6)
        blade(-1, 42.0, 5.0, "ネオン", NEON_PINK, 1.9)
        blade(1, 48.0, 5.0, "夜市", NEON_CYAN, 2.2)

        # Shop fronts: a tube below each awning, and lines up a few of the walls
        colors = list(tubes)
        for side in (-1, 1):
            for index, y in enumerate(np.arange(-6, 60, 6.5)):
                color = colors[(index * 2 + (side > 0)) % len(colors)]
                tubes[color].append((
                    [side * (FACADE - 0.62), y, 2.55], [0.07, 3.6, 0.07]
                ))
        for side, y, bottom, top, color in (
            (1, 2.0, 3.0, 13.0, NEON_VIOLET), (-1, 10.0, 3.0, 15.0, NEON_CYAN),
            (1, 21.0, 4.0, 18.0, NEON_PINK), (-1, 26.0, 4.0, 20.0, NEON_PINK),
            (1, 32.0, 4.0, 20.0, NEON_CYAN),
        ):
            tubes[color].append((
                [side * (FACADE - 0.25), y, (bottom + top) / 2], [0.08, 0.08, top - bottom]
            ))
        # The edges of the pavements
        for side, color in ((-1, NEON_CYAN), (1, NEON_PINK)):
            tubes[color].append((
                [side * (ROAD_HALF_WIDTH - 0.01), 40, 0.13], [0.05, 110, 0.04]
            ))

        frame = Boxes(boards)
        frame.set_pbr_material(PBRMaterial(roughness=0.35))
        parts = [frame]
        for color, boxes in tubes.items():
            tube = Boxes(boxes)
            tube.set_pbr_material(_neon(color, 5.0))
            parts.append(tube)
        return [*parts, *texts]

    def make_lanterns(self):
        """Paper lanterns on cables from one side of the street to the other."""
        parts = []
        paper = ShaderStyle(LANTERN_WGSL + HAZE_WGSL, params=self.haze.get_params())
        for y, height, sag in ((-1.0, 6.2, 0.8), (5.5, 7.4, 1.1), (12.0, 9.6, 1.0)):
            def hang(point):
                return point + sag * (1 - (point[0] / FACADE) ** 2) * IN

            cable = Line3D(
                [-FACADE, y, height], [FACADE, y + 1.2, height],
                width=0.045, resolution=(7, 41), color="#15161a",
            )
            cable.apply_function(hang)
            self.haze.apply(cable)
            parts.append(cable)
            for x in np.linspace(-3.6, 3.6, 5):
                lantern = Sphere(radius=0.27, resolution=(24, 13))
                lantern.stretch(1.25, 2)
                lantern.move_to(hang(np.array([x, y + 0.6 + 0.1 * x, height - 0.36])))
                lantern.set_pbr_material(_neon("#ff3a08", 2.6))
                paper.apply(lantern)
                parts.append(lantern)
        return parts

    def make_walkers(self):
        """People with umbrellas on the pavements, which give the street its scale."""
        parts = []
        for x, y, color in (
            (-4.8, 1.5, "#d01048"), (4.9, 4.5, "#e8edf5"), (5.2, 5.3, "#14161c"),
            (-5.0, 9.5, "#1a9fd0"), (4.8, 13.0, "#ffb400"), (-4.9, 17.5, "#14161c"),
            (-1.2, 20.0, "#d01048"), (5.0, 22.0, "#7a1cff"), (0.9, 26.0, "#e8edf5"),
        ):
            coat = Cone(resolution=(17, 2), color="#2a2d38")
            coat.stretch(0.3, 0).stretch(0.26, 1).stretch(0.72, 2)
            head = Sphere(radius=0.13, resolution=(17, 9), color="#a37f6b")
            umbrella = Cone(resolution=(13, 2), color=color)
            umbrella.stretch(0.62, 0).stretch(0.62, 1).stretch(0.18, 2)
            ground = 0.18 if abs(x) > ROAD_HALF_WIDTH else 0.0
            for part, z in ((coat, 0.75), (head, 1.42), (umbrella, 1.75)):
                part.move_to([x, y, ground + z])
            umbrella.set_pbr_material(PBRMaterial(roughness=0.25, specular=0.7))
            parts.extend((coat, head, umbrella))
        return parts

    def make_idol(self):
        """The battered helmet as a monument above the end of the street, in a neon halo."""
        helmet = GLTFModel("tests/assets/DamagedHelmet.glb", height=6.4)
        # Turns toward the camera by the end of the scene
        helmet.rotate(-70 * DEG, axis=OUT).move_to([0, 36, 9.2])
        ring = Group()
        for radius, tilt, color in ((5.0, 12, NEON_PINK), (5.5, -9, NEON_CYAN)):
            halo = Torus(r1=radius, r2=0.06, resolution=(121, 9))
            halo.rotate(tilt * DEG, axis=RIGHT).move_to([0, 36, 9.2])
            halo.set_pbr_material(_neon(color, 5.0))
            ring.add(halo)
        return helmet, ring

    def make_traffic(self):
        """Hover cars in two lanes above the street, each with its speed."""
        traffic = []
        for x, y, z, speed, paint in (
            (-1.9, 14, 3.9, -7.0, "#c0143c"),
            (1.9, -9, 3.3, 9.0, "#d8dee8"),
            (-2.4, 38, 5.6, -6.0, "#2468ff"),
            (2.4, 8, 6.9, 7.5, "#ffb400"),
            (-2.0, 62, 4.3, -7.5, "#7d8794"),
            (2.0, 30, 4.6, 8.0, "#7a1cff"),
        ):
            car = self.make_car(paint)
            if speed < 0:
                car.rotate(PI, axis=OUT, about_point=ORIGIN)
            car.shift([x, y, z])
            traffic.append((car, speed))
        return traffic

    def make_car(self, paint):
        """A car around the origin that heads for +y."""
        body = Boxes([
            ([0, 0, 0], [1.5, 3.4, 0.38]),
            ([0, 1.75, -0.05], [1.25, 0.35, 0.24]),
            ([0, -0.25, 0.32], [1.3, 2.1, 0.3]),
            ([0.82, -1.2, -0.02], [0.3, 0.95, 0.42]),
            ([-0.82, -1.2, -0.02], [0.3, 0.95, 0.42]),
            ([0.8, 1.1, -0.04], [0.26, 0.8, 0.36]),
            ([-0.8, 1.1, -0.04], [0.26, 0.8, 0.36]),
            ([0, -1.6, 0.52], [1.7, 0.28, 0.05]),
        ])
        body.set_pbr_material(PBRMaterial(metallic=0.85, roughness=0.22, base_color=paint))
        cabin = Boxes([([0, -0.2, 0.56], [1.1, 1.45, 0.26])])
        cabin.set_pbr_material(
            PBRMaterial(roughness=0.05, specular=1.0, base_color="#05070b")
        )
        lights = []
        for color, strength, boxes in (
            ("#cfe6ff", 6.0, [([dx, 1.94, 0], [0.36, 0.04, 0.09]) for dx in (-0.45, 0.45)]),
            (rgb_to_color([1, 0.01, 0.03]), 7.0, [([0, -1.72, 0.08], [1.35, 0.04, 0.09])]),
            (NEON_CYAN, 4.0, [
                ([dx, dy, -0.27], [0.24, 0.6, 0.05])
                for dx in (-0.8, 0.8) for dy in (-1.2, 1.1)
            ]),
        ):
            light = Boxes(boxes)
            light.set_pbr_material(_neon(color, strength))
            lights.append(light)
        return Group(body, cabin, *lights)

    def make_rain(self, count=2600, height=14.0):
        """Streaks which fall by one height of the box they fill, over and over."""
        random = np.random.default_rng(7)
        places = random.uniform([-6, -6, 0], [6, 40, height], size=(count, 3))
        lengths = random.uniform(0.25, 0.6, count)
        # Twice, one above the other, so that there is no gap when it starts again
        boxes = [
            (place + level * height * OUT, [0.007, 0.007, length])
            for level in (0, 1)
            for place, length in zip(places, lengths)
        ]
        rain = Boxes(boxes, color="#9fc4e8", opacity=0.2, shading=(0, 0, 0))
        ShaderStyle(RAIN_WGSL).apply(rain)
        rain.set_pbr(cast_shadows=False)
        start = rain.get_center().copy()
        rain.add_updater(
            lambda m: m.move_to(start + (self.time * 13.0 % height) * IN), call=False
        )
        return rain
