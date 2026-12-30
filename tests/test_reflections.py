import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

TESTS = Path(__file__).parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity

from phanimlib import BLACK, GREEN, RED, WHITE, Camera, Light, Skybox, Sphere, Square, Square3D

DARK = Light([0, 0, 5], intensity=0.0)


def pbr(mob, **settings):
    return mob.set_pbr(**{"metallic": 0.0, "roughness": 1.0, "specular": 0.0, **settings})


def mirror(roughness=0.05):
    floor = Square3D(side_length=8, resolution=(2, 2), color=WHITE)
    return pbr(floor, metallic=1.0, roughness=roughness)


def wall(color, y, x=0.0, strength=0.4):
    """Glows, faces the camera from y and stands on the floor."""
    shape = Square3D(side_length=2, resolution=(2, 2), color=BLACK)
    shape.rotate(np.pi / 2, axis=[1, 0, 0]).move_to([x, y, 1])
    return pbr(shape, emission=color, emission_strength=strength)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class ReflectionTests(unittest.TestCase):
    """A mirror on the floor, seen at an angle of 45 degrees from -y."""

    SIZE = 160

    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(parity.shared_renderer())

    def camera(self, level="medium", samples=1, ambient=0.0, **settings):
        camera = Camera(resolution=(self.SIZE, self.SIZE), samples=samples)
        camera.set_lighting(
            ambient_intensity=ambient, ambient_color=WHITE, key=DARK, fill=DARK, rim=DARK,
        )
        camera.frame.set_shape(6, 6)
        camera.frame.reorient(0, 45)
        return camera.set_pbr_quality(level, **{"gi_bounds": ((0, 0, 0), 9.0), **settings})

    @staticmethod
    def picture(camera, *mobs):
        camera.capture(*mobs)
        return np.asarray(camera.get_image().convert("RGB"), dtype=float)

    @staticmethod
    def light(shown):
        shown = shown / 255
        return np.where(shown <= 0.04045, shown / 12.92, ((shown + 0.055) / 1.055) ** 2.4)

    def test_a_mirror_shows_what_stands_on_it(self):
        for level in ("medium", "high"):
            for samples in (1, 4):
                with self.subTest(level=level, samples=samples):
                    # Its lamp shines on the mirror either way, but only the reflection hides the gray
                    # surroundings behind it
                    with_it, without = (
                        self.picture(
                            self.camera(level, samples, reflections=on), mirror(), wall(RED, 1.0),
                        )[71, 80]
                        for on in (True, False)
                    )
                    self.assertGreater(with_it[0], 120)
                    self.assertLess(with_it[1], 0.4 * with_it[0])
                    self.assertGreater(without[1], 90)

    def test_outlines_are_as_blurred_as_the_surface_is_rough(self):
        def steepest(roughness):
            """The largest step between pixels across the side of a reflected wall, as a share
            of the whole way from the wall to what is next to it."""
            camera = self.camera(samples=4, gi=False)
            camera.frame.reorient(0, 65)
            shown = self.light(self.picture(camera, mirror(roughness), wall(RED, 1.0)))
            # Red has no green, and the gray surroundings do
            row = shown[95, 25:80, 1]
            return np.abs(np.diff(row)).max() / np.ptp(row)

        self.assertGreater(steepest(0.02), 0.5)
        self.assertLess(steepest(0.35), 0.25)

    def test_a_mirror_shows_what_the_picture_does_not(self):
        # The wall is above the picture and faces away from the camera. As a lamp it would be a highlight.
        ball = pbr(Sphere(radius=0.9, resolution=(48, 24), color=WHITE), metallic=1.0, roughness=0.3)
        ball.move_to([0, 0, 1])
        camera = self.camera()
        above = pbr(
            Square3D(side_length=3, resolution=(2, 2), color=GREEN).rotate(np.pi / 2, axis=[1, 0, 0])
        ).move_to([0, -2.9, 5])
        camera.set_lighting(key=Light([0, 2, 6], intensity=3.0, radius=0.0))
        shown = self.picture(camera, ball, above)
        greener = shown[30:88, 50:110, 1] - shown[30:88, 50:110, 0]
        self.assertGreater(greener.max(), 40)

    def test_a_closed_room_reflects_no_ambient_light(self):
        def shown(level, roughness, *walls):
            ball = pbr(Sphere(radius=0.7, color=WHITE), metallic=1.0, roughness=roughness)
            # Exactly the room, whose walls then lie on the sides
            camera = self.camera(level, ambient=1.0, gi_bounds=((0, 0, 0), 8.0))
            camera.frame.set_shape(1.2, 1.2)
            return self.light(self.picture(camera, ball, *walls)).mean()

        room = []
        for axis in range(3):
            for side in (-1, 1):
                shape = Square3D(side_length=8, resolution=(2, 2), color=BLACK)
                if axis < 2:
                    shape.rotate(np.pi / 2, axis=np.eye(3)[1 - axis])
                room.append(pbr(shape.shift(4 * side * np.eye(3)[axis])))
        for level in ("low", "medium", "high"):
            for roughness in (0.1, 0.5, 0.9):
                with self.subTest(level=level, roughness=roughness):
                    self.assertGreater(shown(level, roughness), 0.05)
                    self.assertLess(shown(level, roughness, *room), 0.03)

    def test_white_metals_next_to_each_other_vanish_under_an_even_sky(self):
        """Whatever they mirror of each other is as bright as the sky."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "even_sky.png"
            Image.new("RGB", (64, 32), (150, 150, 150)).save(path)
            for level in ("medium", "high"):
                with self.subTest(level=level):
                    balls = [
                        pbr(Sphere(radius=0.9, color=WHITE), metallic=1.0, roughness=0.2)
                        .move_to([x, 0, 0]) for x in (-1, 1)
                    ]
                    camera = self.camera(level)
                    shown = self.light(self.picture(camera, Skybox(str(path)), *balls))
                    shown = shown[..., 1] / shown[0, 0, 1]
                    # Of about 5600 pixels on the balls. Only those next to the gap may be darker.
                    self.assertLess((shown < 0.8).sum(), 110)
                    self.assertLess(shown.max(), 1.02)

    def test_flat_shapes_in_front_of_a_mirror_stay_as_they_are(self):
        for samples in (1, 4):
            for opacity in (1.0, 0.5):
                with self.subTest(samples=samples, opacity=opacity):
                    label = Square(
                        side_length=1.5, fill_color=BLACK, fill_opacity=opacity, stroke_width=0,
                    ).fix_in_frame()
                    pictures = [
                        self.picture(self.camera(samples=samples), mirror(), wall(RED, 1.0), *more)
                        for more in ((), (label,))
                    ]
                    middle = slice(self.SIZE // 2 - 10, self.SIZE // 2 + 10)
                    before, after = (picture[middle, middle, 0] for picture in pictures)
                    self.assertGreater(before.max(), 80)
                    if opacity == 1.0:
                        self.assertLess(after.max(), 2)
                    else:
                        self.assertLess(after.max(), 0.85 * before.max())

    def holes(self, *between):
        """The share of a red wall's reflection where the gray fallback shows, if these stand in
        front of the wall."""
        camera = self.camera(samples=4, gi=False)
        camera.frame.reorient(0, 65)
        wide = wall(RED, 2.0).stretch(3.0, 0).stretch(2.0, 2, about_edge=np.array([0, 0, -1]))
        shown = self.picture(camera, mirror(), wide, *between)
        return (shown[65:98, 50:110, 1] > 50).mean()

    def test_see_through_things_do_not_hide_what_is_behind_them(self):
        # Thin and upright, as rain is. Rays follow one for its whole length.
        drops = [
            pbr(Square3D(side_length=1, resolution=(2, 2), color=BLACK, opacity=0.05))
            .stretch(0.06, 0).stretch(3.0, 1).rotate(np.pi / 2, axis=[1, 0, 0])
            .move_to([x, 0.0, 1.6])
            for x in np.linspace(-1, 1, 9)
        ]
        self.assertLess(self.holes(), 0.01)
        self.assertLess(self.holes(*drops), 0.01)

    def test_what_is_hidden_behind_a_thing_leaves_no_hole(self):
        # Rays pass behind the bar and meet the wall where the bar hides it
        bar = pbr(Square3D(side_length=1, resolution=(2, 2), color=BLACK))
        bar.stretch(2.5, 0).stretch(0.4, 1).rotate(np.pi / 2, axis=[1, 0, 0])
        self.assertLess(self.holes(bar.move_to([0, 1.0, 1.4])), 0.02)

    def test_a_frame_with_a_moving_camera_is_the_same_alone(self):
        def scene():
            ball = pbr(Sphere(radius=0.6, color=WHITE), metallic=1.0, roughness=0.2)
            return mirror(), wall(RED, 1.0), ball.move_to([0.5, -0.5, 0.6])

        camera = self.camera(gi_bounds=None)
        for angle in np.linspace(0, 20, 5):
            camera.frame.reorient(angle, 50)
            last = self.picture(camera, *scene())
        alone = self.camera(gi_bounds=None)
        alone.frame = camera.frame.copy()
        np.testing.assert_array_equal(self.picture(alone, *scene()), last)

    def test_slowly_turning_changes_the_picture_little(self):
        """What a mirror shows must not jump between frames."""
        camera = self.camera(samples=4)
        frames = []
        for angle in np.linspace(0, 1.0, 9):
            camera.frame.reorient(angle, 60)
            frames.append(self.picture(camera, mirror(0.1), wall(RED, 1.0), wall(GREEN, 2.0, 1.5)))
        frames = np.array(frames)
        # Between its neighbors in time, but for a few pixels
        middle = 0.5 * (frames[2:] + frames[:-2])
        jumps = np.abs(frames[1:-1] - middle).max(-1)
        self.assertLess((jumps > 40).mean(), 0.005)


if __name__ == "__main__":
    unittest.main()
