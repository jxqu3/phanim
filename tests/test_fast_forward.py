"""A reload may take plays from the last run, but nobody must be able to tell.

``tests/tools/check_fast_forward.py`` does the same with edits of all example scenes.
"""

import gc
import textwrap
import unittest
import weakref
from unittest.mock import patch

from phanimlib.config import manim_config
from phanimlib.scene import fast_forward
from phanimlib.scene.code_changes import find_changes
from tests.parity import (
    frame_differences, load_scene, packed_frames, record_code, record_with_truth, reload_code,
    shared_renderer,
)

HEADER = "from phanimlib import *\nimport random\n"


def scene_code(construct, top="", members=""):
    return (
        HEADER + textwrap.dedent(top)
        + "\nclass Example(Scene):\n"
        + textwrap.indent(textwrap.dedent(members), " " * 4)
        + "\n    def construct(self):\n"
        + textwrap.indent(textwrap.dedent(construct), " " * 8)
    )


class CodeChangesTests(unittest.TestCase):
    CONSTRUCT = textwrap.dedent("""
        dot = Dot()
        self.wait(first())
        self.part()
        self.wait(LENGTH)
        self.wait(2)
    """)
    TOP = "LENGTH = 1\ndef first():\n    return 1\ndef inner():\n    return 1\n"
    MEMBERS = "color = RED\ndef part(self):\n    self.wait(inner())\n"

    def first_affected(self, construct=CONSTRUCT, top=TOP, members=MEMBERS, before=None):
        old = before or scene_code(self.CONSTRUCT, self.TOP, self.MEMBERS)
        new = scene_code(construct, top, members)
        changes = find_changes(load_scene(new, "Example"), {"scene.py": old}, {"scene.py": new})
        return changes.first_affected if changes.statements else changes.reason

    def test_statements(self):
        self.assertEqual(self.first_affected(), 5)
        self.assertEqual(self.first_affected(self.CONSTRUCT + "self.wait(3)\n"), 5)
        self.assertEqual(self.first_affected(self.CONSTRUCT.replace("self.wait(2)", "")), 4)
        self.assertEqual(self.first_affected(self.CONSTRUCT.replace("(2)", "(3)")), 4)
        self.assertEqual(self.first_affected(self.CONSTRUCT.replace("Dot()", "Dot(ORIGIN)")), 0)

    def test_definitions_reach_the_statements_which_use_them(self):
        for old, new, expected in (
            ("LENGTH = 1", "LENGTH = 2", 3),
            ("def first():\n    return 1", "def first():\n    return 2", 1),
            ("def inner():\n    return 1", "def inner():\n    return 2", 2),
            ("LENGTH = 1", "LENGTH = 1\nUNUSED = 3", 5),
            ("LENGTH = 1", "LENGTH = 1\ndef Dot():\n    return Square()", 0),
        ):
            with self.subTest(new):
                self.assertEqual(self.first_affected(top=self.TOP.replace(old, new)), expected)
        self.assertEqual(self.first_affected(members=self.MEMBERS.replace("inner()", "3")), 2)

    def test_a_name_which_becomes_local(self):
        construct = self.CONSTRUCT + "LENGTH = 3\n"
        self.assertEqual(self.first_affected(construct), 3)

    def test_what_runs_in_full(self):
        for name, change in {
            "attribute": {"members": self.MEMBERS.replace("RED", "BLUE")},
            "hook": {"members": self.MEMBERS + "def setup(self):\n    pass\n"},
            "module level": {"top": self.TOP + "print()\n"},
            "star import": {"top": self.TOP + "from math import *\n"},
        }.items():
            with self.subTest(name):
                self.assertIsInstance(self.first_affected(**change), str)

    def test_computed_names_are_in_doubt_once_another_name_changed(self):
        construct = self.CONSTRUCT.replace("self.part()", "getattr(self, 'pa' + 'rt')()")
        before = scene_code(construct, self.TOP, self.MEMBERS)
        self.assertEqual(self.first_affected(construct + "self.wait()\n", before=before), 5)
        top = self.TOP.replace("LENGTH = 1", "LENGTH = 2")
        self.assertEqual(self.first_affected(construct, top=top, before=before), 2)


class FastForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def setUp(self):
        fast_forward._needs_every_frame.clear()

    def check(self, construct, reused, edit="\nself.wait(0.4)\n", restarts=0, **parts):
        """Reload after an edit, and compare every frame with a run in full."""
        construct = textwrap.dedent(construct)
        new = scene_code(construct + edit, **parts)
        old, _ = record_code(scene_code(construct, **parts), "Example")
        _, truth = record_with_truth(load_scene(new, "Example"))
        scene = reload_code(old, new, "Example")
        self.assertEqual(scene.used.num_jumped, reused)
        self.assertEqual(scene.used.restarts, restarts)
        self.assertEqual(frame_differences(scene, truth, 1e-5), {})
        return old, scene

    def test_animations_and_waits(self):
        self.check("""
            square, text = Square(), Text("abc")
            self.play(ShowCreation(square))
            self.wait(0.5)
            self.play(square.animate.shift(RIGHT), FadeIn(text))
            self.play(ReplacementTransform(square, Circle()), FadeOut(text))
            self.play(FadeIn(Dot()), self.frame.animate.shift(UP))
        """, reused=5)

    def test_updaters_without_dt(self):
        construct = """
            dot, number = Dot(), DecimalNumber(0)
            number.add_updater(lambda mob: mob.set_value(40 * dot.get_x()))
            follower = always_redraw(lambda: Line(ORIGIN, dot.get_center()))
            self.add(dot, number, follower)
            self.play(dot.animate.shift(3 * RIGHT))
            self.wait(0.5)
        """
        self.check(construct, reused=2)
        with patch.object(manim_config.timeline, "fast_forward", "no_updaters"):
            self.check(construct, reused=0)

    def test_packed_frames(self):
        construct = """
            dots, number = VGroup(Dot(), Dot(), Dot()).arrange(RIGHT), DecimalNumber(0)
            number.add_updater(lambda mob: mob.set_value(40 * dots.get_y()))
            self.add(Square(), dots, number)
            self.play(dots.animate.shift(3 * UP), run_time=2)
            self.play(ShowCreation(Circle()), run_time=2)
        """
        with packed_frames():
            old, scene = self.check(construct, reused=2)
            packed = [frame.state for frame in scene.timeline.frames if frame.state._chunk]
            self.assertGreater(len(packed), 20)
            # The chunks of the new scene do not lead back to the old one
            gone = weakref.ref(old)
            del old
            gc.collect()
            self.assertIsNone(gone())

    def test_what_needs_every_frame(self):
        for name, construct in {
            "dt": """
                dot = Dot().add_updater(lambda mob, dt: mob.shift(dt * RIGHT))
                self.add(dot)
                self.wait(0.5)
            """,
            "succession": """
                dot = Dot()
                self.play(Succession(dot.animate.shift(UP), dot.animate.shift(RIGHT)))
            """,
            "background": """
                self.play_bg(Dot().animate.shift(UP), run_time=2)
                self.wait(0.5)
            """,
            "random": """
                dot = Dot().add_updater(lambda mob: mob.set_x(random.random()))
                self.add(dot)
                self.wait(0.5)
            """,
        }.items():
            with self.subTest(name):
                self.check(construct, reused=0)

    def test_own_animations(self):
        top = """
            class Steps(Animation):
                {flag}
                def interpolate_mobject(self, alpha):
                    self.mobject.set_x(alpha)
        """
        construct = "self.play(Steps(Dot()))"
        self.check(construct, reused=0, top=top.format(flag="pass"))
        self.check(construct, reused=1, top=top.format(flag="needs_every_frame = False"))

    def test_another_end_starts_the_build_again(self):
        construct = """
            dot = Dot().add_updater(lambda mob: mob.shift(0.1 * RIGHT))
            self.wait(0.5)
            self.add(dot)
            self.wait(0.5)
            dot.clear_updaters()
            self.wait(0.6)
        """
        self.check(construct, reused=2, restarts=1)
        # Known from now on
        self.check(construct, reused=2)

    def test_a_mobject_from_within_a_play(self):
        # Whether something still holds it must not matter
        construct = """
            self.made, group = [], VGroup(Dot(), Dot())
            def renew(mob):
                self.made.append(Dot().set_x(self.time))
                mob.set_submobjects([mob[0], self.made[-1]])
            group.add_updater(renew)
            self.add(group)
            self.wait(1)
            group.clear_updaters()
        """
        self.check(construct, reused=1)

    def test_what_an_updater_leaves_behind(self):
        for name, update in {
            "a variable": "self.made.append(Dot().set_x(len(self.made)))",
            "a mobject from within the play": (
                "mob.set_submobjects("
                "[mob[0], *([self.made[0]] if 0.3 < self.time < 0.6 else [])])"
            ),
        }.items():
            with self.subTest(name):
                fast_forward._needs_every_frame.clear()
                self.check(f"""
                    self.made, group = [Dot().set_x(3)], VGroup(Dot())
                    group.add_updater(lambda mob: {update})
                    self.add(group)
                    self.wait(1)
                    group.clear_updaters()
                    group.add(self.made[-1])
                    self.wait(0.5)
                    self.wait(0.6)
                """, reused=2, restarts=1)

    def test_an_error_on_the_way_starts_the_build_again(self):
        with patch.object(fast_forward.FastForward, "_take_frames", side_effect=ValueError):
            self.check("self.wait(0.5)", reused=0, restarts=1)

    def test_zones_lights_and_effects(self):
        self.check("""
            bloom = self.add_bloom()
            zone = self.add_zone("one", move_camera=False)
            zone.add(Square())
            light = self.camera.light_source
            self.go_to_zone("one", run_time=0.5)
            self.play(light.animate.shift(RIGHT))
            matrix = Matrix([[1, 2], [3, 4]])
            self.play(FadeIn(matrix))
        """, reused=3)

    def test_the_new_scene_is_the_one_restored(self):
        old, scene = self.check("""
            self.square = Square()
            self.add(self.square)
            self.play(self.square.animate.shift(2 * RIGHT), rate_func=linear)
        """, reused=1)
        scene.timeline.seek_frame(5)
        self.assertAlmostEqual(scene.square.get_x(), 1, places=5)
        self.assertAlmostEqual(old.square.get_x(), 2, places=5)
        # Also from a frame which was taken over once already
        code = scene_code("""
            self.square = Square()
            self.add(self.square)
            self.play(self.square.animate.shift(2 * RIGHT), rate_func=linear)
        """)
        scene.timeline.seek_to_end()
        third = reload_code(scene, code, "Example")
        self.assertEqual(third.used.num_jumped, 1)
        third.timeline.seek_frame(5)
        self.assertAlmostEqual(third.square.get_x(), 1, places=5)

    def test_the_old_scene_is_let_go_of(self):
        old, scene = self.check("""
            dot = Dot().add_updater(lambda mob: mob.set_y(self.time))
            line = always_redraw(lambda: Line(ORIGIN, dot.get_center()))
            self.add(dot, line)
            self.wait(0.5)
        """, reused=1)
        gone = weakref.ref(old)
        del old
        gc.collect()
        self.assertIsNone(gone())
        scene.timeline.seek_frame(3)


if __name__ == "__main__":
    unittest.main()
