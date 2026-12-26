"""The timeline has to show the same scene as the video, frame for frame.

Every scene here is run once while the state of each video frame is copied, see
``parity.record_with_truth``. Seeking to a frame must then give that state back.
"""

import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from phanimlib.config import manim_config
from phanimlib.constants import BLUE, ORANGE, RED, RIGHT, UP
from phanimlib.mobject.changing import TracedPath
from phanimlib.mobject.geometry import Dot, Square
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.value_tracker import ValueTracker
from phanimlib.scene.scene import EndScene, Scene
from phanimlib.utils.rate_functions import linear
from tests.parity import record_with_truth, scene_differences, scene_state, shared_renderer


class PythonStateScene(Scene):
    """An updater which reads a Python value that changes from play to play."""

    def construct(self):
        self.x = 0.0
        dot = Dot().add_updater(lambda mob: mob.move_to([self.x, 0, 0]))
        self.add(dot)
        for x in (1.0, 2.0, 3.0):
            self.x = x
            self.wait(0.3)


class StepPerCallScene(Scene):
    """An updater without dt which moves its mobject at every call."""

    def construct(self):
        self.add(Dot().add_updater(lambda mob: mob.shift(0.1 * RIGHT)))
        self.wait(0.5)


class RandomUpdaterScene(Scene):
    def construct(self):
        self.add(Dot().add_updater(
            lambda mob: mob.move_to([random.random(), np.random.random(), 0])
        ))
        self.wait(0.5)


class IntegratorScene(Scene):
    """A spring stepped by dt whose rest position is animated."""

    def construct(self):
        rest = ValueTracker(0.0)
        dot = Dot()
        dot.speed = 0.0

        def step(mob, dt):
            mob.speed += (rest.get_value() - mob.get_x()) * dt
            mob.shift(mob.speed * dt * RIGHT)

        dot.add_updater(step)
        self.add(rest, dot)
        self.play(rest.animate.set_value(2.0), run_time=0.5, rate_func=linear)
        self.wait(0.5)


class TracedPathScene(Scene):
    def construct(self):
        dot = Dot()
        self.add(dot, TracedPath(dot.get_center))
        self.play(dot.animate.shift(2 * RIGHT), run_time=0.6, rate_func=linear)
        self.play(dot.animate.shift(UP), run_time=0.6, rate_func=linear)


class BackgroundScene(Scene):
    """A background animation which spans a play and a wait and ends in neither."""

    def construct(self):
        square, dot = Square(), Dot()
        self.add(square, dot)
        self.play_bg(square.animate.shift(2 * RIGHT), run_time=0.8, rate_func=linear)
        self.play(dot.animate.shift(UP), run_time=0.5, rate_func=linear)
        self.wait(0.5)


class ZoneScene(Scene):
    def construct(self):
        zone = self.add_zone("first", move_camera=False)
        zone.add(Square())
        self.add_zone("second", move_camera=False).add(Dot())
        self.go_to_zone("second", run_time=0.4)
        self.wait(0.2)
        self.go_to_zone("first", run_time=0.4)


class ReorderedScene(Scene):
    """Children which change places in the middle of a play."""

    def construct(self):
        group = VGroup(*(
            Square(side_length=0.2 + 0.1 * index).set_fill(color, 0.8)
            for index, color in enumerate((RED, BLUE, ORANGE))
        ))
        self.swapped = False

        def swap(mob, dt):
            if self.time > 0.25 and not self.swapped:
                self.swapped = True
                mob.reverse_submobjects()

        self.add(group.add_updater(swap))
        self.wait(0.6)


class ChangesBetweenPlaysScene(Scene):
    """Mobjects which come and go at the very time of a play's last frame."""

    def construct(self):
        square, dot = Square(), Dot()
        self.add(square)
        self.play(square.animate.shift(RIGHT), run_time=0.3)
        self.remove(square)
        self.add(dot)
        self.wait(0.3)
        dot.set_color(RED)
        self.play(dot.animate.shift(UP), run_time=0.3)


class DepthTestScene(Scene):
    """An attribute which changes the picture but no point, uniform or link."""

    def construct(self):
        square = Square()
        self.add(square)
        self.wait(0.3)
        square.depth_test = True
        self.wait(0.3)


class _Window:
    """The least a preview scene needs of a window, without opening one."""

    _rust = None
    _native_renderer = None

    def init_for_scene(self, scene) -> None:
        pass

    def get_size(self) -> tuple[int, int]:
        return (64, 36)


class TimelineFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def check(self, scene_class):
        scene, truth = record_with_truth(scene_class)
        timeline = scene.timeline
        self.assertGreater(len(truth), 4)
        times = [round(frame.time, 9) for frame in timeline.frames]
        order = [index for index, frame in enumerate(timeline.frames) if frame.in_video]
        self.assertEqual([times[index] for index in order], sorted(truth))

        random.Random(0).shuffle(order)
        wrong = {}
        for index in order:
            timeline.seek_frame(index)
            found = scene_differences(truth[times[index]], scene_state(scene))
            if found:
                wrong[times[index]] = found
        report = "\n".join(f"t={t}: {'; '.join(wrong[t])}" for t in sorted(wrong))
        if wrong:
            self.fail(f"{len(wrong)} of {len(order)} frames differ\n{report}")

    def test_integrator(self):
        self.check(IntegratorScene)

    def test_traced_path(self):
        self.check(TracedPathScene)

    def test_play_bg(self):
        self.check(BackgroundScene)

    def test_zones(self):
        self.check(ZoneScene)

    def test_reordered_children(self):
        self.check(ReorderedScene)

    def test_updater_reading_python_state(self):
        self.check(PythonStateScene)

    def test_updater_stepping_per_call(self):
        self.check(StepPerCallScene)

    def test_updater_with_random_numbers(self):
        self.check(RandomUpdaterScene)

    def test_changes_between_plays(self):
        self.check(ChangesBetweenPlaysScene)

    def test_pausing_a_live_run_changes_nothing(self):
        states = []

        class PausedScene(Scene):
            def construct(self):
                self.add(Dot().add_updater(lambda mob: mob.shift(0.1 * RIGHT)))
                self.wait(0.3)
                self.timeline.pause()
                states.append(scene_state(self))
                self.timeline._draw_idle_frame()
                states.append(scene_state(self))

        record_with_truth(PausedScene)
        self.assertEqual(scene_differences(*states), [])

    def test_preview_steps_at_the_fps_of_the_video(self):
        scene = Scene(
            window=_Window(),
            camera_config={"fps": 24},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        self.assertEqual(scene.camera.fps, 24)

    def test_jumps_show_what_a_play_starts_from(self):
        """The frame at that time shows the end of the play before, see above."""
        scene, _ = record_with_truth(ChangesBetweenPlaysScene)
        timeline = scene.timeline

        def shown():
            return [type(mob) for mob in scene.mobjects[1:]]

        timeline.rewind()
        self.assertEqual(shown(), [Square])
        timeline.next_segment()
        self.assertEqual((shown(), timeline.current_time), ([Dot], timeline.segments[1].start_time))
        timeline.seek_frame(timeline.current_index)
        self.assertEqual(shown(), [Square])

        # Playing on from a jump must not fall back to that frame
        timeline.next_segment()
        timeline.previous_segment()
        timeline.next_segment()
        timeline.play()
        dot = scene.mobjects[1]
        self.assertIs(type(dot), Dot)
        now = timeline._play_wall_start
        with patch("phanimlib.scene.timeline.time.time", return_value=now + 0.01), \
                patch("phanimlib.scene.timeline.time.sleep"):
            timeline.step_interact()
        self.assertEqual(shown(), [Dot])

    def test_changes_after_the_last_play_are_the_last_frame(self):
        class EndingScene(Scene):
            def construct(self):
                self.add(Square())
                self.wait(0.3)
                self.add(Dot())

        scene, truth = record_with_truth(EndingScene)
        timeline = scene.timeline
        self.assertEqual(len(timeline.frames), 1 + len(truth) + 1)
        timeline.rewind()
        timeline.seek(timeline.end_time)
        self.assertEqual(len(scene.mobjects), 3)
        timeline.step(-1)
        self.assertEqual(len(scene.mobjects), 2)

        # Nothing changed, so nothing is added
        scene, truth = record_with_truth(StepPerCallScene)
        self.assertEqual(len(scene.timeline.frames), 1 + len(truth))

    def test_slides_start_and_rest_on_their_own_content(self):
        class TwoSlidesScene(Scene):
            def construct(self):
                square, dot = Square(), Dot()
                self.add_slide()
                self.add(square)
                self.play(square.animate.shift(RIGHT), run_time=0.3)
                self.add(Square())
                self.add_slide()
                self.remove(*self.mobjects[1:])
                self.add(dot)
                self.play(dot.animate.shift(UP), run_time=0.3)

        scene, _ = record_with_truth(TwoSlidesScene, slides_mode=True)
        timeline = scene.timeline
        self.assertTrue(timeline.show_slide(0, play=True))
        self.assertEqual([type(mob) for mob in scene.mobjects[1:]], [Square])
        now = timeline._play_wall_start
        with patch("phanimlib.scene.timeline.time.time", return_value=now + 5), \
                patch("phanimlib.scene.timeline.time.sleep"):
            timeline.step_interact()
        self.assertFalse(timeline.is_playing)
        self.assertEqual([type(mob) for mob in scene.mobjects[1:]], [Square, Square])
        self.assertTrue(timeline.next_slide(play=True))
        self.assertEqual([type(mob) for mob in scene.mobjects[1:]], [Dot])

    def test_controls_still_update_what_follows_them(self):
        class ControlledScene(Scene):
            def construct(self):
                self.handle, self.follower = Dot(), Dot()
                self.follower.add_updater(lambda mob: mob.move_to(self.handle))
                self.add(self.handle, self.follower)
                self.wait(0.3)

        scene, _ = record_with_truth(ControlledScene)
        scene.handle.shift(RIGHT)
        scene.timeline._draw_idle_frame()
        self.assertEqual(scene.follower.get_x(), 0)

        def ignore(mob, event):
            return None

        scene.handle.add_mouse_drag_listner(ignore)
        self.addCleanup(scene.handle.remove_mouse_drag_listner, ignore)
        scene.timeline._draw_idle_frame()
        self.assertAlmostEqual(scene.follower.get_x(), 1)

    # What follows fails today. TIMELINE_PLAN.md says which phase mends it, and
    # that phase removes the mark.

    @unittest.expectedFailure  # Phase 3
    def test_depth_test(self):
        self.check(DepthTestScene)

    @unittest.expectedFailure  # Phase 2
    def test_saving_an_imported_module_reloads(self):
        # Imported here, since it adds a name to the package that test_public_api checks
        from phanimlib.module_loader import ModuleLoader

        name = "phanim_reload_test_helper"
        run_config = dict(manim_config.run)
        with tempfile.TemporaryDirectory() as folder:
            helper = Path(folder, f"{name}.py")
            helper.write_text("VALUE = 1\n", encoding="utf-8")
            source = Path(folder, "scene_file.py")
            source.write_text(f"import {name}\n", encoding="utf-8")
            sys.path.insert(0, folder)
            try:
                manim_config.run.update(show_in_window=True, file_name=str(source))
                ModuleLoader.get_module(str(source))
                scene = Scene(file_writer_config={"write_to_movie": False, "quiet": True})
                scene._watched_file = scene._get_watched_file()
                scene._watched_file_signature = scene._get_file_signature(scene._watched_file)
                scene.check_for_source_reload()

                helper.write_text("VALUE = 22\n", encoding="utf-8")
                os.utime(helper, (time.time() + 5, time.time() + 5))
                deadline = time.monotonic() + 0.6
                with self.assertRaises(EndScene):
                    while time.monotonic() < deadline:
                        scene.check_for_source_reload()
                        time.sleep(0.02)
            finally:
                manim_config.run.clear()
                manim_config.run.update(run_config)
                sys.path.remove(folder)
                sys.modules.pop(name, None)


if __name__ == "__main__":
    unittest.main()
