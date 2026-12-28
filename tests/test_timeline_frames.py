"""The timeline has to show the same scene as the video, frame for frame.

Every scene here is run once while the state of each video frame is copied, see
``parity.record_with_truth``. Seeking to a frame must then give that state back.
"""

import gc
import random
import unittest
from unittest.mock import patch

import numpy as np

from phanimlib import _phanim
from phanimlib.animation.transform import Transform
from phanimlib.config import manim_config
from phanimlib.constants import BLUE, ORANGE, RED, RIGHT, UP
from phanimlib.mobject.changing import TracedPath
from phanimlib.mobject.geometry import Dot, Square
from phanimlib.mobject.three_dimensions import Sphere
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.value_tracker import ValueTracker
from phanimlib.renderer.postprocess import Bloom, Posterize, PostProcessingEffect
from phanimlib.scene.interactive_scene import SELECT_KEY, InteractiveScene
from phanimlib.scene.scene import Scene
from phanimlib.utils.rate_functions import linear
from tests.parity import (
    packed_frames, record_with_truth, scene_differences, scene_state, shared_renderer,
)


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

    def check(self, scene_class, then=None):
        self.check_frames(scene_class, then)
        with packed_frames():
            timeline = self.check_frames(scene_class)
            timeline.keep_memory_budget()
        packed = sum(frame.state._chunk is not None for frame in timeline.frames)
        self.assertGreaterEqual(packed, 3)

    def check_frames(self, scene_class, then=None):
        scene, truth = record_with_truth(scene_class)
        if then is not None:
            then(scene.timeline)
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
        return timeline

    def test_frames_past_the_memory_budget(self):
        class MovingScene(Scene):
            def construct(self):
                squares = VGroup(*(Square().shift(i * 0.1 * UP) for i in range(20)))
                self.play(squares.animate.shift(3 * RIGHT), run_time=4.0)

        def pack(timeline):
            roots = [root for frame in timeline.frames for root in frame.state._recorded_nodes()]
            # The frames of other tests count too, until they are collected
            gc.collect()
            before = _phanim.timeline_stats()["held_bytes"]
            # Nothing is needed soon and there is room for nothing, so all of it
            # is packed and moved to the file
            _phanim.timeline_keep(roots, 0, 0, True)
            stats = _phanim.timeline_stats()
            self.assertGreater(stats["disk_bytes"], 0)
            self.assertLess(stats["held_bytes"], before / 2)

        self.check(MovingScene, pack)

        # A build keeps to the budget by itself, and seeks unpack what they show
        with patch.dict(manim_config.timeline, {"memory_budget_mb": 0}), \
                patch("phanimlib.scene.timeline._BUDGET_CHECK_SECONDS", 0):
            self.check(MovingScene)

    def test_blends_are_recorded_as_recipes(self):
        class BlendingScene(Scene):
            def construct(self):
                sphere = Sphere(resolution=(21, 11))
                self.play(sphere.animate.shift(RIGHT).set_color(RED), run_time=1.0)
                self.play(sphere.animate(path_arc=2.0).shift(UP), run_time=1.0)
                self.play(Transform(sphere, sphere.copy().shift(UP), path_arc=(1.0, 2.0)))
                # Written over after every blend, from some point on
                self.count = 0

                def push(mob):
                    self.count += 1
                    if self.count > 8:
                        mob.data["mesh_point"][3] += 0.1

                sphere.add_updater(push)
                self.play(Transform(
                    sphere, sphere.copy().clear_updaters().shift(RIGHT), run_time=1.5,
                    suspend_mobject_updating=False,
                ))

        def pack(timeline):
            roots = [root for frame in timeline.frames for root in frame.state._recorded_nodes()]
            frames = len({root.blob_id(0) for root in roots})
            recipes = _phanim.timeline_stats()["live_recipes"] - before
            self.assertGreater(recipes, frames / 2)
            self.assertLess(recipes, frames - 5)
            _phanim.timeline_keep(roots, 0, 0, True)

        before = _phanim.timeline_stats()["live_recipes"]
        self.check(BlendingScene, pack)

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
        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=now + 0.01), \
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
        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=now + 5), \
                patch("phanimlib.scene.timeline.time.sleep"):
            timeline.step_interact()
        self.assertFalse(timeline.is_playing)
        timeline.give_shown_state()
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

    def test_effects_are_there_only_while_the_scene_has_them(self):
        class PlainEffect(PostProcessingEffect):
            """Has no settings to record."""

            def apply(self, camera, source_texture, output_texture):
                pass

        bloom, other = Bloom(), Bloom()
        plain, posterize = PlainEffect(), Posterize(levels=4)

        class EffectsScene(Scene):
            def construct(self):
                camera = self.camera
                self.add(Dot())
                self.wait(0.2)
                for effect in (bloom, plain, posterize):
                    camera.add_post_processing_effect(effect)
                self.wait(0.2)
                camera.remove_post_processing_effect(bloom)
                camera.add_post_processing_effect(other)
                posterize.set_levels(7)
                self.wait(0.2)

        scene, _ = record_with_truth(EffectsScene)
        camera = scene.camera
        for time, effects, levels in (
            (0.6, [plain, posterize, other], 7),
            (0.4, [bloom, plain, posterize], 4),
            (0.2, [], 4),
            (0.6, [plain, posterize, other], 7),
        ):
            with self.subTest(time=time):
                scene.seek(time)
                self.assertEqual(camera.post_processing_effects, effects)
                self.assertEqual(posterize.levels, levels)
                blooms = [effect for effect in effects if isinstance(effect, Bloom)]
                self.assertIs(camera.bloom_effect, blooms[0] if blooms else None)

        # The same for a frame which is only on screen
        with scene.timeline.browsing():
            scene.timeline.seek(0.2)
        self.assertFalse(scene.timeline.overlay_state()["effects_available"])
        self.assertEqual(len(camera.post_processing_effects), 3)

    def browse(self, scene_class=None):
        """A finished scene whose user is looking at its past, and the dot which moves in it."""
        class MovingDotScene(scene_class or Scene):
            def construct(self):
                self.dot = Dot()
                self.add(self.dot)
                self.play(self.dot.animate.shift(RIGHT), run_time=0.5, rate_func=linear)

        scene, _ = record_with_truth(MovingDotScene)
        with scene.timeline.browsing():
            scene.timeline.seek_frame(1)
        return scene, scene.dot

    def test_browsing_leaves_the_scene_alone(self):
        scene, dot = self.browse()
        timeline = scene.timeline
        self.assertIs(timeline.shown_state, timeline.frames[1].state)
        self.assertEqual((dot.get_x(), scene.time), (1, 0.5))
        # The last frame is the scene itself
        with timeline.browsing():
            timeline.step(-1)
            timeline.seek_to_end()
        self.assertIsNone(timeline.shown_state)
        self.assertEqual(dot.get_x(), 1)

    def test_whoever_needs_the_scene_gets_the_frame_on_screen(self):
        def record(scene):
            scene.timeline.record_frame(force=True)

        for use in (Scene.get_state, Scene.save_state, Scene.pre_play, record, Scene.update_frame):
            with self.subTest(use=use.__name__):
                scene, dot = self.browse()
                use(scene)
                self.assertIsNone(scene.timeline.shown_state)
                self.assertAlmostEqual(dot.get_x(), 0.2, places=5)
        scene, dot = self.browse()
        with scene.timeline.browsing():
            scene.seek(0.3)
        self.assertAlmostEqual(dot.get_x(), 0.6, places=5)

    def test_scenes_which_react_to_the_user_are_kept_at_the_playhead(self):
        class ClickableScene(Scene):
            def on_mouse_press(self, point, button, mods):
                super().on_mouse_press(point, button, mods)

        self.assertIsNone(self.browse(ClickableScene)[0].timeline.shown_state)
        scene, dot = self.browse(InteractiveScene)
        self.assertIsNotNone(scene.timeline.shown_state)
        scene.on_key_press(ord("."), 0)
        self.assertAlmostEqual(dot.get_x(), 0.4, places=5)
        with scene.timeline.browsing():
            scene.on_key_press(ord(","), 0)
            self.assertIsNotNone(scene.timeline.shown_state)
            # Selecting works on the mobjects themselves, and so does moving them
            scene.on_key_press(ord(SELECT_KEY), 0)
            self.assertAlmostEqual(dot.get_x(), 0.2, places=5)
            scene.add_to_selection(dot)
            scene.timeline.seek_frame(3)
            self.assertAlmostEqual(dot.get_x(), 0.6, places=5)

    def test_depth_test(self):
        self.check(DepthTestScene)


if __name__ == "__main__":
    unittest.main()
