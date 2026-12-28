import unittest
from unittest.mock import patch

import numpy as np

from phanimlib.animation.fading import FadeIn, FadeOut
from phanimlib.constants import DOWN, LEFT, ORIGIN, OUT, RIGHT, UP
from phanimlib.event_keys import Keys, Mods
from phanimlib.mobject.geometry import Circle, Dot, Square
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.numbers import DecimalNumber
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.value_tracker import ValueTracker
from phanimlib.renderer.postprocess import Bloom, RTDenoise
from phanimlib.scene.scene import Scene
from phanimlib.scene.zone import Subzone, Zone
from phanimlib.utils.rate_functions import linear
from tests.parity import shared_renderer


class AnimatedDemoScene(Scene):
    def construct(self):
        sq = Square()
        self.sq = sq
        self.tracker = ValueTracker(0.0)
        self.add(sq, self.tracker)

        self.play(sq.animate.shift(RIGHT * 4), run_time=1.0, rate_func=linear)
        self.play(self.tracker.animate.set_value(10.0), run_time=0.5, rate_func=linear)
        self.wait(0.5)
        self.play(FadeOut(sq), run_time=0.5)


class SlideDemoScene(Scene):
    def construct(self):
        sq = Square()
        self.sq = sq
        self.add(sq)
        self.add_slide(label="one")
        self.play(sq.animate.shift(RIGHT * 2), run_time=0.5, rate_func=linear)
        self.add_slide(label="two")
        self.play(sq.animate.shift(RIGHT * 2), run_time=0.5, rate_func=linear)


class TimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def _build_demo_scene(self) -> AnimatedDemoScene:
        scene = AnimatedDemoScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        return scene

    def test_records_frames_and_segments_and_seeks_accurately(self):
        scene = self._build_demo_scene()
        tl = scene.timeline

        self.assertFalse(tl.is_live)
        self.assertFalse(tl.is_playing)
        self.assertEqual(len(tl.segments), 4)
        self.assertAlmostEqual(tl.duration, 2.5, places=5)
        # After FadeOut, square is removed from scene.mobjects
        self.assertNotIn(scene.sq, scene.mobjects)

        # Seek to t=0.5 (midpoint of first 1.0s shift)
        scene.seek(0.5)
        self.assertIn(scene.sq, scene.mobjects)
        self.assertAlmostEqual(tl.current_time, 0.5, places=5)
        self.assertGreater(scene.sq.get_x(), 0.5)
        self.assertLess(scene.sq.get_x(), 3.5)
        self.assertAlmostEqual(float(scene.tracker.get_value()), 0.0, places=5)

        # Seek to t=1.2 (40% through ValueTracker linear animation)
        scene.seek(1.2)
        self.assertAlmostEqual(float(scene.tracker.get_value()), 4.0, places=3)

        # Rewind to t=0.0 restores square at origin
        scene.rewind()
        self.assertAlmostEqual(tl.current_time, 0.0, places=5)
        self.assertAlmostEqual(scene.sq.get_x(), 0.0, places=3)

        # Seek to end removes square again
        tl.seek_to_end()
        self.assertAlmostEqual(tl.current_time, 2.5, places=5)
        self.assertNotIn(scene.sq, scene.mobjects)

        # Rewind by relative duration
        scene.rewind(1.0)
        self.assertAlmostEqual(tl.current_time, 1.5, places=5)
        self.assertAlmostEqual(float(scene.tracker.get_value()), 10.0, places=3)

    def test_play_pause_step_and_segment_navigation(self):
        scene = self._build_demo_scene()
        tl = scene.timeline

        # At end, play() rewinds to start and enters playing state
        tl.play()
        self.assertTrue(tl.is_playing)
        self.assertEqual(tl.current_index, 0)

        # Pause and step forward/backward
        tl.pause()
        self.assertFalse(tl.is_playing)
        tl.step(1)
        self.assertEqual(tl.current_index, 1)
        tl.step(-1)
        self.assertEqual(tl.current_index, 0)

        # Segment jumps
        tl.next_segment()  # -> start of segment 1 (t=1.0)
        self.assertAlmostEqual(tl.current_time, 1.0, places=5)
        tl.next_segment()  # -> start of segment 2 (t=1.5)
        self.assertAlmostEqual(tl.current_time, 1.5, places=5)
        tl.previous_segment()  # -> back to t=1.0
        self.assertAlmostEqual(tl.current_time, 1.0, places=5)
        tl.previous_segment()  # -> back to t=0.0
        self.assertAlmostEqual(tl.current_time, 0.0, places=5)

    def test_step_interact_advances_and_stops_or_loops(self):
        scene = self._build_demo_scene()
        tl = scene.timeline
        tl.rewind()
        tl.play()

        # Simulate elapsed wall time advancing playback to t=1.2
        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=tl._play_wall_start + 1.2):
            with patch("phanimlib.scene.timeline.time.sleep"):
                tl.step_interact()
        self.assertTrue(tl.is_playing)
        self.assertAlmostEqual(tl.current_time, 1.2, places=2)

        # Advance past end without loop -> pauses at end
        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=tl._play_wall_start + 5.0):
            with patch("phanimlib.scene.timeline.time.sleep"):
                tl.step_interact()
        self.assertFalse(tl.is_playing)
        self.assertEqual(tl.current_index, len(tl.frames) - 1)

        # With loop=True -> wraps back to start and stays playing
        tl.loop = True
        tl.play()
        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=tl._play_wall_start + 5.0):
            with patch("phanimlib.scene.timeline.time.sleep"):
                tl.step_interact()
        self.assertTrue(tl.is_playing)
        self.assertEqual(tl.current_index, 0)

    def test_late_sleeps_do_not_add_up_or_skip_frames(self):
        scene = self._build_demo_scene()
        tl = scene.timeline
        frame_dt = tl._frame_dt()
        clock = [100.0]
        starts, late, busy = [], 0.0015, 0.5 * frame_dt

        def sleep(seconds):
            clock[0] += seconds + (late if seconds > 0 else 0.0)

        with patch("phanimlib.scene.timeline.time.perf_counter", lambda: clock[0]), \
                patch("phanimlib.scene.timeline.time.sleep", sleep):
            tl._reset_play_clock()
            for index in range(120):
                clock[0] += 5 * frame_dt if index == 60 else busy
                tl._pace_frame()
                starts.append((clock[0] - 100.0) / frame_dt)
        # Each picture shows a frame of its own. The slow one leaves out what it missed.
        shown = np.round(starts)
        np.testing.assert_array_equal(
            np.diff(shown), np.where(np.arange(119) == 59, 5, 1)
        )
        self.assertLess(np.abs(starts - shown).max(), 1.01 * late / frame_dt)

    def test_jumps_reset_the_frame_history_and_playback_does_not(self):
        scene = self._build_demo_scene()
        tl, camera = scene.timeline, scene.camera

        def resets(action) -> bool:
            before = camera.history_epoch
            action()
            return camera.history_epoch != before

        def playback(elapsed):
            now = tl._play_wall_start + elapsed
            with patch("phanimlib.scene.timeline.time.perf_counter", return_value=now):
                with patch("phanimlib.scene.timeline.time.sleep"):
                    tl.step_interact()

        self.assertTrue(resets(tl.rewind))
        self.assertTrue(resets(lambda: tl.seek(0.5)))
        self.assertTrue(resets(lambda: tl.step(1)))
        tl.play()
        self.assertFalse(resets(lambda: playback(0.3)))
        self.assertFalse(resets(lambda: playback(60.0)))
        tl.loop = True
        tl.play()
        self.assertTrue(resets(lambda: playback(60.0)))

        scene.add_zone("far", move_camera=False)
        self.assertTrue(resets(lambda: scene.go_to_zone("far", animate=False)))
        scene.save_state()
        self.assertTrue(resets(scene.undo))
        self.assertTrue(resets(scene.redo))

    def test_vgroup_submobject_count_restoration_does_not_mutate_snapshot(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.timeline.begin_recording()
        group = VGroup(Square())
        scene.add(group)
        scene.wait(0.2)
        group.add(Square().shift(RIGHT))
        scene.wait(0.2)
        scene.timeline.finish_recording()

        self.assertEqual(len(group.submobjects), 2)
        scene.seek(0.0)
        self.assertEqual(len(group.submobjects), 1)
        scene.timeline.seek_to_end()
        self.assertEqual(len(group.submobjects), 2)
        scene.seek(0.0)
        self.assertEqual(len(group.submobjects), 1)

    def test_overlay_state_reports_transport_and_marks(self):
        scene = self._build_demo_scene()
        tl = scene.timeline
        state = tl.overlay_state()
        self.assertTrue(state["visible"])
        self.assertFalse(state["playing"])
        self.assertAlmostEqual(state["total_time"], tl.duration, places=5)
        self.assertEqual(state["frame_count"], len(tl.frames))
        self.assertEqual(state["scene_title"], "AnimatedDemoScene")
        self.assertFalse(state["ray_tracing"])
        scene.camera.renderer._ray_tracing_active = True
        self.assertTrue(tl.overlay_state()["ray_tracing"])
        scene.camera.renderer._ray_tracing_active = False
        expected_segments = [
            tl._overlay_fraction(segment.start_time) for segment in tl.segments
        ]
        self.assertEqual(
            state["segments"],
            [fraction for fraction in expected_segments if 0.0 < fraction < 1.0],
        )
        for fraction in state["segments"]:
            self.assertGreaterEqual(fraction, 0.0)
            self.assertLessEqual(fraction, 1.0)

        tl.show_overlay = False
        self.assertFalse(tl.overlay_state()["visible"])
        self.assertFalse(tl.overlay_state()["toggles_visible"])
        tl.show_overlay = True

        self.assertTrue(state["toggles_visible"])
        self.assertFalse(state["effects_available"])
        scene.add_post_processing_effect(RTDenoise())
        self.assertFalse(tl.overlay_state()["effects_available"])
        scene.add_post_processing_effect(Bloom())
        self.assertTrue(tl.overlay_state()["effects_available"])

    def test_overlay_actions_drive_the_timeline(self):
        scene = self._build_demo_scene()
        tl = scene.timeline
        self.assertTrue(tl.handle_overlay_action("toggle_play"))
        self.assertTrue(tl.is_playing)
        self.assertTrue(tl.handle_overlay_action("toggle_play"))
        self.assertFalse(tl.is_playing)

        tl.seek(1.5)
        self.assertTrue(tl.handle_overlay_action("rewind"))
        self.assertAlmostEqual(tl.current_time, 0.0, places=5)

        with patch.object(tl, "_sync_audio") as sync_audio:
            self.assertTrue(tl.handle_overlay_action("seek", 0.5))
            self.assertTrue(tl.is_scrubbing)
            self.assertFalse(tl.is_playing)
            self.assertAlmostEqual(tl.current_time, 1.25, delta=0.1)
            sync_audio.assert_not_called()
            self.assertTrue(tl.handle_overlay_action("seek", 0.8))
            self.assertAlmostEqual(tl.current_time, 2.0, delta=0.1)
            self.assertTrue(tl.handle_overlay_action("seek_released"))
            self.assertFalse(tl.is_scrubbing)
            sync_audio.assert_called_once_with(playing=False)

        self.assertFalse(tl.handle_overlay_action("unknown"))

    def test_decimal_number_updates_only_changed_digits_in_place(self):
        number = DecimalNumber(
            12.3,
            num_decimal_places=1,
            font_size=22,
            edge_to_fix=RIGHT,
        ).shift([0.4, -0.3, 0.0])
        number.set_color("#ff8800")
        number.set_z_index(1000)
        number.apply_depth_test()
        glyphs_before = list(number.submobjects)
        right_before = number.get_right().copy()
        style_before = number.family_members_with_points()[0].get_style()

        become_calls = []
        original_become = Mobject.become

        def record_become(mobj, other, *args, **kwargs):
            become_calls.append(mobj)
            return original_become(mobj, other, *args, **kwargs)

        with patch.object(Mobject, "become", record_become):
            with patch.object(number, "set_submobjects_from_number") as rebuild:
                with patch.object(number, "arrange") as arrange:
                    number.set_value(12.4)
        rebuild.assert_not_called()
        arrange.assert_not_called()
        self.assertEqual(len(become_calls), 1)
        self.assertIs(become_calls[0], glyphs_before[3])
        self.assertEqual(number.get_tex(), "12.4")
        self.assertEqual(number.get_value(), 12.4)
        self.assertEqual(len(number.submobjects), len(glyphs_before))
        for before, after in zip(glyphs_before, number.submobjects):
            self.assertIs(before, after)
        np.testing.assert_allclose(number.get_right(), right_before, atol=1e-6)

        expected = DecimalNumber(
            12.4,
            num_decimal_places=1,
            font_size=22,
            edge_to_fix=RIGHT,
        ).move_to(right_before, RIGHT)
        np.testing.assert_allclose(
            number.get_bounding_box(),
            expected.get_bounding_box(),
            atol=1e-5,
        )
        for mob in number.family_members_with_points():
            np.testing.assert_allclose(
                mob.get_style()["fill_rgba"],
                style_before["fill_rgba"],
                atol=1e-6,
            )
        for mob in number.get_family():
            self.assertTrue(mob.depth_test)
            self.assertEqual(mob.z_index, 1000)

        with patch.object(
            number,
            "set_submobjects_from_number",
            wraps=number.set_submobjects_from_number,
        ) as rebuild:
            number.set_value(123.4)
        rebuild.assert_called_once_with(123.4)
        self.assertEqual(number.get_tex(), "123.4")
        self.assertEqual(len(number.submobjects), 5)
        np.testing.assert_allclose(number.get_right(), right_before, atol=1e-6)
        expected = DecimalNumber(
            123.4,
            num_decimal_places=1,
            font_size=22,
            edge_to_fix=RIGHT,
        ).move_to(right_before, RIGHT)
        np.testing.assert_allclose(
            number.get_bounding_box(),
            expected.get_bounding_box(),
            atol=1e-5,
        )

    def test_zone_add_and_remove_are_idempotent(self):
        zone = Zone("main", RIGHT * 2)
        square = Square()
        zone.add(square)
        np.testing.assert_allclose(square.get_center(), [2.0, 0.0, 0.0])
        self.assertEqual(zone.submobjects, [square])

        zone.add(square)
        np.testing.assert_allclose(square.get_center(), [2.0, 0.0, 0.0])
        self.assertEqual(zone.submobjects, [square])

        a = Square().shift(UP)
        b = Square().shift(DOWN)
        zone.add(a, a, b)
        self.assertEqual(zone.submobjects, [square, a, b])
        np.testing.assert_allclose(a.get_center(), [2.0, 1.0, 0.0])
        np.testing.assert_allclose(b.get_center(), [2.0, -1.0, 0.0])

        zone.remove(square)
        np.testing.assert_allclose(square.get_center(), [0.0, 0.0, 0.0])
        self.assertNotIn(square, zone.submobjects)
        zone.add(square)
        np.testing.assert_allclose(square.get_center(), [2.0, 0.0, 0.0])
        self.assertIn(square, zone.submobjects)

        subzone = Subzone("close", RIGHT * 2, scale=2.0, parent=zone)
        dot = Square(side_length=2.0)
        subzone.add(dot)
        np.testing.assert_allclose(dot.get_center(), [2.0, 0.0, 0.0])
        self.assertAlmostEqual(dot.get_width(), 1.0, places=6)
        subzone.add(dot)
        np.testing.assert_allclose(dot.get_center(), [2.0, 0.0, 0.0])
        self.assertAlmostEqual(dot.get_width(), 1.0, places=6)
        self.assertEqual(subzone.submobjects, [dot])

        subzone.remove(dot)
        np.testing.assert_allclose(dot.get_center(), [0.0, 0.0, 0.0])
        self.assertAlmostEqual(dot.get_width(), 2.0, places=6)
        subzone.add(dot)
        np.testing.assert_allclose(dot.get_center(), [2.0, 0.0, 0.0])
        self.assertAlmostEqual(dot.get_width(), 1.0, places=6)

    def test_keyboard_shortcuts_control_timeline(self):
        scene = self._build_demo_scene()
        tl = scene.timeline

        # Space toggles play
        scene.on_key_press(ord(" "), 0)
        self.assertTrue(tl.is_playing)
        scene.on_key_press(ord("p"), 0)
        self.assertFalse(tl.is_playing)

        # Right / Left seek
        tl.rewind()
        scene.on_key_press(Keys.RIGHT, 0)
        self.assertAlmostEqual(tl.current_time, 1.0, places=5)
        scene.on_key_press(Keys.LEFT, Mods.SHIFT)
        self.assertAlmostEqual(tl.current_time, 0.7, places=2)

        # Frame stepping
        idx_before = tl.current_index
        scene.on_key_press(ord("."), 0)
        self.assertEqual(tl.current_index, idx_before + 1)
        scene.on_key_press(ord(","), 0)
        self.assertEqual(tl.current_index, idx_before)

        # Segment navigation and Home/End
        scene.on_key_press(Keys.END, 0)
        self.assertEqual(tl.current_index, len(tl.frames) - 1)
        scene.on_key_press(Keys.HOME, 0)
        self.assertEqual(tl.current_index, 0)
        scene.on_key_press(ord("]"), 0)
        self.assertAlmostEqual(tl.current_time, 1.0, places=5)
        scene.on_key_press(ord("["), 0)
        self.assertAlmostEqual(tl.current_time, 0.0, places=5)

        # Tab toggles overlay visibility
        self.assertTrue(tl.show_overlay)
        scene.on_key_press(Keys.TAB, 0)
        self.assertFalse(tl.show_overlay)
        scene.on_key_press(Keys.TAB, 0)
        self.assertTrue(tl.show_overlay)

    def test_play_bg_runs_alongside_play_and_wait(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.timeline.begin_recording()
        square = Square()
        circle = Circle()
        scene.add(square, circle)

        scene.play_bg(
            square.animate.shift(RIGHT * 4),
            run_time=2.0,
            rate_func=linear,
        )
        self.assertAlmostEqual(square.get_x(), 0.0, places=5)

        scene.play(
            circle.animate.shift(UP * 2),
            run_time=1.0,
            rate_func=linear,
        )
        self.assertAlmostEqual(square.get_x(), 2.0, places=2)
        self.assertAlmostEqual(circle.get_y(), 2.0, places=2)

        scene.wait(1.0)
        self.assertAlmostEqual(square.get_x(), 4.0, places=2)
        scene.wait(1.0)
        self.assertAlmostEqual(square.get_x(), 4.0, places=2)

    def test_play_bg_states_are_recorded_in_timeline(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.timeline.begin_recording()
        square = Square()
        scene.add(square)
        scene.play_bg(
            square.animate.shift(RIGHT * 4),
            run_time=1.0,
            rate_func=linear,
        )
        scene.wait(1.0)
        scene.timeline.finish_recording()

        scene.seek(0.5)
        self.assertAlmostEqual(square.get_x(), 2.0, places=2)
        scene.seek(0.0)
        self.assertAlmostEqual(square.get_x(), 0.0, places=2)
        scene.seek(1.0)
        self.assertAlmostEqual(square.get_x(), 4.0, places=2)

    def test_play_bg_finishes_and_removes_mobject(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.timeline.begin_recording()
        square = Square()
        scene.add(square)
        scene.play_bg(FadeOut(square), run_time=1.0, rate_func=linear)

        scene.wait(0.5)
        self.assertIn(square, scene.mobjects)
        scene.wait(0.5)
        self.assertNotIn(square, scene.mobjects)

    def test_unfinished_background_animation_finishes_at_scene_end(self):
        scene = Scene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.timeline.begin_recording()
        square = Square()
        scene.add(square)
        scene.play_bg(
            square.animate.shift(RIGHT * 4),
            run_time=2.0,
            rate_func=linear,
        )
        scene.wait(0.5)
        self.assertAlmostEqual(square.get_x(), 1.0, places=2)

        scene._finish_background_animations()
        self.assertAlmostEqual(square.get_x(), 4.0, places=2)

    def test_slide_markers_record_ranges_and_end_states(self):
        scene = SlideDemoScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            slides_mode=True,
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        tl = scene.timeline

        self.assertEqual([s.label for s in tl.slides], ["one", "two"])
        self.assertAlmostEqual(tl.slides[0].start_time, 0.0, places=5)
        self.assertAlmostEqual(tl.slides[0].end_time, 0.5, places=5)
        self.assertAlmostEqual(tl.slides[1].start_time, 0.5, places=5)
        self.assertAlmostEqual(tl.slides[1].end_time, 1.0, places=5)

        self.assertTrue(tl.show_slide(0, play=False))
        self.assertAlmostEqual(scene.sq.get_x(), 2.0, places=2)
        self.assertTrue(tl.next_slide(play=False))
        self.assertAlmostEqual(scene.sq.get_x(), 4.0, places=2)
        self.assertTrue(tl.previous_slide(play=False))
        self.assertAlmostEqual(scene.sq.get_x(), 2.0, places=2)

    def test_slide_zone_moves_camera_and_accepts_camera_direction(self):
        class ZoneSlideScene(Scene):
            def construct(self):
                self.add_zone("one", move_camera=False)
                self.add_zone("two", move_camera=False)
                self.add_slide("one", run_time=0.2)
                self.wait(0.2)
                self.add_slide("two", camera_direction=OUT, run_time=0.2)
                self.wait(0.2)

        scene = ZoneSlideScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()

        self.assertEqual(len(scene.timeline.slides), 2)
        self.assertAlmostEqual(scene.timeline.slides[0].end_time, 0.4, places=5)
        self.assertAlmostEqual(scene.timeline.slides[1].end_time, 0.8, places=5)
        scene.timeline.seek_to_end()
        target = scene.zones["two"].get_zone_center()
        self.assertAlmostEqual(scene.frame.get_x(), target[0], places=2)

    def test_seek_restores_zone_and_subzone_registries(self):
        class ZoneSeekScene(Scene):
            def construct(self):
                self.zone = self.add_zone("main", move_camera=False)
                self.wait(0.2)
                self.sub = self.zone.add_subzone(
                    2.0, ORIGIN, name="close", move_camera=False,
                )
                self.wait(0.2)
                self.later = self.add_zone("later", move_camera=False)
                self.wait(0.2)

        scene = ZoneSeekScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()

        self.assertEqual(set(scene.zones), {"main", "later"})
        self.assertEqual(set(scene.zone.subzones), {"close"})

        scene.seek(0.1)
        self.assertEqual(set(scene.zones), {"main"})
        self.assertEqual(scene.zone.subzones, {})
        with self.assertRaises(KeyError):
            scene._find_subzone_by_name("close")
        # Re-creating a zone from before the seek must not say it already exists.
        scene.add_zone("later", move_camera=False)

        scene.seek(0.3)
        self.assertEqual(set(scene.zones), {"main"})
        self.assertIs(scene.zone.subzones["close"], scene.sub)
        self.assertIs(scene._find_subzone_by_name("close"), scene.sub)

        scene.seek(0.5)
        self.assertEqual(set(scene.zones), {"main", "later"})
        self.assertIs(scene.zones["later"], scene.later)

    def test_zone_and_subzone_default_view_direction_is_out(self):
        class DefaultDirectionScene(Scene):
            def construct(self):
                self.expected_out = self._orientation_for_view_direction(OUT).as_matrix()
                self.frame.set_orientation(self._orientation_for_view_direction(UP))
                self.zone = self.add_zone("main", run_time=0.01)
                self.zone_orientation = self.frame.get_orientation().as_matrix().copy()
                self.frame.set_orientation(self._orientation_for_view_direction(UP))
                self.go_to_zone("main", animate=False)
                self.go_zone_orientation = self.frame.get_orientation().as_matrix().copy()
                self.frame.set_orientation(self._orientation_for_view_direction(UP))
                self.sub = self.zone.add_subzone(
                    1.5, ORIGIN, name="detail", run_time=0.01,
                )
                self.sub_orientation = self.frame.get_orientation().as_matrix().copy()
                self.frame.set_orientation(self._orientation_for_view_direction(UP))
                self.go_to_subzone(self.sub, animate=False)
                self.go_sub_orientation = self.frame.get_orientation().as_matrix().copy()

        scene = DefaultDirectionScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()

        np.testing.assert_allclose(scene.zone_orientation, scene.expected_out, atol=1e-6)
        np.testing.assert_allclose(scene.go_zone_orientation, scene.expected_out, atol=1e-6)
        np.testing.assert_allclose(scene.sub_orientation, scene.expected_out, atol=1e-6)
        np.testing.assert_allclose(scene.go_sub_orientation, scene.expected_out, atol=1e-6)

    def test_subzone_moves_camera_closer_with_same_direction(self):
        class SubzoneScene(Scene):
            def construct(self):
                self.base_height = self.frame.get_height()
                self.zone = self.add_zone("main", move_camera=False)
                self.zone.add(Square())
                self.base_center = self.frame.get_center().copy()
                self.base_camera = self.frame.get_implied_camera_location().copy()
                self.base_orientation = self.frame.get_orientation().as_matrix().copy()
                self.sub = self.zone.add_subzone(
                    2.0, ORIGIN, name="close", run_time=0.1,
                )
                self.sub_center = self.frame.get_center().copy()
                self.sub_camera = self.frame.get_implied_camera_location().copy()
                self.sub_orientation = self.frame.get_orientation().as_matrix().copy()

        scene = SubzoneScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.construct()

        self.assertAlmostEqual(
            scene.frame.get_height(), scene.base_height / 2, places=5,
        )
        np.testing.assert_allclose(scene.sub_center, scene.base_center, atol=1e-6)
        np.testing.assert_allclose(
            scene.sub_orientation, scene.base_orientation, atol=1e-6,
        )
        old_distance = np.linalg.norm(scene.base_camera - scene.base_center)
        new_distance = np.linalg.norm(scene.sub_camera - scene.sub_center)
        self.assertAlmostEqual(new_distance, old_distance / 2, places=5)
        np.testing.assert_allclose(
            scene.base_camera - scene.sub_camera,
            np.array([0.0, 0.0, old_distance / 2]),
            atol=1e-5,
        )

    def test_subzone_scales_children_added_with_add_and_play(self):
        class ScalingScene(Scene):
            def construct(self):
                self.zone = self.add_zone("main", move_camera=False)
                self.sub = self.zone.add_subzone(
                    2.0, ORIGIN, name="close", move_camera=False,
                )
                self.added = Square(side_length=2.0).shift(RIGHT * 2)
                self.sub.add(self.added)
                self.nested = self.sub.add_subzone(
                    2.0, ORIGIN, name="deep", move_camera=False,
                )
                self.played = Square(side_length=2.0).shift(RIGHT * 2)
                self.nested.play(
                    FadeIn(self.played), run_time=0.01, rate_func=linear,
                )

        scene = ScalingScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()

        self.assertAlmostEqual(scene.added.get_width(), 1.0, places=5)
        np.testing.assert_allclose(scene.added.get_center(), [1.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(scene.played.get_width(), 0.5, places=5)
        np.testing.assert_allclose(scene.played.get_center(), [0.5, 0.0, 0.0], atol=1e-6)

    def test_subzone_offset_and_go_to_subzone(self):
        class SubzoneNavScene(Scene):
            def construct(self):
                self.base_height = self.frame.get_height()
                self.zone = self.add_zone("main", move_camera=False)
                self.zone.add(Square())
                self.first = self.zone.add_subzone(
                    2.0, RIGHT * 2, name="first", move_camera=False,
                )
                self.second = self.zone.add_subzone(
                    4.0, LEFT * 2, name="second", move_camera=False,
                )
                dot = Dot()
                self.first.add(dot)
                self.dot = dot
                self.go_to_subzone(self.first, animate=False)
                self.first_height = self.frame.get_height()
                self.first_center = self.frame.get_center().copy()
                self.go_to_subzone("main", "second", animate=False)
                self.second_height = self.frame.get_height()
                self.second_center = self.frame.get_center().copy()
                self.go_to_subzone("first", animate=False)
                self.back_height = self.frame.get_height()
                self.go_to_zone("main", animate=False)
                self.zone_height = self.frame.get_height()

        scene = SubzoneNavScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.construct()

        np.testing.assert_allclose(scene.dot.get_center(), [2.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(scene.first_height, scene.base_height / 2, places=5)
        np.testing.assert_allclose(scene.first_center, [2.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(scene.second_height, scene.base_height / 4, places=5)
        np.testing.assert_allclose(scene.second_center, [-2.0, 0.0, 0.0], atol=1e-6)
        self.assertAlmostEqual(scene.back_height, scene.base_height / 2, places=5)
        self.assertAlmostEqual(scene.zone_height, scene.base_height, places=5)

    def test_subzone_camera_direction_and_nested_scale(self):
        class SubzoneDirectionScene(Scene):
            def construct(self):
                self.base_height = self.frame.get_height()
                self.zone = self.add_zone("main", move_camera=False)
                self.sub = self.zone.add_subzone(
                    2.0, ORIGIN, name="side", camera_direction=RIGHT,
                    animate=False,
                )
                self.side_center = self.frame.get_center().copy()
                self.side_camera = self.frame.get_implied_camera_location().copy()
                self.side_height = self.frame.get_height()
                self.nested = self.sub.add_subzone(
                    2.0, UP, name="detail", move_camera=False,
                )
                self.go_to_subzone(self.nested, animate=False)
                self.nested_height = self.frame.get_height()
                self.nested_center = self.frame.get_center().copy()

        scene = SubzoneDirectionScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.construct()

        self.assertAlmostEqual(scene.side_height, scene.base_height / 2, places=5)
        to_camera = scene.side_camera - scene.side_center
        to_camera = to_camera / np.linalg.norm(to_camera)
        np.testing.assert_allclose(to_camera, RIGHT, atol=1e-5)
        self.assertAlmostEqual(scene.nested_height, scene.base_height / 4, places=5)
        np.testing.assert_allclose(scene.nested_center, [0.0, 1.0, 0.0], atol=1e-6)

    def test_a_jump_changes_the_current_slide(self):
        scene = SlideDemoScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            slides_mode=True,
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        tl = scene.timeline
        first, second = tl.slides

        tl.show_slide(1)
        # Where the second one starts, the first one is what is shown
        for time, slide in ((0.2, 0), (0.7, 1), (second.start_time, 0)):
            tl.seek(time)
            self.assertEqual(tl.current_slide, slide)
        tl.next_slide(play=False)
        self.assertEqual(tl.current_slide, 1)
        self.assertEqual(tl.current_index, second.end_frame)

    def test_slides_mode_pauses_at_slide_end_and_space_advances(self):
        scene = SlideDemoScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            slides_mode=True,
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        tl = scene.timeline

        tl.show_slide(0, play=False)
        tl.toggle_play()
        self.assertTrue(tl.is_playing)
        self.assertEqual(tl.current_slide, 1)

        with patch("phanimlib.scene.timeline.time.perf_counter", return_value=tl._play_wall_start + 0.6):
            with patch("phanimlib.scene.timeline.time.sleep"):
                tl.step_interact()
        self.assertFalse(tl.is_playing)
        self.assertEqual(tl.current_slide, 1)
        self.assertAlmostEqual(scene.sq.get_x(), 4.0, places=2)

    def test_headless_movie_export_disables_timeline_by_default(self):
        scene = Scene(
            file_writer_config={"write_to_movie": True, "quiet": True},
        )
        self.assertFalse(scene.timeline.enabled)

        scene_forced = Scene(
            file_writer_config={"write_to_movie": True, "quiet": True},
            record_timeline=True,
        )
        self.assertTrue(scene_forced.timeline.enabled)


if __name__ == "__main__":
    unittest.main()
