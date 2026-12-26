import gc
import unittest
from unittest.mock import patch

import numpy as np

from phanimlib import _phanim
from phanimlib.constants import BLUE, ORANGE, RED, RIGHT, UP
from phanimlib.mobject.geometry import Circle, Line, Square
from phanimlib.mobject.mobject import Mobject, PBRGroup, PBRMaterial
from phanimlib.mobject.numbers import Integer
from phanimlib.mobject.three_dimensions import Sphere
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.mobject.value_tracker import ValueTracker
from phanimlib.scene.scene import Scene
from phanimlib.utils.color import color_to_rgb, rgb_to_hex
from phanimlib.utils.rate_functions import linear
from tests.parity import shared_renderer


class BusyTimelineScene(Scene):
    def construct(self):
        shapes = VMobject()
        self.stat = Square(side_length=0.4).set_fill(BLUE, 0.5)
        self.moving = VMobject()
        for index in range(6):
            square = Square(side_length=0.2).set_fill(ORANGE, 0.6)
            square.move_to([index * 0.3 - 0.75, 0.2, 0])
            self.moving.add(square)
        self.tracker = ValueTracker(1.0)
        self.add(self.stat, self.moving, self.tracker)
        self.play(
            self.moving.animate.shift(RIGHT * 1.2 + UP * 0.4),
            self.tracker.animate.set_value(3.0),
            run_time=0.8,
            rate_func=linear,
        )
        self.wait(0.2)
        self.play(self.moving.animate.shift(UP * 0.5), run_time=0.4, rate_func=linear)


class ReorderScene(Scene):
    def construct(self):
        self.colors = [RED, BLUE, ORANGE]
        self.group = VGroup(*[
            Square(side_length=0.2)
            .set_fill(color, 0.8)
            .move_to([index * 0.3, 0, 0])
            for index, color in enumerate(self.colors)
        ])
        self.add(self.group)
        self.original_order = list(self.group.submobjects)
        self.wait(0.2)
        self.group.reverse_submobjects()
        self.wait(0.2)


class CustomMobject(Mobject):
    def __init__(self):
        self.extra_value = np.array([1.0, 2.0], dtype=np.float64)
        self.extra_tag = "start"
        super().__init__()

    def advance(self, amount):
        self.extra_value[:] = self.extra_value + amount
        self.extra_tag = "changed"


def _build_scene(scene_class, **kwargs):
    scene = scene_class(
        camera_config={"fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        **kwargs,
    )
    scene.setup()
    scene.timeline.begin_recording()
    scene.construct()
    scene.timeline.finish_recording()
    return scene


class TimelineRustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(shared_renderer())

    def test_state_mapping_compatibility_and_dedup(self):
        scene = _build_scene(BusyTimelineScene)
        states = [frame.state for frame in scene.timeline.frames]
        first, second = states[0], states[1]
        self.assertEqual(list(first.mobjects_to_copies), list(second.mobjects_to_copies))
        snapshot = first.mobjects_to_copies[scene.stat]
        self.assertTrue(hasattr(snapshot, "get_points"))
        self.assertTrue(snapshot.looks_identical(snapshot))
        self.assertTrue(first.mobjects_match(first))
        scene.seek(0.0)
        self.assertEqual(first.n_changes(first), 0)
        self.assertEqual(first, first)
        self.assertIsInstance(first.effect_states, tuple)
        self.assertGreater(_phanim.timeline_stats()["live_bytes"], 0)

    def test_buffers_are_released_with_their_states(self):
        def live_blobs():
            gc.collect()
            return _phanim.timeline_stats()["live_blobs"]

        before = live_blobs()
        scene = _build_scene(BusyTimelineScene)
        states = [frame.state for frame in scene.timeline.frames]
        copies = states[-1].mobjects_to_copies
        # The states name their mobjects, and an attribute can lead back to the scene
        copies[scene.stat].scene = scene
        del scene
        self.assertGreater(live_blobs(), before)
        for state in states:
            state.release()
        del state, states
        # A copy keeps what it shows
        self.assertGreater(live_blobs(), before)
        del copies
        self.assertEqual(live_blobs(), before)

    def test_seek_restores_submobject_order(self):
        scene = _build_scene(ReorderScene)
        group = scene.group
        original = scene.original_order
        self.assertEqual(len(original), 3)
        expected = [
            rgb_to_hex(color_to_rgb(color)) for color in scene.colors
        ]

        def colors():
            return [mob.get_fill_color() for mob in group.submobjects]

        scene.seek(0.1)
        self.assertEqual(list(group.submobjects), original)
        self.assertEqual(colors(), expected)

        scene.seek(0.3)
        self.assertEqual(list(group.submobjects), original[::-1])
        self.assertEqual(colors(), expected[::-1])

    def test_branch_recording_after_seek(self):
        scene = _build_scene(BusyTimelineScene)
        scene.timeline.seek(0.4)
        scene.timeline.pause()
        scene.time = 0.4
        scene.timeline.record_frame(force=True)
        frame_count = len(scene.timeline.frames)
        times = [frame.time for frame in scene.timeline.frames]
        self.assertEqual(times, sorted(times))
        self.assertGreater(frame_count, 0)
        self.assertEqual(scene.timeline.current_index, frame_count - 1)
        scene.seek(0.2)
        scene.seek(scene.timeline.end_time)
        self.assertTrue(np.isfinite(scene.time))

    def test_slides_and_effect_state_restore(self):
        from phanimlib.renderer.postprocess import Bloom
        from tests.test_timeline import SlideDemoScene

        scene = SlideDemoScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        effect = Bloom(intensity=1.0, threshold=0.5, radius=4.0)
        scene.camera.add_post_processing_effect(effect)
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        scene.timeline.show_slide(0, play=False)
        state = scene.timeline.frames[0].state
        self.assertTrue(any(effect is item[0] for item in state.effect_states))
        scene.seek(scene.timeline.end_time)
        self.assertGreater(scene.sq.get_x(), 3.0)
        effect.set_params(intensity=2.0, threshold=0.2, radius=2.0)
        state.restore_scene(scene)
        self.assertAlmostEqual(effect.intensity, 1.0)

    def test_custom_subclass_extra_state_and_updaters(self):
        class CustomScene(Scene):
            def construct(self):
                self.custom = CustomMobject()
                self.add(self.custom)
                self.calls = 0

                def bump(mob, dt):
                    if dt > 0:
                        mob.advance(1.0)
                        self.calls += 1

                self.custom.add_updater(bump)
                self.wait(0.3)

        scene = CustomScene(
            camera_config={"fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene.timeline.finish_recording()
        state = scene.timeline.frames[0].state
        snapshot = state.mobjects_to_copies[scene.custom]
        self.assertEqual(snapshot.extra_tag, "start")
        np.testing.assert_allclose(snapshot.extra_value, [1.0, 2.0])
        scene.seek(scene.timeline.end_time)
        self.assertNotAlmostEqual(scene.custom.extra_value[0], 1.0)
        scene.seek(0.0)
        np.testing.assert_allclose(scene.custom.extra_value, [1.0, 2.0])
        self.assertEqual(scene.custom.extra_tag, "start")

    def test_static_subtree_arrays_share_rust_store_buffers(self):
        class StaticScene(Scene):
            def construct(self):
                group = VMobject()
                for index in range(20):
                    square = Square(side_length=0.2).move_to([index * 0.2 - 2, 0, 0])
                    group.add(square)
                self.group = group
                self.mover = Square(side_length=0.1).move_to([0, 1, 0])
                self.add(group, self.mover)
                self.play(self.mover.animate.shift(RIGHT), run_time=0.5, rate_func=linear)

        before = _phanim.timeline_stats()
        scene = _build_scene(StaticScene)
        stats = _phanim.timeline_stats()
        self.assertGreater(stats["dedup_hits"], before["dedup_hits"])
        # Every still square is in all of the frames, but its buffers are held once.
        per_frame_bytes = sum(
            node.data.array.nbytes + node.uniforms.array.nbytes
            for frame in scene.timeline.frames
            for root in frame.state.mobjects_to_copies.values()
            for node in root.get_family()
        )
        self.assertGreater(per_frame_bytes, 3 * (stats["live_bytes"] - before["live_bytes"]))

    def test_playback_leaves_unchanged_arrays_at_their_version(self):
        # The renderer uploads an array again, and may rebuild its acceleration
        # structure, whenever the version moves.
        class RoomScene(Scene):
            def construct(self):
                self.still = Sphere(resolution=(5, 5))
                self.mover = Sphere(resolution=(5, 5))
                self.room = PBRGroup(self.still, self.mover)
                self.add(self.room)
                self.play(self.mover.animate.shift(RIGHT), run_time=0.5, rate_func=linear)

        scene = _build_scene(RoomScene)
        timeline = scene.timeline
        first = timeline.frames[1].state.mobjects_to_copies[scene.room]
        second = timeline.frames[2].state.mobjects_to_copies[scene.room]
        self.assertIs(first.submobjects[0], second.submobjects[0])
        self.assertIsNot(first.submobjects[1], second.submobjects[1])

        timeline.seek_frame(1)
        still = (scene.still.data.version, scene.still.uniforms.version)
        moved = scene.mover.data.version
        x = scene.mover.get_x()
        timeline.seek_frame(2)
        self.assertEqual((scene.still.data.version, scene.still.uniforms.version), still)
        self.assertGreater(scene.mover.data.version, moved)
        self.assertGreater(scene.mover.get_x(), x)

    def test_seek_restores_pbr_group_material_and_members(self):
        class MaterialScene(Scene):
            def construct(self):
                self.first, self.second = Sphere(resolution=(5, 5)), Sphere(resolution=(5, 5))
                self.room = PBRGroup(
                    self.first, self.second, default_material=PBRMaterial(roughness=0.2)
                )
                self.add(self.room)
                self.wait(0.2)
                self.room.set_material(PBRMaterial(roughness=0.9))
                self.wait(0.2)
                self.room.remove(self.second)
                self.wait(0.2)

        scene = _build_scene(MaterialScene)
        for time, roughness, count in ((0.1, 0.2, 2), (0.3, 0.9, 2), (0.6, 0.9, 1), (0.1, 0.2, 2)):
            with self.subTest(time=time):
                scene.seek(time)
                self.assertEqual(len(scene.room.submobjects), count)
                self.assertAlmostEqual(scene.room.default_material.roughness, roughness)
                for member in scene.room.submobjects:
                    self.assertAlmostEqual(
                        float(member.uniforms["pbr_params"][1]), roughness, places=5
                    )

    def test_changes_which_no_assignment_shows_are_recorded(self):
        class InPlaceScene(Scene):
            def construct(self):
                self.line = Line()
                self.styled = Square()
                self.styled._shader_style_slots = set()
                self.zone = self.add_zone("zone", move_camera=False)
                self.add(self.line, self.styled)
                self.seen = []
                for _ in range(3):
                    self.seen.append((
                        self.line.start.copy(), self.line.get_points().copy(),
                        set(self.styled._shader_style_slots), list(self.zone.subzones),
                    ))
                    self.wait(0.2)
                    self.line.start[0] -= 1
                    self.line.data["point"][::2] += 1
                    self.styled._shader_style_slots.add(len(self.seen))
                    self.zone.add_subzone(move_camera=False)

        scene = _build_scene(InPlaceScene)
        for index in (0, 2, 1, 0):
            with self.subTest(play=index):
                scene.seek(0.2 * index + 0.1)
                start, points, slots, subzones = scene.seen[index]
                np.testing.assert_array_equal(scene.line.start, start)
                np.testing.assert_array_equal(scene.line.get_points(), points)
                self.assertEqual(scene.styled._shader_style_slots, slots)
                self.assertEqual(list(scene.zone.subzones), subzones)

    def test_seek_restores_children_which_were_replaced(self):
        class ReplacedScene(Scene):
            def construct(self):
                self.old, self.new = Square(), Circle()
                self.group = VGroup(self.old)
                self.counter = Integer(1)
                self.add(self.group, self.counter)
                self.play(self.counter.animate.set_value(120), run_time=0.5)
                self.group.replace_submobject(0, self.new)
                self.points = self.new.get_points().copy()
                self.wait(0.2)

        scene = _build_scene(ReplacedScene)
        digits = []
        for time in (0.1, 0.6, 0.1, 0.3):
            scene.seek(time)
            with self.subTest(time=time):
                child = scene.old if time < 0.5 else scene.new
                self.assertEqual(list(scene.group.submobjects), [child])
                # A child out of the scene is not written to
                np.testing.assert_array_equal(scene.new.get_points(), scene.points)
            digits.append(list(scene.counter.submobjects))
        # The digits of that frame are gone, and those made for them stay in use
        self.assertTrue(set(digits[2]) & set(digits[3]))

    def test_only_types_with_a_copy_of_their_own_are_copied(self):
        """A new type in this list is copied in full at every frame."""
        def subclasses(cls):
            for child in cls.__subclasses__():
                yield child
                yield from subclasses(child)

        import phanimlib  # noqa: F401
        from phanimlib._engine.frames import has_own_methods

        found = {
            cls.__name__ for cls in subclasses(Mobject)
            if cls.__module__.startswith("phanimlib.")
            and has_own_methods(cls)
            and not any(map(has_own_methods, cls.__bases__))
        }
        self.assertEqual(found, {"FieldLines"})

    def test_check_mode_notices_a_missed_change(self):
        from phanimlib._engine import frames, storage, timeline_check

        scene = _build_scene(BusyTimelineScene)
        with patch.object(frames, "CHECK", True):
            scene.get_state()
            scene.stat.tag = "seen"
            scene.get_state()
            scene.stat.tag = "missed"
            storage.changed_members.clear()
            with self.assertRaisesRegex(timeline_check.TimelineMismatch, "tag"):
                scene.get_state()


if __name__ == "__main__":
    unittest.main()
