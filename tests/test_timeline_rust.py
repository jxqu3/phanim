import gc
import unittest

import numpy as np

from phanimlib import _phanim
from phanimlib.constants import BLUE, ORANGE, RED, RIGHT, UP
from phanimlib.mobject.geometry import Square
from phanimlib.mobject.mobject import Mobject, PBRGroup, PBRMaterial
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

    def setUp(self):
        _phanim.snapshot_clear()

    def tearDown(self):
        gc.collect()
        _phanim.snapshot_clear()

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
        stats = _phanim.snapshot_stats()
        self.assertGreater(stats["live_bytes"], 0)

    def test_snapshots_are_released_with_their_states(self):
        from phanimlib._engine.snapshot import clear_snapshot_store

        clear_snapshot_store()
        scene = _build_scene(BusyTimelineScene)
        self.assertGreater(_phanim.snapshot_stats()["snapshots"], 0)

        states = [frame.state for frame in scene.timeline.frames]
        del scene
        gc.collect()
        # The states still hold their shells.
        self.assertGreater(_phanim.snapshot_stats()["snapshots"], 0)

        del states
        gc.collect()
        self.assertEqual(_phanim.snapshot_stats()["snapshots"], 0)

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

        scene = _build_scene(StaticScene)
        stats = dict(_phanim.snapshot_stats())
        self.assertGreater(stats["dedup_hits"], 0)
        self.assertGreater(stats["dedup_bytes_saved"], 0)
        # Every static square is repeated in the recorded frames, but the store
        # holds only one canonical copy of each repeated buffer.
        frame_states = [frame.state for frame in scene.timeline.frames]
        unique_bytes = stats["live_bytes"]
        per_frame_bytes = sum(
            node.data._length * node.data._dtype.itemsize
            + node.uniforms._length * node.uniforms._dtype.itemsize
            for state in frame_states
            for root in state.mobjects_to_copies.values()
            for node in root.get_family()
            if hasattr(node.data, "_length")
        )
        self.assertGreater(per_frame_bytes, unique_bytes)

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


if __name__ == "__main__":
    unittest.main()
