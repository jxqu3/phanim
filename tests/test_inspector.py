"""What the renderer, scene and memory tabs of the debug window show.

That collecting it leaves a scene as it is, is checked with a preview in ``test_reload.py``.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity
from phanimlib import *
from phanimlib.scene import inspector as inspector_module
from phanimlib.scene.inspector import Inspector, memory_page, renderer_page


class CopiedGroup(VGroup):
    """A type with its own copy method, which frames hold as a copy."""

    def copy(self, *args, **kwargs):
        return super().copy(*args, **kwargs)


class SmoothScene(Scene):
    samples = 4


class TreeTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene(window=None, camera_config={"resolution": (64, 36)})
        self.inspector = Inspector()

    def rows(self):
        return self.inspector.scene_page(self.scene)[1]

    def row(self, kind):
        return next(row for row in self.rows() if row.kind == kind)

    def show_recorded(self):
        """Show the scene as it was recorded, as playback does."""
        self.scene.timeline.shown_state = self.scene.get_state()

    def test_live_and_recorded_mobjects_give_the_same_tree(self):
        group = VGroup(Dot(), CopiedGroup(Square(), Circle()))
        group.inner = group[1]
        self.scene.group = group
        self.scene.add(group.add_updater(lambda mob: mob, call=False), ValueTracker(1))
        self.inspector.toggle(self.row("VGroup").id)
        live = self.rows()
        self.show_recorded()
        # What is on screen counts, not what the scene has become since
        group.set_submobjects([])
        group.clear_updaters()
        recorded = self.rows()

        def shown(rows):
            return [row._replace(id=0, name="") for row in rows]

        kinds = [(row.depth, row.kind) for row in live if row.kind != "CameraFrame"]
        self.assertEqual(kinds, [
            (0, "VGroup"), (1, "Dot"), (1, "CopiedGroup"), (0, "ValueTracker"),
        ])
        self.assertEqual(shown(recorded), shown(live))
        row = next(row for row in recorded if row.kind == "VGroup")
        self.assertEqual((row.name, row.parts, row.updaters), ("self.group", 2, 1))
        self.assertFalse(row.is_drawn)
        dot = next(row for row in recorded if row.kind == "Dot")
        self.assertTrue(dot.is_drawn and dot.points == Dot().get_num_points())

    def test_the_parts_of_a_copy_stay_open_from_frame_to_frame(self):
        self.scene.add(CopiedGroup(VGroup(Square()), Dot()))
        self.show_recorded()
        self.inspector.toggle(self.row("CopiedGroup").id)
        self.inspector.toggle(self.row("VGroup").id)
        self.assertEqual(self.row("Square").depth, 2)
        # Another frame has another copy
        self.show_recorded()
        self.assertEqual(self.row("Square").depth, 2)

    def test_long_lists_are_cut_off_and_searched_to_the_end(self):
        most = inspector_module._MOST_ROWS
        parts = VGroup(*(Dot() for _ in range(most + 50)))
        parts[-1].add(Square())
        self.scene.add(parts, Zone("lower left", ORIGIN))
        self.inspector.toggle(self.row("VGroup").id)
        rows = self.rows()
        self.assertEqual([row.more for row in rows if row.more], [50])
        self.assertLess(len(rows), most + 10)
        for shown in ("live", "recorded"):
            if shown == "recorded":
                self.show_recorded()
            with self.subTest(shown):
                self.inspector.search_for("SQUARE")
                (found,) = self.rows()
                self.assertEqual((found.kind, found.name), ("Square", "in VGroup > Dot"))
                self.inspector.search_for("lower")
                self.assertEqual([row.kind for row in self.rows()], ["Zone"])
                self.inspector.search_for("dot")
                rows = self.rows()
                self.assertEqual((len(rows), rows[-1].more), (most + 1, 50))

    def test_a_tab_waits_for_a_new_picture_and_for_its_turn(self):
        pages = []
        window = SimpleNamespace(show_scene=lambda *page: pages.append(page))
        now = 0.0
        clock = SimpleNamespace(perf_counter=lambda: now)
        with patch.object(inspector_module, "time", clock):
            def show(at, tab="scene"):
                nonlocal now
                now = at
                self.inspector.show(tab, self.scene, window)
                return len(pages)

            self.assertEqual(show(1.0, tab="profiler"), 0)
            self.assertEqual(show(1.0), 1)
            self.assertEqual(show(2.0), 1)
            self.inspector.is_outdated = True
            self.assertEqual(show(2.0), 2)
            self.inspector.is_outdated = True
            self.assertEqual(show(2.1), 2)
            self.assertEqual(show(2.3), 3)
            # What the user asks for does not wait
            self.inspector.search_for("dot")
            self.assertEqual(show(2.31), 4)


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class RendererTests(unittest.TestCase):
    def setUp(self):
        self.scene = SmoothScene(window=None, camera_config={"resolution": (640, 360)})
        self.camera = self.scene.camera
        self.native = self.camera.renderer.native

    def draw(self):
        self.camera.capture(*self.scene.mobjects)

    def memory(self):
        """The bytes in use by group."""
        report = self.native.memory_report()
        if report is None:
            self.skipTest("the graphics API does not tell what is in use")
        parts, used, reserved = report
        self.assertEqual(sum(size for *_, size in parts), used)
        self.assertGreaterEqual(reserved, used)
        groups = {}
        for group, _, _, size in parts:
            groups[group] = groups.get(group, 0) + size
        return groups

    def test_draw_counts_of_known_meshes(self):
        # Two triangles for each of the 21 x 11 points, those at the edges without any area. They
        # are in the scene, the prepass and its depths, and the maps of two lights.
        self.scene.add(*(
            Sphere(resolution=(21, 11)).shift(x * RIGHT).set_pbr(roughness=0.5) for x in (0, 3)
        ))
        self.camera.set_pbr_quality("high", gi=False)
        self.camera.rim_light.shadow = False
        self.draw()
        passes, reused = self.native.draw_stats()
        self.assertFalse(reused)
        self.assertEqual(dict((name, rest) for name, *rest in passes), {
            "shadow": [4, 1848, 5544],
            "prepass": [2, 924, 2772],
            "depth": [2, 924, 2772],
            "scene": [2, 924, 2772],
        })
        for _ in range(4):
            self.draw()
        passes, reused = self.native.draw_stats()
        # The counts stay while the commands are used again. The maps are not drawn again.
        self.assertTrue(reused)
        self.assertEqual([name for name, *_ in passes], ["prepass", "depth", "scene"])
        self.assertEqual(passes[-1], ("scene", 2, 924, 2772))

    def test_memory_of_known_size(self):
        self.scene.add(Square())
        self.draw()
        before = self.memory()
        # Color and depth with 4 samples, one resolved, and the output
        pixels = 640 * 360
        targets = pixels * (4 * 8 + 4 * 4 + 8 + 4)
        self.assertLess(abs(before["frame targets"] / targets - 1), 0.1)

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "image.png"
        Image.new("RGBA", (1024, 1024)).save(path)
        self.camera.enable_shadows(resolution=1024)
        self.scene.add(Sphere(), ImageMobject(str(path)))
        self.draw()
        after = self.memory()
        self.assertLess(abs(after["textures"] / (4 * 1024 ** 2) - 1), 0.1)
        # Three maps, and their smaller levels
        shadows = 3 * 1024 ** 2 * 4 + 3 * 512 ** 2 * 4 * 4 / 3
        self.assertLess(abs(after["shadow maps"] / shadows - 1), 0.1)

    def test_every_large_allocation_has_a_group(self):
        self.camera.set_pbr_quality("low")
        self.camera.post_processing_effects = [Bloom()]
        self.scene.add(
            Sphere().set_pbr(emission=WHITE, emission_strength=4),
            PBRGroup(Sphere(), ray_tracing="auto").shift(3 * RIGHT),
        )
        self.draw()
        parts, *_ = self.native.memory_report() or ((), 0, 0)
        unknown = [
            (label, size) for group, label, _, size in parts
            if group == "other" and label.startswith("phanim") and size > 2 ** 18
        ]
        self.assertEqual(unknown, [])
        voxels = sum(size for group, *_, size in parts if group == "voxels")
        if parts and self.native.voxel_bytes():
            self.assertLess(abs(voxels / self.native.voxel_bytes() - 1), 0.05)

    def test_the_settings_are_those_of_the_frame(self):
        self.assertIsNone(renderer_page(self.scene))
        self.scene.add(Sphere().set_pbr(roughness=0.5))
        self.camera.set_pbr_quality("medium")
        self.camera.post_processing_effects = [Bloom()]
        self.draw()
        self.camera.set_pbr_quality("off")
        self.camera.post_processing_effects = []
        groups, passes, _ = renderer_page(self.scene)
        facts = {name: value for _, group in groups for name, value, _ in group}
        self.assertEqual(facts["size"], "640x360")
        self.assertEqual(facts["antialiasing"], "4 samples")
        self.assertEqual(facts["PBR quality"], "medium")
        self.assertEqual(facts["shadow maps"], "3 of 2048x2048")
        self.assertEqual(facts["effects"], "Bloom")
        self.assertIn("scene", [name for name, *_ in passes])

    def test_the_memory_of_recorded_frames(self):
        _, before, budget, gpu = memory_page(self.scene)
        self.assertEqual(budget, manim_config.timeline.memory_budget_mb * 1024 ** 2)
        dots = VMobject().set_points(np.random.random((30001, 3)))
        self.scene.timeline.enabled = True
        self.scene.add(dots)
        self.scene.timeline.record_frame()
        facts, after, *_ = memory_page(self.scene)
        size = dots.data.array.nbytes
        self.assertGreaterEqual(after - before, size)
        self.assertLess(after - before, 1.1 * size)
        self.assertEqual(facts[0][1], str(len(self.scene.timeline.frames)))


if __name__ == "__main__":
    unittest.main()
