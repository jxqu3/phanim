"""The times behind the profiler tab of the debug window."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity
from phanimlib import *
from phanimlib.scene import profiler as profiler_module
from phanimlib.scene.profiler import Profiler, playing, section, stop_building, waiting


class ProfilerCase(unittest.TestCase):
    """Measures with a clock that only moves when it is told to, in milliseconds."""

    def setUp(self):
        self.now = 0
        clock = patch.object(profiler_module, "perf_counter", lambda: self.now / 1000)
        clock.start()
        self.addCleanup(clock.stop)
        self.profiler = Profiler()
        self.profiler.start()
        self.addCleanup(self.profiler.stop)
        self.names = []

    def work(self, milliseconds):
        self.now += milliseconds

    def end_frame(self):
        """The times of a frame as ``{"path/of/section": (milliseconds, calls)}``."""
        _, names, times = self.profiler.end_frame()
        for parent, name in names:
            self.names.append(name if parent is None else f"{self.names[parent]}/{name}")
        return {self.names[index]: (round(ms, 6), calls) for index, ms, calls in times}


class SectionTests(ProfilerCase):
    def test_sections_nest_and_add_up_until_the_frame_ends(self):
        for _ in range(2):
            with section("outer"):
                self.work(1)
                with section("inner"):
                    self.work(2)
        self.work(4)
        self.assertEqual(self.end_frame(), {
            "playback": (10, 0),
            "playback/outer": (6, 2),
            "playback/outer/inner": (4, 2),
        })
        # The next frame starts from zero, and only sends what is new
        with section("outer"):
            self.work(1)
        self.assertEqual(self.end_frame(), {"playback": (1, 0), "playback/outer": (1, 1)})
        self.assertEqual(len(self.names), 5)

    def test_an_exception_closes_what_it_leaves(self):
        with self.assertRaises(KeyError):
            with section("outer"), section("inner"):
                self.work(1)
                raise KeyError
        with section("after"):
            self.work(1)
        times = self.end_frame()
        self.assertEqual(times["playback/outer/inner"], (1, 1))
        self.assertEqual(times["playback/after"], (1, 1))

    def test_a_section_goes_on_when_a_frame_ends_in_it(self):
        with section("outer"):
            self.work(1)
            first = self.end_frame()
            self.work(2)
        self.assertEqual(first, {"playback": (1, 0), "playback/outer": (1, 0)})
        self.assertEqual(self.end_frame(), {"playback": (2, 0), "playback/outer": (2, 1)})

    def test_waiting_counts_for_no_open_section(self):
        with section("outer"):
            self.work(1)
            with waiting():
                self.work(10)
            self.work(2)
        self.assertEqual(self.end_frame(), {
            "playback": (3, 0), "playback/outer": (3, 1), "waiting": (10, 1),
        })

    def test_measuring_can_begin_and_end_within_sections(self):
        self.profiler.stop()
        with section("not measured"):
            self.profiler.start()
            with section("inner"):
                self.work(1)
        self.assertEqual(self.end_frame(), {"playback": (1, 0), "playback/inner": (1, 1)})
        with section("stopped"):
            self.profiler.stop()
            self.profiler.start()
            with section("inner"):
                self.work(1)
        self.assertEqual(self.end_frame(), {"playback": (1, 0), "playback/inner": (1, 1)})

    def test_a_round_that_draws_nothing_is_part_of_no_frame(self):
        def one_round(draws):
            with section("events"):
                self.work(1)
            frame = self.end_frame() if draws else None
            with waiting():
                self.work(10)
            self.profiler.end_loop()
            return frame

        one_round(True)
        one_round(False)
        one_round(False)
        self.assertEqual(one_round(True), {"playback": (1, 0), "playback/events": (1, 1)})


class BuildingTests(ProfilerCase):
    def test_a_build_and_the_playback_in_its_breaks_are_kept_apart(self):
        with playing():
            pass
        self.end_frame()
        with section("updaters"):
            self.work(5)
            with playing():
                with section("drawing"):
                    self.work(1)
                frame = self.end_frame()
                self.work(2)
            self.work(3)
        self.assertEqual(frame, {
            "building": (5, 0), "building/updaters": (5, 0),
            "playback": (1, 0), "playback/drawing": (1, 1),
        })
        stop_building()
        self.work(4)
        self.assertEqual(self.end_frame(), {
            "building": (3, 0), "building/updaters": (3, 1), "playback": (6, 0),
        })

    def test_measuring_can_begin_while_the_window_is_served(self):
        self.profiler.stop()
        with section("updaters"):
            with playing():
                self.profiler.start()
                self.work(1)
            self.work(2)
        self.assertEqual(self.end_frame()["playback"], (1, 0))
        with playing():
            self.work(1)
            self.assertEqual(self.end_frame(), {"playback": (1, 0)})


class NameTests(ProfilerCase):
    def test_updaters_and_scopes_have_rows_with_a_name(self):
        scene = Scene(window=None, camera_config={"resolution": (64, 36)})
        dots = [Dot() for _ in range(3)]

        def follow(mob):
            with scene.profile("physics"):
                self.work(2)

        def make():
            return Square()

        for dot in dots:
            dot.add_updater(follow, call=False)
        dots[0].add_updater(lambda mob, dt: None, call=False)
        scene.add(*dots, always_redraw(make))
        self.end_frame()
        scene.update_mobjects(0.1)
        times = self.end_frame()
        start = "playback/updaters/"
        self.assertEqual(times[start + "follow on Dot"], (6, 3))
        self.assertEqual(times[start + "follow on Dot/physics"], (6, 3))
        self.assertIn(start + "always_redraw(make) on Square", times)
        self.assertTrue(any(
            name.startswith(start + "lambda in test_profiler.py:") for name in times
        ))


@unittest.skipUnless(parity.gpu_available(), "no GPU adapter available")
class RendererTimeTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(resolution=(640, 360), samples=4)
        self.native = self.camera.renderer.native
        if not self.native.set_gpu_timing(True):
            self.skipTest("the GPU cannot time")
        self.addCleanup(self.native.set_gpu_timing, False)
        self.square = Square(fill_opacity=1)

    def draw(self, number):
        self.native.set_frame_number(number)
        self.camera.capture(self.square.shift(0.01 * RIGHT))

    def test_gpu_times_come_with_the_number_of_their_frame(self):
        self.native.set_gpu_timing(True, wait=False)
        # More at once than there is room for, which leaves some out
        for number in range(100, 140):
            self.draw(number)
        arrived = []
        deadline = time.monotonic() + 5
        while (not arrived or arrived[-1][0] < 139) and time.monotonic() < deadline:
            arrived += self.native.take_gpu_timings()
            if not arrived:
                continue
            # The last one may have been left out
            time.sleep(0.05)
            more = self.native.take_gpu_timings()
            arrived += more
            if not more:
                break
        numbers = [number for number, _ in arrived]
        self.assertTrue(numbers)
        self.assertEqual(numbers, sorted(set(numbers)))
        self.assertTrue(set(numbers) <= set(range(100, 140)))
        # There is room again
        self.draw(200)
        while not (arrived := self.native.take_gpu_timings()) and time.monotonic() < deadline:
            time.sleep(0.01)
        (number, sections), = arrived
        self.assertEqual(number, 200)
        self.assertEqual([name for name, _ in sections][-2:], ["scene", "post/tone curve"])
        self.assertGreater(sum(ms for _, ms in sections), 0)

    def test_waiting_for_the_times_misses_no_frame(self):
        self.camera.post_processing_effects = [Bloom()]
        for number in range(12):
            self.draw(number)
        times = self.camera.renderer.gpu_timings()
        self.assertEqual(times, self.camera.renderer.gpu_timings())
        self.assertGreater(times["scene"], 0)
        # Without the parts of the effects, whose sum it has
        self.assertIn("post", times)
        self.assertFalse(any("/" in name for name in times))

    def test_the_stages_on_the_cpu_cover_the_call(self):
        self.native.set_cpu_timing(True)
        self.addCleanup(self.native.set_cpu_timing, False)
        self.draw(0)
        stages = self.native.cpu_timings()
        names = [name for name, _ in stages]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual((names[0], names[-1]), ("reading inputs", "tidying up"))
        self.assertGreater(sum(ms for _, ms in stages), 0)


if __name__ == "__main__":
    unittest.main()
