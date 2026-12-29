"""Hot reload: noticing saves, and the old preview which stays while a scene is rebuilt.

The real loop of ``run_scenes`` runs on a window without a surface. A test is a
generator which acts as the user: it goes on by one step whenever the window is asked for
its events, and the window closes when it ends.
"""

import contextlib
import io
import os
import random
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from phanimlib import _phanim
from phanimlib.camera.camera import Camera
from phanimlib.config import manim_config
from phanimlib.event_handler import EVENT_DISPATCHER
from phanimlib.scene import fast_forward, profiler, reload
from phanimlib.scene.reload import SourceWatcher
from phanimlib.scene.scene import Scene
from phanimlib.utils.directories import get_shader_dir
from phanimlib.utils.rate_functions import smooth
from phanimlib.window import Window

HELPER = "phanim_reload_test_helper"
# A scene whose build can be slowed down, so that there is time to use the old one
SCENE = """
from phanimlib import *
import time

class Example(Scene):
    version = {version}

    def construct(self):
        dot = Dot().add_updater(lambda mob, dt: time.sleep({delay}))
        self.add(dot)
        self.play(dot.animate.shift(RIGHT), run_time={run_time})
{extra}
"""


def scene_code(version, delay=0.0, run_time=0.2, extra=""):
    return SCENE.format(
        version=version, delay=delay, run_time=run_time,
        extra=textwrap.indent(textwrap.dedent(extra), " " * 8),
    )


class _Surface:
    """What ``Window`` asks of the Rust window host."""

    def __init__(self):
        self.is_closing = False
        self.title = ""
        self.script = None
        self.events = []
        self.deadline = time.monotonic() + 30
        self.failure = None
        self.section_names, self.profile = [], []
        self.scene_pages = []

    def physical_size(self):
        return (64, 36)

    logical_size = physical_size

    def set_title(self, title):
        self.title = title

    def poll_events(self):
        if self.script is not None and not self.is_closing:
            try:
                if time.monotonic() > self.deadline:
                    self.script.throw(TimeoutError("the reload never got here"))
                next(self.script)
            except StopIteration:
                self.is_closing = True
            except BaseException as error:
                self.failure = error
                self.is_closing = True
        events, self.events = self.events, []
        return events

    def set_overlay_state(self, **_state):
        pass

    def add_profile(self, number, names, times):
        self.section_names.extend(name for _, name in names)
        self.profile.append((number, {self.section_names[index] for index, *_ in times}))

    def show_scene(self, _facts, rows, _search):
        self.scene_pages.append([(row.depth, row.kind) for row in rows])

    def destroy(self):
        self.is_closing = True


class _FakeWindow(Window):
    native = None

    def __init__(self, **_kwargs):
        from phanimlib import _phanim
        from phanimlib.window import _RustCanvasShim

        if _FakeWindow.native is None:
            _FakeWindow.native = _phanim.RustRenderer(get_shader_dir(), True, None)
        self.surface = self._rust = _Surface()
        self._native_renderer = _FakeWindow.native
        self.scene = self.kept_preview = self.frame_view = None
        self.pressed_keys = set()
        self.pointer_position = [0, 0]
        self.undrawn_event = True
        self.canvas = _RustCanvasShim(self)
        self._ready = True
        self.drawn = []

    def press(self, key):
        self.surface.events.append(("key_down", {"key": key, "modifiers": ()}))


class HotReloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "scene_file.py"
        self.saves = 0
        run_config = dict(manim_config.run)

        def restore():
            manim_config.run.clear()
            manim_config.run.update(run_config)

        self.addCleanup(restore)
        sys.path.insert(0, str(self.folder))
        self.addCleanup(sys.path.remove, str(self.folder))
        self.addCleanup(sys.modules.pop, HELPER, None)

    def save(self, code, path=None):
        path = path or self.path
        path.write_text(code, encoding="utf-8")
        # Two saves of one size can fall within one step of the file system's clock
        self.saves += 1
        stamp = time.time() + self.saves
        os.utime(path, (stamp, stamp))

    def preview(self, script, **scene_config):
        """Run the loop with ``script(window)`` as the user, and return what was printed."""
        # Imported here, since it adds names to the package that test_public_api checks
        import phanimlib.__main__ as cli

        window = _FakeWindow()
        window.surface.script = script(window)
        manim_config.run.update(
            file_name=str(self.path), scene_names=["Example"],
            show_in_window=True, is_reload=False, embed_line=None,
        )

        def present(camera):
            window.drawn.append(camera)
            window.note_frame_presented()

        # phanimlib takes the flags of the test runner for its own, such as -s
        config = {
            **manim_config.scene, "skip_animations": False, "start_at_animation_number": None,
            "file_writer_config": {"save_last_frame": False}, **scene_config,
        }
        output = io.StringIO()
        with (
            patch.object(cli, "Window", lambda **kwargs: window),
            patch.object(manim_config, "scene", config),
            patch.object(Camera, "_present_rust_frame", present),
            contextlib.redirect_stdout(output),
            contextlib.redirect_stderr(output),
        ):
            cli.run_scenes()
        if window.surface.failure is not None:
            print(output.getvalue(), file=sys.stderr)
            raise window.surface.failure
        self.assertIsNone(window.kept_preview)
        return output.getvalue()

    @staticmethod
    def until(condition):
        while not condition():
            yield

    def finished(self, window, version):
        """Wait until this version is on screen with its whole timeline."""
        yield from self.until(lambda: (
            window.scene is not None
            and getattr(window.scene, "version", None) == version
            and not window.scene.timeline.is_live
            and window.kept_preview is None
        ))

    def test_old_preview_can_be_used_until_the_new_one_is_built(self):
        self.save(scene_code(1, run_time=1))

        def user(window):
            yield from self.finished(window, 1)
            old = window.scene
            old.timeline.pause()
            old.timeline.seek(0.9)
            self.save(scene_code(2, delay=0.02, run_time=1))
            yield from self.until(lambda: window.kept_preview is not None)
            self.assertIs(window.scene, old)
            self.assertIn("reloading", window.surface.title)
            random.seed(7)
            window.drawn.clear()
            start = old.timeline.current_index
            window.press(",")
            window.press(",")
            yield from self.until(lambda: old.timeline.current_index == start - 2 and window.drawn)
            self.assertIsNotNone(window.kept_preview)
            # Drawn by nobody else
            self.assertEqual(set(window.drawn), {old.camera})
            yield from self.until(lambda: window.kept_preview is None)
            # Taken over once that far, with the rest still to be built
            self.assertIsNot(window.scene, old)
            self.assertTrue(window.scene.timeline.is_live)
            # Where the user went meanwhile, not where they were at the save
            self.assertEqual(window.scene.timeline.current_index, start - 2)
            yield from self.finished(window, 2)
            self.assertEqual(window.scene.timeline.current_index, start - 2)
            self.assertFalse(window.scene.timeline.is_playing)
            self.assertEqual(window.surface.title, "Example")
            window.drawn.clear()
            window.press("Home")
            yield from self.until(lambda: window.drawn)
            self.assertEqual(set(window.drawn), {window.scene.camera})

        self.preview(user)

    def test_the_profiler_goes_on_across_a_reload(self):
        self.save(scene_code(1, run_time=1))

        def user(window):
            yield from self.finished(window, 1)
            window.surface.events.append(("debug_view", {"tab": "profiler"}))
            window.scene.timeline.play()
            yield from self.until(lambda: len(window.surface.profile) > 5)
            self.assertFalse(any("building" in names for _, names in window.surface.profile))
            self.save(scene_code(2, delay=0.02, run_time=1))
            yield from self.until(lambda: window.kept_preview is not None)
            seen = len(window.surface.profile)
            window.scene.timeline.play()
            yield from self.until(lambda: window.kept_preview is None)
            during = [names for _, names in window.surface.profile[seen:]]
            self.assertTrue(any({"building", "playback"} <= names for names in during))
            yield from self.finished(window, 2)
            seen = len(window.surface.profile)
            window.scene.timeline.play()
            yield from self.until(lambda: len(window.surface.profile) > seen + 5)
            after = [names for _, names in window.surface.profile[seen + 2:]]
            self.assertFalse(any("building" in names for names in after))
            numbers = [number for number, _ in window.surface.profile]
            self.assertEqual(numbers, list(range(len(numbers))))
            # Closed, it measures nothing more
            window.surface.events.append(("debug_view", {"tab": None}))
            yield from self.until(lambda: window.debug_tab is None)
            self.assertIsNone(profiler.active)

        # Without a GPU device of the window there are no GPU times to send
        with patch.object(_FakeWindow, "_time_renderer", lambda window: None):
            self.preview(user)

    def test_the_scene_tab_leaves_the_recorded_frames_as_they_are(self):
        self.save(scene_code(1, delay=0.005, run_time=0.5, extra="""
            group = Group(Square(), Zone("inner", ORIGIN), Text("a b"))
            group[0].add_updater(lambda mob: mob.shift(0.1 * RIGHT))
            self.add(group)
            self.play(group.animate.rotate(1), run_time=0.5)
            self.remove(dot)
            self.wait(0.2)
        """))
        recorded = {}

        def user(window, watched):
            yield from self.until(
                lambda: window.scene and len(window.scene.timeline.frames) > 10
            )
            timeline = window.scene.timeline
            if watched:
                window.surface.events.append(("debug_view", {"tab": "scene"}))
                yield from self.until(lambda: window.surface.scene_pages)
                # As often as possible, with everything open
                inspector = window._inspector
                show = inspector.show

                def show_all(tab, scene, rust_window):
                    inspector._show_soon()
                    if scene is not None:
                        inspector._open.update(
                            row.id for row in inspector.scene_page(scene)[1]
                        )
                    show(tab, scene, rust_window)

                inspector.show = show_all
            timeline.pause()
            for index in (2, 8, 5):
                timeline.seek_frame(index)
                yield
            self.assertTrue(timeline.is_live)
            timeline.play()
            yield from self.finished(window, 1)
            for index in (0, 40, 20, len(timeline.frames) - 1):
                timeline.seek_frame(index)
                yield
            recorded[watched] = [
                (frame.time, [
                    (node.attributes.record.type.__name__, node.blob_bytes(0), node.blob_bytes(1))
                    for node in _phanim.timeline_family(frame.state._recorded_nodes())
                ])
                for frame in timeline.frames
            ]
            if watched:
                pages = window.surface.scene_pages
                self.assertTrue(any((1, "Square") in page for page in pages))
                self.assertGreater(len(pages), 20)

        for watched in (False, True):
            self.preview(lambda window: user(window, watched))
        self.assertGreater(len(recorded[True]), 40)
        self.assertEqual(recorded[True], recorded[False])

    def test_open_mobjects_stay_open_across_a_reload(self):
        extra = "self.add(VGroup(Dot()), VGroup(Square(), Circle()))"
        self.save(scene_code(1, extra=extra))

        def user(window):
            yield from self.finished(window, 1)
            window.scene.timeline.seek_to_end()
            window.surface.events.append(("debug_view", {"tab": "scene"}))
            yield from self.until(lambda: window.surface.scene_pages)
            rows = window._inspector.scene_page(window.scene)[1]
            second = [row for row in rows if row.kind == "VGroup"][1]
            window.surface.events.append(("page_request", {"toggle": second.id}))
            yield from self.until(lambda: (1, "Square") in window.surface.scene_pages[-1])
            self.save(scene_code(2, extra=extra))
            yield from self.finished(window, 2)
            window.scene.timeline.seek_to_end()
            window.surface.scene_pages.clear()
            window.note_event()
            yield from self.until(lambda: window.surface.scene_pages)
            page = window.surface.scene_pages[-1]
            self.assertIn((1, "Square"), page)
            self.assertNotIn((1, "Dot"), page)

        self.preview(user)

    def test_playback_goes_on_across_a_reload(self):
        self.save(scene_code(1, run_time=2))

        def user(window):
            yield from self.finished(window, 1)
            window.scene.timeline.rewind()
            window.scene.timeline.play()
            old = window.scene
            self.save(scene_code(2, run_time=2, delay=0.001))
            yield from self.until(lambda: window.scene is not old and window.scene is not None)
            start = window.scene.timeline.current_time
            yield from self.until(lambda: window.scene.timeline.current_time > start)
            self.assertTrue(window.scene.timeline.is_playing)

        self.preview(user)

    def test_a_save_during_the_first_run_keeps_what_was_recorded(self):
        self.save(scene_code(1, run_time=5))

        def user(window):
            yield from self.until(lambda: window.scene and len(window.scene.timeline.frames) > 10)
            old = window.scene
            # Scrubbed back, so that a frame recorded now would cut off the others
            old.timeline.pause()
            old.timeline.seek_frame(3)
            count = len(old.timeline.frames)
            self.save(scene_code(2, delay=0.02))
            yield from self.until(lambda: window.kept_preview is not None)
            self.assertGreaterEqual(len(old.timeline.frames), count)
            self.assertEqual(old.timeline.current_index, 3)
            yield from self.finished(window, 2)
            self.assertAlmostEqual(window.scene.timeline.current_time, 3 / 60)

        self.preview(user)

    def test_scrubbing_during_a_live_run_does_not_disturb_it(self):
        def user(window):
            yield from self.until(
                lambda: window.scene is not None and len(window.scene.timeline.frames) > 10
            )
            scene, timeline = window.scene, window.scene.timeline
            self.assertTrue(timeline.is_live)
            timeline.pause()
            dot, count = scene.mobjects[-1], len(timeline.frames)
            for index in (2, 7, 4):
                timeline.seek_frame(index)
                yield
                self.assertEqual(timeline.current_index, index)
                self.assertIs(timeline.shown_state, timeline.frames[index].state)
            # The scene is built on meanwhile
            yield from self.until(lambda: not timeline.is_live)
            self.assertEqual(timeline.current_index, 4)
            self.assertGreater(len(timeline.frames), count)
            self.assertEqual(timeline.frame_times, sorted(set(timeline.frame_times)))
            self.assertAlmostEqual(timeline.end_time, 0.6)
            for index in (4, count, len(timeline.frames) - 1):
                scene.seek(timeline.frame_times[index])
                expected = smooth(timeline.frame_times[index] / 0.6)
                self.assertAlmostEqual(dot.get_x(), expected, places=5)

        self.save(scene_code(1, run_time=0.6, delay=0.02))
        self.preview(user)

    def test_playback_waits_for_the_build_and_goes_on(self):
        def user(window):
            yield from self.until(lambda: window.scene and len(window.scene.timeline.frames) > 1)
            scene, timeline = window.scene, window.scene.timeline
            yield from self.until(lambda: timeline.at_end)
            self.assertTrue(timeline.building and timeline.is_playing)
            reached = timeline.current_index
            yield from self.until(lambda: timeline.current_index > reached)
            self.assertIs(window.scene, scene)

        # Built more slowly than it plays
        self.save(scene_code(1, run_time=0.3, delay=0.02))
        self.preview(user)

    def test_the_end_of_a_scene_built_faster_than_it_plays(self):
        self.save(scene_code(1, run_time=60))
        for at_build in (True, False):

            def user(window):
                yield from self.until(lambda: window.scene and window.scene.timeline.frames)
                timeline = window.scene.timeline
                if at_build:
                    # Stay at the front of the build until there is no more
                    yield from self.until(
                        lambda: timeline.seek_to_end() or not timeline.is_live
                    )
                yield from self.finished(window, 1)
                if not at_build:
                    window.press("End")
                yield from self.until(lambda: timeline.at_end)
                for _ in range(5):
                    yield
                # The window must not wait there until 60 seconds have passed
                window.press("Home")
                yield from self.until(lambda: timeline.current_index < 5)
                timeline.play()
                yield from self.until(lambda: 10 < timeline.current_index < 1000)

            with self.subTest(at_build=at_build):
                self.preview(user)

    def test_what_needs_the_user_waits_for_playback(self):
        def user(window):
            yield from self.until(lambda: window.scene and len(window.scene.timeline.frames) > 1)
            scene, timeline = window.scene, window.scene.timeline
            timeline.pause()
            timeline.seek_frame(0)
            # Built up to the call, where it stays until the user has seen all of it
            yield from self.until(lambda: len(timeline.frames) > 12)
            for _ in range(10):
                yield
            self.assertFalse(hasattr(scene, "asked"))
            self.assertEqual(timeline.current_index, 0)
            timeline.play()
            yield from self.until(lambda: not timeline.is_live)
            # Asked while the scene was live, and building went on ahead afterwards
            self.assertEqual(scene.asked, (False, False))
            self.assertTrue(scene.ahead_again)

        self.save(scene_code(1, extra="""
            def condition():
                self.asked = (self.timeline.building, self.timeline.shown_state is not None)
                return True
            self.wait_until(condition)
            self.ahead_again = self.timeline.building
        """))
        self.preview(user)

    def test_failing_edits_keep_the_old_preview(self):
        self.save(scene_code(1))
        failures = {
            "syntax": "def broken(:\n",
            "import": "import phanim_no_such_module\n" + scene_code(2),
            "running": scene_code(2, extra="raise RuntimeError('half way')"),
            "renamed": (
                scene_code(2).replace("Example", "Other") + "\nclass Another(Other):\n    pass\n"
            ),
        }

        def user(window):
            yield from self.finished(window, 1)
            old = window.scene
            old.timeline.pause()
            for name, code in failures.items():
                with self.subTest(name):
                    # The new scene takes over once past the playhead, so keep that at the end
                    old.timeline.seek_to_end()
                    window.surface.title = ""
                    self.save(code)
                    yield from self.until(lambda: "error" in window.surface.title)
                    self.assertIs(window.scene, old)
                    window.drawn.clear()
                    window.press("Home")
                    yield from self.until(lambda: old.timeline.current_index == 0 and window.drawn)
                    self.assertEqual(set(window.drawn), {old.camera})
                    self.assertIs(manim_config.run.current_scene, old)
            old.timeline.seek(0.1)
            self.save(scene_code(3))
            yield from self.finished(window, 3)
            self.assertAlmostEqual(window.scene.timeline.current_time, 0.1)
            self.assertEqual(window.surface.title, "Example")

        self.assertIn("half way", self.preview(user))

    def test_an_error_past_the_playhead_keeps_what_was_built(self):
        self.save(scene_code(1))

        def user(window):
            yield from self.finished(window, 1)
            old = window.scene
            old.timeline.pause()
            old.timeline.seek(0.05)
            self.save(scene_code(2, extra="raise RuntimeError('half way')"))
            yield from self.until(lambda: "error" in window.surface.title)
            failed = window.scene
            self.assertIsNot(failed, old)
            window.press("Home")
            yield from self.until(lambda: failed.timeline.current_index == 0)
            self.save(scene_code(3))
            yield from self.finished(window, 3)

        self.preview(user)

    def test_an_error_at_the_start_waits_for_a_save(self):
        self.save("raise RuntimeError('at once')\n")

        def user(window):
            yield from self.until(lambda: "error" in window.surface.title)
            self.save(scene_code(1))
            yield from self.finished(window, 1)

        self.preview(user)

    def test_another_save_starts_the_build_again(self):
        self.save(scene_code(1))
        built = []

        def user(window):
            yield from self.finished(window, 1)
            old = window.scene
            self.save(scene_code(2, delay=0.05))
            yield from self.until(lambda: window.kept_preview is not None)
            self.save(scene_code(3))
            while getattr(window.scene, "version", None) != 3:
                built.append(window.scene)
                yield
            self.assertEqual({id(scene) for scene in built if scene}, {id(old)})
            yield from self.finished(window, 3)

        self.preview(user)

    def test_closing_the_window_during_a_build(self):
        self.save(scene_code(1))

        def user(window):
            yield from self.finished(window, 1)
            self.save(scene_code(2, delay=0.05))
            yield from self.until(lambda: window.kept_preview is not None)

        self.preview(user)
        self.assertIsNone(manim_config.run.current_scene)

    def test_f5_reloads_unchanged_code(self):
        self.save(scene_code(1))

        def user(window):
            yield from self.finished(window, 1)
            old = window.scene
            window.press("F5")
            yield from self.until(lambda: window.scene is not old and window.kept_preview is None)

        self.preview(user)

    def test_unchanged_plays_are_taken_from_the_last_run(self):
        def code(last, **parts):
            # Without the version, which is an attribute of the scene
            code = scene_code(0, **parts).replace("lambda mob, dt: time.sleep(0.0)", "lambda mob: None")
            return code.replace("version = 0", "") + f"        self.last = {last}\n"

        steps = """
            stepping = Dot().add_updater(lambda mob: mob.shift(0.1 * RIGHT))
            self.add(stepping)
            self.wait(0.2)
        """
        reports = []

        def report(used):
            reports.append((used.obstacle, used.num_jumped, used.num_plays, used.restarts))

        def user(window):
            def shown(last):
                yield from self.until(lambda: (
                    window.scene is not None and window.kept_preview is None
                    and getattr(window.scene, "last", None) == last
                    and not window.scene.timeline.is_live
                ))
            yield from shown(1)
            self.save(code(2))
            yield from shown(2)
            self.assertEqual(reports[-1], (None, 1, 1, 0))
            dot = window.scene.mobjects[-1]
            window.scene.timeline.pause()
            window.scene.seek(0)
            self.assertAlmostEqual(dot.get_x(), 0, places=5)

            old = window.scene
            window.press("F5")
            yield from self.until(lambda: window.scene is not old)
            yield from shown(2)
            self.assertEqual(reports[-1][:2], ("asked for with F5", 0))

            # The second play depends on how often its updater runs
            self.save(code(3, extra=steps))
            yield from shown(3)
            self.assertEqual(reports[-1], (None, 1, 2, 0))
            self.save(code(4, extra=steps))
            yield from shown(4)
            self.assertEqual(reports[-1], (None, 1, 2, 1))
            self.assertAlmostEqual(window.scene.timeline.end_time, 0.4)

            # A save is compared with what is on screen, not with a version which failed
            self.save(code(5, extra="raise RuntimeError()"))
            yield from self.until(lambda: "error" in window.surface.title)
            self.save(code(6, extra=steps))
            yield from shown(6)
            self.assertEqual(reports[-1], (None, 1, 2, 0))

        self.save(code(1))
        with (
            patch.object(fast_forward.FastForward, "report", report),
            patch.object(fast_forward, "_needs_every_frame", set()),
        ):
            self.preview(user)

    def test_a_scene_which_needs_an_image_takes_the_window(self):
        self.save(scene_code(1))
        sizes = []

        def user(window):
            yield from self.finished(window, 1)
            self.save(scene_code(2, extra="self.size = self.get_image().size\nself.wait(0.1)"))
            yield from self.finished(window, 2)
            sizes.append(window.scene.size)

        self.preview(user)
        self.assertEqual(sizes, [tuple(manim_config.camera.resolution)])

    def test_mobjects_of_a_module_which_was_not_reloaded(self):
        """They are in both scenes, which the old preview must not mind."""
        self.save("from phanimlib import *\nSHARED = Square()\n", self.folder / f"{HELPER}.py")

        def code(version, delay=0.0):
            return f"from {HELPER} import SHARED\n" + scene_code(version, delay, extra="""
                self.add(SHARED)
                self.play(SHARED.animate.move_to(2 * UP), run_time=0.2)
            """)

        self.save(code(1))

        def user(window):
            yield from self.finished(window, 1)
            # The first reload runs every module again
            self.save(code(2))
            yield from self.finished(window, 2)
            old = window.scene
            old.timeline.pause()
            old.timeline.seek_to_end()
            self.save(code(3, delay=0.02))
            yield from self.until(lambda: window.kept_preview is not None)
            # The old scene goes on drawing what it recorded
            window.drawn.clear()
            window.press(",")
            yield from self.until(lambda: window.drawn)
            self.assertIs(window.scene, old)
            self.assertIsNotNone(old.timeline.shown_state)
            self.assertFalse(window.kept_preview.frozen)
            yield from self.finished(window, 3)
            timeline = window.scene.timeline
            timeline.pause()
            timeline.seek_to_end()
            shared = sys.modules[HELPER].SHARED
            self.assertAlmostEqual(shared.get_y(), 2, places=5)

        self.preview(user)

    def test_a_reload_past_the_memory_budget_keeps_the_old_preview(self):
        self.save(scene_code(1))

        def user(window):
            yield from self.finished(window, 1)
            window.scene.timeline.pause()
            window.scene.timeline.seek(0.1)
            self.save(scene_code(2, delay=0.05))
            with patch.dict(manim_config.timeline, {"memory_budget_mb": 0}):
                yield from self.until(lambda: window.kept_preview is not None)
                old = window.kept_preview.scene
                old.timeline.seek(0.2)
                old.timeline.seek(0.1)
                self.assertFalse(window.kept_preview.frozen)
                yield from self.finished(window, 2)
            self.assertAlmostEqual(window.scene.timeline.current_time, 0.1)

        self.preview(user)

    def test_listeners_belong_to_their_own_scene(self):
        extra = "dot.add_mouse_press_listner(lambda mob, event: None)"
        self.save(scene_code(1, extra=extra))
        def count():
            return sum(map(len, EVENT_DISPATCHER.event_listners.values()))

        def user(window):
            yield from self.finished(window, 1)
            first = count()
            for version in (2, 3):
                self.save(scene_code(version, extra=extra))
                yield from self.finished(window, version)
                self.assertEqual(count(), first)

        self.addCleanup(lambda: vars(EVENT_DISPATCHER).update(saved))
        saved = {**vars(EVENT_DISPATCHER), "event_listners": {
            key: list(value) for key, value in EVENT_DISPATCHER.event_listners.items()
        }}
        self.preview(user)

    def test_slides_go_on_from_the_slide_on_screen(self):
        extra = """
            for _ in range(3):
                self.add_slide()
                self.wait(0.1)
        """
        self.save(scene_code(1, extra=extra))

        def user(window):
            yield from self.finished(window, 1)
            window.scene.timeline.show_slide(2)
            self.save(scene_code(2, extra=extra))
            yield from self.finished(window, 2)
            yield
            timeline = window.scene.timeline
            self.assertEqual(timeline.current_slide, 2)
            self.assertAlmostEqual(timeline.current_time, timeline.slides[2].end_time)

        self.preview(user, slides_mode=True)

    def test_presenter_mode_returns_to_its_hold(self):
        extra = "self.wait()\nself.wait()\nself.wait()"
        self.save(scene_code(1, extra=extra))

        def user(window):
            for hold in (1, 2, 3):
                yield from self.until(
                    lambda: window.scene and getattr(window.scene, "_num_holds", 0) == hold
                )
                if hold < 3:
                    window.press(" ")
            self.save(scene_code(2, extra=extra))
            yield from self.until(lambda: getattr(window.scene, "version", None) == 2)
            self.assertEqual(window.scene._num_holds, 3)
            self.assertTrue(window.scene.timeline.is_live)
            window.press(" ")
            yield from self.until(lambda: window.scene._num_holds == 4)
            window.press(" ")
            yield from self.finished(window, 2)

        self.preview(user, presenter_mode=True)

    def test_embed_goes_live_after_a_reload(self):
        self.save(scene_code(1))
        embedded = []

        class Shell:
            def __init__(self, scene):
                # Opened at once, without playing what leads up to it
                assert scene.timeline.at_end, scene.timeline.current_index
                embedded.append((scene, scene.window.scene, scene._reload_state))

            def launch(self):
                pass

        def user(window):
            yield from self.finished(window, 1)
            self.save(scene_code(2, run_time=2, extra="self.embed(close_scene_on_exit=False)"))
            yield from self.finished(window, 2)

        with patch("phanimlib.scene.scene_embed.InteractiveSceneEmbed", Shell):
            self.preview(user)
        (scene, shown, reload_state), = embedded
        self.assertIs(scene, shown)
        self.assertIsNone(reload_state)

    def test_saving_an_imported_module_reloads(self):
        helper = self.folder / f"{HELPER}.py"
        self.save("VALUE = 1\n", helper)
        self.save(f"from {HELPER} import VALUE\n" + scene_code("VALUE"))

        def user(window):
            yield from self.finished(window, 1)
            self.save("VALUE = 2\n", helper)
            yield from self.finished(window, 2)
            # A new name in one file which the other asks for at once
            self.save("OTHER = 3\n", helper)
            self.save(f"from {HELPER} import OTHER\n" + scene_code("OTHER"))
            yield from self.finished(window, 3)
            self.save("raise RuntimeError('in the helper')\n", helper)
            yield from self.until(lambda: "error" in window.surface.title)
            self.save("OTHER = 4\n", helper)
            yield from self.finished(window, 4)

        self.preview(user)


class SourceWatcherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, "code.py")
        self.path.write_text("x = 1\n", encoding="utf-8")
        self.watcher = SourceWatcher(str(self.path))
        self.now = 100.0
        clock = patch.object(reload.time, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def save(self, code):
        self.path.write_text(code, encoding="utf-8")
        self.now += 1
        os.utime(self.path, (self.now, self.now))

    def look(self):
        self.now += reload.CHECK_SECONDS + 0.001
        return self.watcher.poll()

    def test_waits_until_a_file_is_written(self):
        self.save("x = ")
        self.assertIsNone(self.look())
        self.save("x = 2\n")
        self.assertIsNone(self.look())
        self.assertEqual(self.look(), "changed")
        self.assertIsNone(self.look())

    def test_only_other_code_counts(self):
        self.save("# A comment\nx  =  1\n")
        self.assertEqual([self.look(), self.look()], [None, "same"])
        self.save("x = (\n")
        self.assertEqual([self.look(), self.look(), self.look()], [None, "broken", None])
        # Back to what is running
        self.save("x = 1\n")
        self.assertEqual([self.look(), self.look()], [None, "same"])
        self.assertIsNone(self.watcher.error)
        self.assertEqual(self.watcher.poll(force=True), "changed")

    def test_any_save_counts_after_a_failure(self):
        self.watcher.loading_failed(RuntimeError())
        self.save("x = 1\n")
        self.assertEqual([self.look(), self.look()], [None, "changed"])


if __name__ == "__main__":
    unittest.main()
