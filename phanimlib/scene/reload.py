"""Hot reload of a preview: noticing a save, and keeping the old preview meanwhile.

``run_scenes`` in ``__main__.py`` runs the loop. When a save is noticed, the scene on
screen leaves ``Scene.run`` and stays behind as the window's ``KeptPreview``. The
new scene is built off-screen and takes the window over in ``Scene._take_screen``. Until
then it calls ``KeptPreview.pump`` from its frame loops, which keeps the old one usable.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import gc
import os
import random
import time

import numpy as np

from phanimlib.config import manim_config
from phanimlib.event_handler import EVENT_DISPATCHER
from phanimlib.event_handler.event_dispatcher import EventDispatcher
from phanimlib.logger import log
from phanimlib.scene.timeline import WINDOW_FPS

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable
    from phanimlib.mobject.mobject import Mobject
    from phanimlib.scene.scene import Scene
    from phanimlib.window import Window

# How often the source files are looked at. A change counts once two looks agree on it,
# since editors may write a file in several steps.
CHECK_SECONDS = 0.03
# Past this much recorded data in both timelines together, the old one is dropped
MEMORY_LIMIT = 2 * 1024 ** 3
ERROR_TITLE = "Phanim — Scene error (details in terminal)"


class SourceWatcher:
    """Notices when the scene file, or a user module it imports, is saved with other code."""

    def __init__(self, file_name: str):
        self.file_name = os.path.abspath(os.path.expanduser(file_name))
        # What is wrong with the code as it was saved last
        self.error: Exception | None = None
        self._signatures: dict[str, tuple[int, int] | None] = {}
        # The code which was loaded last, and the one which is in the files now
        self._loaded: dict[str, str | None] = {}
        self._saved: dict[str, str | None] = {}
        self._pending: dict[str, tuple[int, int]] | None = None
        self._last_check = 0.0
        self._any_save_counts = False
        self.watch([self.file_name])

    def watch(self, paths: Iterable[str]) -> None:
        """Add files, taking what they hold now for what was loaded."""
        for path in paths:
            path = os.path.abspath(path)
            if path not in self._signatures:
                self._signatures[path] = self._get_signature(path)
                self._loaded[path] = self._saved[path] = self._read(path)

    def watch_imports(self) -> None:
        from phanimlib.module_loader import ModuleLoader

        self.watch(ModuleLoader.get_source_files())

    def get_loaded_code(self) -> dict[str, str] | None:
        """
        The code of each file as it was loaded, or None where a file was saved again
        meanwhile, so that it is not certain which version is running.
        """
        for path, code in self._loaded.items():
            if code is None or self._read(path) != code:
                return None
        return dict(self._loaded)

    def loading_failed(self, error: BaseException) -> None:
        """Reload at the next save whatever it changes, also of the files the error names."""
        from phanimlib.module_loader import ModuleLoader

        self._any_save_counts = True
        paths = set()
        while error is not None:
            if isinstance(error, SyntaxError) and error.filename:
                paths.add(error.filename)
            traceback = error.__traceback__
            while traceback is not None:
                paths.add(traceback.tb_frame.f_code.co_filename)
                traceback = traceback.tb_next
            error = error.__cause__ or error.__context__
        library = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.watch(
            path for path in paths
            if os.path.isfile(path)
            and ModuleLoader._is_user_file(path)
            and not os.path.abspath(path).startswith(library + os.sep)
        )
        self.watch_imports()

    def poll(self, force: bool = False) -> str | None:
        """
        What came of the files since the last call: "changed", "broken" where the new code
        does not compile, "same" where a save left the code as it was loaded, or None where
        nothing was saved. With ``force``, unchanged code counts as changed.
        """
        now = time.monotonic()
        if not force and now - self._last_check < CHECK_SECONDS:
            return None
        self._last_check = now
        changes = {
            path: signature
            for path, known in self._signatures.items()
            # A file can be gone for a moment while an editor replaces it
            if (signature := self._get_signature(path)) not in (known, None)
        }
        if not force:
            if not changes:
                self._pending = None
                return None
            if changes != self._pending:
                self._pending = changes
                return None
        self._pending = None
        self._signatures.update(changes)
        for path in changes:
            self._saved[path] = self._read(path)

        self.error = None
        try:
            for path, code in self._saved.items():
                if code is None:
                    if path == self.file_name:
                        raise OSError(f"Could not read {path}")
                    # Whether another file matters is for the import to say
                    continue
                if force or code != self._loaded[path]:
                    compile(code, path, "exec")
        except (OSError, SyntaxError, ValueError) as error:
            self.error = error
            return "broken"
        if not (force or self._any_save_counts) and all(
            self._is_same_code(code, self._loaded[path]) for path, code in self._saved.items()
        ):
            return "same"
        self._any_save_counts = False
        self._loaded = dict(self._saved)
        return "changed"

    @staticmethod
    def _is_same_code(new: str | None, old: str | None) -> bool:
        """Whether two versions differ at most in comments and layout."""
        if new == old or new is None or old is None:
            return new == old
        try:
            return ast.dump(ast.parse(new)) == ast.dump(ast.parse(old))
        except (SyntaxError, ValueError):
            return False

    @staticmethod
    def _get_signature(path: str) -> tuple[int, int] | None:
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    @staticmethod
    def _read(path: str) -> str | None:
        try:
            with open(path, encoding="utf-8") as file:
                return file.read()
        except (OSError, ValueError):
            return None


def get_source_watcher() -> SourceWatcher | None:
    """
    The watcher of the scene file, if it is previewed. One watcher serves all reloads, so
    that a save which lands while the file is being loaded is not missed.
    """
    run_config = manim_config.run
    if not run_config.show_in_window or not run_config.file_name:
        return None
    watcher = run_config.get("source_watcher")
    path = os.path.abspath(os.path.expanduser(run_config.file_name))
    if not isinstance(watcher, SourceWatcher) or watcher.file_name != path:
        watcher = run_config.source_watcher = SourceWatcher(path)
    return watcher


def wait_for_source_change(window: Window | None) -> bool:
    """Keep a window without a scene open until the code is saved again."""
    watcher = get_source_watcher()
    if watcher is None or window is None:
        return False
    window.scene = None
    window.canvas.set_title(ERROR_TITLE)
    while not window.is_closing:
        window.poll_events()
        news = watcher.poll()
        if news == "changed":
            return True
        if news == "broken":
            log.error("The source still has an error: %s", watcher.error)
        time.sleep(CHECK_SECONDS)
    return False


class KeptPreview:
    """The scene which stays in the window while a reload builds the next one.

    Its timeline can be played and scrubbed as before. Both scenes share the window, the
    renderer, the event listeners and the random numbers, so each of these belongs to the
    old scene except while the new one is being built, see ``_in_charge``. Only the old
    scene draws, until ``hand_over``.
    """

    def __init__(self, scene: Scene):
        self.scene = scene
        self.window: Window = scene.window
        timeline = scene.timeline
        # The live run was stopped, so playback would have gone on past the last frame
        self._unfinished = timeline.is_live
        self._was_playing = timeline.is_playing
        # Which of the presenter's holds the live run had reached
        self._hold = scene._num_holds if self._unfinished and scene.presenter_mode else None
        timeline.stop_recording()
        timeline._sync_live_frontier_clock()
        scene.hold_on_wait = False
        scene._source_watcher = None
        self._events: dict | None = None
        self._next_pump = 0.0
        self._last_pump = 0.0
        self._next_memory_check = 0.0
        # Set where the new scene uses mobjects of this one, which then cannot be drawn
        # from its timeline any more. Its last picture stays.
        self.frozen = False
        self._frozen_transport: dict | None = None
        # Whether this scene may have written into its mobjects since the build began
        self._touched = False

    def get_transport(self) -> dict:
        """Where the user is in the timeline, for the new scene to go on from."""
        if self._frozen_transport is not None:
            return dict(self._frozen_transport)
        scene, timeline = self.scene, self.scene.timeline
        ran_out = self._unfinished and self._was_playing and timeline.at_end
        slide = timeline.current_slide
        return {
            "time": timeline.current_time,
            "is_playing": timeline.is_playing or ran_out and not timeline.manually_paused,
            "camera_view_offset": scene.camera.get_preview_view_offset(),
            "hold": self._hold,
            "slide": slide,
            "rests_on_slide": (
                0 <= slide < len(timeline.slides)
                and not timeline.is_playing
                and timeline.current_index >= timeline.slides[slide].end_frame
            ),
        }

    # The build of the new scene

    def begin_build(self) -> None:
        """Give the shared state to a new scene. Called before its code is imported."""
        if self._events is None:
            self._events = dict(vars(EVENT_DISPATCHER))
        fresh = EventDispatcher()
        for event_type, listeners in self.scene._earlier_listeners.items():
            fresh.event_listners[event_type] = list(listeners)
        vars(EVENT_DISPATCHER).update(vars(fresh))
        self._touched = False
        # The old timeline does not change, so collections during the build need not walk
        # it. In a large scene each of them would stop the window for up to a second.
        gc.freeze()
        self._last_pump = time.monotonic()
        self.window.canvas.set_title(f"{self.scene} — reloading")

    @contextmanager
    def _in_charge(self):
        """Give the shared state back to the old scene for the length of the block."""
        events, own_events = dict(vars(EVENT_DISPATCHER)), self._events
        python_state, numpy_state = random.getstate(), np.random.get_state()
        vars(EVENT_DISPATCHER).update(own_events)
        try:
            yield
        finally:
            own_events.update(vars(EVENT_DISPATCHER))
            vars(EVENT_DISPATCHER).update(events)
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def pump(self, builder: Scene) -> None:
        """Handle the window's events and draw the old scene, if a new picture is due."""
        from phanimlib.scene.scene import EndScene

        start = time.monotonic()
        if start < self._next_pump:
            return
        scene = self.scene
        if self.frozen:
            self.window.poll_events()
        else:
            try:
                with self._in_charge():
                    self._touched |= scene.timeline.is_playing or scene._responds_to_input()
                    self._touched |= scene.timeline.step_beside_build(start - self._last_pump)
                    self._touched |= self.window.has_undrawn_event()
            except EndScene:
                raise
            except Exception as error:
                log.warning("The old preview stays as it is until the reload is done: %r", error)
                self.freeze()
        self._last_pump = start
        if self.window.is_closing or scene.quit_interaction or scene._end_scene_requested:
            raise EndScene()
        if scene._force_source_reload:
            scene._force_source_reload = False
            builder._force_source_reload = True
        end = time.monotonic()
        # Leave the build at least half of the time
        self._next_pump = end + max(1 / WINDOW_FPS, end - start)
        if end >= self._next_memory_check:
            self._next_memory_check = end + 0.5
            if self._exceeds_memory():
                log.info("Both timelines need too much memory; dropping the old preview")
                builder._take_screen()
                del scene
                gc.collect()

    @staticmethod
    def _exceeds_memory() -> bool:
        from phanimlib import _phanim

        if _phanim.timeline_stats()["live_bytes"] <= MEMORY_LIMIT:
            return False
        # Scenes from earlier reloads may still wait to be collected
        gc.unfreeze()
        gc.collect()
        return _phanim.timeline_stats()["live_bytes"] > MEMORY_LIMIT

    def freeze(self) -> None:
        """Leave the last picture on screen and the mobjects alone."""
        if self.frozen:
            return
        self._frozen_transport = self.get_transport()
        self.scene.timeline.pause()
        self.frozen = True
        # Events would seek or change mobjects
        self.window.scene = None

    def notice_shared(self, mobjects: Iterable[Mobject]) -> bool:
        """
        Freeze if the new scene adds mobjects which the old one holds as well, as those made
        in a module which was not reloaded. Returns whether the build has to start again,
        since the old scene may have changed them meanwhile.
        """
        known = self.scene.id_to_mobject_map
        if self.frozen or not any(
            known.get(id(member)) is member
            for mobject in mobjects for member in mobject.get_family()
        ):
            return False
        log.debug("The new scene shares mobjects with the old one, which stays as it is")
        self.freeze()
        return self._touched

    # How it ends

    def hand_over(self, scene: Scene) -> None:
        """Let the new scene take the window, and release this one."""
        old = self.scene
        transport = self.get_transport()
        if scene._reload_state is not None:
            scene._reload_state.update(transport)
        self._release()
        self.window.init_for_scene(scene)
        scene.camera.renderer.new_generation()
        scene.camera.set_preview_view_offset(transport["camera_view_offset"])
        manim_config.run.current_scene = scene
        old._discard()

    def _release(self) -> None:
        gc.unfreeze()
        self.window.kept_preview = None
        self.window.scene = None
        self.scene = None

    def wait_for_save(self) -> bool:
        """
        Go on with the old scene after the new code failed. Returns True once there is
        another version to try, or False when the window was closed.
        """
        from phanimlib.scene.scene import EndScene

        scene = self.scene
        run_config = manim_config.run
        run_config.is_reload = False
        gc.unfreeze()
        if self._events is not None:
            vars(EVENT_DISPATCHER).update(self._events)
            self._events = None
        self.window.scene = scene
        self.window.note_event()
        self.window.canvas.set_title(ERROR_TITLE)
        if self.frozen:
            transport, self._frozen_transport = self._frozen_transport, None
            self.frozen = False
            # The failed scene has changed some of the mobjects
            scene.timeline.seek_frame(scene.timeline.current_index)
            if transport["is_playing"]:
                scene.timeline.play()
        scene._source_watcher = get_source_watcher()
        try:
            while not scene.is_window_closing():
                scene.timeline.step_interact()
        except EndScene:
            pass
        finally:
            scene._source_watcher = None
        if run_config.is_reload:
            run_config.reload_state = self.get_transport()
            return True
        self.close()
        return False

    def close(self) -> None:
        """End the preview, as when its scene is left without a reload."""
        scene = self.scene
        manim_config.run.is_reload = False
        manim_config.run.current_scene = None
        if self._events is not None:
            vars(EVENT_DISPATCHER).update(self._events)
        self._release()
        scene.tear_down()
