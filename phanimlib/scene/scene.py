from __future__ import annotations

from collections import OrderedDict
import math
import platform
import random
import time
from functools import wraps
from contextlib import contextmanager
from contextlib import ExitStack

import numpy as np
from tqdm.auto import tqdm as ProgressDisplay

from phanimlib.animation.animation import Animation
from phanimlib.animation.animation import prepare_animation
from phanimlib.camera.camera import Camera
from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.camera.keyframes import CameraKeyframe, CameraKeyframeTrack
from phanimlib.constants import ORIGIN, OUT, RIGHT, BLACK
from phanimlib.config import manim_config
from phanimlib.event_handler import EVENT_DISPATCHER
from phanimlib.event_handler.event_type import EventType
from phanimlib.event_keys import Keys
from phanimlib.event_keys import Mods
from phanimlib.logger import log
from phanimlib.mobject.mobject import _AnimationBuilder
from phanimlib.mobject.mobject import Group
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.mobject import Point
from phanimlib.mobject.shape_matchers import BackgroundRectangle
from phanimlib.mobject.style import Theme
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.scene.controllers import CameraController as _CameraController
from phanimlib.scene.controllers import CameraGestures as _CameraGestures
from phanimlib.scene.controllers import SceneRuntime as _SceneRuntime
from phanimlib.scene.controllers import SoundTrack as _SoundTrack
from phanimlib.scene.controllers import TimelineController as _TimelineController
from phanimlib.scene.controllers import ZoneManager as _ZoneManager
from phanimlib.scene import profiler as _profiler
from phanimlib.scene.fast_forward import FastForward as _FastForward
from phanimlib.scene.reload import ERROR_TITLE as _ERROR_TITLE
from phanimlib.scene.reload import KeptPreview as _KeptPreview
from phanimlib.scene.reload import allow_collection as _allow_collection
from phanimlib.scene.reload import get_source_watcher as _get_source_watcher
from phanimlib.scene.scene_file_writer import SceneFileWriter
from phanimlib.scene.timeline import SceneTimeline
from phanimlib.scene.zone import Subzone, Zone, _normalize_direction
from phanimlib.renderer.postprocess import Bloom, PostProcessingEffect
from phanimlib.utils.dict_ops import merge_dicts_recursively
from phanimlib.utils.family_ops import extract_mobject_family_members
from phanimlib.utils.family_ops import recursive_mobject_remove
from phanimlib.utils.rate_functions import smooth
from phanimlib.utils.sounds import play_sound
from phanimlib.utils.color import color_to_rgba
from phanimlib.window import Window

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Iterable, TypeVar, Optional
    from phanimlib.scene.reload import SourceWatcher
    from phanimlib.typing import Vect3

    T = TypeVar('T')

    from PIL.Image import Image

    from phanimlib.animation.animation import Animation


class CameraFollow:
    """Handle returned by ``Scene.camera_follow``. Call ``stop()`` to end it."""

    def __init__(self, scene: "Scene", target: Mobject):
        self.scene = scene
        self.target = target
        self._updater = None

    @property
    def active(self) -> bool:
        return self._updater is not None

    def stop(self) -> "CameraFollow":
        """Stop the camera from following the target."""
        if self._updater is not None:
            self.scene.frame.remove_updater(self._updater)
            self._updater = None
            if self.scene._camera_follow_handle is self:
                self.scene._camera_follow_handle = None
        return self


# What the window calls when the user does something
_INPUT_HANDLERS = (
    "on_mouse_motion", "on_mouse_drag", "on_mouse_press", "on_mouse_release",
    "on_mouse_scroll", "on_key_press", "on_key_release",
)


class Scene(object):
    random_seed: int = 0
    pan_sensitivity: float = 0.5
    scroll_sensitivity: float = 20
    drag_to_pan: bool = True
    max_num_saved_states: int = 50
    default_camera_config: dict = dict()
    default_file_writer_config: dict = dict()
    samples = 4
    # See Camera.set_tone_mapping. A camera configuration which names one wins.
    tone_mapping = "standard"
    # See Camera.set_pbr_quality. Likewise.
    pbr_quality = "off"
    # Euler angles, in degrees
    default_frame_orientation = (0, 0)
    # Whether a preview builds the scene as fast as it can and plays it back meanwhile.
    # Turn it off where construct() reacts to the user, or runs its own frame loop.
    build_ahead = True

    def __init__(
        self,
        window: Optional[Window] = None,
        camera_config: dict = dict(),
        file_writer_config: dict = dict(),
        skip_animations: bool = False,
        always_update_mobjects: bool = False,
        start_at_animation_number: int | None = None,
        end_at_animation_number: int | None = None,
        show_animation_progress: bool = False,
        leave_progress_bars: bool = False,
        preview_while_skipping: bool = True,
        presenter_mode: bool = False,
        default_wait_time: float = 1.0,
        invert_zoom_scroll: bool = False,
        record_timeline: bool | None = None,
        show_timeline: bool = True,
        slides_mode: bool = False,
    ):
        self.skip_animations = skip_animations
        self.always_update_mobjects = always_update_mobjects
        self.start_at_animation_number = start_at_animation_number
        self.end_at_animation_number = end_at_animation_number
        self.show_animation_progress = show_animation_progress
        self.leave_progress_bars = leave_progress_bars
        self.preview_while_skipping = preview_while_skipping
        self.presenter_mode = presenter_mode
        self.default_wait_time = default_wait_time
        self.invert_zoom_scroll = invert_zoom_scroll
        self.slides_mode = slides_mode

        self.camera_config = merge_dicts_recursively(
            manim_config.camera,         # Global default
            self.default_camera_config,  # Updated configuration that subclasses may specify
            camera_config,               # Updated configuration from instantiation
        )
        self.file_writer_config = merge_dicts_recursively(
            manim_config.file_writer,
            self.default_file_writer_config,
            file_writer_config,
        )

        # What was listening before any mobject of this scene, see KeptPreview.begin_build
        self._earlier_listeners = {
            event_type: list(listeners)
            for event_type, listeners in EVENT_DISPATCHER.event_listners.items()
        }

        self.window = window
        if self.window and self._kept_preview is None:
            self.window.init_for_scene(self)

        # Core state of the scene
        self.camera: Camera = Camera(
            window=self.window,
            samples=self.samples,
            **{
                "tone_mapping": self.tone_mapping,
                "pbr_quality": self.pbr_quality,
                **self.camera_config,
            }
        )
        if self._kept_preview is not None:
            # An image of this scene is wanted before it is built
            self.camera._before_capture = self._take_screen
        self.frame: CameraFrame = self.camera.frame
        self.frame.reorient(*self.default_frame_orientation)
        self.frame.make_orientation_default()
        # Poses set with camera_keyframe, applied from the scene time on every frame
        self.camera_keyframes = CameraKeyframeTrack()
        self._camera_follow_handle: CameraFollow | None = None

        self.file_writer = SceneFileWriter(self, **self.file_writer_config)
        self.mobjects: list[Mobject] = [self.camera.frame]
        self.id_to_mobject_map: dict[int, Mobject] = dict()
        # The family members a theme has already been offered, kept here so that adding one
        # mobject does not walk the whole scene, see add
        self._themed_members: set[Mobject] = set()
        self.num_plays: int = 0
        self.time: float = 0
        self.skip_time: float = 0
        self.original_skipping_status: bool = self.skip_animations
        self.undo_stack = []
        self.redo_stack = []
        if record_timeline is None:
            record_timeline = (self.window is not None) or (not self.file_writer.write_to_movie)
        self.timeline = SceneTimeline(
            self,
            enabled=record_timeline,
            show_overlay=show_timeline,
        )
        self.zones: dict[str, Zone] = {}
        self.runtime = _SceneRuntime(self)
        self.timeline_controller = _TimelineController(self)
        self.camera_controller = _CameraController(self)
        self.camera_gestures = _CameraGestures(self)
        self.zone_manager = _ZoneManager(self)
        self.sound_track = _SoundTrack(self)
        self._source_watcher: SourceWatcher | None = None
        self._force_source_reload = False
        # Set while a reload builds this scene off-screen: where the user is in the old one
        self._reload_state: dict | None = None
        # The code this scene was made from, by the path of each file
        self._source_code: dict[str, str] | None = None
        # Set while the plays of a reload may be taken from the last run
        self._fast_forward: _FastForward | None = None
        # Whether another scene has taken over the window
        self._replaced = False
        # How often hold_loop was entered
        self._num_holds = 0
        self._end_scene_requested = False
        self.theme: Theme | None = None

        if self.start_at_animation_number is not None:
            self.skip_animations = True
        if self.file_writer.has_progress_display():
            self.show_animation_progress = False

        # Items associated with interaction
        self.mouse_point = Point()
        self.mouse_drag_point = Point()
        self.hold_on_wait = self.presenter_mode
        self.quit_interaction = False

        # Much nicer to work with deterministic scenes
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)

    def __str__(self) -> str:
        return self.__class__.__name__

    @property
    def _background_animations(self):
        return self.runtime.background_animations

    def get_window(self) -> Window | None:
        return self.window

    def run(self) -> None:
        run_config = manim_config.run
        if self._kept_preview is None:
            run_config.current_scene = self
        self.virtual_animation_start_time: float = 0
        self.real_animation_start_time: float = time.time()
        self._source_watcher = _get_source_watcher()
        if self._source_watcher is not None:
            self._source_watcher.watch_imports()
            self._source_code = self._source_watcher.get_loaded_code()
        self._reload_state = (
            getattr(run_config, "reload_state", None) or None
            if self.window is not None else None
        )
        if self._reload_state is not None:
            view_offset = self._reload_state.get("camera_view_offset")
            if view_offset is not None:
                self.camera.set_preview_view_offset(view_offset)
            self._fast_forward = _FastForward.for_reload(self)

        try:
            self.file_writer.begin()
            self.setup()
            if self.window is not None:
                # Keep Typst's one-time compiler/font initialization out of the
                # timeline, where it could appear as a playback hitch.
                from phanimlib.utils.typst_file_writing import warm_typst_compiler
                warm_typst_compiler()
            if self._reload_state is not None and run_config.fast_reload:
                # construct() still replays, so code edits apply, but the frames
                # before the old playhead are not snapshotted. Recording resumes
                # there and covers the rest of the scene.
                self.timeline.record_from(self._reload_state["time"])
            self.timeline.detached = self._builds_ahead()
            self.timeline.begin_recording()
            self.construct()
            self._finish_background_animations()
            self.timeline.finish_recording()
            self._end_fast_forward()
            if self._reload_state is not None:
                # Updated with where the user went during the build
                reload_state = self._reload_state
                self._go_live()
                self._restore_playhead(reload_state)
            self.interact()
        except EndScene:
            if self._leave_for_reload():
                return
            self._finish_background_animations()
            self.timeline.finish_recording()
        except KeyboardInterrupt:
            # Get rid keyboard interupt symbols
            print("", end="\r")
            if self._leave_for_reload():
                return
            self.file_writer.ended_with_interrupt = True
            self.timeline.finish_recording()
        except Exception:
            # What was built of a scene which is on screen can still be looked at
            if (
                self._source_watcher is not None and self.timeline.building
                and self._reload_state is None and self.timeline.frames
            ):
                self._keep()
            raise
        self.tear_down()
        if getattr(run_config, "current_scene", None) is self:
            run_config.current_scene = None

    def _builds_ahead(self) -> bool:
        return (
            self.build_ahead
            and self.window is not None
            and self.timeline.enabled
            and not (self.presenter_mode or self.slides_mode or self.skip_animations)
            and not self.file_writer.write_to_movie
            and self.start_at_animation_number is None
            and self.end_at_animation_number is None
            and not manim_config.run.embed_line
        )

    def _end_fast_forward(self) -> None:
        """Once the scene is built: say what was skipped, and let go of the last one."""
        if self._fast_forward is None:
            return
        self._fast_forward.report()
        self._fast_forward = None
        _allow_collection()

    def _leave_for_reload(self) -> bool:
        """
        Whether this scene ends without closing the preview: it stays on screen until the
        next one is built, or it is itself an unfinished build which is dropped.
        """
        run_config = manim_config.run
        kept = self._kept_preview
        if kept is not None:
            self._discard()
            if not run_config.is_reload:
                kept.close()
            return True
        if not run_config.is_reload or self.window is None:
            return False
        if self._reload_state is not None:
            # There is nothing to keep: neither this scene nor another one is on screen
            self._discard()
            return True
        run_config.reload_state = self._keep().get_transport()
        return True

    def _keep(self) -> _KeptPreview:
        """Leave this scene in the window as the preview, until another one is built."""
        kept = self.window.kept_preview = _KeptPreview(self)
        if self._fast_forward is not None:
            # This one is not built to the end, so the next is compared with the same as it
            kept.reference = self._fast_forward.old
        self._fast_forward = None
        return kept

    def _discard(self) -> None:
        """Tear down a scene whose window another scene goes on using."""
        self._replaced = True
        self._fast_forward = None
        _allow_collection()
        try:
            self.tear_down()
        except Exception as error:
            log.error("Could not tear down the scene from before the reload: %r", error)

    def setup(self) -> None:
        """
        This is meant to be implement by any scenes which
        are comonly subclassed, and have some common setup
        involved before the construct method is called.
        """
        pass

    def construct(self) -> None:
        # Where all the animation happens
        # To be implemented in subclasses
        pass

    def tear_down(self) -> None:
        self.stop_skipping()
        self.timeline.close_audio()
        if self._replaced:
            # What is written, and the window, are up to the scene which took over
            return
        self.file_writer.finish()
        if self.window:
            self.window.destroy()
            self.window = None

    def interact(self) -> None:
        """
        If there is a window, enter a loop which updates the frame, each of those
        pulling whatever events the window has to report
        """
        if self.window is None:
            return
        if self.slides_mode:
            log.info(
                "\nTips: Slides mode. `right`/`space` next slide, `left` previous, " +
                "`home`/`end` first/last, `tab` toggle bar. " +
                "Press `command + q` or `esc` to quit"
            )
        else:
            log.info(
                "\nTips: Using the keys `d`, `f`, or `z` " +
                "you can interact with the scene. " +
                "Timeline: `space`/`p` play/pause, `0`/`home` rewind, " +
                "`left`/`right` seek, `,`/`.` step, `[`/`]` segments, `tab` toggle bar. " +
                "Press `command + q` or `esc` to quit"
            )
        self.skip_animations = False
        if self.slides_mode and self.timeline.slides and self.timeline.current_slide < 0:
            self.timeline.show_slide(0, play=True)
        while not self.is_window_closing():
            self.timeline.step_interact()

    def embed(
        self,
        close_scene_on_exit: bool = True,
        show_animation_progress: bool = False,
    ) -> None:
        if not self.window:
            # Embed is only relevant for interactive development with a Window
            return
        rebuilding = self._reload_state is not None
        self._go_live()
        if rebuilding:
            # The shell was asked for again, not the whole of what leads up to it
            self.timeline.seek_to_end()
        self.timeline.give_shown_state()
        self.show_animation_progress = show_animation_progress
        self.stop_skipping()
        # Imported here rather than with the module, since the shell it brings with it is only
        # wanted by a scene which is embedded
        from phanimlib.scene.scene_embed import InteractiveSceneEmbed

        # The shell reads the locals of whoever called this, so it is launched right here
        with self.timeline.live():
            self.update_frame(force_draw=True)
            InteractiveSceneEmbed(self).launch()

        # End scene when exiting an embed
        if close_scene_on_exit:
            raise EndScene()

    # Only these methods should touch the camera

    def get_image(self) -> Image:
        self.timeline.give_shown_state()
        if self.window is None:
            return self.camera.get_image()
        # A window has the camera drawing at its size, so the frame has to be drawn again
        # at the resolution an image of it is meant to come out at
        with self.camera.at_output_resolution():
            self.camera.capture(*self.mobjects)
            return self.camera.get_image()

    def show(self) -> None:
        self.update_frame(force_draw=True)
        self.get_image().show()

    def update_frame(self, dt: float = 0, force_draw: bool = False) -> None:
        self.check_for_source_reload()
        self.timeline.give_shown_state()
        self.increment_time(dt)
        self._progress_background_animations(dt)
        self.update_mobjects(dt)
        self.draw_frame(dt, force_draw)

    @_profiler.timed("watching files")
    def check_for_source_reload(self) -> None:
        """Restart a preview when its source changes and still compiles."""
        if self._end_scene_requested:
            self._end_scene_requested = False
            raise EndScene()
        watcher = self._source_watcher
        if watcher is None:
            return
        force_reload = self._force_source_reload
        self._force_source_reload = False
        if force_reload:
            # Files other than the code may have changed too
            manim_config.run.run_in_full = True
        news = watcher.poll(force_reload)
        if news is None:
            return
        kept = self._kept_preview
        if news != "changed":
            if news == "broken":
                log.error("Scene reload paused until the source is fixed: %s", watcher.error)
                if self._reload_state is None:
                    self.timeline.pause()
            if kept is None:
                self._show_title()
            return

        log.info("Scene source changed; restarting preview")
        # Shader files and their #INSERT dependencies are cached after first use,
        # and only dropped when a WGSL file actually changed. SVG and glTF caches
        # are keyed by source text or path+mtime, so edited files are read again
        # while unchanged ones stay cached.
        from phanimlib.renderer.shader_source import clear_shader_cache_if_changed
        clear_shader_cache_if_changed()
        # The device outlives the scene, so a changed image is read from its
        # file again rather than drawn as it was first loaded. Unchanged images
        # keep their textures across the reload.
        camera = self.camera if kept is None else kept.scene.camera
        if camera._engine_assets_changed():
            camera._engine_drop_images()
        self._restart_preview()

    def _restart_preview(self) -> None:
        """Leave ``run`` for a new scene, which goes on from where the user is now."""
        kept = self._kept_preview
        if kept is not None:
            reload_state = kept.get_transport()
        elif self._reload_state is not None:
            # Another save landed while a previous version is rebuilding, with nothing on
            # screen. Retain the user's original playhead and transport state, since the
            # reconstruction timeline itself reports playing while it catches up.
            reload_state = dict(self._reload_state)
            reload_state["camera_view_offset"] = self.camera.get_preview_view_offset()
        else:
            # Filled in once this scene is kept, see _leave_for_reload
            reload_state = None
        manim_config.run.reload_state = reload_state
        manim_config.run.is_reload = True
        raise EndScene()

    @property
    def _kept_preview(self) -> _KeptPreview | None:
        """The scene in the window from before a reload, while this one is being built."""
        kept = getattr(self.window, "kept_preview", None)
        return kept if kept is not None and kept.scene is not self else None

    def _take_screen(self) -> None:
        """Show this scene in the window from now on, rather than the one before a reload."""
        self.camera._before_capture = None
        if (kept := self._kept_preview) is not None:
            kept.hand_over(self)
            self._show_title()

    def _go_live(self) -> None:
        """End a reload here, where the scene goes on together with the user."""
        if self._reload_state is None:
            return
        self._take_screen()
        manim_config.run.run_in_full = False
        manim_config.run.reload_state = None
        self._reload_state = None
        self.timeline._sync_live_frontier_clock()

    def _switch_if_built_far_enough(self) -> None:
        """End a reload early, once what the user is looking at is built again."""
        reload_state = self._reload_state
        kept = self._kept_preview
        playhead = (kept.get_transport() if kept is not None else reload_state)["time"]
        # Strictly past it, since the state at a time may still be recorded once more
        if self.timeline.end_time <= playhead + 1e-9:
            return
        self._go_live()
        self._restore_playhead(reload_state)

    def _show_title(self) -> None:
        if self.window is None:
            return
        watcher = self._source_watcher
        broken = watcher is not None and watcher.error is not None
        self.window.canvas.set_title(_ERROR_TITLE if broken else str(self))

    def _restore_playhead(self, reload_state: dict) -> None:
        """Return to where the user was before a reload."""
        timeline = self.timeline
        timeline.seek(reload_state["time"])
        self.virtual_animation_start_time = self.time
        self.real_animation_start_time = time.time()
        slide = reload_state.get("slide", -1)
        if self.slides_mode and timeline.slides:
            if slide < 0:
                # The first slide is still to be shown, see interact
                return
            timeline.current_slide = min(slide, len(timeline.slides) - 1)
            if reload_state["rests_on_slide"]:
                timeline.show_slide(timeline.current_slide)
                return
        if reload_state["is_playing"]:
            timeline.play()
        else:
            # The scene must play internally while rebuilding its timeline,
            # but the user's paused transport state wins after restoration.
            timeline.pause()

    def draw_frame(self, dt: float = 0, force_draw: bool = False) -> None:
        if self.skip_animations and not force_draw:
            return

        if self.is_window_closing():
            raise EndScene()

        if self._reload_state is not None:
            # Off-screen until the playhead is built again, or to the end where the scene
            # cannot play back and build at once
            if (kept := self._kept_preview) is not None:
                kept.pump(self)
            elif self.window is not None:
                self.window.poll_events()
            if self.timeline.building:
                self._switch_if_built_far_enough()
            return

        if self.timeline.building and not self.timeline._pumping:
            self.timeline.pump()
            return

        if self.window is not None and self.slides_mode and self.timeline.is_live:
            # Slides mode builds its timeline off-screen, then presents the first
            # slide in Scene.interact(), instead of playing construct() live.
            if self.is_window_closing():
                raise EndScene()
            self.window.poll_events()
            return

        if self.window is not None and min(self.window.get_size()) <= 0:
            # Keep scene time and animation updates moving while minimized, but do not
            # resize GPU textures or present frames until the window is restored.
            self.window.poll_events()
            return

        if self.window and dt == 0 and not self.window.has_undrawn_event() and not force_draw:
            # In this case, there's no need for new rendering, but we
            # shoudl still listen for new events
            self.window.poll_events()
            return

        self._capture_frame()

        # The loops of the timeline keep their own pace, and the scene's clock stands still
        timeline = self.timeline
        if (
            self.window and not self.skip_animations
            and timeline.shown_state is None and not timeline.detached
        ):
            vt = self.time - self.virtual_animation_start_time
            self._wait_until(self.real_animation_start_time + vt)

    def _capture_frame(self) -> None:
        mobjects = self.mobjects
        if self.window:
            mobjects = list(self.mobjects)
            # The overlay outlines the video's part of the view, which a resize changes
            self.camera.resize_target()
            with _profiler.section("interface state"):
                self.window.set_overlay_state(self.timeline.overlay_state())
        if self.timeline.shown_state is not None:
            self.camera.capture_state(self.timeline.shown_state)
            return
        self.camera.animation_time = self.time
        self.camera.capture(*mobjects)

    def _wait_until(self, wall_time: float) -> None:
        """
        Sleep until the next frame is due. Where the video has fewer frames than the
        window, the window keeps handling its events meanwhile, so that moving the view
        stays smooth.
        """
        window_dt = self.timeline._frame_dt()
        while (left := wall_time - time.time()) > 0:
            if left <= 1.5 * window_dt:
                with _profiler.waiting():
                    time.sleep(left)
                return
            with _profiler.waiting():
                time.sleep(window_dt)
            self.window.poll_events()
            if self.is_window_closing():
                return
            if min(self.window.get_size()) > 0 and self.window.has_undrawn_event():
                self._capture_frame()

    def emit_frame(self) -> None:
        if not self.skip_animations:
            self.file_writer.write_frame()

    # Related to updating

    @_profiler.timed("updaters")
    def update_mobjects(self, dt: float) -> None:
        # The camera keyframe track reads the scene time, not dt, so a seek to a
        # time and a render of that time put the camera in the same place
        if len(self.camera_keyframes) > 0:
            self.camera_keyframes.apply(self.frame, self.time)
        for mobject in self.mobjects:
            # The frame rate is passed in so that if dt spans multiple frames,
            # as it does when animations are skipped, time based updaters are
            # still called once per frame that would have been rendered
            mobject.update(dt, frame_rate=self.camera.fps)

    def profile(self, name: str):
        """
        Time a part of your own code, as a row of the profiler in the debug window (F12):

            with self.profile("physics"):
                self.simulate(dt)

        The row belongs to whatever calls the code, such as an updater. While the profiler
        is not shown this does nothing, so it can stay in the code.
        """
        return _profiler.section(str(name))

    def should_update_mobjects(self) -> bool:
        return self.always_update_mobjects or any(
            mob.has_updaters() for mob in self.mobjects
        )

    def _needs_shown_state(self) -> bool:
        """
        Whether something besides the camera may react to the user in a frame of the past, so
        that the mobjects have to be as they were in it.
        """
        if self.always_update_mobjects or any(EVENT_DISPATCHER.event_listners.values()):
            return True
        # The library's own handlers ask for the state themselves, see give_shown_state
        return any(
            not getattr(type(self), name).__module__.startswith("phanimlib.scene.")
            for name in _INPUT_HANDLERS
        )

    def _responds_to_input(self) -> bool:
        """
        Whether the user can change mobjects of the finished scene, so that updaters which
        follow them have to run although no time passes.
        """
        if self.always_update_mobjects:
            return True
        listening = {
            listner.mobject
            for listners in EVENT_DISPATCHER.event_listners.values()
            for listner in listners
        }
        return len(listening) > 0 and any(
            mob in listening for mob in self.get_mobject_family_members()
        )

    # Related to time

    def get_time(self) -> float:
        return self.time

    def increment_time(self, dt: float) -> None:
        self.time += dt

    # Related to internal mobject organization

    def get_top_level_mobjects(self) -> list[Mobject]:
        # Return only those which are not in the family
        # of another mobject from the scene
        mobjects = self.get_mobjects()
        families = [m.get_family() for m in mobjects]

        def is_top_level(mobject):
            num_families = sum([
                (mobject in family)
                for family in families
            ])
            return num_families == 1
        return list(filter(is_top_level, mobjects))

    def get_mobject_family_members(self) -> list[Mobject]:
        return extract_mobject_family_members(self.mobjects)

    @staticmethod
    def affects_mobject_list(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            func(self, *args, **kwargs)
            return self
        return wrapper

    @affects_mobject_list
    def add(self, *new_mobjects: Mobject):
        """
        Mobjects will be displayed, from background to
        foreground in the order with which they are added.
        """
        # Removed first, so that whatever is being added is treated as new by the theme below
        self.remove(*new_mobjects)
        for mobject in new_mobjects:
            if self.theme is not None:
                self.theme.apply_new(mobject, self._themed_members)
            # Registered as it is added, so that a theme applied later leaves it alone. This
            # is what keeps an add from walking the scene, see _themed_members
            self._themed_members.update(mobject.get_family())
        self.mobjects += new_mobjects
        # No reordering by z_index here: this list stays in the order things were added, and
        # the renderer settles what a z_index has to say about drawing order, see
        # Renderer.resolve
        self.id_to_mobject_map.update({
            id(sm): sm
            for m in new_mobjects
            for sm in m.get_family()
        })
        return self

    def add_mobjects_among(self, values: Iterable):
        """
        This is meant mostly for quick prototyping,
        e.g. to add all mobjects defined up to a point,
        call self.add_mobjects_among(locals().values())
        """
        self.add(*filter(
            lambda m: isinstance(m, Mobject),
            values
        ))
        return self

    def set_theme(self, theme: Theme | None) -> Scene:
        """Set a theme for mobjects added after this call."""
        self.theme = theme
        return self

    @affects_mobject_list
    def replace(self, mobject: Mobject, *replacements: Mobject):
        if mobject in self.mobjects:
            index = self.mobjects.index(mobject)
            self.mobjects = [
                *self.mobjects[:index],
                *replacements,
                *self.mobjects[index + 1:]
            ]
            self._themed_members.difference_update(mobject.get_family())
            for replacement in replacements:
                self._themed_members.update(replacement.get_family())
        return self

    @affects_mobject_list
    def remove(self, *mobjects_to_remove: Mobject):
        """
        Removes anything in mobjects from scenes mobject list, but in the event that one
        of the items to be removed is a member of the family of an item in mobject_list,
        the other family members are added back into the list.

        For example, if the scene includes Group(m1, m2, m3), and we call scene.remove(m1),
        the desired behavior is for the scene to then include m2 and m3 (ungrouped).
        """
        to_remove = set(extract_mobject_family_members(mobjects_to_remove))
        new_mobjects, _ = recursive_mobject_remove(self.mobjects, to_remove)
        self.mobjects = new_mobjects
        # What leaves the scene is new again if it comes back, as far as a theme is concerned
        self._themed_members.difference_update(to_remove)

    @affects_mobject_list
    def remove_all_except(self, *mobjects_to_keep : Mobject):
        self.clear()
        self.add(*mobjects_to_keep)

    def bring_to_front(self, *mobjects: Mobject):
        self.add(*mobjects)
        return self

    @affects_mobject_list
    def bring_to_back(self, *mobjects: Mobject):
        self.remove(*mobjects)
        self.mobjects = list(mobjects) + self.mobjects
        for mobject in mobjects:
            self._themed_members.update(mobject.get_family())
        return self

    @affects_mobject_list
    def clear(self):
        self.mobjects = []
        self._themed_members.clear()
        return self

    def get_mobjects(self) -> list[Mobject]:
        return list(self.mobjects)

    def get_mobject_copies(self) -> list[Mobject]:
        return [m.copy() for m in self.mobjects]

    def point_to_mobject(
        self,
        point: np.ndarray,
        search_set: Iterable[Mobject] | None = None,
        buff: float = 0
    ) -> Mobject | None:
        """
        E.g. if clicking on the scene, this returns the top layer mobject
        under a given point
        """
        if search_set is None:
            search_set = self.mobjects
        for mobject in reversed(search_set):
            if mobject.is_point_touching(point, buff=buff):
                return mobject
        return None

    def get_group(self, *mobjects):
        if all(isinstance(m, VMobject) for m in mobjects):
            return VGroup(*mobjects)
        else:
            return Group(*mobjects)

    def id_to_mobject(self, id_value):
        return self.id_to_mobject_map[id_value]

    def ids_to_group(self, *id_values):
        return self.get_group(*filter(
            lambda x: x is not None,
            map(self.id_to_mobject, id_values)
        ))

    def i2g(self, *id_values):
        return self.ids_to_group(*id_values)

    def i2m(self, id_value):
        return self.id_to_mobject(id_value)

    # Related to skipping

    def update_skipping_status(self) -> None:
        if self.start_at_animation_number is not None:
            if self.num_plays == self.start_at_animation_number:
                self.skip_time = self.time
                if not self.original_skipping_status:
                    self.stop_skipping()
        if self.end_at_animation_number is not None:
            if self.num_plays >= self.end_at_animation_number:
                raise EndScene()

    def stop_skipping(self) -> None:
        self.virtual_animation_start_time = self.time
        self.real_animation_start_time = time.time()
        self.skip_animations = False

    # Methods associated with running animations

    def get_time_progression(
        self,
        run_time: float,
        n_iterations: int | None = None,
        desc: str = "",
        override_skip_animations: bool = False
    ) -> list[float] | np.ndarray | ProgressDisplay:
        if self.skip_animations and not override_skip_animations:
            return [run_time]

        times = self._get_frame_times(run_time)
        self.file_writer.set_progress_display_description(sub_desc=desc)

        if self.show_animation_progress:
            return ProgressDisplay(
                times,
                total=n_iterations,
                leave=self.leave_progress_bars,
                ascii=True if platform.system() == 'Windows' else None,
                desc=desc,
                bar_format="{l_bar} {n_fmt:3}/{total_fmt:3} {rate_fmt}{postfix}",
            )
        else:
            return times

    def _get_frame_times(self, run_time: float) -> np.ndarray:
        if run_time <= 0:
            return np.array([], dtype=float)
        frame_dt = 1 / self.camera.fps
        frame_count = max(1, int(np.ceil(run_time / frame_dt - 1e-10)))
        times = np.arange(1, frame_count + 1, dtype=float) * frame_dt
        # Always record the requested endpoint, even when floating point
        # rounding puts the last regular frame just before the duration.
        times[-1] = run_time
        return times

    def _jump_play(self, run_time: float, animations: Iterable[Animation] = ()) -> bool:
        """Take the frames of a play or wait from before a reload, if they are the same."""
        return self._fast_forward is not None and self._fast_forward.jump(run_time, animations)

    def get_run_time(self, animations: Iterable[Animation]) -> float:
        return np.max([animation.get_run_time() for animation in animations])

    def get_animation_time_progression(
        self,
        animations: Iterable[Animation]
    ) -> list[float] | np.ndarray | ProgressDisplay:
        animations = list(animations)
        run_time = self.get_run_time(animations)
        description = f"{self.num_plays} {animations[0]}"
        if len(animations) > 1:
            description += ", etc."
        time_progression = self.get_time_progression(run_time, desc=description)
        return time_progression

    def get_wait_time_progression(
        self,
        duration: float,
        stop_condition: Callable[[], bool] | None = None
    ) -> list[float] | np.ndarray | ProgressDisplay:
        kw = {"desc": f"{self.num_plays} Waiting"}
        if stop_condition is not None:
            kw["n_iterations"] = -1  # So it doesn't show % progress
            kw["override_skip_animations"] = True
        return self.get_time_progression(duration, **kw)

    def pre_play(self, description: str = "", record_segment: bool = True):
        if self.presenter_mode and self.num_plays == 0:
            self.hold_loop()

        self.update_skipping_status()
        if record_segment:
            self.timeline.begin_segment(description)
        else:
            self.timeline.give_shown_state()

        if not self.skip_animations:
            self.file_writer.begin_animation()

        if self.window:
            self.virtual_animation_start_time = self.time
            self.real_animation_start_time = time.time()

    def post_play(self):
        self.timeline.end_segment()

        if not self.skip_animations:
            self.file_writer.end_animation()

        if self.preview_while_skipping and self.skip_animations and self.window is not None:
            # Show some quick frames along the way
            self.update_frame(dt=0, force_draw=True)

        self.num_plays += 1

    def begin_animations(self, animations: Iterable[Animation]) -> None:
        all_mobjects = set(self.get_mobject_family_members())
        for animation in animations:
            family = animation.mobject.get_family()
            drawn = [mob for mob in family if mob.has_points()]
            shown_already = len(drawn) > 0 and all(mob in all_mobjects for mob in drawn)
            if self.theme is not None and animation.mobject not in all_mobjects and not shown_already:
                self.theme.apply_new(animation.mobject, all_mobjects)
            animation.begin()
            # Anything animated that's not already in the
            # scene gets added to the scene.  Note, for
            # animated mobjects that are in the family of
            # those on screen, this can result in a restructuring
            # of the scene.mobjects list, which is usually desired.
            # A group holding nothing but mobjects already on screen is
            # itself already on screen, though, and restructuring for its
            # sake would cost its ancestors whatever points they draw
            # themselves, so leave the scene as it is.
            if animation.mobject not in all_mobjects and not shown_already:
                self.add(animation.mobject)
                all_mobjects.update(family)

    def progress_through_animations(self, animations: Iterable[Animation]) -> None:
        if self._jump_play(self.get_run_time(animations), animations):
            return
        last_t = 0
        for t in self.get_animation_time_progression(animations):
            self.check_for_source_reload()
            dt = t - last_t
            last_t = t
            # The clock moves before anything else in the frame, so that time
            # based updaters are evaluated at the moment the frame stands for.
            self.increment_time(dt)
            with _profiler.section("animations"):
                for animation in animations:
                    with _profiler.section(type(animation).__name__):
                        animation.update_reference_mobjects(dt, frame_rate=self.camera.fps)
                        alpha = t / animation.run_time if animation.run_time else 1.0
                        animation.interpolate(alpha)
            self._progress_background_animations(dt)
            # Updaters on the mobjects themselves have the last word, applied
            # on top of whatever the animations just interpolated
            self.update_mobjects(dt)
            self.timeline.record_frame()
            with self.timeline.browsing():
                self.draw_frame(dt)
            self.emit_frame()
            self.timeline.handle_live_playback()

    def finish_animations(self, animations: Iterable[Animation]) -> None:
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(self)
        # Note that the passage of time during the animation, including
        # for the case of skipped animations, is handled by
        # progress_through_animations
        self.update_mobjects(0)

    def _progress_background_animations(self, dt: float) -> None:
        self.runtime.progress_background_animations(dt)
    def _finish_background_animations(self) -> None:
        self.runtime.finish_background_animations()
    @affects_mobject_list
    def play(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ) -> None:
        self.runtime.play(
            *proto_animations,
            run_time=run_time,
            rate_func=rate_func,
            lag_ratio=lag_ratio,
        )
    def play_bg(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ) -> None:
        """Start animations now and continue without waiting for their end."""
        self.runtime.play_bg(
            *proto_animations,
            run_time=run_time,
            rate_func=rate_func,
            lag_ratio=lag_ratio,
        )
    def wait(
        self,
        duration: Optional[float] = None,
        stop_condition: Callable[[], bool] = None,
        note: str = None,
        ignore_presenter_mode: bool = False
    ):
        self.runtime.wait(
            duration=duration,
            stop_condition=stop_condition,
            note=note,
            ignore_presenter_mode=ignore_presenter_mode,
        )
    def hold_loop(self):
        self._num_holds += 1
        if self._reload_state is not None:
            # A reload goes on from the hold the presenter was at, or runs to the end
            hold = self._reload_state.get("hold")
            if hold is None or self._num_holds < hold:
                return
            self._go_live()
        while self.hold_on_wait:
            self.update_frame(dt=self.timeline._frame_dt() if self.window else 1 / self.camera.fps)
        self.hold_on_wait = True

    def wait_until(
        self,
        stop_condition: Callable[[], bool],
        max_time: float = 60
    ):
        self.wait(max_time, stop_condition=stop_condition)

    def force_skipping(self):
        self.original_skipping_status = self.skip_animations
        self.skip_animations = True
        return self

    def revert_to_original_skipping_status(self):
        if hasattr(self, "original_skipping_status"):
            self.skip_animations = self.original_skipping_status
        return self

    def add_sound(
        self,
        sound_file: str,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None
    ):
        self.sound_track.add(sound_file, time_offset, gain, gain_to_background)
    def add_post_processing_effect(
        self,
        effect: PostProcessingEffect,
    ) -> PostProcessingEffect:
        """Append a GPU post-processing effect to the scene's render chain."""
        return self.camera.add_post_processing_effect(effect)

    def remove_post_processing_effect(self, effect: PostProcessingEffect) -> None:
        """Remove a previously added GPU post-processing effect."""
        self.camera.remove_post_processing_effect(effect)

    def add_bloom(
        self,
        intensity: float = 1.5,
        threshold: float = 0.2,
        radius: float = 10.0,
        resolution_scale: int = 2,
    ) -> Bloom:
        """Enable a GPU bloom effect for the whole scene and return its settings, see Bloom."""
        effect = Bloom(
            intensity=intensity,
            threshold=threshold,
            radius=radius,
            resolution_scale=resolution_scale,
        )
        self.camera.set_bloom(effect)
        return effect

    def get_timeline_ignored_mobjects(self) -> list[Mobject]:
        return []

    def pause(self) -> None:
        self.timeline_controller.pause()
    def resume(self) -> None:
        self.timeline_controller.resume()
    def toggle_playback(self) -> None:
        self.timeline_controller.toggle_playback()
    def rewind(self, duration: float | None = None) -> None:
        self.timeline_controller.rewind(duration)
    def seek(self, target_time: float) -> None:
        self.timeline_controller.seek(target_time)
    @staticmethod
    def _orientation_for_view_direction(direction: np.ndarray):
        return _CameraController.orientation_for_view_direction(direction)
    def _move_camera_to(
        self,
        point: np.ndarray,
        orientation=None,
        height: float | None = None,
        run_time: float = 1.0,
        animate: bool = True,
    ) -> None:
        self.camera_controller.move_camera_to(
            point,
            orientation=orientation,
            height=height,
            run_time=run_time,
            animate=animate,
        )
    def camera_face(
        self,
        target: Mobject | np.ndarray,
        run_time: float = 1.0,
        animate: bool = True,
        direction: np.ndarray | None = None,
    ) -> None:
        """Center the camera on a mobject or point, optionally viewing from a direction."""
        self.camera_controller.camera_face(
            target, run_time=run_time, animate=animate, direction=direction
        )
    def camera_follow(
        self,
        target: Mobject,
        distance: float | None = None,
        run_time: float = 1.0,
        animate: bool = True,
        direction: np.ndarray | None = None,
    ) -> CameraFollow:
        """Move the camera to a mobject and keep it centered on that mobject."""
        return self.camera_controller.camera_follow(
            target,
            distance=distance,
            run_time=run_time,
            animate=animate,
            direction=direction,
        )
    def stop_camera_follow(self) -> Scene:
        """Stop the active camera follow, if there is one."""
        return self.camera_controller.stop_camera_follow()
    def camera_keyframe(
        self,
        time: float | None = None,
        theta: float | None = None,
        phi: float | None = None,
        gamma: float | None = None,
        center: np.ndarray | tuple[float, float, float] | None = None,
        height: float | None = None,
    ) -> Scene:
        """Set a camera pose at a scene time. The camera moves there smoothly."""
        return self.camera_controller.camera_keyframe(
            time=time,
            theta=theta,
            phi=phi,
            gamma=gamma,
            center=center,
            height=height,
        )
    def clear_camera_keyframes(self) -> Scene:
        """Drop the camera keyframe track and leave the camera where it is."""
        return self.camera_controller.clear_camera_keyframes()
    def add_zone(
        self,
        name: str,
        direction: np.ndarray = RIGHT,
        spacing: float | None = None,
        move_camera: bool = True,
        run_time: float = 1.0,
        camera_direction: np.ndarray = OUT,
    ) -> Zone:
        """Create a named region beside the previous zone and return its group."""
        return self.zone_manager.add_zone(
            name,
            direction=direction,
            spacing=spacing,
            move_camera=move_camera,
            run_time=run_time,
            camera_direction=camera_direction,
        )
    def go_to_zone(
        self,
        name: str,
        direction: np.ndarray = OUT,
        run_time: float = 1.0,
        animate: bool = True,
        camera_direction: np.ndarray | None = None,
    ) -> None:
        """Move the camera to a zone from a viewing direction (``OUT`` by default)."""
        direction = direction if camera_direction is None else camera_direction
        self.zone_manager.go_to_zone(
            name, direction=direction, run_time=run_time, animate=animate
        )
    def _find_subzone_by_name(self, name: str) -> Subzone:
        return self.zone_manager.find_subzone_by_name(name)
    def _resolve_subzone_target(
        self,
        *targets,
        zone: str | Zone | None = None,
        subzone: str | Subzone | None = None,
    ) -> Subzone:
        return self.zone_manager.resolve_subzone_target(
            *targets, zone=zone, subzone=subzone
        )
    def go_to_subzone(
        self,
        *targets,
        zone: str | Zone | None = None,
        subzone: str | Subzone | None = None,
        camera_direction: np.ndarray | None = None,
        direction: np.ndarray | None = None,
        run_time: float = 1.0,
        animate: bool = True,
    ) -> Subzone:
        """Move the camera closer to a subzone."""
        return self.zone_manager.go_to_subzone(
            *targets,
            zone=zone,
            subzone=subzone,
            camera_direction=camera_direction,
            direction=direction,
            run_time=run_time,
            animate=animate,
        )
    def add_slide(
        self,
        zone: str | None = None,
        camera_direction: np.ndarray | None = None,
        run_time: float = 1.0,
        animate: bool = True,
        label: str | None = None,
        direction: np.ndarray | None = None,
    ):
        """Mark a new slide, then move the camera to ``zone`` when given."""
        return self.timeline_controller.add_slide(
            zone=zone,
            camera_direction=camera_direction,
            run_time=run_time,
            animate=animate,
            label=label,
            direction=direction,
        )
    def next_slide(self, play: bool = True) -> bool:
        return self.timeline_controller.next_slide(play=play)
    def previous_slide(self, play: bool = False) -> bool:
        return self.timeline_controller.previous_slide(play=play)
    def get_state(self) -> SceneState:
        self.timeline.give_shown_state()
        return SceneState(self)

    @affects_mobject_list
    def restore_state(self, scene_state: SceneState):
        self.timeline.shown_state = None
        scene_state.restore_scene(self)

    def save_state(self) -> None:
        state = self.get_state()
        if self.undo_stack and state.mobjects_match(self.undo_stack[-1]):
            return
        self.redo_stack = []
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_num_saved_states:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.get_state())
            self.restore_state(self.undo_stack.pop())
            self.camera.reset_history()

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.get_state())
            self.restore_state(self.redo_stack.pop())
            self.camera.reset_history()

    @contextmanager
    def temp_skip(self):
        prev_status = self.skip_animations
        self.skip_animations = True
        try:
            yield
        finally:
            if not prev_status:
                self.stop_skipping()

    @contextmanager
    def temp_progress_bar(self):
        prev_progress = self.show_animation_progress
        self.show_animation_progress = True
        try:
            yield
        finally:
            self.show_animation_progress = prev_progress

    @contextmanager
    def temp_record(self):
        with self.camera.at_output_resolution():
            self.file_writer.begin_insert()
            try:
                yield
            finally:
                self.file_writer.end_insert()

    def temp_config_change(self, skip=False, record=False, progress_bar=False):
        stack = ExitStack()
        if skip:
            stack.enter_context(self.temp_skip())
        if record:
            stack.enter_context(self.temp_record())
        if progress_bar:
            stack.enter_context(self.temp_progress_bar())
        return stack

    def is_window_closing(self):
        return self.window and (self.window.is_closing or self.quit_interaction)

    # Event handling
    def set_floor_plane(self, plane: str = "xy"):
        if plane == "xy":
            self.frame.set_euler_axes("zxz")
        elif plane == "xz":
            self.frame.set_euler_axes("zxy")
        else:
            raise Exception("Only `xz` and `xy` are valid floor planes")

    def on_mouse_motion(
        self,
        point: Vect3,
        d_point: Vect3
    ) -> None:
        assert self.window is not None
        self.mouse_point.move_to(point)

        event_data = {"point": point, "d_point": d_point}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseMotionEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        # Handle perspective changes and frame movements
        self.camera_gestures.on_mouse_motion(d_point)

    def on_mouse_drag(
        self,
        point: Vect3,
        d_point: Vect3,
        buttons: int,
        modifiers: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        self.camera_gestures.on_mouse_drag(d_point)

        event_data = {"point": point, "d_point": d_point, "buttons": buttons, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseDragEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_mouse_press(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        event_data = {"point": point, "button": button, "mods": mods}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MousePressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_mouse_release(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        event_data = {"point": point, "button": button, "mods": mods}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_overlay_action(self, action: str, value: float = 0.0) -> None:
        """Handle an intent produced by a Rust ``InteractiveOverlay`` widget."""
        self.timeline.handle_overlay_action(action, value)

    def on_mouse_scroll(
        self,
        point: Vect3,
        offset: Vect3,
        x_pixel_offset: float,
        y_pixel_offset: float
    ) -> None:
        event_data = {"point": point, "offset": offset}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseScrollEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        self.camera_gestures.on_mouse_scroll(point, y_pixel_offset)

    def on_key_release(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_key_press(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        try:
            char = chr(symbol)
        except OverflowError:
            log.warning("The value of the pressed key is too large.")
            return

        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyPressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        if symbol == Keys.F5 and not (modifiers & Mods.ANY):
            self._force_source_reload = True
        elif char == manim_config.key_bindings.reset:
            # Only the live view is reset, see CameraGestures.reset.
            self.camera_gestures.reset()
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD) and self.timeline.detached:
            # The scene is not the one on screen
            pass
        elif char == "z" and (modifiers & (Mods.CTRL_OR_CMD | Mods.SHIFT)) == (Mods.CTRL_OR_CMD | Mods.SHIFT):
            self.redo()
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD):
            self.undo()
        # command + q
        elif char == manim_config.key_bindings.quit and (modifiers & Mods.CTRL_OR_CMD):
            self.quit_interaction = True
        # Space or right arrow
        elif char == " ":
            if self.presenter_mode and self.hold_on_wait:
                self.hold_on_wait = False
            elif not (modifiers & Mods.ANY):
                self.timeline.toggle_play()
        elif char == "p" and not (modifiers & Mods.ANY):
            self.timeline.toggle_play()
        elif (char == "0" or symbol == Keys.HOME) and not (modifiers & Mods.ANY):
            if self.slides_mode and self.timeline.slides:
                self.timeline.show_slide(0, play=False)
            else:
                self.timeline.rewind()
        elif symbol == Keys.END and not (modifiers & Mods.ANY):
            if self.slides_mode and self.timeline.slides:
                self.timeline.show_slide(len(self.timeline.slides) - 1, play=False)
            else:
                self.timeline.seek_to_end()
        elif char == "," and not (modifiers & Mods.ANY):
            self.timeline.step(-1)
        elif char == "." and not (modifiers & Mods.ANY):
            self.timeline.step(1)
        elif char == "[" and not (modifiers & Mods.ANY):
            if self.slides_mode and self.timeline.slides:
                self.timeline.previous_slide(play=False)
            else:
                self.timeline.previous_segment()
        elif char == "]" and not (modifiers & Mods.ANY):
            if self.slides_mode and self.timeline.slides:
                self.timeline.next_slide(play=True)
            else:
                self.timeline.next_segment()
        elif symbol == Keys.TAB and not (modifiers & Mods.ANY):
            self.timeline.toggle_overlay()
        elif symbol in (Keys.LEFT, Keys.RIGHT):
            if symbol == Keys.RIGHT and self.hold_on_wait:
                self.hold_on_wait = False
            elif not getattr(self, "selection", None) and not (modifiers & (Mods.CTRL_OR_CMD | Mods.ALT)):
                if self.slides_mode and self.timeline.slides:
                    if symbol == Keys.RIGHT:
                        self.timeline.next_slide(play=True)
                    else:
                        self.timeline.previous_slide(play=False)
                else:
                    step_sec = 0.25 if (modifiers & Mods.SHIFT) else 1.0
                    delta = step_sec if symbol == Keys.RIGHT else -step_sec
                    self.timeline.seek(self.timeline.current_time + delta)

    def on_resize(self, width: int, height: int) -> None:
        # The camera fits its view to the window by itself, see
        # Camera._get_view_expansion.
        pass

    def on_show(self) -> None:
        pass

    def on_hide(self) -> None:
        pass

    def on_close(self) -> None:
        pass

    def focus(self) -> None:
        """
        Puts focus on the ManimGL window.
        """
        if not self.window:
            return
        self.window.focus()

    def set_background_color(self, background_color, background_opacity=1) -> None:
        self.camera.background_rgba = list(color_to_rgba(
            background_color, background_opacity
        ))


def _trim_submobjects_to_match(target: Mobject, source: Mobject) -> None:
    if len(target.submobjects) > len(source.submobjects):
        target.set_submobjects(target.submobjects[:len(source.submobjects)])
    elif len(target.submobjects) < len(source.submobjects):
        # Match the live object's shape first. Mobject.become() aligns both
        # sides, which would otherwise mutate the shared (immutable) snapshot.
        missing = source.submobjects[len(target.submobjects):]
        target.set_submobjects([
            *target.submobjects,
            *[submob.copy() for submob in missing],
        ])
    for sm_t, sm_s in zip(target.submobjects, source.submobjects):
        _trim_submobjects_to_match(sm_t, sm_s)


class SceneState():
    # An hour of video has 216000 of them
    __slots__ = (
        "time", "num_plays", "effect_states", "render_state",
        "_roots", "_nodes", "_chunk", "_place", "_copies", "_ray_traced",
    )

    def __init__(
        self,
        scene: Scene,
        ignore: list[Mobject] | None = None,
        reference_state: SceneState | None = None,
    ):
        from phanimlib._engine import frames

        frames.init_state(self, scene, ignore, reference_state)

    @property
    def _entries(self) -> tuple:
        """For each root its record, or a copy if its type copies itself."""
        if self._chunk is None:
            return self._nodes
        from phanimlib._engine import frames

        nodes = frames.unpacked_roots(self._chunk, self._place)
        if not self._nodes:
            return nodes
        # The records go between the copies, which are not packed
        rest = iter(nodes)
        return tuple(next(rest) if entry is None else entry for entry in self._nodes)

    @_entries.setter
    def _entries(self, entries: tuple) -> None:
        self._nodes = entries
        self._chunk = None

    def _pack(self, chunk, index: int) -> None:
        """Read the records from a chunk from now on, instead of holding them."""
        copies = tuple(entry if isinstance(entry, Mobject) else None for entry in self._nodes)
        self._nodes = copies if any(entry is not None for entry in copies) else ()
        self._chunk, self._place = chunk, index

    @property
    def mobjects_to_copies(self) -> OrderedDict[Mobject, Mobject]:
        """Each mobject of the scene with a read-only copy of what it was."""
        if self._copies is None:
            from phanimlib._engine import frames

            self._copies = OrderedDict(
                (mob, entry if isinstance(entry, Mobject) else frames.copy_of(entry))
                for mob, entry in zip(self._roots, self._entries)
            )
        return self._copies

    def _recorded_nodes(self) -> list:
        """The records of the mobjects which are not held as copies."""
        return [entry for entry in self._entries if not isinstance(entry, Mobject)]

    def find_node(self, mobject: Mobject):
        """The record of a mobject the scene held directly, or None."""
        for mob, entry in zip(self._roots, self._entries):
            if mob is mobject:
                return None if isinstance(entry, Mobject) else entry
        return None

    def release(self) -> None:
        """Drop what was recorded. Copies which are still in use keep their part."""
        self._roots = self._entries = ()
        self._copies = None

    def __eq__(self, state: SceneState):
        return all((
            self.time == state.time,
            self.num_plays == state.num_plays,
            self.mobjects_match(state),
            self.effect_states == state.effect_states,
            self.render_state == state.render_state,
        ))

    def mobjects_match(self, state: SceneState):
        from phanimlib._engine import frames

        return self._roots == state._roots and frames.entries_match(
            self._entries, state._entries
        )

    def _looks_like(self, state: SceneState) -> bool:
        """Whether both draw the same, whatever the time and the number of plays."""
        return (
            self.mobjects_match(state)
            and self.effect_states == state.effect_states
            and self.render_state == state.render_state
            and self._ray_traced == state._ray_traced
        )

    def n_changes(self, state: SceneState):
        m2c = state.mobjects_to_copies
        return sum(
            1 - int(mob in m2c and mob.looks_identical(m2c[mob]))
            for mob in self.mobjects_to_copies
        )

    def restore_scene(self, scene: Scene):
        scene.time = self.time
        scene.num_plays = self.num_plays
        from phanimlib._engine import frames

        restored = frames.restore_mobjects(self)
        scene.mobjects = restored
        # Zones are registered by name outside the mobject list, and a zone's
        # subzones live in its own dict rather than in submobjects. Rebuild both
        # from what was actually restored so a seek back cannot leave ghosts
        # that block re-creating a zone by name.
        restored_set = set(restored)
        restored_zones: dict[str, Zone] = {}
        for mob in restored:
            if not isinstance(mob, Zone):
                continue
            mob.subzones = {
                name: subzone
                for name, subzone in mob.subzones.items()
                if subzone in restored_set
            }
            if not isinstance(mob, Subzone):
                restored_zones[mob.name] = mob
        scene.zones = restored_zones
        scene.camera._restore_effects(self)
        # After the mobjects, since the light source may be one of them
        scene.camera.render_state.restore(self.render_state)


class EndScene(Exception):
    pass


class ThreeDScene(Scene):
    samples = 4
    tone_mapping = "khronos"
    default_frame_orientation = (-30, 70)
    always_depth_test = True

    def add(self, *mobjects: Mobject, set_depth_test: bool = True, perp_stroke: bool = True):
        for mob in mobjects:
            # Asked of each member of the family in turn, rather than of what holds them.
            # A group has a say of its own on being fixed in frame, which is nothing to do
            # with what it holds, and animations wrap what they are given in a fresh one,
            # so text fixed in frame would otherwise find itself depth tested for the
            # length of a FadeTransform, and vanish behind whatever it was written over.
            if set_depth_test and self.always_depth_test:
                for sm in mob.get_family():
                    if not sm.is_fixed_in_frame():
                        sm.apply_depth_test(recurse=False)
            if isinstance(mob, VMobject) and mob.has_stroke() and perp_stroke:
                mob.set_flat_stroke(False)
        return super().add(*mobjects)
