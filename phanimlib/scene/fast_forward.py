"""Skips the plays of a reload which are the same as before.

``construct()`` always runs from the top. But where an edit cannot affect a play, only its
last frames are computed, and the others are taken from the last run. What it starts from
and ends with is compared with the recording. If the end is another one, the scene is built
again with that play in full, while the old preview stays on screen.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from phanimlib._engine.carry import CLOSE, CannotCarry, Carrier, CopiesItself
from phanimlib.animation.animation import Animation
from phanimlib.config import manim_config
from phanimlib.logger import log
from phanimlib.scene.code_changes import find_changes
from phanimlib.scene.timeline import get_random_state

if TYPE_CHECKING:
    from typing import Iterable
    from phanimlib.scene.scene import Scene
    from phanimlib.scene.timeline import TimelineSegment

# A play is computed at its last frames only. There are two, since an updater may use what
# another one did in the frame before.
STEPS = 2
# After this many builds which had to start again, a reload runs in full
MAX_RESTARTS = 3
# A scene with its own version of one of these may do something at every frame
_FRAME_METHODS = (
    "update_frame", "draw_frame", "emit_frame", "update_mobjects", "increment_time",
    "progress_through_animations", "get_time_progression", "should_update_mobjects",
    "_progress_background_animations",
)
_INTERPOLATION_METHODS = (
    "interpolate", "update", "interpolate_mobject", "interpolate_submobject",
    "update_reference_mobjects", "get_sub_alpha", "time_spanned_alpha",
)

# Plays which did not end as recorded when they were skipped: the scene, the statement, how
# many like it come before, which play of the statement it is, and the label
_needs_every_frame: set[tuple[str, str, int, int, str]] = set()


def get_setting() -> str:
    setting = manim_config.timeline.fast_forward
    # YAML reads a bare off as False
    return "off" if setting in (False, "off") else str(setting or "all")


def _is_in_library(cls: type) -> bool:
    return cls.__module__.partition(".")[0] == "phanimlib"


def _own_method(cls: type, base: type, names: Iterable[str]) -> str | None:
    """The first of these methods which a class outside of the library replaces."""
    for name in names:
        for owner in cls.__mro__:
            if name in vars(owner):
                if not _is_in_library(owner) and owner is not base:
                    return name
                break
    return None


def needs_every_frame(animation: Animation) -> bool:
    for cls in type(animation).__mro__:
        if (says := vars(cls).get("needs_every_frame")) is not None:
            if says:
                return True
            break
        if not _is_in_library(cls) and any(name in vars(cls) for name in _INTERPOLATION_METHODS):
            return True
    return any(map(needs_every_frame, getattr(animation, "animations", ())))


class FastForward:
    """Decides about every play of one build. See ``Scene._jump_play``."""

    def __init__(self, scene: Scene, old: Scene):
        self.scene = scene
        self.old = old
        self.num_plays = 0
        self.num_jumped = 0
        self._statement: int | None = None
        self._plays_in_statement = 0
        # Skipped plays which had updaters, in this build
        self._suspects: list[tuple] = []
        self.carrier = Carrier()
        self.segments: dict[int, TimelineSegment] = {
            segment.index: segment for segment in old.timeline.segments
        }
        self.changes = find_changes(type(scene), old._source_code, scene._source_code)
        # Why nothing is skipped
        self.obstacle = self._find_obstacle()

    @staticmethod
    def for_reload(scene: Scene) -> FastForward | None:
        """What a scene needs to skip plays, if there is an old scene to take them from."""
        kept = scene._kept_preview
        if kept is None or scene._reload_state is None or not kept.scene.timeline.frames:
            return None
        return FastForward(scene, kept.scene)

    def _find_obstacle(self) -> str | None:
        scene, run_config = self.scene, manim_config.run
        if run_config.run_in_full:
            return "asked for with F5"
        if get_setting() == "off":
            return "timeline.fast_forward is off"
        if scene._reload_state.get("restarts", 0) > MAX_RESTARTS:
            return "too many plays ended in another way than before"
        if run_config.fast_reload:
            return "--fast-reload"
        if run_config.embed_line or scene.presenter_mode or scene.skip_animations:
            return "the scene does not run by itself"
        if not scene.timeline.enabled or scene.file_writer.write_to_movie:
            return "the frames are needed"
        from phanimlib.scene.scene import Scene

        name = _own_method(type(scene), Scene, _FRAME_METHODS)
        if name is not None:
            return f"the scene has its own {name}()"
        if not self.changes.statements:
            return self.changes.reason
        return None

    # One play

    def jump(self, run_time: float, animations: Iterable[Animation]) -> bool:
        """Take the frames of the play which is about to run. False if it has to run."""
        self.num_plays += 1
        kept = self.scene._kept_preview
        if self.obstacle is not None or kept is None or kept.frozen:
            return False
        statement = self._get_statement()
        if statement is None or statement >= self.changes.first_affected:
            return False
        animations = list(animations)
        times = self.scene._get_frame_times(run_time)
        segment = self.segments.get(self.scene.num_plays)
        if statement != self._statement:
            self._statement, self._plays_in_statement = statement, 0
        self._plays_in_statement += 1
        contents = [content for _, _, content in self.changes.statements[:statement + 1]]
        key = (
            type(self.scene).__name__, contents[-1], contents.count(contents[-1]),
            self._plays_in_statement, self.scene.timeline._active_segment_label,
        )
        reason = self._why_not(segment, times, animations, key)
        if reason is not None:
            log.debug("Play %s runs in full: %s", self.scene.num_plays, reason)
            return False
        try:
            self._start_from(segment)
        except CannotCarry as difference:
            log.debug("Play %s starts in another way: %s", self.scene.num_plays, difference)
            if self._suspects and not isinstance(difference, CopiesItself):
                # The code before it is the same, so an updater left something behind which
                # the end of its play did not show
                _needs_every_frame.update(self._suspects)
                self._start_again()
            return False

        from phanimlib.scene.scene import EndScene

        try:
            self._run_last_frames(segment, times, animations)
            self._take_frames(segment)
        except EndScene:
            raise
        except Exception as error:
            log.debug("Play %s has to run in full: %r", self.scene.num_plays, error)
            _needs_every_frame.add(key)
            self._start_again()
        self.num_jumped += 1
        if any(mob.has_updaters() for mob in self._get_updated(animations)):
            self._suspects.append(key)
        self.scene.check_for_source_reload()
        self.scene.draw_frame()
        self.scene.timeline.handle_live_playback()
        return True

    def _get_statement(self) -> int | None:
        """Which statement of construct() is running."""
        frame = sys._getframe(2)
        while frame is not None:
            if frame.f_code is self.changes.code:
                return self.changes.index_of(frame.f_lineno)
            frame = frame.f_back
        return None

    def _why_not(self, segment, times, animations, key) -> str | None:
        scene, timeline = self.scene, self.scene.timeline
        if segment is None or segment.start_state is None:
            return "it was not recorded"
        if key in _needs_every_frame:
            return "it ended in another way before"
        frames = self.old.timeline.frames[segment.start_frame + 1:segment.end_frame + 1]
        if (
            segment.label != timeline._active_segment_label
            or segment.start_time != scene.time
            or len(frames) != len(times)
            or not all(frame.in_video for frame in frames)
            or abs(segment.end_time - scene.time - times[-1]) > 1e-6
        ):
            return "it was another play"
        if len(times) <= STEPS:
            return "it is short"
        if segment.used_random or segment.random_state != timeline._active_segment_random_state:
            return "there are random numbers"
        if scene._background_animations:
            return "there is a background animation"
        if any(map(needs_every_frame, animations)):
            return "an animation needs every frame"
        mobjects = self._get_updated(animations)
        if any(mob.has_time_based_updaters() for mob in mobjects):
            return "an updater takes dt"
        if get_setting() == "no_updaters" and any(mob.has_updaters() for mob in mobjects):
            return "there are updaters"
        return None

    def _get_updated(self, animations) -> list:
        return [
            *self.scene.mobjects,
            *(mob for animation in animations for mob in _get_mobjects(animation)),
        ]

    def _start_from(self, segment: TimelineSegment) -> None:
        timeline = self.scene.timeline
        if self.carrier.compare(segment.start_state, timeline._active_segment_start_state) == CLOSE:
            timeline._active_segment_start_state = self._write(segment.start_state)

    def _write(self, old):
        """Give the scene the recorded numbers, so that rounding cannot add up."""
        from phanimlib._engine import frames

        state = self.carrier.carry(old)
        frames.restore_mobjects(state)
        return state

    def _run_last_frames(self, segment, times, animations) -> None:
        scene = self.scene
        frames = self.old.timeline.frames[segment.end_frame + 1 - STEPS:segment.end_frame + 1]
        last_t = 0
        for t, frame in zip(times[-STEPS:], frames):
            dt = t - last_t
            last_t = t
            # Not added up, which would round in another way than frame by frame
            scene.time = frame.time
            for animation in animations:
                animation.update_reference_mobjects(dt, frame_rate=scene.camera.fps)
                animation.interpolate(t / animation.run_time)
            scene.update_mobjects(dt)

    def _take_frames(self, segment: TimelineSegment) -> None:
        timeline = self.scene.timeline
        old = self.old.timeline.frames[segment.start_frame + 1:segment.end_frame + 1]
        if get_random_state() != timeline._active_segment_random_state:
            raise CannotCarry("random numbers were used")
        end = timeline._capture_state(timeline._active_segment_start_state)
        close = self.carrier.compare(old[-1].state, end) == CLOSE
        states = [self.carrier.carry(frame.state) for frame in old[:-1]]
        states.append(self._write(old[-1].state) if close else end)
        timeline.take_frames(states)

    def _start_again(self) -> None:
        run_config = manim_config.run
        restarts = self.scene._reload_state.get("restarts", 0) + 1
        try:
            self.scene._restart_preview()
        finally:
            run_config.reload_state["restarts"] = restarts

    # Telling the user

    def report(self) -> None:
        """Say in one line how much was skipped."""
        if self.obstacle is not None:
            log.info("Full replay: %s", self.obstacle)
        elif self.num_jumped == 0 and self.changes.first_affected == 0:
            log.info("Full replay: %s", self._get_edit())
        else:
            line = self.changes.line
            rest = "" if line is None else f", from line {line} on in full: {self.changes.reason}"
            log.info("Reused %d of %d plays%s", self.num_jumped, self.num_plays, rest)

    def _get_edit(self) -> str:
        line = self.changes.line
        return self.changes.reason + ("" if line is None else f" (line {line})")


def _get_mobjects(animation: Animation) -> list:
    """Everything an animation updates, the parts of a group included."""
    parts = getattr(animation, "animations", None)
    if parts is not None:
        return [mob for part in parts for mob in _get_mobjects(part)]
    return [animation.mobject, *animation.get_reference_mobjects()]
