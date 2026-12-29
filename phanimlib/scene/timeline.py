from __future__ import annotations

from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import zip_longest
import random
import time
from typing import TYPE_CHECKING

import numpy as np

from phanimlib import _phanim
from phanimlib._engine.frames import close_chunks, pack_states
from phanimlib.config import manim_config
from phanimlib.logger import log
from phanimlib.scene import profiler

if TYPE_CHECKING:
    from phanimlib.scene.scene import Scene, SceneState

# How often the preview window handles events and shows a new picture. The scene
# itself steps at the fps of the video, which can be another.
WINDOW_FPS = 60
# While a build is waited for, sound goes on once this much is built past the playhead
_AUDIO_LEAD_SECONDS = 0.25
# How often the memory which recorded frames take up is looked at, and how many
# frames past the playhead are unpacked ahead of time
_BUDGET_CHECK_SECONDS = 0.25
_UNPACKED_AHEAD = 30
# Frames this far from the playhead and from the end are packed into chunks of so many,
# and the next chunks have their tables ready
_OPEN_FRAMES = 120
_CHUNK_FRAMES = 64
_CHUNKS_AHEAD = 4
# Which share of the time may go into that, and what a frame takes up apart from its records
_PACKING_SHARE = 0.1
_FRAME_BYTES = 400


@dataclass(slots=True)
class TimelineFrame:
    time: float
    state: SceneState
    # Whether the video has this frame too. The others are the states before the
    # first animation and after the last one.
    in_video: bool = False


@dataclass
class TimelineSegment:
    index: int
    label: str
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    # What the segment starts from. The frame at that time still shows the end of
    # the segment before, as the video does.
    start_state: SceneState | None = None
    # The random numbers at the start, and whether the segment used any
    random_state: tuple | None = None
    used_random: bool = False


def get_random_state() -> tuple:
    """The state of `random` and of NumPy, in a form that can be compared."""
    name, keys, *rest = np.random.get_state()
    return random.getstate(), name, keys.tobytes(), *rest


@dataclass
class Slide:
    """A named stretch of the timeline that starts at a Scene.add_slide() call."""
    index: int
    label: str
    zone: str | None
    start_time: float
    start_frame: int
    end_time: float
    end_frame: int
    end_state: SceneState | None = None
    start_state: SceneState | None = None


class SceneTimeline:
    """Records scene states across frames and provides play/pause/rewind/seek playback."""

    def __init__(
        self,
        scene: Scene,
        enabled: bool = True,
        show_overlay: bool = True,
        playback_speed: float = 1.0,
        loop: bool = False,
    ):
        self.scene: Scene = scene
        self.enabled: bool = enabled
        self.show_overlay: bool = show_overlay
        self.playback_speed: float = playback_speed
        self.loop: bool = loop

        self.frames: list[TimelineFrame] = []
        self.frame_times: list[float] = []
        self.segments: list[TimelineSegment] = []
        self.slides: list[Slide] = []
        self.current_slide: int = -1
        self._active_slide: Slide | None = None

        self.current_index: int = -1
        self.is_playing: bool = False
        self.is_live: bool = False
        self.manually_paused: bool = False
        self.is_scrubbing: bool = False
        # The recorded state on screen, where that is not the state the scene is in
        self.shown_state: SceneState | None = None
        self._browsing = 0
        # Set while the playhead moves on its own, apart from the scene: that one is being
        # built ahead, or is kept from before a reload. It is then never written into, and
        # every picture is a recorded state.
        self.detached: bool = False
        # Set while `pump` draws
        self._pumping = False
        self._next_pump = 0.0
        # When the last picture was due, see `_pace_frame`
        self._picture_due = 0.0
        self._pumped_frames = 0
        # Whether playback waits for the build to get further
        self._waiting = False
        # When set, frames before this scene time are not recorded. Fast reload
        # uses it to replay construct() without snapshotting the part before
        # the old playhead.
        self._record_from: float | None = None
        self._next_budget_check = 0.0
        self._last_budget_check = 0.0

        self._active_segment_start_time: float | None = None
        self._active_segment_start_frame: int = 0
        self._active_segment_label: str = ""
        self._active_segment_start_state: SceneState | None = None
        self._active_segment_random_state: tuple | None = None
        self._play_anchor_time: float = 0.0
        self._play_wall_start: float = 0.0
        self._audio_player = None
        self._audio_unavailable = False

    def _sync_audio(self, playing: bool | None = None) -> None:
        """Place the soundtrack at the timeline playhead and set its transport state."""
        if not self.enabled or not self.scene.file_writer.includes_sound:
            return
        if self._audio_unavailable:
            return
        if self._audio_player is None:
            try:
                from phanimlib.utils.sounds import TimelineAudioPlayer
                self._audio_player = TimelineAudioPlayer(self.scene.file_writer.audio_segment)
            except Exception:
                # Audio output is optional; the visual preview remains usable without a
                # supported output device or the optional sounddevice package.
                self._audio_unavailable = True
                return
        should_play = self.is_playing and not self._waiting if playing is None else playing
        if getattr(self.scene, "_reload_state", None) is not None:
            should_play = False
        self._audio_player.set_position(self.current_time, should_play)

    def suspend_audio(self) -> bool:
        """Pause preview audio if it is playing; report whether it was paused."""
        if self._audio_player is None or not self.is_playing:
            return False
        self._sync_audio(playing=False)
        return True

    def resume_audio(self) -> None:
        """Restore preview audio playback after `suspend_audio`."""
        self._sync_audio(playing=True)

    def audio_changed(self) -> None:
        """Refresh the preview stream after the scene soundtrack is edited."""
        if self._audio_player is not None:
            self._audio_player.set_segment(self.scene.file_writer.audio_segment)
        self._sync_audio()

    def close_audio(self) -> None:
        if self._audio_player is not None:
            self._audio_player.close()
            self._audio_player = None

    @property
    def start_time(self) -> float:
        return self.frames[0].time if self.frames else 0.0

    @property
    def end_time(self) -> float:
        return self.frames[-1].time if self.frames else 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    @property
    def current_time(self) -> float:
        if 0 <= self.current_index < len(self.frames):
            return self.frames[self.current_index].time
        return self.scene.time

    @property
    def progress(self) -> float:
        if self.duration <= 0:
            return 0.0
        return float(np.clip((self.current_time - self.start_time) / self.duration, 0.0, 1.0))

    @property
    def at_end(self) -> bool:
        return len(self.frames) > 0 and self.current_index >= len(self.frames) - 1

    @property
    def building(self) -> bool:
        """Whether construct() runs ahead of the playhead."""
        return self.detached and self.is_live

    def _follow(self, index: int) -> None:
        """Put the playhead on a frame which was just recorded, unless it moves on its own."""
        if self.detached:
            index = max(0, min(self.current_index, len(self.frames) - 1))
        self.current_index = index

    # Recording lifecycle

    def begin_recording(self) -> None:
        self.is_live = True
        self.is_playing = True
        self.manually_paused = False
        # Slides mode builds the timeline off-screen and starts audio in interact().
        self._sync_audio(playing=not self.scene.slides_mode)
        if self.enabled and not self.scene.skip_animations:
            self.record_frame(force=True)
        self._reset_play_clock()

    def record_from(self, time_value: float) -> None:
        """Skip recording frames before `time_value`, then record normally.

        The replay still runs every animation, so code edits apply; only the
        timeline snapshots before the old playhead are skipped.
        """
        self._record_from = float(time_value)

    def stop_recording(self) -> None:
        """Keep what a scene which is left unfinished has recorded, as it is.

        Nothing is recorded any more: the playhead may be in the past, where a new
        frame would cut off all that follow.
        """
        if not self.is_live:
            return
        self._record_from = None
        self._active_segment_start_time = None
        self._active_segment_start_state = None
        self._close_active_slide()
        self.is_live = False
        self._reset_play_clock()

    def finish_recording(self) -> None:
        if not self.is_live:
            self.is_playing = False
            self._sync_audio(playing=False)
            return
        # The scene may have become shorter than the old playhead, in which
        # case nothing was recorded yet; always keep the final frame.
        self._record_from = None
        if self.enabled and not self.scene.skip_animations:
            self._record_final_state()
        self._close_active_slide()
        self.is_live = False
        # The scene may have been built faster than it plays, which nothing waits for now
        self._sync_live_frontier_clock()
        if self.detached:
            self._attach_finished_scene()
            return
        self.is_playing = False
        self._sync_audio(playing=False)
        if self.frames:
            self.current_index = len(self.frames) - 1

    def _attach_finished_scene(self) -> None:
        """Join playhead and scene once it is built. Playback goes on where it is."""
        self.detached = False
        self._waiting = False
        if self.at_end or not self.frames:
            # The scene itself is what the last frame shows
            self.shown_state = None
        else:
            with self.browsing():
                self._put_state(self.shown_state or self.frames[self.current_index].state)
        self._sync_audio()
        self._note_window_event()

    def begin_segment(self, label: str = "") -> None:
        if not self.enabled or self.scene.skip_animations:
            return
        self.record_frame(force=True)
        self._active_segment_start_time = self.scene.time
        self._active_segment_start_frame = max(0, len(self.frames) - 1)
        self._active_segment_label = label
        self._active_segment_start_state = self._current_state()
        self._active_segment_random_state = get_random_state()
        slide = self._active_slide
        if slide is not None and abs(slide.start_time - self.scene.time) < 1e-9:
            # Mobjects are usually added after the marker, so the slide starts
            # from what its first animation starts from
            slide.start_state = self._active_segment_start_state

    def end_segment(self) -> None:
        if not self.enabled or self.scene.skip_animations:
            self._active_segment_start_time = None
            return
        self.record_frame(force=True)
        if self._active_segment_start_time is not None:
            start_time = self._active_segment_start_time
            start_frame = self._active_segment_start_frame
            start_state = self._active_segment_start_state
            if self.frames and start_time < self.frames[0].time:
                # Fast reload did not record the frames before its playhead,
                # so this segment can only start at the first kept frame.
                start_time = self.frames[0].time
                start_frame = 0
                start_state = None
            if self.frames and start_time < self.scene.time - 1e-9:
                self.segments.append(
                    TimelineSegment(
                        index=self.scene.num_plays,
                        label=self._active_segment_label,
                        start_time=start_time,
                        end_time=self.scene.time,
                        start_frame=start_frame,
                        end_frame=max(0, len(self.frames) - 1),
                        start_state=start_state,
                        random_state=self._active_segment_random_state,
                        used_random=self._active_segment_random_state != get_random_state(),
                    )
                )
            self._active_segment_start_time = None
            self._active_segment_start_state = None

    def mark_slide(self, label: str = "", zone: str | None = None) -> Slide:
        """Record a new slide boundary at the current scene time."""
        now = float(self.scene.time)
        if self.enabled and not self.scene.skip_animations:
            self.record_frame(force=True)
        last_frame = max(0, len(self.frames) - 1)
        state = None
        if self.enabled and not self.scene.skip_animations:
            state = self._current_state() or self._capture_state()
        first_time = self.frames[0].time if self.frames else now
        if not self.slides and now > first_time + 1e-9:
            # Content before the first marker still forms a slide of its own.
            self.slides.append(Slide(
                index=0,
                label="",
                zone=None,
                start_time=first_time,
                start_frame=0,
                end_time=now,
                end_frame=last_frame,
                end_state=state,
            ))
        if self._active_slide is not None:
            self._active_slide.end_time = now
            self._active_slide.end_frame = last_frame
            self._active_slide.end_state = state
        slide = Slide(
            index=len(self.slides),
            label=label,
            zone=zone,
            start_time=now,
            start_frame=last_frame,
            end_time=now,
            end_frame=last_frame,
            start_state=state,
        )
        self.slides.append(slide)
        self._active_slide = slide
        return slide

    def _close_active_slide(self) -> None:
        if self._active_slide is None:
            return
        last_frame = max(0, len(self.frames) - 1)
        state = self.frames[-1].state if self.frames else None
        self._active_slide.end_time = float(self.end_time if self.frames else self.scene.time)
        self._active_slide.end_frame = last_frame
        self._active_slide.end_state = state
        self._active_slide = None

    def _slide_index_for_time(self, time_value: float) -> int:
        # Where one slide ends and the next starts, the first one is still shown
        index = 0
        for slide in self.slides:
            if slide.start_time < time_value - 1e-9:
                index = slide.index
            else:
                break
        return index

    def show_slide(self, index: int, play: bool = False) -> bool:
        """Show a slide, optionally playing its animation up to its end."""
        if not self.slides:
            return False
        idx = int(np.clip(index, 0, len(self.slides) - 1))
        slide = self.slides[idx]
        self.current_slide = idx
        self.scene.camera.reset_history()
        has_animation = slide.end_time > slide.start_time + 1e-6 and len(self.frames) > 1
        if play and has_animation:
            self.is_playing = False
            self.manually_paused = False
            self._show_start(slide.start_frame, slide.start_state, reset_play_clock=False)
            self.play()
            return True
        self.is_playing = False
        self.manually_paused = True
        if self.frames:
            self.current_index = int(np.clip(
                slide.end_frame, 0, len(self.frames) - 1,
            ))
        if slide.end_state is not None:
            self._put_state(slide.end_state)
        elif self.frames:
            self.seek_frame(
                min(slide.end_frame, len(self.frames) - 1),
                reset_play_clock=False,
            )
        self._sync_audio(playing=False)
        self._note_window_event()
        return True

    def next_slide(self, play: bool = True) -> bool:
        if not self.slides:
            return False
        target = 0 if self.current_slide < 0 else self.current_slide + 1
        if target >= len(self.slides):
            return False
        return self.show_slide(target, play=play)

    def previous_slide(self, play: bool = False) -> bool:
        if not self.slides:
            return False
        if self.current_slide <= 0:
            return self.show_slide(0, play=play)
        return self.show_slide(self.current_slide - 1, play=play)

    def _capture_state(self, reference: SceneState | None = None) -> SceneState:
        from phanimlib.scene.scene import SceneState

        return SceneState(
            self.scene,
            ignore=self.scene.get_timeline_ignored_mobjects(),
            reference_state=reference,
        )

    def _current_state(self) -> SceneState | None:
        """The scene as it is now, right after a forced ``record_frame``.

        That is the last frame, unless it belongs to the video and was kept.
        None while fast reload does not record yet.
        """
        if not self.frames or self._record_from is not None:
            return None
        last = self.frames[-1]
        return self._capture_state(last.state) if last.in_video else last.state

    def _record_final_state(self) -> None:
        """Record what the scene ends with, as a frame of its own where it is new."""
        self.record_frame(force=True)
        state = self._current_state()
        if state is None:
            return
        last = self.frames[-1]
        if last.in_video and not state._looks_like(last.state):
            self.frames.append(TimelineFrame(time=last.time, state=state))
            self.frame_times.append(last.time)
            self._follow(len(self.frames) - 1)

    @profiler.timed("recording")
    def record_frame(self, force: bool = False) -> None:
        """Record the scene at its current time.

        The play and wait loops call this once for every frame of the video.
        ``force`` records the state between two of them. It takes the place of
        another such state at the same time, but never that of a video frame.
        """
        if not self.enabled or self.scene.skip_animations:
            return
        # Whoever records another state goes on from the one on screen
        self.give_shown_state()
        if self._record_from is not None:
            if self.scene.time < self._record_from - 1e-9:
                return
            self._record_from = None
        t = float(self.scene.time)

        # A seek during live recording creates a new branch. Discard the old
        # future before appending, otherwise frame_times stops being sorted and
        # bisect-based seeking can no longer reach older frames reliably.
        if self.frames and t <= self.frame_times[-1]:
            idx = bisect_left(self.frame_times, t)
            in_video = self.frame_times[idx] == t and self.frames[idx].in_video
            if in_video and idx == len(self.frames) - 1:
                self._follow(idx)
                return
            if in_video and force:
                del self.frames[idx + 1:]
                del self.frame_times[idx + 1:]
            else:
                state = self._capture_state(self.frames[idx - 1].state if idx > 0 else None)
                del self.frames[idx:]
                del self.frame_times[idx:]
                self.frames.append(TimelineFrame(time=t, state=state, in_video=not force))
                self.frame_times.append(t)
            # The frames past the new branch are gone, so a segment kept has to end within
            # what is left of the timeline, or seeking to it lands on the wrong frame
            last = len(self.frames) - 1
            kept = []
            for segment in self.segments:
                if segment.end_time > t:
                    continue
                segment.end_frame = min(segment.end_frame, last)
                segment.start_frame = min(segment.start_frame, segment.end_frame)
                kept.append(segment)
            self.segments = kept
            # Slides recorded past the branch point into the deleted future too,
            # including their end states, so drop or clamp them to the new end.
            kept_slides = []
            for slide in self.slides:
                if slide.start_time > t + 1e-9:
                    continue
                if slide.end_time > t + 1e-9:
                    slide.end_time = t
                    slide.end_frame = last
                    slide.end_state = self.frames[last].state
                slide.end_frame = min(slide.end_frame, last)
                slide.start_frame = min(slide.start_frame, slide.end_frame)
                slide.index = len(kept_slides)
                kept_slides.append(slide)
            self.slides = kept_slides
            self._active_slide = self.slides[-1] if self.slides else None
            if (
                self._active_segment_start_time is not None
                and self._active_segment_start_time > t
            ):
                self._active_segment_start_time = t
                self._active_segment_start_frame = last
            self._follow(last)
            return

        state = self._capture_state(self.frames[-1].state if self.frames else None)
        self.frames.append(TimelineFrame(time=t, state=state, in_video=not force))
        self.frame_times.append(t)
        self._follow(len(self.frames) - 1)
        self.keep_memory_budget()

    # Memory

    @profiler.timed("memory budget")
    def keep_memory_budget(self) -> None:
        """
        Pack the recorded frames far from the playhead, and keep all of them within
        ``timeline.memory_budget_mb``. Past it, they are compressed, and then moved to a
        temporary file. A thread of its own does this, so the call only tells it what is
        needed soonest.
        """
        start = time.monotonic()
        if start < self._next_budget_check:
            return
        self._next_budget_check = start + _BUDGET_CHECK_SECONDS
        timelines = [self]
        window = self.scene.window
        kept = None if window is None else window.kept_preview
        if kept is not None:
            if kept.scene is self.scene:
                # The build beside it looks after both
                return
            timelines.append(kept.scene.timeline)
        elif self.scene._fast_forward is not None:
            timelines.append(self.scene._fast_forward.old.timeline)

        since = min(start - self._last_budget_check, 1.0)
        self._last_budget_check = start
        pack_until = start + _PACKING_SHARE * max(since, _BUDGET_CHECK_SECONDS)
        soon, later, needed = [], [], set()
        for timeline in timelines:
            near, chunks, far = timeline._records_by_distance(pack_until)
            # This unpacks them, if they are packed
            soon.extend(root for state in near for root in state._recorded_nodes())
            needed.update(state._chunk for state in near if state._chunk is not None)
            soon.extend(chunks)
            later.append(far)
        close_chunks(needed)

        budget = int(manim_config.timeline.memory_budget_mb * 1024 ** 2)
        budget -= sum(len(timeline.frames) for timeline in timelines) * _FRAME_BYTES
        stats = _phanim.timeline_stats()
        over = stats["held_bytes"] + stats["record_bytes"] > budget
        # Playback also needs to stay ahead of what is packed, or only known by its recipe
        unpack = self.is_playing and (
            stats["live_recipes"] > 0 or stats["held_bytes"] < stats["live_bytes"]
        )
        if over or unpack:
            records, ahead = soon, len(soon)
            # Within the budget nothing is compressed, so there is no need to list them
            for group in zip_longest(*later) if over else ():
                for record in group:
                    if isinstance(record, _phanim.TimelineChunk):
                        records.append(record)
                    elif record is not None:
                        records.extend(record._recorded_nodes())
            try:
                _phanim.timeline_keep(records, ahead, max(budget, 0), False)
            except (OSError, RuntimeError) as error:
                log.warning("The timeline stays over its memory budget: %s", error)
        # A long timeline takes a while to list, so look less often then
        end = time.monotonic()
        spent = end - max(start, min(pack_until, end))
        self._next_budget_check = end + max(_BUDGET_CHECK_SECONDS, 20 * spent)

    def memory_bytes(self, stats: dict[str, int]) -> int:
        """What recorded frames take up in memory, given ``timeline_stats()``."""
        return stats["held_bytes"] + stats["record_bytes"] + len(self.frames) * _FRAME_BYTES

    def _records_by_distance(self, pack_until: float) -> tuple[list, list, list]:
        """
        The recorded states which are needed soonest, as at the playhead, just past it and
        at the end, where a build goes on. Then the chunks which come next. Then all chunks
        and the states which are in none, the nearest first. Until the given time, more of
        those are packed.
        """
        count = len(self.frames)
        if not count:
            return [], [], []
        at = min(max(self.current_index, 0), count - 1)
        near = {at: None, count - 1: None}
        near.update(dict.fromkeys(range(at + 1, min(count, at + 1 + _UNPACKED_AHEAD))))
        far, index = [], 0
        while index < count:
            state = self.frames[index].state
            if state._chunk is not None:
                # Those of one chunk follow each other, though the last may be cut off
                far.append((index, state._chunk))
                index += len(state._chunk) - state._place
                continue
            stop = index + 1
            while stop < count and self.frames[stop].state._chunk is None:
                stop += 1
            far.extend(self._pack_run(index, stop, at, pack_until))
            index = stop
        next_chunks = [
            chunk for start, chunk in far
            if start > at and isinstance(chunk, _phanim.TimelineChunk)
        ]
        far = [item for item in far if item[0] not in near]
        far.sort(key=lambda item: abs(item[0] - at))
        return (
            [self.frames[i].state for i in near], next_chunks[:_CHUNKS_AHEAD],
            [record for _, record in far],
        )

    def _pack_run(self, start: int, stop: int, at: int, until: float):
        """
        Pack what is far away of a run of frames without a chunk. Gives where each chunk and
        each frame which is left begins, with the chunk or the state.
        """
        last = len(self.frames) - _OPEN_FRAMES
        index = start
        while index < stop:
            if index < at + _OPEN_FRAMES and index + _CHUNK_FRAMES > at - _OPEN_FRAMES:
                # Around the playhead
                end = min(stop, at + _OPEN_FRAMES)
            elif index + _CHUNK_FRAMES > min(stop, last) or time.monotonic() > until:
                end = stop
            else:
                states = [frame.state for frame in self.frames[index:index + _CHUNK_FRAMES]]
                packed = pack_states(states)
                yield index, states[0]._chunk
                index += packed
                continue
            yield from ((i, self.frames[i].state) for i in range(index, end))
            index = end

    def take_frames(self, states: list[SceneState]) -> None:
        """Add frames of the video which were recorded by the scene before a reload."""
        self.frames.extend(
            TimelineFrame(time=state.time, state=state, in_video=True) for state in states
        )
        self.frame_times.extend(state.time for state in states)
        self._follow(len(self.frames) - 1)
        self.keep_memory_budget()

    # What is on screen

    @contextmanager
    def browsing(self):
        """
        Draw recorded states by themselves for the length of the block, for the loops in which
        nothing but the user moves the playhead. Elsewhere a seek changes the scene at once.
        """
        self._browsing += 1
        try:
            yield
        finally:
            self._browsing -= 1

    def _put_state(self, state: SceneState) -> None:
        """Show a state at the playhead.

        The scene itself takes on the last one. There the live run goes on, and there the
        user may change a finished scene. A detached playhead leaves the scene alone.
        """
        if self.detached or (
            self._browsing and not self.at_end and not self.scene._needs_shown_state()
        ):
            self.shown_state = state
        else:
            self.shown_state = None
            self.scene.restore_state(state)

    def give_shown_state(self) -> None:
        """Put the scene in the state on screen, for whoever wants to read or change it.

        With a detached playhead the scene stays as it is: scene code wants it that way.
        """
        if self.detached:
            return
        state, self.shown_state = self.shown_state, None
        if state is not None:
            with profiler.section("restoring the scene"):
                self.scene.restore_state(state)

    # Transport controls

    def _reset_play_clock(self) -> None:
        self._play_anchor_time = self.current_time
        self._play_wall_start = time.perf_counter()
        # Pictures are due in the middle of what each frame covers. Halfway between two, a
        # little delay would skip one frame and show another twice.
        self._picture_due = self._play_wall_start

    def _note_window_event(self) -> None:
        if self.scene.window is not None:
            self.scene.window.note_event()

    def play(self) -> None:
        if not self.is_live and self.at_end and len(self.frames) > 1:
            self.seek_frame(0)
        self.is_playing = True
        self.manually_paused = False
        self._reset_play_clock()
        self._sync_audio(playing=True)
        self._note_window_event()

    def pause(self) -> None:
        self.is_playing = False
        self.manually_paused = True
        self._sync_audio(playing=False)
        self._note_window_event()

    def toggle_play(self) -> None:
        if self.is_playing:
            self.pause()
            return
        if self.scene.slides_mode and self.slides:
            if self.current_slide < 0:
                self.show_slide(0, play=True)
                return
            slide = self.slides[self.current_slide]
            at_slide_end = (
                self.current_index >= slide.end_frame
                or abs(self.current_time - slide.end_time) < 1e-6
            )
            if at_slide_end:
                if self.current_slide + 1 < len(self.slides):
                    self.show_slide(self.current_slide + 1, play=True)
                else:
                    self.show_slide(self.current_slide, play=True)
                return
            self.play()
            return
        self.play()

    def rewind(self, duration: float | None = None) -> None:
        if not self.frames:
            return
        if duration is None:
            self.seek_frame(0)
        else:
            self.seek(self.current_time - float(duration))

    def seek_to_end(self) -> None:
        if self.frames:
            self.seek_frame(len(self.frames) - 1)

    def seek_fraction(self, fraction: float, sync_audio: bool = True) -> None:
        if not self.frames:
            return
        clamped = float(np.clip(fraction, 0.0, 1.0))
        if clamped <= 0.0:
            self.seek_frame(0, sync_audio=sync_audio)
            return
        if clamped >= 1.0:
            self.seek_frame(len(self.frames) - 1, sync_audio=sync_audio)
            return
        target_time = self.start_time + clamped * self.duration
        self.seek(target_time, sync_audio=sync_audio)

    def seek(
        self,
        target_time: float,
        sync_audio: bool = True,
        reset_play_clock: bool = True,
    ) -> None:
        if not self.frames:
            return
        if target_time <= self.start_time:
            self.seek_frame(
                0,
                sync_audio=sync_audio,
                reset_play_clock=reset_play_clock,
            )
            return
        if target_time >= self.end_time:
            self.seek_frame(
                len(self.frames) - 1,
                sync_audio=sync_audio,
                reset_play_clock=reset_play_clock,
            )
            return
        self.seek_frame(
            self._nearest_frame(target_time),
            sync_audio=sync_audio,
            reset_play_clock=reset_play_clock,
        )

    def _nearest_frame(self, target_time: float) -> int:
        clamped = float(np.clip(target_time, self.start_time, self.end_time))
        idx = bisect_left(self.frame_times, clamped)
        if idx >= len(self.frame_times):
            idx = len(self.frame_times) - 1
        elif idx > 0:
            before = self.frame_times[idx - 1]
            after = self.frame_times[idx]
            if abs(clamped - before) <= abs(after - clamped):
                idx -= 1
        return idx

    def seek_frame(
        self,
        index: int,
        sync_audio: bool = True,
        reset_play_clock: bool = True,
    ) -> None:
        if not self.frames:
            return
        idx = int(np.clip(index, 0, len(self.frames) - 1))
        self._show_state(idx, self.frames[idx].state, sync_audio, reset_play_clock)

    def _show_start(
        self,
        index: int,
        state: SceneState | None,
        reset_play_clock: bool = True,
    ) -> None:
        """Seek to where a segment or slide starts, and show the state it starts from."""
        idx = min(index, len(self.frames) - 1)
        self._show_state(idx, state or self.frames[idx].state, True, reset_play_clock)

    @profiler.timed("finding the state")
    def _show_state(
        self,
        index: int,
        state: SceneState,
        sync_audio: bool,
        reset_play_clock: bool,
    ) -> None:
        self.current_index = index
        # Updaters must not run here: the state already holds what they did, and
        # the Python values they read are those of the end of the scene.
        self._put_state(state)
        if reset_play_clock:
            # A jump. Playback also seeks, from frame to frame, but keeps its clock.
            self.scene.camera.reset_history()
            if self.slides:
                self.current_slide = self._slide_index_for_time(self.current_time)
        if sync_audio:
            self._sync_audio()
        if self.is_playing and reset_play_clock:
            self._reset_play_clock()
        self._note_window_event()

    def step(self, delta_frames: int = 1) -> None:
        if not self.frames:
            return
        self.pause()
        self.seek_frame(self.current_index + delta_frames)

    def previous_segment(self) -> None:
        if not self.frames:
            return
        if not self.segments:
            self.rewind()
            return
        curr_t = self.current_time
        for seg in reversed(self.segments):
            if seg.start_time < curr_t - 1e-3:
                self._show_start(seg.start_frame, seg.start_state)
                return
        self.rewind()

    def next_segment(self) -> None:
        if not self.frames:
            return
        curr_t = self.current_time
        for seg in self.segments:
            if seg.start_time > curr_t + 1e-3:
                self._show_start(seg.start_frame, seg.start_state)
                return
        self.seek_to_end()

    # Overlay & live/interactive loops

    def toggle_overlay(self, show: bool | None = None) -> None:
        self.show_overlay = (not self.show_overlay) if show is None else bool(show)
        self._note_window_event()

    def should_show_overlay(self) -> bool:
        return self.enabled and self.show_overlay and len(self.frames) > 1

    def _overlay_fraction(self, time_value: float) -> float:
        if self.duration <= 0:
            return 0.0
        return float(np.clip((time_value - self.start_time) / self.duration, 0.0, 1.0))

    def overlay_state(self) -> dict:
        """Snapshot for the Rust ``InteractiveOverlay`` widgets."""
        from phanimlib.renderer.postprocess import RTDenoise

        camera = getattr(self.scene, "camera", None)
        renderer = getattr(camera, "renderer", None)
        ray_tracing = bool(getattr(renderer, "ray_tracing_active", False))
        memory = _phanim.timeline_stats()
        shown, effects = {}, getattr(camera, "post_processing_effects", ())
        if self.shown_state is not None:
            shown = self.shown_state.render_state
            effects = [effect for effect, _ in self.shown_state.effect_states]
        pbr_quality = shown.get("pbr_quality", getattr(camera, "pbr_quality", "off"))
        expand_x, expand_y = (
            camera._get_view_expansion() if camera is not None else (1.0, 1.0)
        )
        return {
            "visible": self.should_show_overlay(),
            "playing": self.is_playing,
            "current_time": max(0.0, self.current_time - self.start_time),
            "total_time": self.duration,
            "progress": self.progress,
            "segments": [
                fraction
                for segment in self.segments
                if 0.0 < (fraction := self._overlay_fraction(segment.start_time)) < 1.0
            ],
            "slides": [
                fraction
                for slide in self.slides
                if 0.0 < (fraction := self._overlay_fraction(slide.start_time)) < 1.0
            ],
            "frame_index": self.current_index,
            "frame_count": len(self.frames),
            "building": self.building,
            "memory_bytes": self.memory_bytes(memory),
            "disk_bytes": memory["disk_bytes"],
            "ray_tracing": ray_tracing,
            "scene_title": type(self.scene).__name__,
            # Unlike the transport bar, these also serve a scene of one still frame
            "toggles_visible": self.enabled and self.show_overlay,
            "video_extent": (1.0 / expand_x, 1.0 / expand_y),
            "render_scale": camera._preview_render_scale() if camera is not None else 1.0,
            "tone_mapping": shown.get("tone_mapping", getattr(camera, "tone_mapping", None)),
            "ray_tracing_available": bool(getattr(renderer, "ray_tracing_wanted", False)),
            "effects_available": pbr_quality != "off" or any(
                not isinstance(effect, RTDenoise)
                for effect in effects
            ),
        }

    def _sync_live_frontier_clock(self) -> None:
        self.scene.virtual_animation_start_time = self.scene.time
        self.scene.real_animation_start_time = time.time()

    def _frame_dt(self) -> float:
        """Seconds from one picture of the window to the next."""
        return 1.0 / WINDOW_FPS

    def _pace_frame(self) -> None:
        """
        Sleep until the next picture is due. That is counted from when the last one was due,
        not from when it was drawn, as each sleep ends a little late.
        """
        frame_dt = self._frame_dt()
        now = time.perf_counter()
        # Pictures that were missed are left out
        missed = max(int((now - self._picture_due) / frame_dt), 1)
        self._picture_due += missed * frame_dt
        with profiler.waiting():
            time.sleep(max(self._picture_due - now, 0.0))
        if profiler.active is not None:
            profiler.active.end_loop()

    def _draw_idle_frame(self) -> None:
        self.keep_memory_budget()
        self._update_idle_mobjects()
        self.scene.draw_frame(dt=0)

    def _update_idle_mobjects(self) -> None:
        """Run the updaters which may run while the scene stands still.

        A recorded frame already holds what its updaters did, and a live run which
        is paused must go on from where it was. What is left are the tools of
        InteractiveScene, and a finished scene the user is changing.
        """
        scene = self.scene
        still_frame = len(self.frames) <= 1
        if not (self.is_live or self.detached) and (
            still_frame or self.at_end and scene._responds_to_input()
        ):
            scene.update_mobjects(0)
            return
        with profiler.section("updaters"):
            for mobject in scene.get_timeline_ignored_mobjects():
                if mobject in scene.mobjects:
                    mobject.update(0)

    def _playback_limit(self) -> tuple[float, int]:
        """Time and frame where the current play stretch ends."""
        limit_time = self.end_time
        limit_index = len(self.frames) - 1
        if self.scene.slides_mode and self.slides:
            # Derive the slide from the playhead rather than trusting a cached
            # index: a seek or scrub moves the playhead without touching it.
            current = self.current_time
            slide = next(
                (
                    candidate for candidate in self.slides
                    if candidate.end_time > current + 1e-9
                ),
                self.slides[-1],
            )
            self.current_slide = slide.index
            limit_time = min(limit_time, slide.end_time)
            limit_index = min(slide.end_frame, len(self.frames) - 1)
        return limit_time, limit_index

    def _playback_step(
        self,
        limit_time: float,
        limit_index: int,
        *,
        loop_at_limit: bool = False,
        pause_at_limit: bool = False,
    ) -> bool:
        """Advance the playhead one frame toward the wall-clock target and draw it.

        Returns True once the playhead reaches ``limit_time``. There it rests on
        ``limit_index``, pausing when ``pause_at_limit`` is set, or wraps back to
        the start when ``loop_at_limit`` is set.
        """
        elapsed = (time.perf_counter() - self._play_wall_start) * self.playback_speed
        target_time = self._play_anchor_time + elapsed
        reached = target_time >= limit_time
        self.keep_memory_budget()
        if self._waiting and limit_time - target_time > _AUDIO_LEAD_SECONDS:
            self._waiting = False
            self._sync_audio()
        if reached and self.building:
            # Wait here, and go on by itself once there is more
            if not self.at_end:
                self.seek_frame(limit_index, sync_audio=False, reset_play_clock=False)
            self._reset_play_clock()
            if not self._waiting:
                self._waiting = True
                self._sync_audio(playing=False)
        elif not reached:
            index = self._nearest_frame(target_time)
            # The window can be faster than the video. And a segment which was
            # jumped to keeps showing its start until its first frame is due.
            if index != self.current_index:
                self.seek_frame(index, sync_audio=False, reset_play_clock=False)
        elif loop_at_limit:
            self.seek_frame(0)
            self._reset_play_clock()
            if self.scene.slides_mode and self.slides:
                self.current_slide = 0
        else:
            self.seek_frame(limit_index, reset_play_clock=False)
            if self.scene.slides_mode and self.slides:
                # Rest on the whole slide, with what was added after its last animation
                end_state = self.slides[self.current_slide].end_state
                if end_state is not None:
                    self._put_state(end_state)
            if pause_at_limit:
                self.is_playing = False
                self._sync_audio(playing=False)
        self.scene.draw_frame(dt=0, force_draw=True)
        return reached

    def handle_live_playback(self) -> None:
        """Handles pause, rewind, and catch-up playback while construct() is running."""
        if not self.enabled or self.scene.window is None or not self.frames:
            return
        if self.building:
            # The user moves about while construct() goes on, see `pump`
            return
        if self.scene._reload_state is not None:
            # Nobody is watching, so where construct() pauses or seeks it goes on at once
            if not self.at_end:
                self.seek_frame(len(self.frames) - 1)
            self.is_playing = True
            self.manually_paused = False
            return
        if self.is_playing and self.at_end:
            return

        self._reset_play_clock()
        with self.browsing():
            self._browse_live_run()
        self._sync_live_frontier_clock()

    def _browse_live_run(self) -> None:
        """Let the user go back in time until playback has caught up with the live run."""
        from phanimlib.scene.scene import EndScene

        while not (self.is_playing and self.at_end):
            if self.scene._end_scene_requested:
                self.scene._end_scene_requested = False
                raise EndScene()
            if self.scene.is_window_closing():
                raise EndScene()
            self.scene.check_for_source_reload()

            if self.is_playing:
                if self._playback_step(self.end_time, len(self.frames) - 1):
                    break
            else:
                self._draw_idle_frame()
            self._pace_frame()

    # Building ahead

    def pump(self) -> None:
        """
        While construct() runs ahead of the playhead: handle the window's events and draw
        what is at the playhead, if a new picture is due. Returns at once otherwise.
        """
        from phanimlib.scene.scene import EndScene

        start = time.monotonic()
        if self._pumping or start < self._next_pump:
            return
        if len(self.frames) != self._pumped_frames:
            # The transport bar shows how much is built, also while paused
            self._pumped_frames = len(self.frames)
            self._note_window_event()
        self._pumping = True
        try:
            if self.frames and self.shown_state is None:
                self.shown_state = self.frames[self.current_index].state
            with self.browsing(), profiler.playing():
                if self.is_playing and self.frames:
                    self._play_on()
                else:
                    self._draw_idle_frame()
        finally:
            self._pumping = False
        end = time.monotonic()
        # Leave the build at least half of the time
        self._next_pump = end + max(self._frame_dt(), end - start)
        if self.scene.is_window_closing():
            raise EndScene()

    def stop_building_ahead(self) -> None:
        """
        Let the scene go on together with the user from here, once playback has caught up
        with it. For what needs the user at this very moment.
        """
        if not self.detached or self._pumping:
            return
        if self.building and self.scene._reload_state is None and self.frames:
            # What was changed since the last frame is shown before the scene goes live
            if not self.scene.skip_animations:
                self._record_final_state()
            self._reset_play_clock()
            # As in `pump`, what is drawn here is the recorded state at the playhead
            self._pumping = True
            try:
                with self.browsing(), profiler.playing():
                    self._browse_live_run()
            finally:
                self._pumping = False
            self._waiting = False
            self._sync_live_frontier_clock()
            self._sync_audio()
        self.detached = False
        self.shown_state = None
        profiler.stop_building()

    @contextmanager
    def live(self):
        """Like `stop_building_ahead`, and go on ahead again after the block."""
        resume = self.building and not self._pumping
        self.stop_building_ahead()
        yield
        if resume and self.is_live:
            self.detached = True
            self._reset_play_clock()

    def step_interact(self) -> None:
        """Runs one iteration of Scene.interact()."""
        profiler.stop_building()
        self.scene.check_for_source_reload()
        if not self.is_playing and self._still_frame_moves():
            self.scene.update_frame(self._frame_dt())
            return
        with self.browsing():
            if self.is_playing and self.frames:
                self._play_on()
            else:
                self._draw_idle_frame()

        self._pace_frame()

    def step_beside_build(self) -> None:
        """Like ``step_interact``, but without waiting, while another scene is being built."""
        with self.browsing():
            if self.is_playing and self.frames:
                self._play_on()
            else:
                self._draw_idle_frame()

    def _play_on(self) -> None:
        limit_time, limit_index = self._playback_limit()
        loop_at_limit = (
            self.loop
            and len(self.frames) > 1
            and limit_time >= self.end_time - 1e-9
        )
        self._playback_step(
            limit_time,
            limit_index,
            loop_at_limit=loop_at_limit,
            pause_at_limit=not loop_at_limit,
        )

    def _still_frame_moves(self) -> bool:
        """Whether this is a scene of one frame whose updaters go on in real time."""
        return (
            len(self.frames) <= 1
            and not self.detached
            and not self.manually_paused
            and self.scene.should_update_mobjects()
        )

    # Overlay interaction

    def handle_overlay_action(self, action: str, value: float = 0.0) -> bool:
        """Apply an intent from the Rust overlay widgets."""
        if action == "toggle_play":
            self.toggle_play()
        elif action == "rewind":
            self.rewind()
        elif action == "seek":
            if not self.is_scrubbing:
                if self.is_playing:
                    self.pause()
                self.is_scrubbing = True
            self.seek_fraction(float(value), sync_audio=False)
        elif action == "seek_released":
            was_scrubbing = self.is_scrubbing
            self.is_scrubbing = False
            if was_scrubbing:
                self._sync_audio(playing=False)
        else:
            return False
        return True
