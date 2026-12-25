from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from phanimlib.scene.scene import Scene, SceneState


@dataclass
class TimelineFrame:
    time: float
    state: SceneState


@dataclass
class TimelineSegment:
    index: int
    label: str
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int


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
        # When set, frames before this scene time are not recorded. Fast reload
        # uses it to replay construct() without snapshotting the part before
        # the old playhead.
        self._record_from: float | None = None

        self._active_segment_start_time: float | None = None
        self._active_segment_start_frame: int = 0
        self._active_segment_label: str = ""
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
        should_play = self.is_playing if playing is None else playing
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
            self._audio_player.close()
            self._audio_player = None
        self._sync_audio(playing=self.is_playing)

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

    # Recording lifecycle

    def begin_recording(self) -> None:
        self.is_live = True
        self.is_playing = True
        self.manually_paused = False
        # Slides mode builds the timeline off-screen and starts audio in interact().
        self._sync_audio(playing=not self.scene.slides_mode)
        if self.enabled and not self.scene.skip_animations:
            self.record_frame()

    def record_from(self, time_value: float) -> None:
        """Skip recording frames before `time_value`, then record normally.

        The replay still runs every animation, so code edits apply; only the
        timeline snapshots before the old playhead are skipped.
        """
        self._record_from = float(time_value)

    def finish_recording(self) -> None:
        # The scene may have become shorter than the old playhead, in which
        # case nothing was recorded yet; always keep the final frame.
        self._record_from = None
        if self.enabled and not self.scene.skip_animations:
            self.record_frame(force=True)
        self._close_active_slide()
        self.is_live = False
        self.is_playing = False
        self._sync_audio(playing=False)
        if self.frames:
            self.current_index = len(self.frames) - 1

    def begin_segment(self, label: str = "") -> None:
        if not self.enabled or self.scene.skip_animations:
            return
        self.record_frame(force=True)
        self._active_segment_start_time = self.scene.time
        self._active_segment_start_frame = max(0, len(self.frames) - 1)
        self._active_segment_label = label

    def end_segment(self) -> None:
        if not self.enabled or self.scene.skip_animations:
            self._active_segment_start_time = None
            return
        self.record_frame(force=True)
        if self._active_segment_start_time is not None:
            start_time = self._active_segment_start_time
            start_frame = self._active_segment_start_frame
            if self.frames and start_time < self.frames[0].time:
                # Fast reload did not record the frames before its playhead,
                # so this segment can only start at the first kept frame.
                start_time = self.frames[0].time
                start_frame = 0
            if self.frames and start_time < self.scene.time - 1e-9:
                self.segments.append(
                    TimelineSegment(
                        index=self.scene.num_plays,
                        label=self._active_segment_label,
                        start_time=start_time,
                        end_time=self.scene.time,
                        start_frame=start_frame,
                        end_frame=max(0, len(self.frames) - 1),
                    )
                )
            self._active_segment_start_time = None

    def mark_slide(self, label: str = "", zone: str | None = None) -> Slide:
        """Record a new slide boundary at the current scene time."""
        from phanimlib.scene.scene import SceneState

        now = float(self.scene.time)
        if self.enabled and not self.scene.skip_animations:
            self.record_frame(force=True)
        last_frame = max(0, len(self.frames) - 1)
        state = None
        if self.enabled and not self.scene.skip_animations:
            if self.frames and abs(self.frames[-1].time - now) < 1e-9:
                state = self.frames[-1].state
            else:
                state = SceneState(
                    self.scene,
                    ignore=self.scene.get_timeline_ignored_mobjects(),
                )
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
        )
        self.slides.append(slide)
        self._active_slide = slide
        return slide

    def _close_active_slide(self) -> None:
        if self._active_slide is None:
            return
        last_frame = max(0, len(self.frames) - 1)
        state = self.frames[-1].state if self.frames else None
        self._active_slide.end_time = float(self.scene.time)
        self._active_slide.end_frame = last_frame
        self._active_slide.end_state = state
        self._active_slide = None

    def _slide_index_for_time(self, time_value: float) -> int:
        index = 0
        for slide in self.slides:
            if slide.start_time <= time_value + 1e-9:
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
            start_frame = min(slide.start_frame, len(self.frames) - 1)
            self.seek_frame(start_frame, sync_audio=True, reset_play_clock=False)
            self.play()
            return True
        self.is_playing = False
        self.manually_paused = True
        if self.frames:
            self.current_index = int(np.clip(
                slide.end_frame, 0, len(self.frames) - 1,
            ))
        if slide.end_state is not None:
            self.scene.restore_state(slide.end_state)
            self.scene.update_mobjects(0)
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

    def record_frame(self, force: bool = False) -> None:
        if not self.enabled or self.scene.skip_animations:
            return
        if self._record_from is not None:
            if self.scene.time < self._record_from - 1e-9:
                return
            self._record_from = None
        from phanimlib.scene.scene import SceneState

        t = float(self.scene.time)
        ignored = self.scene.get_timeline_ignored_mobjects()

        # A seek during live recording creates a new branch. Discard the old
        # future before appending, otherwise frame_times stops being sorted and
        # bisect-based seeking can no longer reach older frames reliably.
        if self.frames and t <= self.frame_times[-1]:
            idx = bisect_left(self.frame_times, t)
            if idx < len(self.frames) and self.frame_times[idx] == t:
                if not force and idx == len(self.frames) - 1:
                    return
                ref_state = self.frames[idx - 1].state if idx > 0 else None
                state = SceneState(self.scene, ignore=ignored, reference_state=ref_state)
                self.frames[idx] = TimelineFrame(time=t, state=state)
                del self.frames[idx + 1:]
                del self.frame_times[idx + 1:]
            else:
                ref_state = self.frames[idx - 1].state if idx > 0 else None
                state = SceneState(self.scene, ignore=ignored, reference_state=ref_state)
                del self.frames[idx:]
                del self.frame_times[idx:]
                self.frames.append(TimelineFrame(time=t, state=state))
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
            self.current_index = last
            return

        ref_state = self.frames[-1].state if self.frames else None
        state = SceneState(self.scene, ignore=ignored, reference_state=ref_state)
        self.frames.append(TimelineFrame(time=t, state=state))
        self.frame_times.append(t)
        self.current_index = len(self.frames) - 1

    # Transport controls

    def _reset_play_clock(self) -> None:
        self._play_anchor_time = self.current_time
        self._play_wall_start = time.time()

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
        clamped = float(np.clip(target_time, self.start_time, self.end_time))
        idx = bisect_left(self.frame_times, clamped)
        if idx >= len(self.frame_times):
            idx = len(self.frame_times) - 1
        elif idx > 0:
            before = self.frame_times[idx - 1]
            after = self.frame_times[idx]
            if abs(clamped - before) <= abs(after - clamped):
                idx -= 1
        self.seek_frame(
            idx,
            sync_audio=sync_audio,
            reset_play_clock=reset_play_clock,
        )

    def seek_frame(
        self,
        index: int,
        sync_audio: bool = True,
        reset_play_clock: bool = True,
    ) -> None:
        if not self.frames:
            return
        idx = int(np.clip(index, 0, len(self.frames) - 1))
        self.current_index = idx
        self.scene.restore_state(self.frames[idx].state)
        self.scene.update_mobjects(0)
        if reset_play_clock:
            # A jump. Playback also seeks, from frame to frame, but keeps its clock.
            self.scene.camera.reset_history()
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
                self.seek_frame(seg.start_frame)
                return
        self.rewind()

    def next_segment(self) -> None:
        if not self.frames:
            return
        curr_t = self.current_time
        for seg in self.segments:
            if seg.start_time > curr_t + 1e-3:
                self.seek_frame(seg.start_frame)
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
            "ray_tracing": ray_tracing,
            "scene_title": type(self.scene).__name__,
            # Unlike the transport bar, these also serve a scene of one still frame
            "toggles_visible": self.enabled and self.show_overlay,
            "video_extent": (1.0 / expand_x, 1.0 / expand_y),
            "render_scale": camera._preview_render_scale() if camera is not None else 1.0,
            "tone_mapping": getattr(camera, "tone_mapping", None),
            "ray_tracing_available": bool(getattr(renderer, "ray_tracing_wanted", False)),
            "effects_available": getattr(camera, "pbr_quality", "off") != "off" or any(
                not isinstance(effect, RTDenoise)
                for effect in getattr(camera, "post_processing_effects", ())
            ),
        }

    def _sync_live_frontier_clock(self) -> None:
        self.scene.virtual_animation_start_time = self.scene.time
        self.scene.real_animation_start_time = time.time()

    def _frame_dt(self) -> float:
        return 1.0 / max(1, self.scene.camera.fps)

    def _pace_frame(self, loop_start: float, frame_dt: float) -> None:
        time.sleep(max(frame_dt - (time.time() - loop_start), 0.0))

    def _draw_idle_frame(self) -> None:
        self.scene.update_mobjects(0)
        self.scene.draw_frame(dt=0)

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
        elapsed = (time.time() - self._play_wall_start) * self.playback_speed
        target_time = self._play_anchor_time + elapsed
        reached = target_time >= limit_time
        if not reached:
            self.seek(
                target_time,
                sync_audio=False,
                reset_play_clock=False,
            )
        elif loop_at_limit:
            self.seek_frame(0)
            self._reset_play_clock()
            if self.scene.slides_mode and self.slides:
                self.current_slide = 0
        else:
            self.seek_frame(limit_index, reset_play_clock=False)
            if pause_at_limit:
                self.is_playing = False
                self._sync_audio(playing=False)
        self.scene.draw_frame(dt=0, force_draw=True)
        return reached

    def handle_live_playback(self) -> None:
        """Handles pause, rewind, and catch-up playback while construct() is running."""
        if not self.enabled or self.scene.window is None or not self.frames:
            return
        if self.is_playing and self.at_end:
            return

        from phanimlib.scene.scene import EndScene

        frame_dt = self._frame_dt()
        self._reset_play_clock()

        while not (self.is_playing and self.at_end):
            if self.scene._end_scene_requested:
                self.scene._end_scene_requested = False
                raise EndScene()
            if self.scene.is_window_closing():
                raise EndScene()
            self.scene.check_for_source_reload()

            loop_start = time.time()
            if self.is_playing:
                if self._playback_step(self.end_time, len(self.frames) - 1):
                    break
            else:
                self._draw_idle_frame()
            self._pace_frame(loop_start, frame_dt)

        self._sync_live_frontier_clock()

    def step_interact(self) -> None:
        """Runs one iteration of Scene.interact()."""
        self.scene.check_for_source_reload()
        frame_dt = self._frame_dt()
        loop_start = time.time()

        if self.is_playing and self.frames:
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
        elif (
            len(self.frames) <= 1
            and not self.manually_paused
            and self.scene.should_update_mobjects()
        ):
            self.scene.update_frame(frame_dt)
            return
        else:
            self._draw_idle_frame()

        self._pace_frame(loop_start, frame_dt)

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
