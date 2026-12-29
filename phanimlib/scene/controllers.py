"""Small controllers that hold the non-trivial internals of Scene.

The public Scene methods stay as thin delegates so existing scenes and the
public API keep the same names and behavior.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np

from phanimlib.animation.animation import Animation, prepare_animation
from phanimlib.camera.keyframes import CameraKeyframe
from phanimlib.config import manim_config
from phanimlib.constants import OUT, RIGHT, ORIGIN
from phanimlib.logger import log
from phanimlib.mobject.mobject import Mobject
from phanimlib.scene import profiler
from phanimlib.scene.zone import Subzone, Zone, _normalize_direction
from phanimlib.utils.rate_functions import smooth

if TYPE_CHECKING:
    from typing import Callable, Optional
    from phanimlib.mobject.mobject import _AnimationBuilder
    from phanimlib.scene.scene import Scene


class SceneRuntime:
    """Lifecycle helpers for play, wait and background animations."""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.background_animations: list[tuple[Animation, float]] = []

    @profiler.timed("animations")
    def progress_background_animations(self, dt: float) -> None:
        scene = self.scene
        if not self.background_animations:
            return
        active = []
        finished = []
        for animation, elapsed in self.background_animations:
            elapsed += dt
            run_time = animation.run_time
            alpha = 1.0 if run_time <= 0 else min(elapsed / run_time, 1.0)
            with profiler.section(type(animation).__name__):
                animation.update_reference_mobjects(dt, frame_rate=scene.camera.fps)
                animation.interpolate(alpha)
            if run_time <= 0 or elapsed >= run_time - 1e-9:
                finished.append(animation)
            else:
                active.append((animation, elapsed))
        self.background_animations = active
        for animation in finished:
            animation.finish()
            animation.clean_up_from_scene(scene)

    def finish_background_animations(self) -> None:
        if not self.background_animations:
            return
        animations = [animation for animation, _ in self.background_animations]
        self.background_animations = []
        self.scene.finish_animations(animations)

    def play(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ) -> None:
        scene = self.scene
        if len(proto_animations) == 0:
            log.warning("Called Scene.play with no animations")
            return
        animations = list(map(prepare_animation, proto_animations))
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        description = ", ".join(type(a).__name__ for a in animations[:2])
        if len(animations) > 2:
            description += ", ..."
        scene.pre_play(description, record_segment=False)
        with profiler.section("starting animations"):
            scene.begin_animations(animations)
        # Animation.begin() establishes each mobject's true starting appearance
        # (for example, an empty path for ShowCreation). Capture that state after
        # it runs so timeline playback never flashes the untouched full object.
        scene.timeline.begin_segment(description)
        scene.progress_through_animations(animations)
        scene.finish_animations(animations)
        scene.post_play()

    def play_bg(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ) -> None:
        scene = self.scene
        if len(proto_animations) == 0:
            log.warning("Called Scene.play_bg with no animations")
            return
        animations = list(map(prepare_animation, proto_animations))
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        scene.begin_animations(animations)
        for animation in animations:
            self.background_animations.append((animation, 0.0))

    def wait(
        self,
        duration: Optional[float] = None,
        stop_condition: Callable[[], bool] = None,
        note: str = None,
        ignore_presenter_mode: bool = False,
    ) -> None:
        scene = self.scene
        if duration is None:
            duration = scene.default_wait_time
        scene.pre_play("Wait")
        scene.update_mobjects(dt=0)
        if scene.presenter_mode and not scene.skip_animations and not ignore_presenter_mode:
            if note:
                log.info(note)
            scene.hold_loop()
        elif stop_condition is not None or not scene._jump_play(duration):
            # A condition may ask for what the user does, so the scene waits for them
            with scene.timeline.live() if stop_condition is not None else nullcontext():
                self._run_wait(duration, stop_condition)
        scene.post_play()

    def _run_wait(self, duration: float, stop_condition: Callable[[], bool] | None) -> None:
        scene = self.scene
        time_progression = scene.get_wait_time_progression(duration, stop_condition)
        last_t = 0
        for t in time_progression:
            scene.check_for_source_reload()
            dt = t - last_t
            last_t = t
            scene.increment_time(dt)
            self.progress_background_animations(dt)
            scene.update_mobjects(dt)
            scene.timeline.record_frame()
            with scene.timeline.browsing():
                scene.draw_frame(dt)
            scene.emit_frame()
            scene.timeline.handle_live_playback()
            if stop_condition is not None and stop_condition():
                break


class TimelineController:
    """Transport, slide markers and timeline-facing scene helpers.

    Scene code calls these, and expects the mobjects at the time it asked for.
    """

    def __init__(self, scene: Scene):
        self.scene = scene

    @property
    def timeline(self):
        return self.scene.timeline

    def pause(self) -> None:
        self.timeline.stop_building_ahead()
        self.timeline.pause()

    def resume(self) -> None:
        self.timeline.stop_building_ahead()
        self.timeline.play()

    def toggle_playback(self) -> None:
        self.timeline.stop_building_ahead()
        self.timeline.toggle_play()

    def rewind(self, duration: float | None = None) -> None:
        self.timeline.stop_building_ahead()
        self.timeline.rewind(duration)
        self.timeline.give_shown_state()

    def seek(self, target_time: float) -> None:
        self.timeline.stop_building_ahead()
        self.timeline.seek(target_time)
        self.timeline.give_shown_state()

    def add_slide(
        self,
        zone: str | None = None,
        camera_direction: np.ndarray | None = None,
        run_time: float = 1.0,
        animate: bool = True,
        label: str | None = None,
        direction: np.ndarray | None = None,
    ):
        scene = self.scene
        view_direction = camera_direction if camera_direction is not None else direction
        slide = self.timeline.mark_slide(
            label=label if label is not None else (zone or ""),
            zone=zone,
        )
        if zone is not None:
            scene.go_to_zone(
                zone,
                direction=view_direction,
                run_time=run_time,
                animate=animate,
            )
        return slide

    def next_slide(self, play: bool = True) -> bool:
        found = self.timeline.next_slide(play=play)
        self.timeline.give_shown_state()
        return found

    def previous_slide(self, play: bool = False) -> bool:
        found = self.timeline.previous_slide(play=play)
        self.timeline.give_shown_state()
        return found


class CameraGestures:
    """Mouse and key navigation of the preview camera.

    The scene routes events here, and this moves only the preview frame: the
    canonical camera frame belongs to the scene and is recorded every frame,
    so moving it here would change what the scene plays back.
    """

    def __init__(self, scene: Scene):
        self.scene = scene

    def _commit(self, frame) -> None:
        self.scene.camera.update_preview_view_offset(frame)

    def on_mouse_motion(self, d_point: np.ndarray) -> None:
        window = self.scene.window
        if window is None:
            return
        frame = self.scene.camera.get_preview_frame()
        if window.is_key_pressed(ord(manim_config.key_bindings.pan_3d)):
            ff_d_point = frame.to_fixed_frame_point(d_point, relative=True)
            ff_d_point *= self.scene.pan_sensitivity
            # FPS mouse-look: right turns the view right, up looks up.
            frame.increment_theta(-ff_d_point[0])
            frame.increment_phi(ff_d_point[1])
            self._commit(frame)
        elif window.is_key_pressed(ord(manim_config.key_bindings.pan)):
            frame.shift(-d_point)
            self._commit(frame)

    def on_mouse_drag(self, d_point: np.ndarray) -> None:
        if not self.scene.drag_to_pan:
            return
        frame = self.scene.camera.get_preview_frame()
        frame.shift(-d_point)
        self._commit(frame)

    def on_mouse_scroll(self, point: np.ndarray, y_pixel_offset: float) -> None:
        rel_offset = -y_pixel_offset / self.scene.camera.get_pixel_height()
        if self.scene.invert_zoom_scroll:
            rel_offset *= -1
        frame = self.scene.camera.get_preview_frame()
        frame.scale(
            1 - self.scene.scroll_sensitivity * rel_offset,
            about_point=point,
        )
        self._commit(frame)

    def reset(self) -> None:
        self.scene.camera.reset_preview_view()


class CameraController:
    """Camera moves, follow handles and keyframe tracks."""

    def __init__(self, scene: Scene):
        self.scene = scene

    @staticmethod
    def orientation_for_view_direction(direction: np.ndarray):
        from scipy.spatial.transform import Rotation

        view_direction = _normalize_direction(direction)
        orientation, _ = Rotation.align_vectors([view_direction], [OUT])
        return orientation

    def move_camera_to(
        self,
        point: np.ndarray,
        orientation=None,
        height: float | None = None,
        run_time: float = 1.0,
        animate: bool = True,
    ) -> None:
        scene = self.scene
        point = np.asarray(point, dtype=float)
        if animate:
            frame_animation = scene.frame.animate.move_to(point)
            if orientation is not None:
                frame_animation.set_orientation(orientation)
            if height is not None:
                frame_animation.set_height(height)
            scene.play(frame_animation, run_time=run_time)
        else:
            scene.frame.move_to(point)
            if orientation is not None:
                scene.frame.set_orientation(orientation)
            if height is not None:
                scene.frame.set_height(height)
            scene.camera.reset_history()

    def camera_face(
        self,
        target: Mobject | np.ndarray,
        run_time: float = 1.0,
        animate: bool = True,
        direction: np.ndarray | None = None,
    ) -> None:
        scene = self.scene
        point = target.get_center() if isinstance(target, Mobject) else np.array(target, dtype=float)
        orientation = None
        if direction is not None:
            orientation = self.orientation_for_view_direction(direction)
        self.move_camera_to(
            point,
            orientation=orientation,
            run_time=run_time,
            animate=animate,
        )

    def camera_follow(
        self,
        target: Mobject,
        distance: float | None = None,
        run_time: float = 1.0,
        animate: bool = True,
        direction: np.ndarray | None = None,
    ):
        from phanimlib.scene.scene import CameraFollow

        scene = self.scene
        if not isinstance(target, Mobject):
            raise TypeError("camera_follow target must be a Mobject")
        if run_time < 0 or not math.isfinite(run_time):
            raise ValueError("camera_follow run_time must be a non-negative finite number")
        height = None
        if distance is not None:
            distance = float(distance)
            if not math.isfinite(distance) or distance <= 0:
                raise ValueError("camera_follow distance must be a positive finite number")
            fovy = float(scene.frame.get_field_of_view())
            height = 2.0 * distance * math.tan(0.5 * fovy)
        scene.stop_camera_follow()
        orientation = None
        if direction is not None:
            orientation = self.orientation_for_view_direction(direction)
        start_frame = scene.frame.copy()
        end_frame = scene.frame.copy()
        if orientation is not None:
            end_frame.set_orientation(orientation)
        if height is not None:
            end_frame.set_height(height)
        start_center = start_frame.get_center()
        moving = bool(animate) and run_time > 0
        start_time = scene.time if moving else -math.inf
        pose_finished = [False]

        def follow(frame):
            if moving:
                alpha = min(max((scene.time - start_time) / run_time, 0.0), 1.0)
            else:
                alpha = 1.0
            alpha = smooth(alpha)
            if alpha < 1.0 or not pose_finished[0]:
                frame.interpolate(start_frame, end_frame, alpha)
                # The copies an animation makes of the frame run this updater too, and
                # come first, so they must not mark the pose as reached
                if frame is scene.frame:
                    pose_finished[0] = alpha >= 1.0
            target_center = target.get_center()
            frame.move_to(start_center + (target_center - start_center) * alpha)

        handle = CameraFollow(scene, target)
        handle._updater = follow
        scene.frame.add_updater(follow)
        scene._camera_follow_handle = handle
        if moving:
            scene.play(
                Animation(scene.frame, run_time=run_time, name="CameraFollow"),
                run_time=run_time,
            )
        return handle

    def stop_camera_follow(self):
        if self.scene._camera_follow_handle is not None:
            self.scene._camera_follow_handle.stop()
        return self.scene

    def camera_keyframe(
        self,
        time: float | None = None,
        theta: float | None = None,
        phi: float | None = None,
        gamma: float | None = None,
        center: np.ndarray | tuple[float, float, float] | None = None,
        height: float | None = None,
    ):
        scene = self.scene
        if time is None:
            time = scene.time
        scene.camera_keyframes.add(CameraKeyframe(
            time=float(time),
            theta=None if theta is None else float(theta),
            phi=None if phi is None else float(phi),
            gamma=None if gamma is None else float(gamma),
            center=None if center is None else np.array(center, dtype=float),
            height=None if height is None else float(height),
        ))
        return scene

    def clear_camera_keyframes(self):
        self.scene.camera_keyframes.clear()
        return self.scene


class ZoneManager:
    """Named zones and nested subzones."""

    def __init__(self, scene: Scene):
        self.scene = scene

    def add_zone(
        self,
        name: str,
        direction: np.ndarray = RIGHT,
        spacing: float | None = None,
        move_camera: bool = True,
        run_time: float = 1.0,
        camera_direction: np.ndarray = OUT,
    ) -> Zone:
        scene = self.scene
        if name in scene.zones:
            raise ValueError(f"A zone named {name!r} already exists")
        direction = _normalize_direction(direction)
        if spacing is None:
            spacing = 0.8 * scene.frame.get_width()
        previous = next(reversed(scene.zones.values()), None)
        offset = (
            previous.offset + direction * float(spacing)
            if previous is not None else ORIGIN.copy()
        )
        zone = Zone(name, offset)
        zone._scene = scene
        zone.view_height = scene.frame.get_height()
        scene.zones[name] = zone
        scene.add(zone)
        if move_camera:
            scene.go_to_zone(name, run_time=run_time, direction=camera_direction)
        return zone

    def go_to_zone(
        self,
        name: str,
        direction: np.ndarray = OUT,
        run_time: float = 1.0,
        animate: bool = True,
    ) -> None:
        scene = self.scene
        try:
            zone = scene.zones[name]
        except KeyError:
            known = ", ".join(scene.zones) or "none"
            raise KeyError(f"Unknown zone {name!r}. Known zones: {known}") from None
        if direction is None:
            direction = OUT
        orientation = scene._orientation_for_view_direction(direction)
        scene._move_camera_to(
            zone.get_zone_center(),
            orientation=orientation,
            height=zone.view_height,
            run_time=run_time,
            animate=animate,
        )

    def find_subzone_by_name(self, name: str) -> Subzone:
        scene = self.scene
        matches = []
        all_names = []

        def collect(zone: Zone) -> None:
            for subzone in zone.subzones.values():
                all_names.append(subzone.name)
                if subzone.name == name:
                    matches.append(subzone)
                collect(subzone)

        for zone in scene.zones.values():
            collect(zone)
        if not matches:
            known = ", ".join(all_names) or "none"
            raise KeyError(f"Unknown subzone {name!r}. Known subzones: {known}")
        if len(matches) > 1:
            raise KeyError(
                f"Subzone name {name!r} is ambiguous. Pass the zone and subzone names."
            )
        return matches[0]

    def resolve_subzone_target(
        self,
        *targets,
        zone: str | Zone | None = None,
        subzone: str | Subzone | None = None,
    ) -> Subzone:
        scene = self.scene
        items = list(targets)
        if subzone is not None:
            if items:
                raise TypeError("Pass the subzone once")
            items.append(subzone)
        if zone is not None:
            if not items:
                raise TypeError("go_to_subzone() needs a subzone")
            items.insert(0, zone)
        if len(items) == 1:
            target = items[0]
            if isinstance(target, Subzone):
                return target
            if isinstance(target, str):
                return self.find_subzone_by_name(target)
            raise TypeError(f"Unsupported subzone target: {target!r}")
        if len(items) == 2:
            parent_ref, sub_ref = items
            if isinstance(parent_ref, Zone):
                parent = parent_ref
            elif isinstance(parent_ref, str):
                parent = scene.zones.get(parent_ref)
                if parent is None:
                    parent = self.find_subzone_by_name(parent_ref)
            else:
                raise TypeError(f"Unsupported zone target: {parent_ref!r}")
            if isinstance(sub_ref, Subzone):
                return sub_ref
            if isinstance(sub_ref, str):
                try:
                    return parent.subzones[sub_ref]
                except KeyError:
                    known = ", ".join(parent.subzones) or "none"
                    raise KeyError(
                        f"Unknown subzone {sub_ref!r} in zone {parent.name!r}. "
                        f"Known subzones: {known}"
                    ) from None
            raise TypeError(f"Unsupported subzone target: {sub_ref!r}")
        raise TypeError("go_to_subzone() takes a subzone, or a zone and a subzone")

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
        scene = self.scene
        target = self.resolve_subzone_target(
            *targets,
            zone=zone,
            subzone=subzone,
        )
        view_direction = camera_direction if camera_direction is not None else direction
        if view_direction is None:
            view_direction = OUT
        orientation = scene._orientation_for_view_direction(view_direction)
        height = target.view_height
        if height is None:
            if target.parent is not None and target.parent.view_height is not None:
                height = target.parent.view_height / target.scale
            else:
                height = scene.frame.get_height() / target.scale
        scene._move_camera_to(
            target.get_zone_center(),
            orientation=orientation,
            height=height,
            run_time=run_time,
            animate=animate,
        )
        return target


class SoundTrack:
    """Scene soundtrack placement."""

    def __init__(self, scene: Scene):
        self.scene = scene

    def add(
        self,
        sound_file: str,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None,
    ):
        scene = self.scene
        if scene.skip_animations:
            return
        time = scene.get_time() + time_offset
        scene.file_writer.add_sound(sound_file, time, gain, gain_to_background)
        scene.timeline.audio_changed()
