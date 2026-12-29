from __future__ import annotations

import numpy as np

from phanimlib.constants import ASPECT_RATIO
from phanimlib.constants import FRAME_HEIGHT
from phanimlib.event_keys import Keys
from phanimlib.event_keys import Mods
from phanimlib._presenter import FrameView as _FrameView
from phanimlib.renderer.shader_source import TONE_MAPPINGS as _TONE_MAPPINGS
from phanimlib.scene import profiler as _profiler
from phanimlib.scene.inspector import Inspector as _Inspector
from phanimlib.renderer.shader_source import read_shader_file

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Optional, Sequence
    from phanimlib.scene.reload import KeptPreview
    from phanimlib.scene.scene import Scene


# The Rust host names keys the way a browser does, manim names them after event_keys.py, and this
# is where the two meet. A key which types something needs no entry, being named by what it
# types in both.
KEY_NAMES: dict[str, int] = {
    "Backspace": Keys.BACKSPACE,
    "Tab": Keys.TAB,
    "Enter": Keys.ENTER,
    "Escape": Keys.ESCAPE,
    "Delete": Keys.DELETE,
    "ArrowLeft": Keys.LEFT,
    "ArrowRight": Keys.RIGHT,
    "ArrowUp": Keys.UP,
    "ArrowDown": Keys.DOWN,
    "Home": Keys.HOME,
    "End": Keys.END,
    "F5": Keys.F5,
    "Shift": Keys.SHIFT,
    "Control": Keys.CTRL,
    "Alt": Keys.ALT,
    "Meta": Keys.CMD,
}
MOD_NAMES: dict[str, int] = {
    "Shift": Mods.SHIFT,
    "Control": Mods.CTRL,
    "Alt": Mods.ALT,
    "Meta": Mods.CMD,
}
# A wheel is reported in hundredths of a notch, where scroll_sensitivity expects whole ones
WHEEL_NOTCH = 100.0
# The shader which puts a finished frame on the surface, see RustPresenter
PRESENT_SHADER = "present.wgsl"
# What scales a frame up to a larger window, for upscaler="fsr"
UPSCALE_SHADER = "upscale.wgsl"
# Where the corner named by a position string sits along each edge of the monitor
POSITION_STEPS = {"L": 0.0, "U": 0.0, "O": 0.5, "R": 1.0, "D": 1.0}


def to_key(name: str) -> Optional[int]:
    """
    manim's name for a key, or None for one it has no name for, which is every key nothing
    can be bound to. A letter comes back the same whether or not shift was held, so that a
    binding tested while shift is down still matches.
    """
    if name in KEY_NAMES:
        return KEY_NAMES[name]
    return ord(name.lower()[0]) if len(name) == 1 else None


def to_mods(names: Sequence[str]) -> int:
    return sum(MOD_NAMES.get(name, 0) for name in names)


def _merge_pointer_moves(events: Sequence[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """
    Keeps only the last of each run of pointer moves with the same buttons and modifiers.

    A mouse can report 1000 moves a second and handling one moves the camera, so handling
    each made a slow frame collect more moves and get slower still. No movement is lost,
    since on_pointer_move measures it from the last position it saw.
    """
    merged: list[tuple[str, dict]] = []
    for event_type, event in events:
        if event_type == "pointer_move" and merged and merged[-1][0] == event_type:
            last = merged[-1][1]
            if (last["buttons"], last["modifiers"]) == (event["buttons"], event["modifiers"]):
                merged.pop()
        merged.append((event_type, event))
    return merged


class _RustCanvasShim:
    """Minimal canvas shim for callers using ``window.canvas.set_title``."""

    def __init__(self, window: "Window"):
        self._window = window

    def set_title(self, title: str) -> None:
        native = self._window._rust
        if native is not None:
            native.set_title(str(title))

    def get_physical_size(self) -> tuple[int, int]:
        native = self._window._rust
        return native.physical_size() if native is not None else (0, 0)

    def get_logical_size(self) -> tuple[int, int]:
        native = self._window._rust
        return native.logical_size() if native is not None else (0, 0)

    def get_closed(self) -> bool:
        native = self._window._rust
        return bool(native is None or native.is_closing)

    def close(self) -> None:
        self._window.destroy()


class Window(object):
    """
    Where a scene is previewed: somewhere to show a finished frame, and where mouse and key
    events come from.

    manim drives its own loop, self.wait and self.embed being that loop, so a frame is asked
    for whenever the scene says rather than from a callback the window decides when to call.
    The Rust window host owns the winit window, surface, input queue and presentation pass;
    this class translates its events into manim's handlers and keeps the public API.
    """

    # The HUD's render settings. They are kept here because the window outlives a reloaded
    # scene, and only change preview frames, see Camera._preview_allows.
    ray_tracing_enabled: bool = True
    effects_enabled: bool = True
    # Replaces the camera's render_scale once the slider has been moved
    preview_render_scale: float | None = None
    # Replaces the camera's tone_mapping once one is chosen in the debug window
    preview_tone_mapping: str | None = None
    # Which tab the debug window shows, None while it is closed
    debug_tab: str | None = None
    # Fills those tabs which show the renderer, the scene and memory. Made with the first one.
    _inspector: _Inspector | None = None
    # Kept while the debug window is open, which knows its sections by number
    _own_profiler: _profiler.Profiler | None = None
    # The renderer that times its frames for it
    _timed_renderer = None

    def __init__(
        self,
        scene: Optional[Scene] = None,
        position_string: str = "UR",
        monitor_index: int = 1,
        full_screen: bool = False,
        size: Optional[tuple[int, int]] = None,
        position: Optional[tuple[int, int]] = None,
        wait_ready: bool = True,
        # How a frame drawn below the window's size is scaled up to it, which is where
        # render_scale is under 1: "bilinear" or the sharper "fsr". Written frames are not
        # affected.
        upscaler: str = "bilinear",
        upscale_sharpness: float = 0.5,
    ):
        try:
            from phanimlib import _phanim
        except ImportError as err:
            raise RuntimeError(
                "The preview window requires the compiled phanimlib._phanim extension"
            ) from err

        self.scene: Optional[Scene] = None
        # The scene from before a reload, until the new one is built
        self.kept_preview: Optional[KeptPreview] = None
        self.frame_view = None
        self.pressed_keys: set[int] = set()
        self.pointer_position = np.zeros(2)
        self.undrawn_event = True
        self._backend = "rust"
        # The GPU renderer shared by the scenes this window runs, see
        # RustEngineRenderer. It is tied to this window's device.
        self._native_renderer = None
        self._rust = _phanim.RustWindow(
            read_shader_file(PRESENT_SHADER),
            read_shader_file(UPSCALE_SHADER),
            str(scene) if scene is not None else "Phanim",
            position_string=position_string,
            monitor_index=int(monitor_index),
            full_screen=bool(full_screen),
            size=None if size is None else (int(size[0]), int(size[1])),
            position=None if position is None else (int(position[0]), int(position[1])),
            upscaler=str(upscaler),
            upscale_sharpness=float(upscale_sharpness),
        )
        self.canvas = _RustCanvasShim(self)
        self.format = None
        self._ready = False
        if wait_ready:
            self.wait_ready()
        if scene:
            self.init_for_scene(scene)

    def wait_ready(self) -> None:
        """Block until the window and its GPU presenter exist, then show it.

        A window built with ``wait_ready=False`` finishes its GPU setup on the
        window thread while the caller does other work (such as importing the
        scene file); calling this joins that work and makes the window visible.
        """
        if self._ready:
            return
        if self._rust is None:
            return
        self._rust.wait_ready()
        self._rust.show()
        self._ready = True

    @property
    def glfw_window(self):
        """Legacy property; the Rust window host has no GLFW window handle."""
        return None

    @property
    def _uses_rust_bytes(self) -> bool:
        return True

    def _logical_size(self) -> tuple[int, int]:
        return self._rust.logical_size()

    def init_for_scene(self, scene: Scene) -> None:
        """
        Resets the state and updates the scene associated to this window.

        This is necessary when we want to reuse an *existing* window after a
        `scene.reload()` was requested, which will create new scene instances.
        """
        self.pressed_keys.clear()
        self.undrawn_event = True
        self.scene = scene
        self.canvas.set_title(str(scene))

    def configure(self) -> None:
        """Compatibility no-op; the Rust presenter configures its own surface."""
        return None

    def get_size(self) -> tuple[int, int]:
        """How many pixels there are to draw, which is not the size in screen coordinates"""
        return self._rust.physical_size()

    def show(self, frame_view: _FrameView) -> None:
        """Show one finished frame, as the camera's Presenter interface asks."""
        self.frame_view = frame_view
        self._show_rgba(frame_view.width, frame_view.height, frame_view.rgba)

    def _show_rgba(self, width: int, height: int, rgba) -> None:
        """Present one finished RGBA frame through the Rust window host."""
        if width <= 0 or height <= 0 or min(self.get_size()) <= 0:
            return
        with _profiler.presenting(self._rust):
            self._rust.present_rgba(int(width), int(height), bytes(rgba))
        self._note_drawn_frame()
        self.undrawn_event = False
        self.poll_events()

    def note_frame_presented(self) -> None:
        """Bookkeeping after a frame was presented without ``show``.

        The direct GPU path presents the renderer's texture on the window's
        device, so no RGBA bytes pass through Python, but the window still has
        to record the present and drain its events like ``_show_rgba`` does.
        """
        self._note_drawn_frame()
        self.undrawn_event = False
        self.poll_events()

    def _note_drawn_frame(self) -> None:
        self._end_profiled_frame()
        if self._inspector is not None:
            self._inspector.is_outdated = True

    def _end_profiled_frame(self) -> None:
        """Send the times of the frame which was just presented to the debug window."""
        profiler = _profiler.active
        if profiler is None or profiler is not self._own_profiler or self._rust is None:
            return
        # What this takes counts for the next frame
        with _profiler.section("profiler"):
            self._time_renderer()
            self._rust.add_profile(*profiler.end_frame())

    def _time_renderer(self) -> None:
        """Have the renderer time its frames exactly while the profiler is measuring."""
        measuring = self._own_profiler is not None and _profiler.active is self._own_profiler
        wanted = self._native_renderer if measuring else None
        if wanted is self._timed_renderer:
            return
        if self._timed_renderer is not None:
            self._timed_renderer.set_cpu_timing(False)
            self._timed_renderer.set_gpu_timing(False)
        if wanted is not None:
            wanted.set_cpu_timing(True)
            wanted.set_gpu_timing(True, wait=False)
        self._timed_renderer = wanted

    def _show_profiler(self, tab: str | None) -> None:
        """Measure while the profiler's tab is shown."""
        if tab == "profiler":
            if self._own_profiler is None:
                self._own_profiler = _profiler.Profiler()
            self._own_profiler.start()
        elif self._own_profiler is not None:
            self._own_profiler.stop()
            if tab is None:
                # The next debug window starts without the names of the sections
                self._own_profiler = None
        self._time_renderer()

    def set_overlay_state(self, state: dict | None = None) -> None:
        """Hand the timeline HUD state to the Rust ``InteractiveOverlay``."""
        if self._rust is None:
            return
        state = state or {}
        scene_curve = state.get("tone_mapping")
        curves = list(_TONE_MAPPINGS)
        self._rust.set_overlay_state(
            visible=bool(state.get("visible", False)),
            playing=bool(state.get("playing", False)),
            current_time=float(state.get("current_time", 0.0)),
            total_time=float(state.get("total_time", 0.0)),
            progress=float(state.get("progress", 0.0)),
            segments=[float(value) for value in state.get("segments", ())],
            slides=[float(value) for value in state.get("slides", ())],
            frame_index=int(state.get("frame_index", -1)),
            frame_count=int(state.get("frame_count", 0)),
            ray_tracing=bool(state.get("ray_tracing", False)),
            scene_title=str(state.get("scene_title", "")),
            toggles_visible=bool(state.get("toggles_visible", False)),
            video_extent=tuple(state.get("video_extent", (1.0, 1.0))),
            building=bool(state.get("building", False)),
            memory_bytes=int(state.get("memory_bytes", 0)),
            disk_bytes=int(state.get("disk_bytes", 0)),
            ray_tracing_toggle=(
                self.ray_tracing_enabled, bool(state.get("ray_tracing_available", False)),
            ),
            effects_toggle=(
                self.effects_enabled, bool(state.get("effects_available", False)),
            ),
            render_scale=float(state.get("render_scale", 1.0)),
            tone_mappings=[f"Scene ({scene_curve})", *curves] if scene_curve else [],
            tone_mapping=(
                0 if self.preview_tone_mapping is None
                else curves.index(self.preview_tone_mapping) + 1
            ),
        )

    def draw(self) -> None:
        """Compatibility no-op; presentation is driven by ``_show_rgba``."""
        return None

    def init_present_resources(self) -> None:
        """Compatibility no-op; the Rust presenter owns its resources."""
        return None

    def present(self, target_view) -> None:
        """Compatibility no-op; the Rust presenter draws onto the surface."""
        return None

    @_profiler.timed("events")
    def poll_events(self) -> None:
        """
        Hands whatever the window has to say to the handlers below, and notices if it has been
        closed. The Rust host fills its queue from the winit event loop thread.
        """
        if self._rust is None:
            return
        if self._timed_renderer is not None:
            self._timed_renderer.send_gpu_timings(self._rust)
        for event_type, event in _merge_pointer_moves(self._rust.poll_events()):
            if event_type == "wake":
                # The overlay took an input event; the scene still needs a frame.
                self.note_event()
                continue
            if event_type == "overlay_action":
                # The widget which was clicked has to be drawn again
                self.note_event()
                if event["action"] == "set_ray_tracing":
                    self.ray_tracing_enabled = bool(event["value"])
                elif event["action"] == "set_effects":
                    self.effects_enabled = bool(event["value"])
                elif event["action"] == "set_render_scale":
                    self.preview_render_scale = float(event["value"])
                elif event["action"] == "set_tone_mapping":
                    # The first entry follows the scene
                    index = int(event["value"])
                    self.preview_tone_mapping = list(_TONE_MAPPINGS)[index - 1] if index else None
                elif event["action"] in ("set_fsr", "set_sharpness"):
                    pass  # The Rust presenter has already applied it
                elif self.scene is not None:
                    self.scene.on_overlay_action(event["action"], event.get("value", 0.0))
                continue
            handler = getattr(self, f"on_{event_type}", None)
            if handler is not None:
                handler(event)
        if self._inspector is not None and self._rust is not None:
            self._inspector.show(self.debug_tab, self.scene, self._rust)

    @property
    def is_closing(self) -> bool:
        if self._rust is None:
            return True
        return self._rust.is_closing

    def has_undrawn_event(self) -> bool:
        return self.undrawn_event

    def is_key_pressed(self, key: int) -> bool:
        return key in self.pressed_keys

    def focus(self) -> None:
        if self._rust is not None:
            self._rust.focus()

    def destroy(self) -> None:
        self._show_profiler(None)
        native = self._rust
        self._rust = None
        self._native_renderer = None
        self.kept_preview = None
        if native is not None:
            native.destroy()

    # Where it opens

    def get_monitor(self, index: int):
        """Legacy helper; monitor selection happens inside the Rust window host."""
        return None

    def get_monitor_area(self, monitor) -> tuple[int, int, int, int]:
        """The monitor's usable area in logical screen coordinates, or a default one"""
        if monitor is None:
            return (0, 0, 1920, 1080)
        return tuple(monitor)

    def get_default_size(self, monitor, full_screen: bool) -> tuple[int, int]:
        """The size to open at, worked out by the Rust host from the logical area"""
        _, _, width, height = self.get_monitor_area(monitor)
        from phanimlib import _phanim

        return _phanim.window_default_size(width, height, full_screen, ASPECT_RATIO)

    def get_position(self, monitor, position_string: str) -> tuple[int, int]:
        """
        Which corner of the monitor to open in, named by a pair of characters as in UR for
        upper right or OO for the middle, see the window section of default_config.yml.

        The area is in logical screen coordinates, as the Rust host keeps it, and the
        placement itself is the host's own.
        """
        if not isinstance(position_string, str) or len(position_string) != 2:
            raise ValueError("position_string must have two characters")
        if any(character not in POSITION_STEPS for character in position_string):
            raise ValueError(f"invalid position_string '{position_string}'")
        left, top, width, height = self.get_monitor_area(monitor)
        size = self._logical_size()
        from phanimlib import _phanim

        return _phanim.window_position_from_string(
            left, top, width, height, size[0], size[1], position_string
        )

    # Events, translated and handed to the scene

    def note_event(self) -> None:
        self.undrawn_event = True

    def pixel_coords_to_space_coords(
        self,
        px: float,
        py: float,
        relative: bool = False
    ) -> np.ndarray:
        """
        Where in the scene a place in the window is, both measuring y upwards from the
        bottom, see event_position for where an event's own way round is undone.
        """
        if self.scene is None or not hasattr(self.scene, "frame"):
            return np.zeros(3)

        pixel_shape = np.array(self._logical_size())
        if min(pixel_shape) <= 0:
            return np.zeros(3)
        # The whole view the window shows, in canonical units: the inverse of the
        # frame_rescale_factors in Camera.refresh_uniforms.
        camera = self.scene.camera
        frame = camera.get_preview_frame()
        fixed_frame_shape = np.array([
            frame.get_width() / frame.get_scale(),
            FRAME_HEIGHT,
        ]) * camera._get_view_expansion()

        coords = np.zeros(3)
        coords[:2] = (fixed_frame_shape / pixel_shape) * np.array([px, py])
        if not relative:
            coords[:2] -= 0.5 * fixed_frame_shape
        return frame.from_fixed_frame_point(coords, relative)

    def event_position(self, event: dict) -> np.ndarray:
        """
        Where in the window something happened, measuring y upwards from the bottom the way
        the scene does, where an event measures it downwards from the top.
        """
        _, height = self._logical_size()
        return np.array([event["x"], height - event["y"]])

    def event_point(self, event: dict) -> np.ndarray:
        return self.pixel_coords_to_space_coords(*self.event_position(event))

    def on_pointer_move(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        position = self.event_position(event)
        movement = position - self.pointer_position
        self.pointer_position = position
        point = self.pixel_coords_to_space_coords(*position)
        d_point = self.pixel_coords_to_space_coords(*movement, relative=True)
        if event["buttons"]:
            # A move with a button held is what manim means by a drag; nothing but the
            # buttons distinguishes the two
            self.scene.on_mouse_drag(
                point, d_point, event["buttons"], to_mods(event["modifiers"]),
            )
        else:
            self.scene.on_mouse_motion(point, d_point)

    def on_pointer_down(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        self.pointer_position = self.event_position(event)
        self.scene.on_mouse_press(
            self.event_point(event), event["button"], to_mods(event["modifiers"]),
        )

    def on_pointer_up(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        self.scene.on_mouse_release(
            self.event_point(event), event["button"], to_mods(event["modifiers"]),
        )

    def on_wheel(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        notches = np.array([event["dx"], event["dy"]]) / WHEEL_NOTCH
        self.scene.on_mouse_scroll(
            self.event_point(event),
            self.pixel_coords_to_space_coords(*notches, relative=True),
            *notches,
        )

    def on_key_down(self, event: dict) -> None:
        self.note_event()
        key = to_key(event["key"])
        if key is None:
            return
        self.pressed_keys.add(key)
        if self.scene:
            try:
                self.scene.on_key_press(key, to_mods(event["modifiers"]))
            except Exception as err:
                # Reload exits are handled by Scene.run. Defer the signal until
                # event dispatch returns.
                from phanimlib.scene.scene import EndScene
                if not isinstance(err, EndScene):
                    raise
                self.scene._end_scene_requested = True

    def on_key_up(self, event: dict) -> None:
        self.note_event()
        key = to_key(event["key"])
        if key is None:
            return
        self.pressed_keys.discard(key)
        if self.scene:
            self.scene.on_key_release(key, to_mods(event["modifiers"]))

    def on_resize(self, event: dict) -> None:
        self.note_event()
        if self.scene:
            self.scene.on_resize(event["width"], event["height"])

    def on_debug_view(self, event: dict) -> None:
        self.debug_tab = event["tab"]
        self._show_profiler(self.debug_tab)
        if self._inspector is None:
            self._inspector = _Inspector()
        self._inspector.change_tab(self.debug_tab)
        # A tab may show what is only collected with a frame
        self.note_event()

    def on_page_request(self, event: dict) -> None:
        if self._inspector is None:
            return
        if "toggle" in event:
            self._inspector.toggle(event["toggle"])
        else:
            self._inspector.search_for(event["search"])

    def on_close(self, event: dict) -> None:
        self.note_event()
        if self.scene:
            self.scene.on_close()
