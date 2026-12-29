"""Pure-logic tests for the phase 5 Rust window host (no physical window)."""

from __future__ import annotations

import unittest


class WindowRustTests(unittest.TestCase):
    def setUp(self):
        from phanimlib import _phanim

        self._phanim = _phanim

    def test_pixel_coords_guard_zero_logical_size(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        window = object.__new__(Window)
        window._rust = SimpleNamespace(logical_size=lambda: (0, 0))
        window.scene = SimpleNamespace(frame=object())
        result = window.pixel_coords_to_space_coords(10.0, 20.0)
        self.assertEqual(result.tolist(), [0.0, 0.0, 0.0])

    def test_get_position_validates_config_string(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        window = object.__new__(Window)
        window._rust = SimpleNamespace(logical_size=lambda: (960, 540))
        monitor = (100, 50, 1920, 1080)
        self.assertEqual(window.get_position(monitor, "UL"), (100, 50))
        self.assertEqual(window.get_position(monitor, "UR"), (1060, 50))
        self.assertEqual(window.get_position(monitor, "DL"), (100, 590))
        self.assertEqual(window.get_position(monitor, "OO"), (580, 320))
        for position_string in ("", "U", "URR", "XX", "UX", "U1", None):
            with self.subTest(position_string=position_string):
                with self.assertRaises(ValueError):
                    window.get_position(monitor, position_string)

    def test_the_resize_key_works_with_and_without_shift(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from phanimlib.event_keys import Mods
        from phanimlib.scene.interactive_scene import RESIZE_KEY, InteractiveScene
        from phanimlib.scene.scene import Scene

        scene = object.__new__(InteractiveScene)
        scene.timeline = SimpleNamespace(detached=False, give_shown_state=lambda: None)
        scene.save_state = scene.toggle_selection_mode = lambda: None
        calls = []
        scene.prepare_resizing = lambda about_corner=False: calls.append(about_corner)
        with patch.object(Scene, "on_key_press"):
            for modifiers in (0, Mods.SHIFT, Mods.CTRL):
                scene.on_key_press(ord(RESIZE_KEY), modifiers)
        self.assertEqual(calls, [False, True])

    def test_window_forwards_overlay_state(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        calls = []
        window = object.__new__(Window)
        window._rust = SimpleNamespace(set_overlay_state=lambda **kwargs: calls.append(kwargs))
        window.set_overlay_state({
            "visible": True,
            "playing": True,
            "current_time": 1.5,
            "total_time": 3.0,
            "progress": 0.5,
            "segments": [0.25],
            "slides": [0.75],
            "frame_index": 4,
            "frame_count": 9,
            "ray_tracing": True,
            "scene_title": "Demo",
            "video_extent": (0.75, 1.0),
        })
        self.assertTrue(calls[0]["visible"])
        self.assertTrue(calls[0]["playing"])
        self.assertEqual(calls[0]["segments"], [0.25])
        self.assertEqual(calls[0]["slides"], [0.75])
        self.assertTrue(calls[0]["ray_tracing"])
        self.assertEqual(calls[0]["scene_title"], "Demo")
        self.assertEqual(calls[0]["video_extent"], (0.75, 1.0))

        window.set_overlay_state(None)
        self.assertFalse(calls[1]["visible"])
        self.assertFalse(calls[1]["ray_tracing"])
        self.assertEqual(calls[1]["current_time"], 0.0)

    def test_window_dispatches_overlay_events(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        class FakeRust:
            @staticmethod
            def poll_events():
                return [
                    ("wake", {}),
                    ("overlay_action", {"action": "seek", "value": 0.5}),
                ]

        received = []
        window = object.__new__(Window)
        window._rust = FakeRust()
        window.scene = SimpleNamespace(
            on_overlay_action=lambda action, value: received.append((action, value)),
        )
        window.undrawn_event = False
        window.poll_events()
        self.assertTrue(window.undrawn_event)
        self.assertEqual(received, [("seek", 0.5)])

    def test_queued_pointer_moves_are_handled_once_without_losing_movement(self):
        from types import SimpleNamespace

        import numpy as np

        from phanimlib.window import Window

        def move(x, buttons=()):
            return ("pointer_move", {"x": x, "y": 0.0, "buttons": list(buttons), "modifiers": []})

        key = {"key": "d", "modifiers": []}
        events = [
            move(1.0), move(3.0), ("key_down", key), move(4.0), move(9.0), ("key_up", key),
            move(10.0), move(12.0, [1]), move(15.0, [1]),
        ]
        calls = []
        window = object.__new__(Window)
        window._rust = SimpleNamespace(poll_events=lambda: events, logical_size=lambda: (100, 0))
        window.pressed_keys = set()
        window.pointer_position = np.zeros(2)
        window.pixel_coords_to_space_coords = lambda x, y, relative=False: x
        window.scene = SimpleNamespace(
            on_mouse_motion=lambda point, d_point: calls.append(("move", d_point)),
            on_mouse_drag=lambda point, d_point, *args: calls.append(("drag", d_point)),
            on_key_press=lambda *args: calls.append("press"),
            on_key_release=lambda *args: calls.append("release"),
        )
        window.poll_events()
        self.assertEqual(calls, [
            ("move", 3.0), "press", ("move", 6.0), "release", ("move", 1.0), ("drag", 5.0),
        ])

    def test_render_toggles_stay_with_the_window(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        states = []
        events = [
            ("overlay_action", {"action": "set_ray_tracing", "value": 0.0}),
            ("overlay_action", {"action": "set_fsr", "value": 1.0}),
            ("overlay_action", {"action": "set_sharpness", "value": 0.8}),
            ("overlay_action", {"action": "set_render_scale", "value": 0.5}),
        ]
        window = object.__new__(Window)
        window._rust = SimpleNamespace(
            poll_events=lambda: events,
            set_overlay_state=lambda **kwargs: states.append(kwargs),
        )
        # A toggle is not the scene's to handle, so it needs no scene.
        window.scene = None
        window.undrawn_event = False
        window.poll_events()
        self.assertTrue(window.undrawn_event)
        self.assertEqual(window.preview_render_scale, 0.5)
        window.set_overlay_state({"ray_tracing_available": True})
        self.assertEqual(states[0]["ray_tracing_toggle"], (False, True))
        self.assertEqual(states[0]["effects_toggle"], (True, False))

    def test_a_chosen_tone_curve_stays_with_the_window_until_the_scene_is_chosen(self):
        from types import SimpleNamespace

        from phanimlib.renderer.shader_source import TONE_MAPPINGS
        from phanimlib.window import Window

        states = []
        events = []
        window = object.__new__(Window)
        window._rust = SimpleNamespace(
            poll_events=lambda: events,
            set_overlay_state=lambda **kwargs: states.append(kwargs),
        )
        window.scene = None
        window.set_overlay_state({"tone_mapping": "khronos"})
        names = states[-1]["tone_mappings"]
        self.assertEqual(names, ["Scene (khronos)", *TONE_MAPPINGS])
        self.assertEqual(states[-1]["tone_mapping"], 0)
        for index, name in enumerate(names):
            events[:] = [("overlay_action", {"action": "set_tone_mapping", "value": float(index)})]
            window.poll_events()
            self.assertEqual(window.preview_tone_mapping, name if index else None)
            # As after a reload, when another scene has another curve
            window.set_overlay_state({"tone_mapping": "standard"})
            self.assertEqual(states[-1]["tone_mapping"], index)

    def test_the_window_knows_which_debug_tab_is_shown(self):
        from types import SimpleNamespace

        from phanimlib.window import Window

        window = object.__new__(Window)
        window.scene = None
        for tab in ("overview", None):
            window.undrawn_event = False
            events = [("debug_view", {"tab": tab})]
            window._rust = SimpleNamespace(poll_events=lambda: events)
            window.poll_events()
            self.assertEqual(window.debug_tab, tab)
            self.assertTrue(window.has_undrawn_event())


if __name__ == "__main__":
    unittest.main()
