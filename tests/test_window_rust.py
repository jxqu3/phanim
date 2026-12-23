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
        })
        self.assertTrue(calls[0]["visible"])
        self.assertTrue(calls[0]["playing"])
        self.assertEqual(calls[0]["segments"], [0.25])
        self.assertEqual(calls[0]["slides"], [0.75])
        self.assertTrue(calls[0]["ray_tracing"])
        self.assertEqual(calls[0]["scene_title"], "Demo")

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


if __name__ == "__main__":
    unittest.main()
