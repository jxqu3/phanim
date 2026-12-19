"""Pure-logic tests for the phase 5 Rust window host (no physical window)."""

from __future__ import annotations

import unittest


class WindowRustTests(unittest.TestCase):
    def setUp(self):
        from phanimlib import _phanim

        self._phanim = _phanim

    def test_model_title_and_lifecycle(self):
        model = self._phanim.RustWindowModel("Scene", 640, 360)
        self.assertEqual(model.title, "Scene")
        self.assertEqual(model.set_title("Phanim — Scene error"), "Phanim — Scene error")
        self.assertEqual(model.title, "Phanim — Scene error")
        model.hide()
        self.assertTrue(model.hidden)
        self.assertFalse(model.should_present())
        model.show()
        self.assertTrue(model.should_present())
        model.close()
        self.assertTrue(model.closed)
        self.assertFalse(model.should_present())

    def test_model_zero_size_resize_guard(self):
        model = self._phanim.RustWindowModel("Scene", 640, 360)
        self.assertFalse(model.resize((0, 0), (0, 0)))
        self.assertEqual(model.logical_size, (0, 0))
        self.assertTrue(model.resize((640, 360), (1280, 720)))
        self.assertEqual(model.physical_size, (1280, 720))
        self.assertTrue(model.should_present())

    def test_position_strings_and_workarea(self):
        fn = self._phanim.window_position_from_string
        # area at (100, 50), 1920x1080, window 960x540
        self.assertEqual(fn(100, 50, 1920, 1080, 960, 540, "UL"), (100, 50))
        self.assertEqual(fn(100, 50, 1920, 1080, 960, 540, "UR"), (1060, 50))
        self.assertEqual(fn(100, 50, 1920, 1080, 960, 540, "DL"), (100, 590))
        self.assertEqual(fn(100, 50, 1920, 1080, 960, 540, "OO"), (580, 320))
        with self.assertRaises(ValueError):
            fn(0, 0, 1920, 1080, 960, 540, "XX")

    def test_default_size_monitor_clamp_and_scale(self):
        self.assertEqual(self._phanim.window_default_size(1920, 1080, False, 16 / 9), (960, 540))
        self.assertEqual(self._phanim.window_default_size(1920, 1080, True, 16 / 9), (1920, 1080))
        self.assertEqual(self._phanim.window_clamp_monitor_index(3, 9), 2)
        self.assertIsNone(self._phanim.window_clamp_monitor_index(0, 0))
        self.assertEqual(self._phanim.window_logical_area(0, 0, 3840, 2160, 2.0), (0, 0, 1920, 1080))

    def test_key_translation(self):
        fn = self._phanim.window_translate_key
        self.assertEqual(fn("Enter"), "Enter")
        self.assertEqual(fn("Escape"), "Escape")
        self.assertEqual(fn("Space"), " ")
        self.assertEqual(fn("a"), "a")
        self.assertEqual(fn("a", "A"), "A")
        self.assertIsNone(fn(""))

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

    def test_surface_format_selection_prefers_non_srgb(self):
        fn = self._phanim.window_select_surface_format
        self.assertEqual(
            fn(["bgra8unorm-srgb", "bgra8unorm", "rgba8unorm"]),
            "bgra8unorm",
        )
        self.assertEqual(fn(["rgba8unorm-srgb"]), "rgba8unorm-srgb")


if __name__ == "__main__":
    unittest.main()
