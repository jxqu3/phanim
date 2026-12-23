import os
import unittest
from unittest.mock import patch

from phanimlib import _engine


class EngineInfoTests(unittest.TestCase):
    def test_diagnostics_always_report_the_rust_engine(self):
        # PHANIM_ENGINE is a leftover name; setting it must change nothing.
        with patch.dict(os.environ, {"PHANIM_ENGINE": "python"}, clear=False):
            info = _engine.engine_info()
        self.assertEqual(info["requested"], "rust")
        self.assertTrue(info["extension_available"])
        self.assertTrue(all(info["capabilities"].values()))
        self.assertEqual(
            info["engines"],
            {name: "rust" for name in _engine.SUBSYSTEMS},
        )

    def test_ray_tracing_status_tracks_hardware(self):
        from phanimlib._engine import (
            hardware_capability,
            ray_tracing_status,
            set_hardware_capability,
        )

        previous = hardware_capability("ray_tracing")
        try:
            set_hardware_capability("ray_tracing", True)
            self.assertEqual(ray_tracing_status(), "available")
            self.assertEqual(_engine.engine_info()["ray_tracing"], "available")
            set_hardware_capability("ray_tracing", False)
            self.assertEqual(ray_tracing_status(), "unavailable")
            self.assertEqual(_engine.engine_info()["ray_tracing"], "unavailable")
        finally:
            if previous is None:
                _engine._HARDWARE_CAPABILITIES.pop("ray_tracing", None)
            else:
                set_hardware_capability("ray_tracing", previous)


if __name__ == "__main__":
    unittest.main()
