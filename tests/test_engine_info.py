import importlib
import os
import unittest
from unittest.mock import patch

from phanimlib import _engine


class EngineInfoTests(unittest.TestCase):
    def test_extension_module_binding(self):
        module = importlib.import_module("phanimlib._phanim")
        self.assertTrue(module.backend_available())
        self.assertEqual(module.ping(), "pong")
        self.assertTrue(module.engine_version())
        self.assertTrue(module.core_version())

    def test_diagnostics_report_rust_engine(self):
        info = _engine.engine_info()
        self.assertEqual(info["requested"], "rust")
        self.assertTrue(info["extension_available"])
        self.assertEqual(set(info["engines"]), set(_engine.SUBSYSTEMS))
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

    def test_engine_environment_variable_is_ignored(self):
        with patch.dict(os.environ, {"PHANIM_ENGINE": "python"}, clear=False):
            self.assertEqual(_engine.requested_engine(), "rust")
            self.assertEqual(_engine.subsystem_engine("renderer"), "rust")
            self.assertEqual(_engine.subsystem_engine("unknown"), "rust")
        with patch.dict(os.environ, {"PHANIM_ENGINE": "js"}, clear=False):
            self.assertEqual(_engine.requested_engine(), "rust")


if __name__ == "__main__":
    unittest.main()
