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

    def test_default_resolves_rust_where_a_capability_exists(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PHANIM_ENGINE", None)
            info = _engine.engine_info()
        self.assertEqual(info["requested"], "auto")
        self.assertTrue(info["extension_available"])
        self.assertEqual(set(info["engines"]), set(_engine.SUBSYSTEMS))
        self.assertTrue(info["capabilities"]["field_lines"])
        self.assertTrue(info["capabilities"]["implicit_surface"])
        self.assertTrue(info["capabilities"]["import"])
        self.assertTrue(info["capabilities"]["renderer"])
        self.assertTrue(info["capabilities"]["timeline"])
        self.assertEqual(info["engines"]["field_lines"], "rust")
        self.assertEqual(info["engines"]["implicit_surface"], "rust")
        self.assertEqual(info["engines"]["import"], "rust")
        self.assertEqual(info["engines"]["renderer"], "rust")
        self.assertEqual(info["engines"]["timeline"], "rust")
        self.assertEqual(info["engines"]["window"], "python")

    def test_python_request_keeps_python_for_every_subsystem(self):
        with patch.dict(os.environ, {"PHANIM_ENGINE": "python"}, clear=False):
            engines = _engine.resolve_engines()
        self.assertEqual(set(engines.values()), {"python"})

    def test_rust_request_uses_rust_only_for_enabled_subsystems(self):
        with patch.dict(os.environ, {"PHANIM_ENGINE": "rust"}, clear=False):
            engines = _engine.resolve_engines()
        self.assertEqual(engines["field_lines"], "rust")
        self.assertEqual(engines["implicit_surface"], "rust")
        self.assertEqual(engines["import"], "rust")
        self.assertEqual(engines["renderer"], "rust")
        self.assertEqual(engines["timeline"], "rust")

    def test_subsystem_engine_helper(self):
        with patch.dict(os.environ, {"PHANIM_ENGINE": "python"}, clear=False):
            self.assertEqual(_engine.subsystem_engine("field_lines"), "python")
        with patch.dict(os.environ, {"PHANIM_ENGINE": "rust"}, clear=False):
            self.assertEqual(_engine.subsystem_engine("field_lines"), "rust")
        self.assertEqual(_engine.subsystem_engine("unknown"), "python")

    def test_invalid_engine_name_raises(self):
        with patch.dict(os.environ, {"PHANIM_ENGINE": "js"}, clear=False):
            with self.assertRaises(ValueError):
                _engine.requested_engine()


if __name__ == "__main__":
    unittest.main()
