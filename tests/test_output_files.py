"""Where output goes, and which scene the command line picks."""

from __future__ import annotations

import inspect
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from phanimlib.config import get_output_directory
from phanimlib.extract_scene import insert_embed_line_to_module
from phanimlib.scene.scene_file_writer import _with_extension


class _RunConfig(SimpleNamespace):
    def update(self, **kwargs):
        vars(self).update(kwargs)


class OutputNameTests(unittest.TestCase):
    def test_a_dot_in_a_name_is_kept(self):
        for name, expected in (
            ("take1", "take1.mp4"), ("take1.5", "take1.5.mp4"),
            ("take.mp4", "take.mp4"), ("take.png", "take.mp4"),
        ):
            with self.subTest(name=name):
                self.assertEqual(_with_extension(Path("out", name), ".mp4"), Path("out", expected))

    def test_a_dot_in_a_module_name_is_kept(self):
        source = Path("scenes", "part1.5.py").absolute()
        for prefix, expected in (
            ("", Path("videos", "part1.5")),
            (str(source.parent.parent), Path("videos", "scenes", "part1.5")),
        ):
            config = SimpleNamespace(directories=SimpleNamespace(
                output="videos", mirror_module_path=True, removed_mirror_prefix=prefix,
            ))
            args = SimpleNamespace(video_dir=None, file=str(source))
            self.assertEqual(Path(get_output_directory(args, config)), expected)


class EmbedLineTests(unittest.TestCase):
    def test_the_class_above_the_line_may_have_no_parentheses(self):
        config = _RunConfig(embed_line=3, scene_names=[])
        source = "class Plain:\n    def construct(self):\n        pass\n"
        with patch.object(inspect, "getsource", return_value=source):
            insert_embed_line_to_module(ModuleType("scenes"), config)
        self.assertEqual(config.scene_names, ["Plain"])


if __name__ == "__main__":
    unittest.main()
