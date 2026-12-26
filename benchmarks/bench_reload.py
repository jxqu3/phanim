"""Hot reload in a real preview window, from a save to the first new picture.

Opens a window, so run it by hand and leave the window alone meanwhile. The scene
is rebuilt off-screen from the start, then its file is saved several times while
the preview is paused near the end. Every save changes only the last play, so the plays
before it can be taken from the last run. Every reload is split into its steps:

- detection: from the save until the running scene stops
- import: loading the scene file and the user modules that changed
- creation: building the Scene, with its camera
- replay: running construct() with recording
- restore: seeking to the old playhead
- first picture: until the frame has been presented

The longest freeze is the longest time in all this without the window handling events.

    uv run python benchmarks/bench_reload.py [SCENE ...] [--saves 3] [--write]
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from common import ROOT, print_json

# phanimlib parses sys.argv on import, so take our own flags out first.
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    del sys.argv[1:]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import phanimlib.__main__ as cli  # noqa: E402
from phanimlib import extract_scene  # noqa: E402
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.config import manim_config  # noqa: E402
from phanimlib.scene.scene import EndScene, Scene  # noqa: E402
from phanimlib.scene.timeline import SceneTimeline  # noqa: E402

from bench_timeline import save_baseline  # noqa: E402

SCENES = ("GraphExample", "OpeningManimExample", "CoordinateSystemExample")
STEPS = ("detection", "import", "creation", "replay", "restore", "first_picture")
SOURCE = """from example_scenes import {name} as Original


class ReloadedScene(Original):
    def construct(self):
        super().construct()
        self.wait(0.1 * {save})
"""


def measure_reloads(name: str, saves: int = 3) -> dict:
    """Save a scene file ``saves`` times under a running preview and time each reload."""
    marks: dict[str, float] = {}
    reloads: list[dict[str, float]] = []
    save = 0

    def mark(key: str) -> None:
        marks[key] = time.perf_counter()

    def timed(function, before=None, after=None):
        def wrapper(*args, **kwargs):
            if before:
                mark(before)
            result = function(*args, **kwargs)
            if after:
                mark(after)
            return result
        return wrapper

    check = Scene.check_for_source_reload
    is_closing = Scene.is_window_closing
    run = Scene.run
    capture = Camera.capture
    interact_step = SceneTimeline.step_interact
    windows = []
    window_class = cli.Window
    poll_events = window_class.poll_events
    freeze = last_poll = 0.0

    def checked(scene):
        try:
            check(scene)
        except EndScene:
            mark("detected")
            raise

    def first_run(scene):
        if not reloads and "saved" not in marks:
            # Build the first timeline off-screen too, rather than in real time,
            # and rest at the end, where a reload has the most to replay
            manim_config.run.reload_state = {"time": 1e9, "is_playing": False}
        return run(scene)

    def open_window(*args, **kwargs):
        windows.append(window_class(*args, **kwargs))
        return windows[-1]

    def polled(window):
        nonlocal freeze, last_poll
        now = time.perf_counter()
        if "saved" in marks and "shown" not in marks:
            freeze = max(freeze, now - max(last_poll, marks["saved"]))
        poll_events(window)
        last_poll = time.perf_counter()

    def captured(camera, *mobjects):
        result = capture(camera, *mobjects)
        if "restored" in marks and "shown" not in marks:
            mark("shown")
        return result

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "reloaded_scene.py")

        def write() -> None:
            nonlocal save
            save += 1
            path.write_text(SOURCE.format(name=name, save=save), encoding="utf-8")

        def step(timeline):
            nonlocal freeze
            if "shown" in marks and "saved" in marks:
                at = [marks[key] for key in (
                    "saved", "detected", "imported", "created", "replayed", "restored", "shown",
                )]
                # What lies between two steps, such as setup(), goes to the later one
                reloads.append({
                    key: (end - start) * 1000 for key, start, end in zip(STEPS, at, at[1:])
                })
                reloads[-1]["longest_freeze"] = freeze * 1000
                marks.clear()
                freeze = 0.0
            if len(reloads) >= saves:
                return
            if "saved" not in marks:
                interact_step(timeline)
                marks.clear()
                write()
                mark("saved")
            interact_step(timeline)

        write()
        manim_config.run.update(
            file_name=str(path),
            scene_names=["ReloadedScene"],
            show_in_window=True,
            is_reload=False,
        )
        with (
            patch.object(Scene, "check_for_source_reload", checked),
            patch.object(Scene, "is_window_closing",
                         lambda scene: len(reloads) >= saves or is_closing(scene)),
            patch.object(cli, "Window", open_window),
            patch.object(window_class, "poll_events", polled),
            patch.object(Scene, "run", first_run),
            patch.object(Camera, "capture", captured),
            patch.object(SceneTimeline, "step_interact", step),
            patch.object(SceneTimeline, "finish_recording",
                         timed(SceneTimeline.finish_recording, after="replayed")),
            patch.object(SceneTimeline, "seek", timed(SceneTimeline.seek, after="restored")),
            patch.object(extract_scene, "get_module",
                         timed(extract_scene.get_module, after="imported")),
            patch.object(extract_scene, "get_scenes_to_render",
                         timed(extract_scene.get_scenes_to_render, after="created")),
        ):
            try:
                cli.run_scenes()
            finally:
                for window in windows:
                    window.destroy()
    if len(reloads) < saves:
        raise RuntimeError(f"The window closed after {len(reloads)} of {saves} reloads")
    result = {
        f"{key}_ms": round(statistics.median(reload[key] for reload in reloads), 1)
        for key in (*STEPS, "longest_freeze")
    }
    result["total_ms"] = round(
        statistics.median(sum(reload[key] for key in STEPS) for reload in reloads), 1,
    )
    result["reloads"] = len(reloads)
    return result


def measure_in_child(name: str, saves: int) -> dict:
    """Measure one scene in a process of its own, which can only ever open one window."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder, "result.json")
        subprocess.run(
            [sys.executable, __file__, name, "--saves", str(saves), "--case-out", str(out)],
            check=True,
        )
        return json.loads(out.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="*", default=SCENES)
    parser.add_argument("--saves", type=int, default=3)
    parser.add_argument("--write", action="store_true", help="save to timeline_baseline.json")
    parser.add_argument("--label", default="baseline", help="name of the saved entry")
    parser.add_argument("--case-out", help=argparse.SUPPRESS)
    args = parser.parse_args(ARGUMENTS)
    if args.case_out:
        result = measure_reloads(args.scenes[0], args.saves)
        Path(args.case_out).write_text(json.dumps(result), encoding="utf-8")
        return
    results = {}
    for name in args.scenes:
        results[name] = measure_in_child(name, args.saves)
        if args.write:
            # After every scene, so that closing a later window loses nothing
            save_baseline(args.label, "reload", {name: results[name]})
    print_json("reload", results)


if __name__ == "__main__":
    main()
