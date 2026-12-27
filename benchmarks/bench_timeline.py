"""Timeline snapshot and seek benchmark on busy and static-heavy scenes.

`--scenes` measures whole replays of the example scenes instead, each run in a
process of its own: with and without recording, a seek, memory, and how far the
plays which a reload could jump end from those which ran in full, and which share of
the recorded points could be rebuilt instead of stored. `--write` saves this to `timeline_baseline.json`, where `--label` names the entry.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pickle
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common import BENCHMARKS, ROOT, machine_info, measure, pack_timeline, print_json, write_json

# phanimlib parses sys.argv on import, so take our own flags out first.
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    del sys.argv[1:]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phanimlib import _engine  # noqa: E402
from phanimlib.constants import BLUE, RIGHT, UP  # noqa: E402
from phanimlib.mobject.geometry import Square  # noqa: E402
from phanimlib.mobject.types.vectorized_mobject import VGroup  # noqa: E402
from phanimlib.mobject.value_tracker import ValueTracker  # noqa: E402
from phanimlib.scene.scene import Scene, SceneState  # noqa: E402
from phanimlib.utils.rate_functions import linear  # noqa: E402


class BusyScene(Scene):
    def construct(self):
        shapes = VGroup(
            *(
                Square(side_length=0.3)
                .set_fill(BLUE, 0.6)
                .move_to([(index % 10 - 4.5) * 0.6, (index // 10 - 2.5) * 0.5, 0])
                for index in range(60)
            )
        )
        tracker = ValueTracker(0.0)
        self.shapes = shapes
        self.tracker = tracker
        self.add(shapes, tracker)
        self.play(
            shapes.animate.shift(RIGHT * 1.5 + UP * 0.2),
            tracker.animate.set_value(1.0),
            run_time=1.0,
            rate_func=linear,
        )


class StaticHeavyScene(Scene):
    """One group with many static children and one small mover."""

    def construct(self):
        children = [
            Square(side_length=0.2)
            .set_fill(BLUE, 0.5)
            .move_to([(index % 16 - 7.5) * 0.25, (index // 16 - 2.5) * 0.25, 0])
            for index in range(64)
        ]
        self.mover = Square(side_length=0.2).move_to([0, 1.4, 0])
        children.append(self.mover)
        self.shapes = VGroup(*children)
        self.add(self.shapes)
        self.play(
            self.mover.animate.shift(RIGHT * 1.0),
            run_time=1.0,
            rate_func=linear,
        )


def build_scene(scene_class=BusyScene):
    scene = scene_class(
        camera_config={"fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
    )
    scene.setup()
    scene.timeline.begin_recording()
    scene.construct()
    scene.timeline.finish_recording()
    return scene


def _payload_bytes(scene) -> int:
    if _engine.subsystem_engine("timeline") == "rust":
        from phanimlib import _phanim

        return int(_phanim.timeline_stats()["live_bytes"])
    seen: set[int] = set()
    total = 0
    for frame in scene.timeline.frames:
        for root in frame.state.mobjects_to_copies.values():
            for node in root.get_family():
                data = getattr(node, "data", None)
                uniforms = getattr(node, "uniforms", None)
                if data is None or uniforms is None:
                    continue
                if id(data.array) not in seen:
                    seen.add(id(data.array))
                    total += data.array.nbytes + uniforms.array.nbytes
    return total


def run() -> dict:
    scene = build_scene()
    results = {
        "recorded_frames": len(scene.timeline.frames),
        "mobject_count": len(scene.mobjects),
        "record_state_ms": measure(lambda: SceneState(scene), repeats=5, warmup=1),
        "seek_restore_ms": measure(lambda: scene.seek(0.5), repeats=5, warmup=1),
        "seek_end_ms": measure(lambda: scene.seek(0.95), repeats=5, warmup=1),
    }
    if _engine.subsystem_engine("timeline") == "rust":
        from phanimlib import _phanim

        store_before = int(_phanim.timeline_stats()["live_bytes"])
        static_scene = build_scene(StaticHeavyScene)
        payload = int(_phanim.timeline_stats()["live_bytes"]) - store_before
    else:
        static_scene = build_scene(StaticHeavyScene)
        payload = _payload_bytes(static_scene)
    static_frames = max(1, len(static_scene.timeline.frames))
    results["static_frames"] = static_frames
    results["static_snapshot_payload_bytes"] = payload
    results["static_snapshot_bytes_per_frame"] = round(payload / static_frames, 1)
    return results


# Whole replays ----------------------------------------------------------------

BASELINE = BENCHMARKS / "timeline_baseline.json"
SCENES = (
    "OpeningManimExample",
    "AnimatingMethods",
    "GraphExample",
    "SurfaceExample",
    "CoordinateSystemExample",
    "StylesExample",
    "PBRGallery",
    "ManyMembersScene",
)
# "record" and "plain" replay with and without the timeline. The others replay
# without it and save the state at the end of every play: "full" runs every frame,
# "jump_still" jumps plays without updaters and "jump_all" also those whose
# updaters take no dt. "reload" builds the scene again as a hot reload does after an edit
# to its last play, and only times that second build. "shares" records as "record" does,
# and then looks at what was recorded.
MODES = ("record", "plain", "full", "jump_still", "jump_all", "reload", "shares")


class ManyMembersScene(Scene):
    """2000 members which stay as they are and 10 which move."""

    def construct(self):
        def square(index):
            place = [(index % 50 - 24.5) * 0.25, (index // 50 - 20) * 0.18, 0]
            return Square(side_length=0.1).set_fill(BLUE, 0.5).move_to(place)

        still = VGroup(*(square(index) for index in range(2000)))
        moving = VGroup(*(square(index) for index in range(2000, 2010)))
        self.add(still, moving)
        self.play(moving.animate.shift(RIGHT), run_time=2.0, rate_func=linear)


def _find_scene(name: str) -> type:
    if name == "ManyMembersScene":
        return ManyMembersScene
    import example_scenes

    return getattr(example_scenes, name)


def run_case(name: str, mode: str, ends_path: str | None = None) -> dict:
    """Replay one scene in this process, without a window and with drawing off."""
    import random

    import numpy as np

    from phanimlib import _phanim
    from phanimlib.utils.typst_file_writing import warm_typst_compiler
    from tests.parity import scene_state

    if mode == "shares":
        blended, blend_ends = _note_blends()
    ends = []
    spent = 0.0  # Time in this benchmark's own code, to be taken off
    jumped = 0

    class Replayed(_find_scene(name)):
        def draw_frame(self, *args, **kwargs):
            pass

        def get_time_progression(self, run_time, *args, **kwargs):
            nonlocal jumped
            times = super().get_time_progression(run_time, *args, **kwargs)
            if not mode.startswith("jump") or kwargs.get("override_skip_animations"):
                return times
            if self.runtime.background_animations or any(
                mob.has_updaters() if mode == "jump_still" else mob.has_time_based_updaters()
                for mob in self.mobjects
            ):
                return times
            jumped += 1
            return [run_time]

        def post_play(self):
            nonlocal spent
            super().post_play()
            if ends_path is not None:
                start = time.perf_counter()
                state = scene_state(self)
                # Holds live objects, and no play of a jumped scene changes it
                del state["render_state"]
                state["random"] = (random.getstate(), pickle.dumps(np.random.get_state()))
                ends.append(state)
                spent += time.perf_counter() - start

    Replayed.__name__ = name
    warm_typst_compiler()
    scene = Replayed(
        file_writer_config={"write_to_movie": False, "quiet": True},
        record_timeline=mode in ("record", "shares"),
    )
    scene.virtual_animation_start_time = 0
    scene.real_animation_start_time = time.time()
    scene.setup()
    scene.timeline.begin_recording()
    start = time.perf_counter()
    scene.construct()
    scene._finish_background_animations()
    scene.timeline.finish_recording()
    result = {"replay_s": time.perf_counter() - start - spent}

    if mode == "record":
        timeline = scene.timeline
        stats = _phanim.timeline_stats()
        result["frames"] = len(timeline.frames)
        result["members"] = max(
            sum(len(root.get_family()) for root in frame.state.mobjects_to_copies.values())
            for frame in timeline.frames[::30]
        )
        result["snapshot_mb"] = round(int(stats["live_bytes"]) / 1e6, 1)
        # Part of it is in the tables of the chunks, so only the sum says what frames take
        result["with_bookkeeping_mb"] = round(
            (stats["live_bytes"] + stats["record_bytes"]) / 1e6, 1
        )
        # Playback goes from frame to frame and scrubbing jumps, so measure both
        count = len(timeline.frames)
        middle = count // 2
        for key, indices in (
            ("playback_seek_ms", range(middle, min(middle + 30, count))),
            ("jump_seek_ms", [(index * 7919) % count for index in range(30)]),
        ):
            times = []
            for index in indices:
                start = time.perf_counter()
                timeline.seek_frame(index)
                times.append((time.perf_counter() - start) * 1000)
            result[key] = round(statistics.median(times), 2)
        # The same as the window does it, up to where the picture is drawn
        camera = scene.camera
        for key, indices in (
            ("playback_show_ms", range(middle, min(middle + 30, count))),
            ("scrub_show_ms", [(index * 7919) % count for index in range(30)]),
        ):
            times = []
            with timeline.browsing():
                for index in indices:
                    start = time.perf_counter()
                    timeline.seek_frame(index)
                    state = timeline.shown_state
                    if state is None:
                        continue
                    camera._place_recorded_frame(state)
                    with camera._using_settings_of(state):
                        camera.renderer._recorded.collect(state, camera.renderer._collect_copied)
                    times.append((time.perf_counter() - start) * 1000)
            result[key] = round(statistics.median(times), 2)
        # Last, since it moves every buffer to the disk
        result["packed_disk_mb"] = round(pack_timeline(timeline)["disk_bytes"] / 1e6, 1)
    if mode == "shares":
        result["shares"] = recorded_shares(scene.timeline, blended)
        result["shares"]["recipe_ends_mb"] = round(sum(blend_ends.values()) / 1e6, 2)
    if ends_path is not None:
        result["plays"] = scene.num_plays
        result["jumped"] = jumped
        Path(ends_path).write_bytes(pickle.dumps(ends))
    return result


def _digest(data) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


def _note_blends() -> tuple[set[bytes], dict[bytes, int]]:
    """
    From now on, collect what every blend of a mobject's data comes to, and the size of each
    different array it starts from or ends at.
    """
    from phanimlib.utils.structured_array import StructuredArray

    results: set[bytes] = set()
    ends: dict[bytes, int] = {}
    blend = StructuredArray.interpolate

    def interpolate(self, array1, array2, *args, **kwargs):
        blend(self, array1, array2, *args, **kwargs)
        # Field 0 is the data and field 1 the uniforms
        if self.skip_interpolation or self._engine_field != 0:
            return
        results.add(_digest(self.array.tobytes()))
        for end in (array1, array2):
            ends[_digest(end.array.tobytes())] = end.array.nbytes

    StructuredArray.interpolate = interpolate
    return results, ends


class _MatrixFit:
    """Whether records of one mobject are its reference record times a matrix."""

    def __init__(self, array):
        import numpy as np

        self.array = array
        points = np.column_stack([array["point"].astype(np.float64), np.ones(len(array))])
        self.points = points
        self.inverse = np.linalg.pinv(points)

    def holds(self, array) -> bool:
        import numpy as np

        if array.dtype != self.array.dtype or len(array) != len(self.array):
            return False
        # Blends of equal values are off by a rounding step, see P-35
        if not all(
            np.allclose(array[name], self.array[name], rtol=1e-6, atol=1e-6)
            for name in array.dtype.names if name != "point"
        ):
            return False
        points = array["point"].astype(np.float64)
        off = np.abs(self.points @ (self.inverse @ points) - points).max()
        return bool(off <= 5e-7 * max(1.0, np.abs(points).max()))


def recorded_shares(timeline, blended: set[bytes]) -> dict:
    """
    Which share of the bytes recorded as points could be rebuilt: as the result of a blend
    (exactly), or as an earlier record of the same mobject times a matrix.
    """
    import numpy as np

    from phanimlib.mobject.types.surface import Surface

    kinds = ("recipe", "matrix", "surface_matrix", "recipe_or_matrix", "plan")
    found = dict.fromkeys(kinds, 0)
    total = 0
    references: dict[int, _MatrixFit] = {}
    seen_nodes: set[int] = set()
    seen_blobs: set[int] = set()
    for frame in timeline.frames:
        stack = list(frame.state._recorded_nodes())
        while stack:
            node = stack.pop()
            if id(node) in seen_nodes:
                continue
            seen_nodes.add(id(node))
            stack.extend(node.children)
            blob = node.blob_id(0)
            if blob in seen_blobs or not node.blob_len(0):
                continue
            seen_blobs.add(blob)
            record = node.attributes.record
            raw = node.blob_bytes(0)
            recipe = _digest(raw) in blended
            matrix = False
            array = np.frombuffer(raw, dtype=record.dtypes[0])
            if "point" in array.dtype.names:
                reference = references.get(node.handle)
                matrix = reference is not None and reference.holds(array)
                if not matrix:
                    references[node.handle] = _MatrixFit(array)
            surface = matrix and issubclass(record.type, Surface)
            total += len(raw)
            for kind, holds in zip(
                kinds, (recipe, matrix, surface, recipe or matrix, recipe or surface)
            ):
                found[kind] += len(raw) * holds
    return {
        "data_mb": round(total / 1e6, 1),
        **{f"{kind}_percent": round(100 * size / max(total, 1), 1) for kind, size in found.items()},
    }


def run_reload(name: str) -> dict:
    """Time the build of a scene which gets one more ``wait`` at its end."""
    import ast
    import inspect

    from phanimlib.utils.typst_file_writing import warm_typst_compiler
    from tests.parity import record_code, reload_code, shared_renderer

    scene_class = _find_scene(name)
    code = Path(inspect.getsourcefile(scene_class)).read_text(encoding="utf-8")
    module = ast.parse(code)
    if name == "ManyMembersScene":
        # Not the rest of this file, which reads the command line
        module.body = [
            node for node in module.body if getattr(node, "name", None) == name
        ]
        code = "from phanimlib import *\n" + ast.unparse(module)
        module = ast.parse(code)
    construct = next(
        item for node in module.body if getattr(node, "name", None) == name
        for item in node.body if getattr(item, "name", None) == "construct"
    )
    construct.body.append(ast.parse("self.wait(0.5)").body[0])
    warm_typst_compiler()
    # The preview keeps the renderer of its window as well
    with shared_renderer():
        old, _ = record_code(code, name, fps=60)
        start = time.perf_counter()
        scene = reload_code(old, ast.unparse(module), name, fps=60)
        spent = time.perf_counter() - start
    return {
        "replay_s": spent,
        "plays": scene.used.num_plays,
        "jumped": scene.used.num_jumped,
        "restarts": scene._reload_state.get("restarts", 0),
    }


def compare_ends(full_path: Path, jumped_path: Path) -> dict:
    """How the ends of plays differ between two saved runs."""
    from tests.parity import member_differences

    full, jumped = (pickle.loads(path.read_bytes()) for path in (full_path, jumped_path))
    if len(full) != len(jumped):
        return {"error": f"{len(full)} plays became {len(jumped)}"}
    differing = 0
    largest: dict[str, float] = {}
    random_differs = 0
    time_error = 0.0
    for left, right in zip(full, jumped):
        random_differs += left["random"] != right["random"]
        time_error = max(time_error, abs(left["time"] - right["time"]))
        if len(left["members"]) != len(right["members"]):
            differing += 1
            largest["members"] = float("inf")
            continue
        found = False
        for pair in zip(left["members"], right["members"]):
            for key, size in member_differences(*pair).items():
                found = True
                key = f"{pair[0][0]} {key}"
                largest[key] = max(largest.get(key, 0.0), size)
        differing += found
    return {
        "ends": len(full),
        "ends_differing": differing,
        # Strings, since JSON has no infinity
        "largest_differences": {key: f"{size:.3g}" for key, size in sorted(largest.items())},
        "random_state_differs": random_differs,
        "time_error_s": time_error,
    }


def _run_child(name: str, mode: str, ends_path: Path | None = None) -> dict:
    command = [sys.executable, __file__, "--case", name, mode]
    if ends_path is not None:
        command.append(str(ends_path))
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{name} {mode} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def measure_scene(name: str, repeats: int = 1) -> dict:
    """The replay measurements of one scene. Times are medians over the repeats."""
    with tempfile.TemporaryDirectory() as folder:
        runs = {
            mode: [
                _run_child(
                    name, mode,
                    Path(folder, mode) if mode in ("full", "jump_still", "jump_all") else None,
                )
                # The shares are the same every time
                for _ in range(1 if mode == "shares" else repeats)
            ]
            for mode in MODES
        }
        seconds = {
            mode: statistics.median(run["replay_s"] for run in runs[mode]) for mode in MODES
        }
        recorded = runs["record"][0]
        result = {
            "frames": recorded["frames"],
            "members": recorded["members"],
            "replay_s": round(seconds["record"], 2),
            "replay_without_recording_s": round(seconds["plain"], 2),
            "recording_per_frame_ms": round(
                (seconds["record"] - seconds["plain"]) * 1000 / recorded["frames"], 2
            ),
            "playback_seek_ms": statistics.median(r["playback_seek_ms"] for r in runs["record"]),
            "jump_seek_ms": statistics.median(r["jump_seek_ms"] for r in runs["record"]),
            "playback_show_ms": statistics.median(r["playback_show_ms"] for r in runs["record"]),
            "scrub_show_ms": statistics.median(r["scrub_show_ms"] for r in runs["record"]),
            "snapshot_mb": recorded["snapshot_mb"],
            "with_bookkeeping_mb": recorded["with_bookkeeping_mb"],
            "packed_disk_mb": recorded["packed_disk_mb"],
            "shares": runs["shares"][0]["shares"],
        }
        reloads = {key: runs["reload"][0][key] for key in ("plays", "jumped", "restarts")}
        result["reload"] = {"replay_s": round(seconds["reload"], 2), **reloads}
        for mode in ("jump_still", "jump_all"):
            result[mode] = {
                "replay_s": round(seconds[mode], 2),
                "plays": runs[mode][0]["plays"],
                "jumped": runs[mode][0]["jumped"],
                **compare_ends(Path(folder, "full"), Path(folder, mode)),
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="*", metavar="NAME", help="replay these scenes, or all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--write", action="store_true", help="save to timeline_baseline.json")
    parser.add_argument("--label", default="baseline", help="name of the saved entry")
    parser.add_argument("--case", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args(ARGUMENTS)
    if args.case:
        case = run_reload(args.case[0]) if args.case[1] == "reload" else run_case(*args.case)
        print(json.dumps(case))
        return
    if args.scenes is None:
        print_json("timeline", run())
        return
    results = {}
    for name in args.scenes or SCENES:
        print(f"Replaying {name}", file=sys.stderr, flush=True)
        results[name] = measure_scene(name, args.repeats)
    print_json("timeline_scenes", results)
    if args.write:
        save_baseline(args.label, "replay", results)


def save_baseline(label: str, section: str, results: dict) -> None:
    """Put results under a label, and keep those of other scenes and labels."""
    payload = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    entry = payload.setdefault(label, {})
    entry["recorded_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    entry["machine"] = machine_info()
    entry.setdefault(section, {}).update(results)
    write_json(BASELINE, payload)


if __name__ == "__main__":
    main()
