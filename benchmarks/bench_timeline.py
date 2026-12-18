"""Timeline snapshot and seek benchmark on busy and static-heavy scenes."""

from __future__ import annotations

import sys

from common import ROOT, measure, print_json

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

        return int(_phanim.snapshot_stats()["live_bytes"])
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

        store_before = int(_phanim.snapshot_stats()["live_bytes"])
        static_scene = build_scene(StaticHeavyScene)
        payload = int(_phanim.snapshot_stats()["live_bytes"]) - store_before
    else:
        static_scene = build_scene(StaticHeavyScene)
        payload = _payload_bytes(static_scene)
    static_frames = max(1, len(static_scene.timeline.frames))
    results["static_frames"] = static_frames
    results["static_snapshot_payload_bytes"] = payload
    results["static_snapshot_bytes_per_frame"] = round(payload / static_frames, 1)
    return results


if __name__ == "__main__":
    print_json("timeline", run())
