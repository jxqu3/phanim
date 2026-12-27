"""What the timeline of a long video takes, and what of it.

The scenes are those of ``tests/long_preview.py``, as long as ``--minutes`` says. Nothing is drawn. Memory is what the process
holds on top of the scene, and ``by_cause`` tells it apart. ``record_ms`` is one frame with all
of the scene's own work, ``longest_ms`` the longest pause between two frames, and ``list_ms``
what the scene waits for while the timeline looks after its budget.

``--write`` saves the results to ``long_baseline.json``, where ``--label`` names the entry.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import statistics
import subprocess
import sys
import time

from common import BENCHMARKS, ROOT, machine_info, pack_timeline, print_json, write_json

# phanimlib parses sys.argv on import, so take our own flags out first.
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    del sys.argv[1:]

import psutil  # noqa: E402

from phanimlib import _phanim  # noqa: E402

BASELINE = BENCHMARKS / "long_baseline.json"
FPS = 60


SCENES = {"gallery": "LongGallery", "shapes": "LongShapes"}


def private_bytes() -> int:
    memory = psutil.Process().memory_info()
    return getattr(memory, "private", memory.rss)


def causes(timeline) -> dict:
    """How many of what the recorded states are made of, and what the buffers take."""
    nodes, records, links = set(), set(), 0
    blobs: dict[str, dict[int, int]] = {"data": {}, "uniforms": {}}
    kept = []
    for frame in timeline.frames:
        for node in _phanim.timeline_family(frame.state._recorded_nodes()):
            if id(node) in nodes:
                continue
            nodes.add(id(node))
            kept.append(node)
            records.add(id(node.attributes))
            links += len(node.children)
            for field, name in enumerate(blobs):
                blobs[name][node.blob_id(field)] = node.blob_len(field)
    return {
        "frames": len(timeline.frames), "nodes": len(nodes), "links": links,
        "attribute_records": len(records),
        **{f"{name}_buffers": len(found) for name, found in blobs.items()},
        **{f"{name}_mb": round(sum(found.values()) / 1e6, 1) for name, found in blobs.items()},
    }


def time_seeks(timeline) -> dict:
    result, count = {}, len(timeline.frames)
    for key, indices in (
        ("play", range(count // 2, count // 2 + 120)),
        ("jump", [(index * 7919) % count for index in range(60)]),
    ):
        times = []
        for index in indices:
            start = time.perf_counter()
            timeline.seek_frame(index)
            times.append((time.perf_counter() - start) * 1000)
        result[f"{key}_ms"] = round(statistics.median(times), 2)
        result[f"{key}_worst_ms"] = round(max(times), 2)
    return result


def run(name: str, minutes: float) -> dict:
    ticks, lists = [], []
    os.environ["PHANIM_MINUTES"] = str(minutes)
    from tests import long_preview

    class Recorded(getattr(long_preview, SCENES[name])):
        def draw_frame(self, *args, **kwargs):
            ticks.append(time.perf_counter())

    scene = Recorded(
        camera_config={"fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
    )
    timeline = scene.timeline
    keep = timeline.keep_memory_budget

    def timed_keep():
        start = time.perf_counter()
        keep()
        lists.append((time.perf_counter() - start) * 1000)

    timeline.keep_memory_budget = timed_keep
    scene.setup()
    timeline.begin_recording()
    gc.collect()
    before = private_bytes()
    scene.construct()
    scene._finish_background_animations()
    timeline.finish_recording()
    gaps = [(b - a) * 1000 for a, b in zip(ticks, ticks[1:])]
    after = private_bytes()
    stats = dict(_phanim.timeline_stats())
    count = len(timeline.frames)
    result = {
        "minutes": minutes, "frames": count,
        "memory_mb": round((after - before) / 1e6, 1),
        "bytes_per_frame": round((after - before) / count),
        "record_ms": round(statistics.median(gaps), 3),
        "record_mean_ms": round(statistics.fmean(gaps), 3),
        "longest_ms": round(max(gaps), 1), "list_ms": round(max(lists), 1),
        "stats": stats,
    }
    start = time.perf_counter()
    gc.collect()
    result["collect_ms"] = round((time.perf_counter() - start) * 1000, 1)
    result.update(time_seeks(timeline))
    if hasattr(timeline, "_records_by_distance"):
        packed = pack_timeline(timeline)
        result["packed"] = {
            "memory_mb": round((private_bytes() - before) / 1e6, 1),
            "disk_mb": round(packed["disk_bytes"] / 1e6, 1),
            **time_seeks(timeline),
        }
    result["by_cause"] = causes(timeline)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", help=f"some of {', '.join(SCENES)}")
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--write", action="store_true", help="save to long_baseline.json")
    parser.add_argument("--label", default="baseline", help="name of the saved entry")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(ARGUMENTS)
    names = args.scenes or list(SCENES)
    if args.one:
        print(json.dumps(run(names[0], args.minutes)))
        return
    results = {}
    for name in names:
        # Each in a process of its own, or the memory of one would count for the next
        done = subprocess.run(
            [sys.executable, __file__, name, "--one", "--minutes", str(args.minutes)],
            cwd=ROOT, capture_output=True, text=True,
        )
        if done.returncode:
            sys.exit(done.stderr)
        results[name] = json.loads(done.stdout.splitlines()[-1])
    print_json("long", results)
    if args.write:
        payload = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
        payload.setdefault(args.label, {"machine": machine_info()})[f"{args.minutes:g} min"] = {
            "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "results": results,
        }
        write_json(BASELINE, payload)


if __name__ == "__main__":
    main()
