"""Shared timing and JSON helpers for benchmark scripts."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parent
ROOT = BENCHMARKS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def measure(fn, *, repeats: int = 5, warmup: int = 1) -> float | None:
    """Run ``fn`` and return the median time in milliseconds."""
    if repeats <= 0:
        return None
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return round(statistics.median(times), 4)


def pack_timeline(timeline) -> dict:
    """
    Leave a timeline as it is without any room at all, with everything compressed and moved
    to the disk, and give its ``timeline_stats``.
    """
    from phanimlib import _phanim
    from phanimlib._engine.frames import close_chunks

    count = None
    while True:
        near, _, far = timeline._records_by_distance(time.monotonic() + 60)
        if len(far) == count:
            break
        count = len(far)
    close_chunks(set())
    records = []
    for record in (*near, *far):
        if isinstance(record, _phanim.TimelineChunk):
            records.append(record)
        elif record._chunk is not None:
            records.append(record._chunk)
        else:
            records.extend(record._recorded_nodes())
    _phanim.timeline_keep(records, 0, 0, True)
    return dict(_phanim.timeline_stats())


def machine_info() -> dict:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }


def print_json(name: str, results: dict) -> None:
    print(json.dumps({"benchmark": name, "results": results}, indent=2))


def write_json(path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
