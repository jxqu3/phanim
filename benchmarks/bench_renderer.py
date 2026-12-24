"""Renderer cost per frame on a text-heavy, a moving-object and a many-shapes scene.

The 1080p cases have 4x MSAA, as scenes do. Their ``cpu_ms`` is ``Camera.capture``
and their ``gpu_ms`` comes from timestamp queries. One shape moves in them, so that
the uniforms change without the render bundle being recorded again.
"""

from __future__ import annotations

import statistics
import sys
import time

from common import ROOT, measure, print_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
import parity  # noqa: E402
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.constants import BLUE, DOWN, RIGHT  # noqa: E402
from phanimlib.mobject.geometry import Circle  # noqa: E402
from phanimlib.mobject.svg.text_mobject import Text  # noqa: E402
from phanimlib.mobject.types.vectorized_mobject import VGroup  # noqa: E402
from phanimlib.utils.color import rgb_to_color  # noqa: E402


def make_labels() -> VGroup:
    return VGroup(
        *(
            Text(f"line {index}: f(x) = x^2 + {index}", font_size=22)
            for index in range(12)
        )
    ).arrange(DOWN, buff=0.12)


def make_shapes(count: int = 800) -> VGroup:
    """Shapes that cannot be merged into one draw, since each has its own fill."""
    rng = np.random.default_rng(0)
    shapes = VGroup()
    for x, y, red, green, blue in rng.random((count, 5)):
        shape = Circle(radius=0.12, stroke_width=1)
        shape.set_fill(rgb_to_color((red, green, blue)), opacity=0.8)
        shape.move_to([13 * x - 6.5, 7 * y - 3.5, 0])
        shapes.add(shape)
    return shapes


def frame_times(mobject, repeats: int = 60, warmup: int = 10) -> dict:
    """Median CPU and GPU time of a 1080p frame with 4x MSAA."""
    camera = Camera(resolution=(1920, 1080), samples=4)
    timed = camera.renderer.set_gpu_timing(True)
    cpu, gpu = [], []
    for index in range(warmup + repeats):
        mobject[0].shift(RIGHT * (0.01 if index % 2 else -0.01))
        start = time.perf_counter()
        camera.capture(mobject)
        elapsed = (time.perf_counter() - start) * 1000.0
        sections = camera.renderer.gpu_timings()  # waits for the GPU
        if index >= warmup:
            cpu.append(elapsed)
            gpu.append(sum(sections.values()))
    result = {"cpu_ms": round(statistics.median(cpu), 3)}
    if timed:
        result["gpu_ms"] = round(statistics.median(gpu), 3)
    return result


def run() -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}

    try:
        camera = Camera(resolution=(640, 360))

        labels = make_labels()

        def text_frame():
            camera.capture(labels)

        moving = Circle(radius=0.6, fill_color=BLUE, fill_opacity=1)
        step = [0]

        def moving_frame():
            step[0] += 1
            moving.shift(RIGHT * (0.01 if step[0] % 2 else -0.01))
            camera.capture(moving)

        results = {
            "text_heavy_frame_ms": measure(text_frame, repeats=8, warmup=2),
            "moving_object_frame_ms": measure(moving_frame, repeats=8, warmup=2),
            "text_1080p_msaa": frame_times(make_labels()),
            "shapes_1080p_msaa": frame_times(make_shapes()),
        }
        return results
    except Exception as error:
        return {"skipped": f"renderer unavailable: {error}"}


if __name__ == "__main__":
    print_json("renderer", run())
