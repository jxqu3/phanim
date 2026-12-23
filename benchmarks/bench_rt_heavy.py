"""A heavy ray-traced frame, split into CPU, GPU pass and readback time.

Three area lights cast soft shadows, AO and reflections are on at the default
sample counts, and the scene holds mirror, rough-metal and glass surfaces. It
is measured still and with one sphere moving, recorded and live-preview, at two
output resolutions and four render scales.

``cpu_ms`` is ``Camera.capture`` (prepare, encode and submit), the ``gpu_*``
values come from timestamp queries, and ``readback_ms`` is ``get_frame_bytes``
after the GPU has finished, which the live preview does not pay.

``--reference`` also writes PNGs to ``benchmarks/reference/``: the frame at
default settings and a converged one averaged over many sample seeds.
``--write`` saves the timings to ``benchmarks/rt_baseline.json``.
"""

from __future__ import annotations

import statistics
import sys
import time

from common import BENCHMARKS, ROOT, machine_info, print_json, write_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

# phanimlib parses sys.argv on import, so take our own flag out first.
WRITE_REFERENCES = __name__ == "__main__" and "--reference" in sys.argv
if WRITE_REFERENCES:
    sys.argv.remove("--reference")
WRITE_BASELINE = __name__ == "__main__" and "--write" in sys.argv
if WRITE_BASELINE:
    sys.argv.remove("--write")

import numpy as np  # noqa: E402
import parity  # noqa: E402
from PIL import Image  # noqa: E402
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.constants import BLUE, WHITE  # noqa: E402
from phanimlib.mobject.mobject import PBRGroup, PBRMaterial  # noqa: E402
from phanimlib.mobject.three_dimensions import Sphere, Square3D  # noqa: E402
from phanimlib.renderer.lighting import Light  # noqa: E402
from phanimlib.renderer.postprocess import RTDenoise  # noqa: E402

RESOLUTIONS = ((640, 360), (1920, 1080))
RENDER_SCALES = (1.0, 0.75, 0.67, 0.5)
MSAA_SAMPLES = 4  # the Scene default
WARMUP, REPEATS = 3, 8


def make_scene(resolution, render_scale=1.0):
    camera = Camera(
        resolution=resolution, render_scale=render_scale, samples=MSAA_SAMPLES
    )
    camera.set_lighting(
        ambient_intensity=0.18,
        key=Light([-4, -3, 8], color=WHITE, intensity=1.3, radius=0.6),
        fill=Light([4, -2, 5], color=BLUE, intensity=0.35, radius=0.6),
        rim=Light([0, 4, 6], color=WHITE, intensity=0.35, radius=0.6),
    )
    floor = Square3D(side_length=20, resolution=(5, 5), color="#8c8c8c")
    wall = Square3D(side_length=20, resolution=(4, 4), color="#5577bb")
    wall.rotate(np.pi / 2, axis=np.array([1.0, 0.0, 0.0]))
    wall.move_to([0.0, 3.0, 7.0])

    def sphere(position, color, **material):
        ball = Sphere(radius=0.8, resolution=(32, 20), color=color)
        ball.move_to(position)
        ball.set_pbr_material(PBRMaterial(base_color=color, **material))
        return ball

    mirror = sphere([-2.0, 0.4, 0.8], "#fff7e8", metallic=1.0, roughness=0.02)
    rough = sphere([0.0, 1.0, 0.8], "#e0a060", metallic=1.0, roughness=0.35)
    glass = sphere(
        [1.9, 0.0, 0.8],
        "#eaf6ff",
        metallic=0.0,
        roughness=0.04,
        transmission=1.0,
        ior=1.5,
    )
    mover = sphere([-0.4, -1.4, 0.8], "#cc4455", metallic=0.0, roughness=0.5)

    group = PBRGroup(
        floor,
        wall,
        mirror,
        rough,
        glass,
        mover,
        default_material=PBRMaterial(metallic=0.0, roughness=0.7),
        ray_tracing="on",
    )
    group.set_pbr(rt_shadows=True, rt_ao=True, rt_reflections=True)
    camera.frame.set_height(5.0)
    camera.frame.increment_phi(np.deg2rad(65))
    return camera, group, mover


def time_frames(camera, group, mover, moving: bool) -> dict:
    samples: dict[str, list[float]] = {}
    for index in range(WARMUP + REPEATS):
        if moving:
            mover.shift([0.02 if index % 2 else -0.02, 0.0, 0.0])
        start = time.perf_counter()
        camera.capture(group)
        captured = time.perf_counter()
        gpu = camera.renderer.gpu_timings()  # waits for the GPU
        finished = time.perf_counter()
        camera.get_frame_bytes()
        read = time.perf_counter()
        if index < WARMUP:
            continue
        frame = {"cpu_ms": (captured - start) * 1000.0}
        frame.update({f"gpu_{name}_ms": ms for name, ms in gpu.items()})
        if gpu:
            frame["gpu_total_ms"] = sum(gpu.values())
        frame["readback_ms"] = (read - finished) * 1000.0
        for name, value in frame.items():
            samples.setdefault(name, []).append(value)
    return {
        name: round(statistics.median(values), 3) for name, values in samples.items()
    }


def run() -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}
    results: dict = {"msaa": MSAA_SAMPLES, "configs": []}
    for resolution in RESOLUTIONS:
        for scale in RENDER_SCALES:
            camera, group, mover = make_scene(resolution, scale)
            if not camera.renderer.ray_tracing_supported:
                return {"skipped": "hardware ray queries not supported"}
            results["gpu_timing"] = camera.renderer.set_gpu_timing(True)
            for preview in (False, True):
                camera._is_interactive_preview = lambda preview=preview: preview
                for moving in (False, True):
                    entry = {
                        "resolution": f"{resolution[0]}x{resolution[1]}",
                        "render_scale": scale,
                        "mode": "preview" if preview else "recorded",
                        "moving": moving,
                    }
                    entry.update(time_frames(camera, group, mover, moving))
                    results["configs"].append(entry)
    return results


def capture_pixels(camera, group) -> np.ndarray:
    camera.capture(group)
    return np.asarray(camera.get_image(), dtype=np.float64)


def write_references(resolution=(1280, 720), seeds=64) -> None:
    out = BENCHMARKS / "reference"
    out.mkdir(exist_ok=True)

    def save(pixels, name):
        image = Image.fromarray(np.rint(pixels).astype(np.uint8), "RGBA")
        image.convert("RGB").save(out / name, optimize=True)

    camera, group, _ = make_scene(resolution)
    camera._is_interactive_preview = lambda: False
    save(capture_pixels(camera, group), "heavy_default.png")

    # Unfiltered maximum-sample frames, averaged over seeds.
    camera.add_post_processing_effect(RTDenoise(enabled=False))
    total = 0.0
    for seed in range(seeds):
        group.set_pbr(
            sample_seed=float(seed),
            rt_shadow_samples=32,
            rt_ao_samples=32,
            rt_reflection_samples=32,
        )
        total = total + capture_pixels(camera, group)
    save(total / seeds, "heavy_reference.png")


if __name__ == "__main__":
    if WRITE_REFERENCES:
        write_references()
    else:
        results = run()
        print_json("ray_tracing_heavy", results)
        if WRITE_BASELINE:
            payload = {"machine": machine_info(), "results": results}
            write_json(BENCHMARKS / "rt_baseline.json", payload)
