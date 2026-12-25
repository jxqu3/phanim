"""PBR shading, raster shadows, acceleration structure builds and ray counts.

``shading`` draws one scene with the legacy lighting, with PBR and with PBR plus
the raster shadow map. ``acceleration`` draws one ``Sphere(resolution=(101, 101))``
still and moving, with ray tracing off and on, so the cost of building its
acceleration structures can be told apart from the cost of uploading a moved mesh.
``ray_count`` turns on one ray-traced effect at a time in the heavy ray-traced
scene and raises its sample count. ``emissive`` does the same with one lamp, and with
32 at the default count.

``cpu_ms`` is ``Camera.capture`` (prepare, encode and submit); the ``gpu_*`` values
come from timestamp queries and are missing where the device has none.
"""

from __future__ import annotations

import statistics
import sys
import time

from common import ROOT, print_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
import parity  # noqa: E402
from bench_rt_heavy import (  # noqa: E402
    make_emissive_scene,
    make_scene as make_heavy_scene,
)
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.constants import WHITE  # noqa: E402
from phanimlib.mobject.mobject import Group, PBRGroup, PBRMaterial  # noqa: E402
from phanimlib.mobject.three_dimensions import Sphere, Square3D  # noqa: E402
from phanimlib.renderer.lighting import Light  # noqa: E402

RESOLUTION = (1920, 1080)
MSAA_SAMPLES = 4  # the Scene default
WARMUP, REPEATS = 10, 20
SAMPLE_COUNTS = (1, 4, 8, 16, 32)
# What to switch on, and the setting that holds its sample count
RAY_EFFECTS = {
    "shadows": ("rt_shadows", "rt_shadow_samples"),
    "ao": ("rt_ao", "rt_ao_samples"),
    "reflections": ("rt_reflections", "rt_reflection_samples"),
}


def time_frames(camera, group, mover=None) -> dict:
    """Median times of a frame, moving ``mover`` before each one."""
    camera.renderer.set_gpu_timing(True)
    samples: dict[str, list[float]] = {}
    for index in range(WARMUP + REPEATS):
        if mover is not None:
            mover.shift([0.02 if index % 2 else -0.02, 0.0, 0.0])
        start = time.perf_counter()
        camera.capture(group)
        frame = {"cpu_ms": (time.perf_counter() - start) * 1000.0}
        gpu = camera.renderer.gpu_timings()  # waits for the GPU
        frame.update({f"gpu_{name}_ms": ms for name, ms in gpu.items()})
        if index >= WARMUP:
            for name, value in frame.items():
                samples.setdefault(name, []).append(value)
    return {
        name: round(statistics.median(values), 3) for name, values in samples.items()
    }


def make_camera():
    camera = Camera(resolution=RESOLUTION, samples=MSAA_SAMPLES)
    camera._is_interactive_preview = lambda: False
    camera.set_lighting(key=Light([-4, -3, 8], color=WHITE, intensity=1.3))
    camera.frame.set_height(5.0)
    camera.frame.increment_phi(np.deg2rad(50))
    return camera


def run_shading() -> dict:
    results = {}
    for name in ("legacy", "pbr", "pbr_raster_shadows"):
        camera = make_camera()
        floor = Square3D(side_length=20, resolution=(5, 5), color="#8c8c8c")
        balls = [
            Sphere(radius=0.7, resolution=(48, 24), color="#cc4455").move_to([x, 0, 0.7])
            for x in (-2.4, -0.8, 0.8, 2.4)
        ]
        scene = Group(floor, *balls)
        if name != "legacy":
            scene.set_pbr(metallic=0.0, roughness=0.5)
        if name == "pbr_raster_shadows":
            camera.enable_shadows(resolution=2048)
        results[name] = time_frames(camera, scene)
        if name == "pbr_raster_shadows":
            # A still scene reuses its shadow map; a moving caster redraws it
            results[f"{name}_moving"] = time_frames(camera, scene, balls[0])
    return results


def run_acceleration() -> dict:
    results: dict = {}
    for mode in ("off", "on"):
        for moving in (False, True):
            camera = make_camera()
            ball = Sphere(radius=1.0, resolution=(101, 101))
            group = PBRGroup(
                ball, default_material=PBRMaterial(roughness=0.5), ray_tracing=mode
            )
            entry = time_frames(camera, group, ball if moving else None)
            if mode == "on":
                info = camera.renderer.acceleration_info
                entry["triangles"] = info["triangles"]
                entry["builds"] = info["builds"]
            results[f"rt_{mode}_{'moving' if moving else 'still'}"] = entry
    return results


def run_ray_count() -> dict:
    results: dict = {}
    camera, group, _ = make_heavy_scene(RESOLUTION)
    camera._is_interactive_preview = lambda: False
    off = {flag: False for flag, _ in RAY_EFFECTS.values()}
    group.set_pbr(**off)
    results["no_sampled_rays"] = time_frames(camera, group)
    for name, (flag, count) in RAY_EFFECTS.items():
        for samples in SAMPLE_COUNTS:
            group.set_pbr(**{**off, flag: True, count: samples})
            results[f"{name}_{samples}"] = time_frames(camera, group)
    return results


def run_emissive() -> dict:
    results: dict = {}
    camera, room, _ = make_emissive_scene(1, RESOLUTION)
    for samples in (0, *SAMPLE_COUNTS):
        room.set_pbr(rt_emissive_samples=samples)
        results[f"one_lamp_{samples}"] = time_frames(camera, room)
    camera, room, _ = make_emissive_scene(32, RESOLUTION)
    results["many_lamps_16"] = time_frames(camera, room)
    return results


def run() -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}
    results = {
        "resolution": f"{RESOLUTION[0]}x{RESOLUTION[1]}",
        "msaa": MSAA_SAMPLES,
        "shading": run_shading(),
    }
    if not make_camera().renderer.ray_tracing_supported:
        skipped = {"skipped": "hardware ray queries not supported"}
        return {**results, "acceleration": skipped, "ray_count": skipped,
                "emissive": skipped}
    results["acceleration"] = run_acceleration()
    results["ray_count"] = run_ray_count()
    results["emissive"] = run_emissive()
    return results


if __name__ == "__main__":
    print_json("pbr", run())
