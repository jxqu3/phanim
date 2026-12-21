"""SSGI and SSAO frame cost, with the half-resolution GI path measured."""

from __future__ import annotations

import sys

from common import ROOT, measure, print_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import parity  # noqa: E402
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.constants import RED, WHITE  # noqa: E402
from phanimlib.mobject.three_dimensions import Sphere, Square3D  # noqa: E402
from phanimlib.renderer.lighting import Light  # noqa: E402
from phanimlib.renderer.postprocess import SSAO, SSGI  # noqa: E402


def make_scene(effect, resolution=(1920, 1080)):
    camera = Camera(resolution=resolution, samples=1)
    camera.frame.reorient(20, 65)
    camera.set_lighting(
        ambient_intensity=0.12,
        key=Light([-3, -2, 8], color=WHITE, intensity=1.2),
    )
    floor = Square3D(side_length=5.0, resolution=(4, 4), color=RED)
    floor.set_pbr(metallic=0.0, roughness=0.9)
    sphere = Sphere(radius=0.8, resolution=(28, 18)).set_color("#f2f2f2")
    sphere.move_to([0.0, 0.0, 0.8])
    sphere.set_pbr(metallic=0.0, roughness=0.7)
    camera.add_post_processing_effect(effect)
    return camera, floor, sphere


def run() -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}

    try:
        results = {}
        for name, effect in (
            (
                "ssgi_half_resolution_frame_ms",
                SSGI(
                    radius=1.0,
                    intensity=1.8,
                    sample_count=8,
                    half_resolution=True,
                    denoise_steps=2,
                ),
            ),
            (
                "ssgi_full_resolution_frame_ms",
                SSGI(
                    radius=1.0,
                    intensity=1.8,
                    sample_count=8,
                    half_resolution=False,
                    denoise_steps=2,
                ),
            ),
            (
                "ssao_half_resolution_frame_ms",
                SSAO(radius=1.0, intensity=0.8, sample_count=8, half_resolution=True),
            ),
        ):
            camera, floor, sphere = make_scene(effect)

            def frame():
                camera.capture(floor, sphere)
                camera.get_frame_bytes()

            results[name] = measure(frame, repeats=6, warmup=2)
        return results
    except Exception as error:
        return {"skipped": f"renderer unavailable: {error}"}


if __name__ == "__main__":
    print_json("ssgi", run())
