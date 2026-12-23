"""Ray-traced PBR frame cost, recorded and live-preview.

The scene puts a mirror, a glass sphere and a stack of glass panes in front of
a striped backdrop, so the RT path travels through multiple transmissive
interfaces. `recorded_frame_ms` measures the full bounce budget and
`preview_frame_ms` the capped interactive-preview path.
"""

from __future__ import annotations

import sys

from common import ROOT, measure, print_json

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TESTS = ROOT / "tests"
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

import numpy as np  # noqa: E402
import parity  # noqa: E402
from phanimlib.camera.camera import Camera  # noqa: E402
from phanimlib.constants import BLUE, WHITE  # noqa: E402
from phanimlib.mobject.mobject import PBRGroup, PBRMaterial  # noqa: E402
from phanimlib.mobject.three_dimensions import (  # noqa: E402
    Sphere,
    Square3D,
    TriangularPrism,
)
from phanimlib.renderer.lighting import Light  # noqa: E402


def make_scene(resolution=(640, 360)):
    camera = Camera(resolution=resolution, samples=1)
    camera.set_lighting(
        ambient_intensity=0.18,
        key=Light([-4, -3, 8], color=WHITE, intensity=1.3, radius=0.3),
        fill=Light([4, -2, 5], color=BLUE, intensity=0.35, radius=0.3),
        rim=Light([0, 4, 6], color=WHITE, intensity=0.35, radius=0.3),
    )
    floor = Square3D(side_length=10, resolution=(5, 5), color="#8c8c8c")
    wall = Square3D(side_length=10, resolution=(4, 4), color="#5577bb")
    wall.rotate(np.pi / 2, axis=np.array([1.0, 0.0, 0.0]))
    wall.move_to([0.0, 3.0, 2.0])

    mirror = Sphere(radius=0.9, resolution=(32, 20), color="#fff7e8")
    mirror.move_to([-1.4, 0.0, 1.0])
    mirror.set_pbr_material(
        PBRMaterial(metallic=1.0, roughness=0.02, base_color="#fff7e8")
    )

    glass = Sphere(radius=0.9, resolution=(32, 20), color="#eaf6ff")
    glass.move_to([1.2, 0.0, 1.0])
    glass.set_pbr_material(
        PBRMaterial(
            metallic=0.0,
            roughness=0.04,
            transmission=1.0,
            ior=1.5,
            base_color="#eaf6ff",
        )
    )

    prism = TriangularPrism(width=1.0, height=1.2, depth=1.0, color="#e8f4ff")
    prism.move_to([0.0, 1.6, 0.6])
    prism.set_pbr_material(
        PBRMaterial(
            metallic=0.0,
            roughness=0.04,
            transmission=1.0,
            ior=1.6,
            base_color="#e8f4ff",
        )
    )

    panes = []
    for index in range(3):
        pane = Square3D(side_length=2.2, resolution=(2, 2), color="#eaf6ff")
        pane.rotate(np.pi / 2, axis=np.array([1.0, 0.0, 0.0]))
        pane.move_to([-0.4, -2.2 - index * 0.35, 1.1])
        pane.set_pbr_material(
            PBRMaterial(
                metallic=0.0,
                roughness=0.04,
                transmission=1.0,
                ior=1.5,
                base_color="#eaf6ff",
            )
        )
        panes.append(pane)

    group = PBRGroup(
        floor,
        wall,
        mirror,
        glass,
        prism,
        *panes,
        default_material=PBRMaterial(metallic=0.0, roughness=0.7),
        ray_tracing="on",
    )
    group.set_pbr(
        rt_reflections=True,
        rt_shadows=False,
        rt_ao=False,
        sample_seed=0.0,
        rt_reflection_samples=1,
    )
    camera.frame.set_height(4.5)
    camera.capture(group)
    return camera, group


def run() -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}

    try:
        camera, group = make_scene()
        if not camera.renderer.ray_tracing_supported:
            return {"skipped": "hardware ray queries not supported"}
        results = {}
        for name, preview in (
            ("recorded_frame_ms", False),
            ("preview_frame_ms", True),
        ):
            camera._is_interactive_preview = lambda preview=preview: preview

            def frame():
                camera.capture(group)
                camera.get_frame_bytes()

            results[name] = measure(frame, repeats=6, warmup=2)
        return results
    except Exception as error:
        return {"skipped": f"renderer unavailable: {error}"}


if __name__ == "__main__":
    print_json("ray_tracing", run())
