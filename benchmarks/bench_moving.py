"""What it costs to move a large mesh, or many, compared with leaving them alone.

The scenes are ``DamagedHelmet.glb`` (46356 vertices) and 40 spheres of 101x51 points,
each still and moving. ``capture`` draws them with ray tracing, with raster only and with
raster shadows. ``cpu_ms`` is ``Camera.capture``, without the time to move the mesh, and
the ``gpu_*`` values come from timestamp queries. ``step`` is the work of the scene for one
frame: a blend of ``.animate`` straight and along an arc, recording a state after each of
these, and a direct ``shift`` and ``rotate``.

``--write`` saves the results to ``moving_baseline.json``, where ``--label`` names the entry.
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time

from common import BENCHMARKS, ROOT, machine_info, measure, print_json, write_json

# phanimlib parses sys.argv on import, so take our own flags out first.
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    del sys.argv[1:]

from bench_pbr import MSAA_SAMPLES, RESOLUTION, make_camera, time_frames  # noqa: E402
import parity  # noqa: E402
from phanimlib.animation.animation import prepare_animation  # noqa: E402
from phanimlib.constants import OUT, PI, RIGHT, UP  # noqa: E402
from phanimlib.mobject.mobject import Group, PBRGroup, PBRMaterial  # noqa: E402
from phanimlib.mobject.three_dimensions import Sphere, Square3D  # noqa: E402
from phanimlib.mobject.types.three_d_model import GLTFModel  # noqa: E402
from phanimlib.scene.scene import Scene, SceneState  # noqa: E402

BASELINE = BENCHMARKS / "moving_baseline.json"
HELMET = ROOT / "tests" / "assets" / "DamagedHelmet.glb"
# The ray tracing of the group, and whether there are raster shadows
MODES = {
    "ray_traced": ("on", False),
    "raster": ("off", False),
    "raster_shadows": ("off", True),
}


def make_helmet():
    return GLTFModel(str(HELMET), height=2.5).move_to([0, 0, 1.4])


def make_spheres():
    return Group(*(
        Sphere(radius=0.25, resolution=(101, 51), color="#cc4455").move_to(
            [(index % 8 - 3.5) * 0.7, (index // 8 - 2) * 0.7, 0.5]
        )
        for index in range(40)
    ))


def run_capture(make_mover) -> dict:
    results = {}
    for name, (ray_tracing, shadows) in MODES.items():
        for moving in (False, True):
            key = f"{name}_{'moving' if moving else 'still'}"
            camera = make_camera()
            if ray_tracing == "on" and not camera.renderer.ray_tracing_supported:
                results[key] = {"skipped": "hardware ray queries not supported"}
                continue
            if shadows:
                camera.enable_shadows(resolution=2048)
            mover = make_mover()
            floor = Square3D(side_length=20, resolution=(5, 5), color="#8c8c8c")
            group = PBRGroup(
                floor, mover,
                default_material=PBRMaterial(metallic=0.0, roughness=0.5),
                ray_tracing=ray_tracing,
            )
            results[key] = time_frames(camera, group, mover if moving else None)
    return results


def run_step(make_mover) -> dict:
    results = {}
    for name, change in (
        ("straight", lambda mob: mob.animate.shift(RIGHT + UP)),
        ("arc", lambda mob: mob.animate.rotate(PI / 2, axis=OUT)),
    ):
        scene = Scene(file_writer_config={"write_to_movie": False, "quiet": True})
        mover = make_mover()
        scene.add(mover)
        animation = prepare_animation(change(mover))
        animation.begin()
        states = [SceneState(scene)]
        blends, records = [], []
        for index in range(1, 50):
            start = time.perf_counter()
            animation.interpolate(index / 100)
            blended = time.perf_counter()
            states.append(SceneState(scene))
            blends.append((blended - start) * 1000.0)
            records.append((time.perf_counter() - blended) * 1000.0)
        results[f"{name}_ms"] = round(statistics.median(blends[5:]), 4)
        results[f"{name}_record_ms"] = round(statistics.median(records[5:]), 4)
    mover = make_mover()
    results["shift_ms"] = measure(lambda: mover.shift(0.01 * RIGHT), repeats=40, warmup=5)
    results["rotate_ms"] = measure(lambda: mover.rotate(0.01, axis=UP), repeats=40, warmup=5)
    return results


def run() -> dict:
    has_gpu = parity.gpu_available()
    results: dict = {"resolution": f"{RESOLUTION[0]}x{RESOLUTION[1]}", "msaa": MSAA_SAMPLES}
    for name, make_mover in (("helmet", make_helmet), ("spheres", make_spheres)):
        if name == "helmet" and not HELMET.exists():
            results[name] = {"skipped": f"{HELMET.name} is not there"}
            continue
        results[name] = {
            "step": run_step(make_mover),
            "capture": (
                run_capture(make_mover) if has_gpu else {"skipped": "no GPU adapter available"}
            ),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="save to moving_baseline.json")
    parser.add_argument("--label", default="baseline", help="name of the saved entry")
    args = parser.parse_args(ARGUMENTS)
    results = run()
    print_json("moving", results)
    if args.write:
        payload = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
        payload[args.label] = {
            "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "machine": machine_info(),
            "results": results,
        }
        write_json(BASELINE, payload)


if __name__ == "__main__":
    main()
