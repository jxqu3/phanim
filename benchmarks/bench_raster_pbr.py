"""What a PBR frame without ray tracing costs, and how far it is from the right picture.

Every scene is timed at 1080p, still and with one object moving, as GPU milliseconds per
section, and compared at a small size with a reference in ``reference/raster/``. The
settings are ``plain`` and the qualities of ``Camera.set_pbr_quality``. ``without_gi`` is
medium without light that bounces. In those of ``BOUNDED_SETTINGS`` it only bounces in the
scene's volume, and they are only measured if they are named after ``--write``. ``wall`` and
``turned_wall`` show how much of it leaks into a dark room.

``street`` times ``CyberpunkStreet`` at fixed moments, on the GPU and the CPU. ``lamp`` compares
the light of a glowing sphere on a floor with the exact one, for several sizes in voxels.

The references do not depend on the raster code. Shadows, mirrors, glass and the helmet
come from the ray tracer, averaged over many seeds. Bounced light and reflections of the
sky, which it does not have, come from ``path_tracer.py``.

``--reference [scene ...]`` renders the references (needs ray tracing, takes minutes).
``--write [setting ...]`` saves the results for this GPU and tier to
``raster_pbr_baseline.json``, and ``--pictures`` the frames next to the references.
``PHANIM_GPU_TIER`` and ``PHANIM_GPU_ADAPTER`` choose the device, see ``crates/phanim-render/src/device.rs``.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# phanimlib parses sys.argv on import, so take our own flags out first.
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if ARGUMENTS:
    del sys.argv[1:]

from common import BENCHMARKS, machine_info, print_json, write_json

import numpy as np
from PIL import Image

import path_tracer as pt
from bench_rt_heavy import (  # also puts the tests folder on the path
    aces_pixels,
    linear_pixels,
    quality,
)
import parity
from phanimlib.camera.camera import Camera
from phanimlib.mobject.mobject import Group, PBRGroup, PBRMaterial
from phanimlib.mobject.three_dimensions import Sphere, Square3D, TriangularPrism
from phanimlib.mobject.types.image_mobject import Skybox
from phanimlib.mobject.types.three_d_model import GLTFModel
from phanimlib.renderer.pbr_quality import PBR_QUALITIES, place_voxels
from phanimlib.renderer.lighting import Light
from phanimlib.renderer.postprocess import RTDenoise
from phanimlib.utils.color import _written_to_linear, color_to_rgb

REFERENCES = BENCHMARKS / "reference" / "raster"
BASELINE = BENCHMARKS / "raster_pbr_baseline.json"
TIMED_SIZE = (1920, 1080)
COMPARED_SIZE = (640, 360)
MSAA_SAMPLES = 4  # the Scene default
WARMUP, REPEATS = 5, 15
PATHS_PER_PIXEL = 1024
RAY_TRACED_SEEDS = 64
DARK = Light([0, 0, 5], intensity=0.0)
STREET_TIMES = (0.5, 7.0)
LAMP_RADII = (0.5, 0.9, 1.8, 3.8, 6.8)  # in voxels of 128 to a side
LAMP_PLACES = ((0.0, 0.0, 0.0), (0.5, 0.25, 0.5), (0.25, 0.7, 0.8))  # within a voxel
LAMP_VOLUME = 8.5


@dataclass
class SceneParts:
    camera: Camera
    mobjects: list
    mover: object
    # What the light is multiplied by before the tone curve, for the comparison
    exposure: float = 1.0
    # For the path tracer, None if the reference is ray traced
    world: pt.World | None = None
    # Which ray-traced effects belong to the reference
    ray_traced: dict = field(default_factory=dict)
    group: PBRGroup | None = None
    # Where light bounces in the settings with voxels: a center and a size
    volume: tuple = ((0, 0, 0), 10.0)


def linear(color) -> tuple:
    return tuple(_written_to_linear(color_to_rgb(color)))


class Builder:
    """Makes shapes for the engine and for the path tracer from one description."""

    def __init__(self):
        self.mobs, self.shapes = [], []

    def _add(self, mob, shape, color, roughness, metallic, glow, strength):
        mob.set_color(color)
        mob.set_pbr_material(PBRMaterial(
            base_color=color, metallic=metallic, roughness=roughness, specular=0.0,
            emission=glow, emission_strength=strength if glow else 0.0,
        ))
        emission = np.multiply(linear(glow), strength) if glow else np.zeros(3)
        shape.look = pt.Look(
            linear(color), roughness if metallic else None, tuple(emission)
        )
        self.mobs.append(mob)
        self.shapes.append(shape)
        return mob

    def quad(self, center, u, v, color, roughness=1.0, metallic=0.0, glow=None, strength=1.0):
        center, u, v = (np.asarray(value, dtype=float) for value in (center, u, v))
        mob = Square3D(resolution=(2, 2))
        places = mob.get_points()
        mob.set_points(center + places[:, :1] * u + places[:, 1:2] * v)
        return self._add(
            mob, pt.Quad(center, u, v, None), color, roughness, metallic, glow, strength
        )

    def ball(self, center, radius, color, roughness=1.0, metallic=0.0, glow=None, strength=1.0):
        mob = Sphere(radius=radius, resolution=(64, 32)).move_to(center)
        shape = pt.Ball(np.asarray(center, dtype=float), radius, None)
        return self._add(mob, shape, color, roughness, metallic, glow, strength)

    def box(self, center, half_sizes, turn, color):
        """A box standing upright, turned by an angle in degrees."""
        cosine, sine = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
        axes = np.diag(half_sizes) @ [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]
        faces = [
            self.quad(center + side * axes[i], axes[i - 2], axes[i - 1], color)
            for i in range(3) for side in (-1, 1)
        ]
        return faces

    def room(self, size, height, left, right, other="#d0d0d0"):
        """A room without a front wall, standing on z = 0 around the origin."""
        half, middle = size / 2, height / 2
        x, y, z = np.diag([half, half, middle])
        up = np.array([0, 0, middle])
        self.quad([0, 0, 0], x, y, other)
        self.quad([0, 0, height], x, y, other)
        self.quad(up + y, x, z, other)
        self.quad(up - x, y, z, left)
        self.quad(up + x, y, z, right)


def make_camera(size, height, center, phi, theta=0.0, **lighting) -> Camera:
    camera = Camera(resolution=size, samples=MSAA_SAMPLES)
    camera.set_lighting(**{"key": DARK, "fill": DARK, "rim": DARK, **lighting})
    camera.frame.set_height(height)
    camera.frame.reorient(theta, phi)
    camera.frame.move_to(center)
    camera.enable_shadows(resolution=2048, softness=1.0)
    return camera


def cornell(size) -> SceneParts:
    """Light which bounces off colored walls. The lamp is a point under the ceiling."""
    key = Light([0, -0.4, 3.6], intensity=2.2, shadow_target=[0, 0, 0], shadow_angle=75)
    camera = make_camera(size, 4.6, [0, 0, 2], 90, key=key, ambient_intensity=0.0)
    make = Builder()
    make.room(4, 4, "#c03028", "#38a040")
    make.box([-0.75, 0.6, 1.2], [0.55, 0.55, 1.2], 18, "#d0d0d0")
    mover = make.ball([0.8, -0.4, 0.6], 0.6, "#d0d0d0")
    world = pt.World(
        make.shapes, [(key.position, _written_to_linear(key.color) * key.intensity)]
    )
    return SceneParts(camera, make.mobs, mover, 0.8, world, volume=((0, 0, 2), 4.25))


def lamps(size) -> SceneParts:
    """A room with no light but that of glowing spheres."""
    camera = make_camera(size, 4.6, [0, 0, 1.5], 80, ambient_intensity=0.0)
    make = Builder()
    make.room(6, 3, "#b8b8b8", "#b8b8b8", "#b8b8b8")
    make.box([1.2, 0.9, 0.5], [0.5, 0.5, 0.5], 30, "#c8c8c8")
    make.ball([-0.4, 0.8, 0.5], 0.5, "#c8c8c8")
    make.ball([-1.9, 1.2, 0.35], 0.35, "#000000", glow="#ffb060", strength=8.0)
    make.ball([1.9, -0.6, 0.12], 0.12, "#000000", glow="#60a0ff", strength=40.0)
    mover = make.ball([0.5, -0.5, 1.8], 0.12, "#000000", glow="#ff60a0", strength=30.0)
    return SceneParts(
        camera, make.mobs, mover, 2.0, pt.World(make.shapes), volume=((0, 0, 1.5), 6.25)
    )


def lamps_once(size) -> SceneParts:
    """The same with a reference of only the light that comes from the lamps directly. That is
    all there is with one bounce, which no longer has to look like all of them."""
    scene = lamps(size)
    scene.world.bounces = 1
    return scene


def sky_picture() -> np.ndarray:
    """A panorama with a sun, clouds, hills and a tiled ground, as written colors."""
    height, width = 512, 1024
    rows, columns = np.mgrid[0:height, 0:width]
    around = (columns + 0.5) / width * 2 * np.pi - np.pi
    above = (0.5 - (rows + 0.5) / height) * np.pi
    up = np.clip(np.sin(above), 0, 1)[..., None]
    sky = (1 - up) * [0.72, 0.80, 0.90] + up * [0.14, 0.28, 0.62]
    clouds = sum(
        np.sin(k * around + 2.1 * k) * np.sin(1.7 * k * above + k) / k for k in (3, 5, 8, 13)
    )
    sky = sky + (np.clip(1.5 * clouds, 0, 1) * 0.35)[..., None] * (1 - sky)
    sun = np.sin(above) * np.sin(0.7) + np.cos(above) * np.cos(0.7) * np.cos(around + 1.9)
    sky = np.where((sun > np.cos(0.12))[..., None], 1.0, sky)
    hills = 0.08 + 0.05 * np.sin(3 * around) + 0.03 * np.sin(11 * around + 1)
    sky = np.where((above < hills)[..., None], [0.16, 0.25, 0.14], sky)
    away = 1 / np.tan(np.clip(-above, 1e-3, None))
    tiles = np.floor(away * np.cos(around)) + np.floor(away * np.sin(around))
    ground = np.where((tiles % 2 == 0)[..., None], [0.62, 0.50, 0.38], [0.28, 0.20, 0.16])
    picture = np.where((above < 0)[..., None], ground, sky)
    return np.rint(255 * np.clip(picture, 0, 1)).astype(np.uint8)


def metals(size) -> SceneParts:
    """Metals of growing roughness under a detailed sky, with nothing else to light them."""
    picture = sky_picture()
    path = Path(tempfile.gettempdir()) / "phanim_bench_sky.png"
    Image.fromarray(picture).save(path)
    camera = make_camera(size, 5.6, [0.7, 0, 0], 80, 15)
    make = Builder()
    for index, roughness in enumerate((0.05, 0.2, 0.4, 0.6, 0.8, 1.0)):
        place = [-2.0 + 2.0 * (index % 3), 0, 1.0 - 2.0 * (index // 3)]
        color = "#f0c060" if index % 2 else "#e8e8e8"
        mover = make.ball(place, 0.85, color, roughness, 1.0)
    make.ball([3.9, 0, 0], 0.85, "#c0c0c0")
    shown = picture / 255
    light = np.where(shown <= 0.04045, shown / 12.92, ((shown + 0.055) / 1.055) ** 2.4)
    world = pt.World(make.shapes, sky=light)
    return SceneParts(camera, [Skybox(str(path)), *make.mobs], mover, 1.0, world)


def shadows(size) -> SceneParts:
    """Three lights with a size, whose shadows widen with distance."""
    look = dict(shadow_angle=35, shadow_target=[0, 0, 0])
    camera = make_camera(
        size, 5.0, [0, 0, 0.6], 60, ambient_intensity=0.1,
        key=Light([-4, -3, 7], intensity=1.6, radius=0.5, **look),
        fill=Light([5, -2, 5], color="#80a8ff", intensity=0.9, radius=0.3, **look),
        rim=Light([1, 5, 6], color="#ffb080", intensity=0.9, radius=0.8, **look),
    )
    make = Builder()
    make.quad([0, 0, 0], [8, 0, 0], [0, 8, 0], "#d8d8d8")
    make.box([-1.8, 0.6, 1.0], [0.12, 0.12, 1.0], 20, "#d0a060")
    make.box([1.9, 0.5, 0.35], [0.7, 0.35, 0.35], -25, "#60a0c0")
    mover = make.ball([0.2, -0.3, 1.1], 0.5, "#c05050")
    return SceneParts(camera, make.mobs, mover, ray_traced=dict(rt_shadows=True))


def mirrors(size) -> SceneParts:
    """Polished floor and mirror spheres in a room without a sky."""
    camera = make_camera(
        size, 4.6, [0, 0, 1.3], 76, ambient_intensity=0.25,
        key=Light([-1, -2.5, 3.8], intensity=1.8, shadow_angle=70, shadow_target=[0, 1, 0]),
    )
    make = Builder()
    make.room(8, 4, "#b04838", "#3868b0")
    # In front of the camera's side, so that mirrors facing it see something
    make.quad([0, -9, 2], [6, 0, 0], [0, 0, 4], "#806040")
    make.mobs[0].set_pbr_material(
        PBRMaterial(base_color="#707070", metallic=0.9, roughness=0.05)
    )
    make.box([-2.2, 1.6, 0.9], [0.4, 0.4, 0.9], 35, "#e0c040")
    make.ball([1.9, 1.3, 0.7], 0.7, "#f0d0a0", 0.25, 1.0)
    make.ball([0.1, -0.6, 0.35], 0.35, "#50b060")
    mover = make.ball([-0.4, 1.0, 0.8], 0.8, "#f0f0f0", 0.02, 1.0)
    return SceneParts(
        camera, make.mobs, mover, ray_traced=dict(rt_shadows=True, rt_reflections=True)
    )


def glass(size) -> SceneParts:
    """A glass sphere, a prism and two panes in front of a pattern."""
    camera = make_camera(
        size, 5.0, [0, 0, 1.2], 72, ambient_intensity=0.35,
        key=Light([-3, -4, 6], intensity=1.6, shadow_angle=50),
    )
    make = Builder()
    # Not a floor with a style, which rays that go through glass do not show
    for index in range(96):
        row, column = divmod(index, 12)
        make.quad(
            [column - 5.5, row - 3.5, 0], [0.5, 0, 0], [0, 0.5, 0],
            "#585858" if (row + column) % 2 else "#303030", 0.8,
        )
    colors = ("#c04840", "#e0c050", "#4080c0", "#50a060")
    for index in range(24):
        row, column = divmod(index, 8)
        make.quad(
            [-5.25 + 1.5 * column, 3, 0.75 + 1.5 * row], [0.75, 0, 0], [0, 0, 0.75],
            colors[(row + 2 * column) % 4] if (row + column) % 2 else "#e8e8e8",
        )

    def clear(ior, **settings):
        return PBRMaterial(
            metallic=0.0, roughness=0.03, transmission=1.0, ior=ior,
            base_color="#f4fbff", **settings,
        )

    ball = Sphere(radius=0.8, resolution=(64, 32)).move_to([-1.8, 0.3, 0.85])
    ball.set_pbr_material(clear(1.5))
    prism = TriangularPrism(width=1.3, height=1.8, depth=1.2).move_to([0.2, 0.5, 0.95])
    prism.set_pbr_material(clear(1.5))
    panes = []
    for index in range(2):
        pane = Square3D(side_length=1.8, resolution=(2, 2))
        pane.rotate(np.pi / 2, axis=np.array([1.0, 0, 0]))
        pane.move_to([2.1 + 0.4 * index, 0.3 + 0.6 * index, 1.0])
        panes.append(pane.set_pbr_material(clear(1.5)))
    return SceneParts(
        camera, [*make.mobs, ball, prism, *panes], ball,
        ray_traced=dict(rt_shadows=True, rt_reflections=True),
    )


def helmet(size) -> SceneParts | None:
    """A detailed model on a floor, in ambient light and one lamp."""
    path = Path(parity.__file__).parent / "assets" / "DamagedHelmet.glb"
    if not path.exists():
        return None
    camera = make_camera(
        size, 3.4, [0, 0, 0.9], 70, ambient_intensity=0.45,
        key=Light([-4, -3, 6], intensity=1.6, radius=0.3, shadow_angle=30),
    )
    make = Builder()
    make.quad([0, 0, -0.1], [7, 0, 0], [0, 7, 0], "#a0a0a0")
    model = GLTFModel(str(path)).rotate(0.6).move_to([0, 0, 0.9])
    return SceneParts(
        camera, [*make.mobs, model], model,
        ray_traced=dict(rt_shadows=True, rt_ao=True, rt_reflections=True),
    )


def wall(size, turn=0.0) -> SceneParts:
    """Two rooms with a wall without thickness between them, and a lamp in only one.
    Whatever light is in the other has leaked."""
    cosine, sine = np.cos(np.deg2rad(turn)), np.sin(np.deg2rad(turn))
    x, y, z = np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]) * 1.5
    lamp = Light(-x + 1.7 * z, intensity=2.2, shadow_target=[0, 0, 0], shadow_angle=75)
    camera = make_camera(size, 3.6, z, 90, turn, key=lamp, ambient_intensity=0.0)
    make = Builder()
    for room in (-x, x):
        make.quad(room, x, y, "#d0d0d0")
        make.quad(room + 2 * z, x, y, "#d0d0d0")
        make.quad(room + y + z, x, z, "#d0d0d0")
        make.quad(2 * room + z, y, z, "#d0d0d0")
    make.quad(z, y, z, "#d0d0d0")
    mover = make.ball(-0.6 * x + 0.3 * z, 0.45, "#d0d0d0")
    make.ball(0.6 * x + 0.3 * z, 0.45, "#d0d0d0")
    world = pt.World(
        make.shapes, [(lamp.position, _written_to_linear(lamp.color) * lamp.intensity)]
    )
    volume = ((0, 0, 1.5), 6.25 if turn == 0 else 7.0)
    return SceneParts(camera, make.mobs, mover, 1.0, world, volume=volume)


def turned_wall(size) -> SceneParts:
    return wall(size, 30.0)


SCENES: dict[str, Callable] = {
    "cornell": cornell,
    "lamps": lamps,
    "lamps_once": lamps_once,
    "metals": metals,
    "shadows": shadows,
    "mirrors": mirrors,
    "glass": glass,
    "helmet": helmet,
    "wall": wall,
    "turned_wall": turned_wall,
}


def bounded(quality) -> Callable:
    def turn_on(camera, volume):
        camera.set_pbr_quality(quality, gi_bounds=volume)
    return turn_on


# Those where light bounces only in the scene's volume
BOUNDED_SETTINGS: dict[str, Callable] = {
    f"{quality}_bounded": bounded(quality) for quality in ("low", "medium", "high")
}
# What each setting does to the camera
SETTINGS: dict[str, Callable] = {
    "plain": lambda camera: None,
    "low": lambda camera: camera.set_pbr_quality("low"),
    "medium": lambda camera: camera.set_pbr_quality("medium"),
    "high": lambda camera: camera.set_pbr_quality("high"),
    "without_gi": lambda camera: camera.set_pbr_quality("medium", gi=False),
}


def build(name, size, ray_traced=False, setting="plain"):
    """The scene and all of it as one mobject to draw, or None if a file is missing."""
    scene = SCENES[name](size)
    if scene is None:
        return None, None
    sky = [mob for mob in scene.mobjects if isinstance(mob, Skybox)]
    scene.group = PBRGroup(
        *(mob for mob in scene.mobjects if mob not in sky),
        ray_tracing="on" if ray_traced else "off",
    )
    if ray_traced:
        scene.group.set_pbr(**scene.ray_traced)
    if setting in BOUNDED_SETTINGS:
        BOUNDED_SETTINGS[setting](scene.camera, scene.volume)
    else:
        SETTINGS[setting](scene.camera)
    return scene, Group(*sky, scene.group)


def shown(light, exposure) -> np.ndarray:
    return aces_pixels(np.asarray(light) * exposure)


def rms(first, second) -> float:
    return float(np.sqrt(((first - second) ** 2).mean()))


def make_reference(name) -> dict | None:
    scene, drawn = build(name, COMPARED_SIZE, ray_traced=False)
    if scene is None:
        return None
    if scene.world is not None:
        scene.camera.capture(drawn)  # which sets the uniforms
        uniforms = scene.camera.gpu.frame_uniforms
        view = pt.View.from_uniforms(uniforms["view"], uniforms["frame_rescale_factors"])
        halves = pt.render(scene.world, view, COMPARED_SIZE, PATHS_PER_PIXEL)
    else:
        scene, drawn = build(name, COMPARED_SIZE, ray_traced=True)
        if not scene.camera.renderer.ray_tracing_supported:
            raise SystemExit("references need a GPU with ray tracing")
        scene.camera.add_post_processing_effect(RTDenoise(enabled=False))
        halves = [0.0, 0.0]
        for seed in range(RAY_TRACED_SEEDS):
            scene.group.set_pbr(
                sample_seed=float(seed), rt_shadow_samples=32, rt_ao_samples=32,
                rt_reflection_samples=32,
            )
            light = linear_pixels(scene.camera, drawn)
            halves[seed % 2] = halves[seed % 2] + 2 * light / RAY_TRACED_SEEDS
    save(shown((halves[0] + halves[1]) / 2, scene.exposure), f"{name}.png")
    noise = rms(*(shown(half, scene.exposure) for half in halves)) / 2
    return {"reference_noise": round(noise, 2)}


def save(pixels, name) -> None:
    REFERENCES.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.rint(pixels).astype(np.uint8), "RGB")
    image.save(REFERENCES / name, optimize=True)


def error(name, setting, picture_name=None) -> dict | None:
    path = REFERENCES / f"{name}.png"
    if not path.exists():
        return None
    scene, drawn = build(name, COMPARED_SIZE, setting=setting)
    pixels = shown(linear_pixels(scene.camera, drawn), scene.exposure)
    if picture_name:
        save(pixels, picture_name)
    reference = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    return quality(pixels, reference, np.ones(reference.shape[:2], dtype=bool))


def leak(name, setting) -> float:
    """How much light bounces into the dark room of `wall`, as a share of what bounces in the
    lit one next to it."""
    lights = []
    for one in (setting, "without_gi"):
        scene, drawn = build(name, COMPARED_SIZE, setting=one)
        lights.append(linear_pixels(scene.camera, drawn))
    bounced, middle = lights[0] - lights[1], COMPARED_SIZE[0] // 2
    # Without the edge of the wall itself, which stands in the middle
    lit, dark = bounced[:, middle - 260:middle - 10], bounced[:, middle + 10:middle + 260]
    return round(float(dark.mean() / lit.mean()), 4)


def timings(name, setting) -> dict:
    scene, drawn = build(name, TIMED_SIZE, setting=setting)
    renderer = scene.camera.renderer
    if not renderer.set_gpu_timing(True):
        return {"skipped": "the GPU cannot time its work"}
    results = {}
    for moving in (False, True):
        sections: dict[str, list[float]] = {}
        for index in range(WARMUP + REPEATS):
            if moving:
                scene.mover.shift([0.02 if index % 2 else -0.02, 0.0, 0.0])
            scene.camera.capture(drawn)
            measured = renderer.gpu_timings()
            measured["total"] = sum(measured.values())
            if index >= WARMUP:
                for section, ms in measured.items():
                    sections.setdefault(section, []).append(ms)
        results["moving" if moving else "still"] = {
            section: round(statistics.median(values), 3)
            for section, values in sections.items()
        }
    return results


def street(setting) -> dict:
    """The milliseconds of `CyberpunkStreet` around fixed moments, while everything moves.
    ``cpu`` is all that Python and the engine do for a frame, without waiting for the GPU."""
    from example_scenes import CyberpunkStreet
    from phanimlib.scene.scene import EndScene

    results = {}

    class Timed(CyberpunkStreet):
        def setup(self):
            super().setup()
            self.frame_start = 0.0
            SETTINGS[setting](self.camera)
            self.camera.renderer.set_gpu_timing(True)

        def draw_frame(self, *args, **kwargs):
            frame = round(self.time * self.camera.fps)
            for moment in STREET_TIMES:
                index = frame - round(moment * self.camera.fps)
                if not 0 <= index < WARMUP + REPEATS:
                    continue
                self._capture_frame()
                cpu = (time.perf_counter() - self.frame_start) * 1000
                measured = self.camera.renderer.gpu_timings()
                measured["total"] = sum(measured.values())
                measured["cpu"] = cpu
                if index >= WARMUP:
                    sections = results.setdefault(f"{moment} s", {})
                    for section, ms in measured.items():
                        sections.setdefault(section, []).append(ms)
                if moment == STREET_TIMES[-1] and index == WARMUP + REPEATS - 1:
                    raise EndScene()
            self.frame_start = time.perf_counter()

    scene = Timed(
        camera_config={"resolution": TIMED_SIZE, "fps": 60},
        file_writer_config={"write_to_movie": False, "quiet": True},
        record_timeline=False,
    )
    scene.setup()
    try:
        scene.construct()
    except EndScene:
        pass
    finally:
        scene.camera.renderer.set_gpu_timing(False)
    return {
        moment: {
            section: round(statistics.median(values), 3) for section, values in sections.items()
        }
        for moment, sections in results.items()
    }


def lamp(setting) -> dict:
    """The light of a glowing sphere on a floor as a share of the exact one, and how much this
    share varies from place to place, for each radius in voxels."""
    count = PBR_QUALITIES["medium"].voxels
    bounds = (0.0, 0.0, 0.0, LAMP_VOLUME)
    voxel = place_voxels((0, 0, 0), 1.0, 1, count, bounds).cubes[0].size / count
    size, width = 480, 3.0
    results = {}
    for radius_in_voxels in LAMP_RADII:
        radius, shares, spreads = radius_in_voxels * voxel, [], []
        for place in LAMP_PLACES:
            center = np.array([0.0, 0.0, 1.3]) + voxel * np.array(place)
            camera = Camera(resolution=(size, size), samples=1)
            camera.set_lighting(ambient_intensity=0.0, key=DARK, fill=DARK, rim=DARK)
            camera.frame.set_shape(width, width)
            camera.set_pbr_quality(setting, gi_bounds=((0, 0, 0), LAMP_VOLUME))
            make = Builder()
            # Black, so that nothing bounces twice
            make.quad([0, 0, 0], [4, 0, 0], [0, 4, 0], "#000000")
            make.ball(center, radius, "#000000", glow="#ffffff", strength=30.0)
            camera.capture(*make.mobs)
            found = camera.renderer.temporal_buffer("bounced")[..., 0].astype(float)
            count = len(found)
            across = ((np.arange(count) + 0.5) / count - 0.5) * width
            x, y = np.meshgrid(across, -across)
            distance = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + center[2] ** 2)
            exact = 30.0 * radius**2 * center[2] / distance**3
            # The camera is above the sphere, which hides the floor below it
            free = np.hypot(x - center[0], y - center[1]) > 1.8 * radius + 0.1
            share = found[free] / exact[free]
            shares.append(share.mean())
            spreads.append(share.std() / share.mean())
        results[str(radius_in_voxels)] = {
            "share": [round(float(value), 3) for value in shares],
            "spread": [round(float(value), 3) for value in spreads],
        }
    return results


def run(settings=tuple(SETTINGS), pictures=False) -> dict:
    if not parity.gpu_available():
        return {"skipped": "no GPU adapter available"}
    results: dict = {}
    with parity.shared_renderer():
        for name in SCENES:
            scene, _ = build(name, COMPARED_SIZE)
            if scene is None:
                results[name] = {"skipped": "tests/assets/DamagedHelmet.glb is missing"}
                continue
            results["gpu"] = scene.camera.renderer.adapter_name
            results[name] = {
                setting: {
                    "error": error(
                        name, setting, f"{name}_{setting}.png" if pictures else None
                    ),
                    "gpu_ms": timings(name, setting),
                }
                for setting in settings
            }
            if name in ("wall", "turned_wall"):
                for setting in set(settings) - {"plain", "without_gi"}:
                    results[name][setting]["leak"] = leak(name, setting)
        plain = [setting for setting in settings if setting in SETTINGS]
        if (Path(parity.__file__).parent / "assets" / "DamagedHelmet.glb").exists():
            results["street"] = {
                setting: {"ms": street(setting)} for setting in plain if setting != "plain"
            }
        results["lamp"] = {
            setting: lamp(setting) for setting in plain if setting in PBR_QUALITIES
        }
    results["tier"] = os.environ.get("PHANIM_GPU_TIER") or "full"
    return results


def main() -> None:
    if ARGUMENTS and ARGUMENTS[0] == "--reference":
        names = ARGUMENTS[1:] or list(SCENES)
        with parity.shared_renderer():
            print_json("raster_pbr", {name: make_reference(name) for name in names})
        return
    pictures = ARGUMENTS == ["--pictures"]
    write = ARGUMENTS[:1] == ["--write"]
    known = {*SETTINGS, *BOUNDED_SETTINGS}
    if ARGUMENTS and not pictures and not (write and set(ARGUMENTS[1:]) <= known):
        raise SystemExit(__doc__)
    results = run(ARGUMENTS[1:] if write and ARGUMENTS[1:] else tuple(SETTINGS), pictures)
    print_json("raster_pbr", results)
    if write and "skipped" not in results:
        saved = json.loads(BASELINE.read_text("utf-8")) if BASELINE.exists() else {}
        saved["machine"] = machine_info()
        device = f"{results['gpu']}, {results['tier']}"
        entry = saved.setdefault("results", {}).setdefault(device, {})
        for name, result in results.items():
            if isinstance(result, dict):
                # Keeps a setting which was not measured this time
                entry.setdefault(name, {}).update(result)
            else:
                entry[name] = result
        write_json(BASELINE, saved)


if __name__ == "__main__":
    main()
