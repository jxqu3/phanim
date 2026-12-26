"""A small path tracer in NumPy, which makes the references for bounced light and for
reflections of the sky. The engine's own ray tracer has neither.

It knows quads and spheres, and two materials: matte ones, which reflect light evenly to
all sides, and metals, whose light bouncing more than once between microfacets is included.
Lights follow Phanim: a point light does not fade with distance, and lights a white surface
facing it with its intensity over pi. Matte surfaces have no highlights here, so scenes for
it should set ``specular=0``, and point lights are not seen in metals.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache, partial

import numpy as np

EPSILON = 1e-4
MAX_BOUNCES = 12
# Paths may end at random from here on, the dark ones first
ROULETTE_BOUNCE = 4
MIN_ALPHA = 1e-3
# Few enough for the arrays to stay in the processor's cache
RAYS_AT_ONCE = 16384
SAMPLES_PER_TASK = 8


@dataclass
class Look:
    """What a shape is made of. Colors are linear light."""

    color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Roughness as the engine has it, for a metal. None is matte.
    metal_roughness: float | None = None
    emission: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Quad:
    """The points center + a * u + b * v, with a and b from -1 to 1."""

    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    look: Look

    def hit(self, origins, directions):
        normal = np.cross(self.u, self.v)
        normal = normal / np.linalg.norm(normal)
        facing = directions @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = ((self.center - origins) @ normal) / facing
            place = origins + distance[:, None] * directions - self.center
            inside = (np.abs(place @ self.u) <= self.u @ self.u) & (
                np.abs(place @ self.v) <= self.v @ self.v
            )
        return np.where(inside & (distance > EPSILON), distance, np.inf)

    def normals(self, points):
        normal = np.cross(self.u, self.v)
        return np.broadcast_to(normal / np.linalg.norm(normal), points.shape)


@dataclass
class Ball:
    center: np.ndarray
    radius: float
    look: Look

    def hit(self, origins, directions):
        to_center = self.center - origins
        middle = (to_center * directions).sum(-1)
        # From the closest point of the ray, which stays precise for far spheres
        off = to_center - middle[:, None] * directions
        inside = self.radius ** 2 - (off * off).sum(-1)
        half = np.sqrt(np.maximum(inside, 0.0))
        near, far = middle - half, middle + half
        distance = np.where(near > EPSILON, near, far)
        return np.where((inside > 0) & (distance > EPSILON), distance, np.inf)

    def normals(self, points):
        return (points - self.center) / self.radius


@dataclass
class World:
    shapes: list
    # Position and light (color times intensity) of each point light
    lights: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    # An equirectangular picture of linear light, laid out as Skybox has it
    sky: np.ndarray | None = None
    # How many surfaces a path meets at most: 1 for direct light alone, 2 for light that
    # bounces once
    bounces: int = MAX_BOUNCES


@dataclass
class View:
    """Where rays start and the points at the picture's corners, from the uniforms of
    a camera, see project_point.wgsl."""

    eye: np.ndarray
    middle: np.ndarray
    right: np.ndarray
    up: np.ndarray

    @classmethod
    def from_uniforms(cls, view_matrix, rescale) -> View:
        to_world = np.linalg.inv(np.asarray(view_matrix, dtype=float).reshape(4, 4).T)
        place = lambda *point: (to_world @ np.array([*point, 1.0]))[:3]  # noqa: E731
        middle = place(0, 0, 0)
        return cls(
            place(0, 0, 1 / rescale[2]),
            middle,
            place(1 / rescale[0], 0, 0) - middle,
            place(0, 1 / rescale[1], 0) - middle,
        )

    def rays(self, pixels, width, height, rng):
        """One ray through a random place in each of the pixels, counted row by row."""
        rows, columns = np.divmod(pixels, width)
        x = 2 * (columns + rng.random(len(pixels))) / width - 1
        y = 1 - 2 * (rows + rng.random(len(pixels))) / height
        points = self.middle + x[:, None] * self.right + y[:, None] * self.up
        return np.broadcast_to(self.eye, points.shape), unit(points - self.eye)


def unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def frames(normals):
    """Two directions at right angles to each normal and to each other."""
    helper = np.where(
        np.abs(normals[:, :1]) > 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]
    )
    tangents = unit(np.cross(helper, normals))
    return tangents, np.cross(normals, tangents)


def sky_light(sky, directions):
    """The picture in these directions, blended between its pixels."""
    height, width = sky.shape[:2]
    u = np.arctan2(directions[:, 1], directions[:, 0]) / (2 * np.pi) + 0.5
    v = 0.5 - np.arcsin(np.clip(directions[:, 2], -1, 1)) / np.pi
    x, y = u * width - 0.5, np.clip(v * height - 0.5, 0, height - 1)
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    across, down = (x - left)[:, None], (y - top)[:, None]
    bottom = np.minimum(top + 1, height - 1)
    left, right = left % width, (left + 1) % width
    upper = sky[top, left] * (1 - across) + sky[top, right] * across
    lower = sky[bottom, left] * (1 - across) + sky[bottom, right] * across
    return upper * (1 - down) + lower * down


def smith(cosine, alpha):
    """Smith's lambda of the GGX distribution."""
    tangent2 = np.maximum(1 - cosine ** 2, 0) / np.maximum(cosine ** 2, 1e-12)
    return 0.5 * (np.sqrt(1 + alpha ** 2 * tangent2) - 1)


def sample_ggx(views, alpha, rng):
    """Reflected directions for views given in the surface's frame, and their weight
    without the Fresnel term. Samples the normals which the view sees."""
    stretched = unit(views * np.stack([alpha, alpha, np.ones_like(alpha)], -1))
    # A point on the spherical cap that the reflections cover (Dupuy and Benyoub)
    angle = 2 * np.pi * rng.random(len(views))
    z = (1 - rng.random(len(views))) * (1 + stretched[:, 2]) - stretched[:, 2]
    sine = np.sqrt(np.clip(1 - z * z, 0, 1))
    halves = np.stack([sine * np.cos(angle), sine * np.sin(angle), z], -1) + stretched
    normals = unit(halves * np.stack([alpha, alpha, np.ones_like(alpha)], -1))
    lights = 2 * (views * normals).sum(-1, keepdims=True) * normals - views
    in_view, out = smith(views[:, 2], alpha), smith(lights[:, 2], alpha)
    weight = np.where(lights[:, 2] > 0, (1 + in_view) / (1 + in_view + out), 0.0)
    return lights, weight, (views * normals).sum(-1)


@lru_cache(maxsize=1)
def albedo_table(size=32, samples=8192):
    """How much light a white metal reflects after one bounce, by the cosine of the view
    and by roughness, both from 0 to 1."""
    rng = np.random.default_rng(0)
    table = np.empty((size, size))
    for row, cosine in enumerate(np.linspace(1e-3, 1, size)):
        view = np.tile([np.sqrt(1 - cosine ** 2), 0.0, cosine], (samples, 1))
        for column, roughness in enumerate(np.linspace(0, 1, size)):
            alpha = np.full(samples, max(roughness ** 2, MIN_ALPHA))
            table[row, column] = sample_ggx(view, alpha, rng)[1].mean()
    return table


def reflected_share(cosine, roughness):
    table = albedo_table()
    size = len(table)
    x, y = np.clip(cosine, 0, 1) * (size - 1), np.clip(roughness, 0, 1) * (size - 1)
    row, column = np.minimum(x.astype(int), size - 2), np.minimum(y.astype(int), size - 2)
    a, b = x - row, y - column
    return (
        (table[row, column] * (1 - b) + table[row, column + 1] * b) * (1 - a)
        + (table[row + 1, column] * (1 - b) + table[row + 1, column + 1] * b) * a
    )


def closest(world, origins, directions):
    distance = np.full(len(origins), np.inf)
    index = np.full(len(origins), -1)
    for number, shape in enumerate(world.shapes):
        found = shape.hit(origins, directions)
        nearer = found < distance
        distance[nearer], index[nearer] = found[nearer], number
    return distance, index


def blocked(world, origins, directions, reach, skip=None):
    result = np.zeros(len(origins), dtype=bool)
    for shape in world.shapes:
        if shape is not skip:
            result |= shape.hit(origins, directions) < reach - EPSILON
    return result


def light_on_matte(world, points, normals, rng):
    """Light that arrives straight from the lights and from glowing spheres, times the
    share a white matte surface reflects."""
    total = np.zeros_like(points)
    for position, light in world.lights:
        to_light = position - points
        reach = np.linalg.norm(to_light, axis=-1)
        towards = to_light / reach[:, None]
        cosine = (towards * normals).sum(-1)
        lit = np.flatnonzero(cosine > 0)
        lit = lit[~blocked(world, points[lit], towards[lit], reach[lit])]
        total[lit] += cosine[lit, None] * light / np.pi
    for shape in world.shapes:
        if not isinstance(shape, Ball) or not any(shape.look.emission):
            continue
        # A random direction in the cone the sphere fills
        to_center = shape.center - points
        away = np.linalg.norm(to_center, axis=-1)
        sine2 = np.minimum((shape.radius / away) ** 2, 1.0)
        # 1 - cos, written so that it stays precise for small spheres
        spread = sine2 / (1 + np.sqrt(1 - sine2))
        z = 1 - rng.random(len(points)) * spread
        ring = np.sqrt(np.maximum(1 - z * z, 0))
        angle = 2 * np.pi * rng.random(len(points))
        axis = to_center / away[:, None]
        tangents, others = frames(axis)
        towards = (
            (ring * np.cos(angle))[:, None] * tangents
            + (ring * np.sin(angle))[:, None] * others
            + z[:, None] * axis
        )
        cosine = (towards * normals).sum(-1)
        lit = np.flatnonzero((cosine > 0) & (away > shape.radius))
        reach = shape.hit(points[lit], towards[lit])
        # At the rim, rounding may let the ray pass
        reach = np.where(np.isinf(reach), away[lit], reach)
        clear = ~blocked(world, points[lit], towards[lit], reach, skip=shape)
        lit = lit[clear]
        share = 2 * spread[lit] * cosine[lit]
        total[lit] += share[:, None] * np.asarray(shape.look.emission)
    return total


def trace(world, origins, directions, rng):
    """The light that comes back along each ray, from one random path."""
    light = np.zeros((len(origins), 3))
    share = np.ones((len(origins), 3))
    active = np.arange(len(origins))
    # Matte surfaces already counted the spheres they see
    sees_lamps = np.ones(len(origins), dtype=bool)
    colors = np.array([shape.look.color for shape in world.shapes])
    glow = np.array([shape.look.emission for shape in world.shapes])
    rough = np.array([
        np.nan if shape.look.metal_roughness is None else shape.look.metal_roughness
        for shape in world.shapes
    ])
    is_ball = np.array([isinstance(shape, Ball) for shape in world.shapes])
    for bounce in range(world.bounces):
        distance, index = closest(world, origins, directions)
        missed = index < 0
        if world.sky is not None and missed.any():
            light[active[missed]] += share[missed] * sky_light(
                world.sky, directions[missed]
            )
        keep = ~missed
        active, share, index = active[keep], share[keep], index[keep]
        directions, sees_lamps = directions[keep], sees_lamps[keep]
        if not len(active):
            break
        points = origins[keep] + distance[keep, None] * directions
        counted = (sees_lamps | ~is_ball[index])[:, None]
        light[active] += share * glow[index] * counted

        normals = np.empty_like(points)
        for number, shape in enumerate(world.shapes):
            here = index == number
            normals[here] = shape.normals(points[here])
        normals = np.where(
            (normals * directions).sum(-1, keepdims=True) > 0, -normals, normals
        )
        points = points + EPSILON * normals
        tangents, others = frames(normals)
        color = colors[index]
        local = np.empty_like(points)

        matte = np.isnan(rough[index])
        if matte.any():
            share[matte] *= color[matte]
            light[active[matte]] += share[matte] * light_on_matte(
                world, points[matte], normals[matte], rng
            )
            radius = np.sqrt(rng.random(matte.sum()))
            angle = 2 * np.pi * rng.random(matte.sum())
            local[matte] = np.stack(
                [radius * np.cos(angle), radius * np.sin(angle),
                 np.sqrt(1 - radius ** 2)], -1,
            )
        metal = ~matte
        if metal.any():
            view = -directions[metal]
            seen = np.stack(
                [(view * axis[metal]).sum(-1) for axis in (tangents, others, normals)], -1
            )
            seen[:, 2] = np.maximum(seen[:, 2], 1e-4)
            seen = unit(seen)
            roughness = rough[index[metal]]
            alpha = np.maximum(roughness ** 2, MIN_ALPHA)
            local[metal], weight, cosine = sample_ggx(seen, alpha, rng)
            f0 = color[metal]
            fresnel = f0 + (1 - f0) * (np.clip(1 - cosine, 0, 1) ** 5)[:, None]
            # What bounces on between microfacets comes out as if from the same lobe
            once = reflected_share(seen[:, 2], roughness)[:, None]
            share[metal] *= fresnel * weight[:, None] * (1 + f0 * (1 / once - 1))
        sees_lamps = metal
        directions = unit(
            local[:, :1] * tangents + local[:, 1:2] * others + local[:, 2:] * normals
        )

        survives = share.max(-1) > 0
        if bounce >= ROULETTE_BOUNCE:
            chance = np.clip(share.max(-1), 0.05, 1.0)
            survives &= rng.random(len(share)) < chance
            share = share / chance[:, None]
        active, share, points = active[survives], share[survives], points[survives]
        origins, directions = points, directions[survives]
        sees_lamps = sees_lamps[survives]
    return light


def render_part(world, view, size, first, task):
    """The sum of a few samples for some pixels in a row."""
    rng = np.random.default_rng((first, task))
    pixels = np.arange(first, min(first + RAYS_AT_ONCE, size[0] * size[1]))
    return sum(
        trace(world, *view.rays(pixels, *size, rng), rng) for _ in range(SAMPLES_PER_TASK)
    )


def render(world, view, size, samples) -> tuple[np.ndarray, np.ndarray]:
    """Two pictures of linear light with half the samples each. Their mean is the result,
    and how far they differ tells how much noise is left in it."""
    width, height = size
    tasks = max(2, 2 * round(samples / SAMPLES_PER_TASK / 2))
    parts = [
        (first, task)
        for task in range(tasks) for first in range(0, width * height, RAYS_AT_ONCE)
    ]
    halves = [np.zeros((width * height, 3)) for _ in range(2)]
    # Processes, since NumPy on small arrays keeps other threads waiting. Each reads this
    # when it starts, so that they do not make threads of their own as well.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        work = partial(render_part, world, view, size)
        for (first, task), light in zip(parts, pool.map(work, *zip(*parts))):
            halves[task % 2][first:first + len(light)] += light
    share = tasks * SAMPLES_PER_TASK / 2
    return tuple(half.reshape(height, width, 3) / share for half in halves)
