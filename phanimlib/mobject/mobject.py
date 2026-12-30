from __future__ import annotations

import copy
from functools import wraps
import inspect
import itertools as it
import os
import pickle
import random
import re
import sys
import weakref

import numbers
import numpy as np

from phanimlib.constants import DEFAULT_MOBJECT_TO_EDGE_BUFF
from phanimlib.constants import DEFAULT_MOBJECT_TO_MOBJECT_BUFF
from phanimlib.constants import DOWN, IN, LEFT, ORIGIN, OUT, RIGHT, UP
from phanimlib.constants import FRAME_X_RADIUS, FRAME_Y_RADIUS
from phanimlib.constants import MED_SMALL_BUFF
from phanimlib.constants import TAU
from phanimlib.constants import DEFAULT_MOBJECT_COLOR
from phanimlib._engine import storage as _engine_storage
from phanimlib.event_handler import EVENT_DISPATCHER
from phanimlib.event_handler.event_listner import EventListener
from phanimlib.event_handler.event_type import EventType
from phanimlib.logger import log
from phanimlib.renderer.drawing import Drawing, SurfaceDrawing
from phanimlib.renderer.texture import TextureSource
from phanimlib.renderer.texture import check_texture_filter
from phanimlib.renderer.uniform_block import COMMON_UNIFORMS
from phanimlib.renderer.uniform_block import Uniforms
from phanimlib.renderer.uniform_block import uniform_block_dtype
from phanimlib.scene import profiler as _profiler
from phanimlib.utils.structured_array import StructuredArray
from phanimlib.utils.color import color_gradient
from phanimlib.utils.color import color_to_rgb
from phanimlib.utils.color import get_colormap_list
from phanimlib.utils.color import _rgb_to_hex_or_color
from phanimlib.utils.color import _written_to_linear
from phanimlib.utils.iterables import arrays_match
from phanimlib.utils.iterables import list_update
from phanimlib.utils.iterables import listify
from phanimlib.utils.iterables import resize_array
from phanimlib.utils.iterables import resize_preserving_order
from phanimlib.utils.iterables import resize_with_interpolation
from phanimlib.utils.iterables import keep_larger
from phanimlib.utils.bezier import integer_interpolate
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.paths import is_affine_path
from phanimlib.utils.paths import straight_path
from phanimlib.utils import transforms
from phanimlib.renderer.shader_source import color_function_code
from phanimlib.renderer.shader_source import get_colormap_code
from phanimlib.utils.space_ops import angle_of_vector
from phanimlib.utils.space_ops import get_norm
from phanimlib.utils.space_ops import rotation_matrix as _rotation_matrix
from phanimlib.utils.space_ops import rotation_matrix_transpose

from typing import TYPE_CHECKING
from typing import TypeVar, Generic, Iterable
SubmobjectType = TypeVar('SubmobjectType', bound='Mobject')


if TYPE_CHECKING:
    from typing import Callable, Iterator, Union, Tuple, Optional, Any
    import numpy.typing as npt
    from phanimlib.typing import ManimColor, Vect3, Vect4Array, Vect3Array, Self

    T = TypeVar('T')
    TimeBasedUpdater = Callable[["Mobject", float], "Mobject" | None]
    NonTimeUpdater = Callable[["Mobject"], "Mobject" | None]
    UpdateFunction = Union[TimeBasedUpdater, NonTimeUpdater]


_SNAPSHOT_SKIP_ATTRS = frozenset({
    "data", "uniforms", "submobjects", "family", "parents", "updaters",
    "target", "saved_state", "bounding_box", "textures",
    "pointlike_uniform_keys", "shader_file", "texture_filter",
    "depth_test", "shader_code_replacements", "shader_code_target",
    "_needs_new_bounding_box", "_applied_style_modifiers",
    "_shader_style_slots", "_shader_style_owners",
    "_is_style_decoration", "_style_modifier_ref",
    "_has_updaters_in_family", "_has_time_based_updaters_in_family",
    "updating_suspended", "_is_animating", "skip_box_interpolation",
    "_engine_handle", "_pbr_stack", "_pbr_original",
    "_pbr_override_original", "_pbr_syncing", "_rt_stack", "_rt_original",
})
# Attributes the engine holds as well, see Mobject.__setattr__
_ENGINE_ATTRS = frozenset({"data", "uniforms", "z_index", "submobjects", "parents", "is_static"})
# Assigning one of these does not make the timeline look at a mobject's attributes
# again. Animations write most of them at every frame.
_UNTRACKED_ATTRS = frozenset({
    "submobjects", "parents", "family", "target", "saved_state",
    "bounding_box", "_needs_new_bounding_box", "skip_box_interpolation",
    "_has_updaters_in_family", "_has_time_based_updaters_in_family",
    "updating_suspended", "_is_animating", "_pbr_stack", "_pbr_original",
    "_pbr_override_original", "_pbr_syncing", "_rt_stack", "_rt_original",
    "_bound", "_rt_bound",
})


def _pbr_unit(value, name: str) -> float:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"PBR {name} must be finite")
    return min(max(value, 0.0), 1.0)


def _pbr_ior(value) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 1.0:
        raise ValueError("PBR ior must be finite and at least 1.0")
    return value


def _pbr_nonnegative(value, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"PBR {name} must be finite and non-negative")
    return value


def _pbr_rgb(color) -> np.ndarray:
    if isinstance(color, (tuple, list, np.ndarray)):
        raw = np.asarray(color, dtype=float).reshape(-1)
    else:
        raw = np.asarray(color_to_rgb(color), dtype=float).reshape(-1)
    if raw.size == 4:
        raw = raw[:3]
    if raw.size != 3:
        raise ValueError("PBR colors must have 3 RGB components")
    # Copy, so a caller's array cannot change the material later.
    rgb = raw.copy()
    if not np.all(np.isfinite(rgb)) or np.any(rgb < 0):
        raise ValueError("PBR colors must be finite and non-negative")
    return rgb


def _pbr_direction(value) -> np.ndarray:
    direction = np.array(value, dtype=float)
    length = np.linalg.norm(direction) if direction.shape == (3,) else 0.0
    if not (np.isfinite(length) and length > 0):
        raise ValueError("PBR grating_direction must be a nonzero 3D vector")
    return direction / length


def _is_3d_surface(mob: Mobject) -> bool:
    eligible = getattr(mob, "pbr_eligible", None)
    if eligible is None:
        eligible = issubclass(mob.drawing_class, SurfaceDrawing)
    return bool(eligible)


def _pbr_eligible(mob: Mobject) -> bool:
    """Whether a mobject takes part in PBR: a 3D surface, not fixed in frame."""
    return _is_3d_surface(mob) and not mob.is_fixed_in_frame()


def _pbr_group_eligible(mob: Mobject) -> bool:
    """Whether a PBRGroup's default material applies to this member."""
    return (
        _pbr_eligible(mob)
        and not getattr(mob, "_pbr_override", False)
        and not getattr(mob, "_keeps_pbr_material", False)
    )


def _pbr_ray_tracing_group(mob: Mobject) -> PBRGroup | None:
    """The PBR group whose ray-tracing scope contains this mobject, or None.

    The nearest group in the tree wins, so a nested group overrides its
    parent, and a surface which keeps its own material (a glTF primitive) still
    inherits the scope. Groups at the same distance (a mobject added to several
    groups) fall back to the material binding stack, whose last entry is the
    most recently applied scope.
    """
    seen = {id(mob)}
    queue = [(parent, 1) for parent in getattr(mob, "parents", ())]
    nearest: list[PBRGroup] = []
    best = None
    position = 0
    while position < len(queue):
        node, depth = queue[position]
        position += 1
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, PBRGroup):
            if best is None or depth < best:
                best = depth
                nearest = [node]
            elif depth == best:
                nearest.append(node)
            continue
        for parent in getattr(node, "parents", ()):
            queue.append((parent, depth + 1))
    if not nearest:
        return None
    if len(nearest) == 1:
        return nearest[0]
    stack = getattr(mob, "_pbr_stack", None) or ()
    for ref in reversed(stack):
        group = ref()
        if group in nearest:
            return group
    return nearest[0]


def _pbr_same_color(first, second) -> bool:
    if first is None or second is None:
        return first is second
    return bool(np.array_equal(_pbr_rgb(first), _pbr_rgb(second)))


class PBRMaterial:
    """The material parameters a PBRGroup applies to its 3D members.

    Changing a field on a material that is already applied does not reach the
    members; call ``PBRGroup.set_material`` or ``Mobject.set_pbr_material``
    again to re-apply it.
    """

    def __init__(
        self,
        metallic: float = 0.0,
        roughness: float = 0.5,
        specular: float = 0.5,
        emission: ManimColor | Vect3 | None = None,
        emission_strength: float = 0.0,
        base_color: ManimColor | None = None,
        name: str | None = None,
        transmission: float = 0.0,
        ior: float = 1.5,
        abbe: float = 0.0,
        absorption: float = 0.0,
        spectral_samples: int | None = None,
        grating_spacing: float = 0.0,
        grating_orders: int = 0,
        grating_efficiency: float = 1.0,
        thin_film_thickness: float = 0.0,
        thin_film_ior: float = 1.5,
        grating_direction: Vect3 = RIGHT,
        cast_light: bool | None = None,
        cast_shadows: bool | None = None,
    ):
        self.metallic = _pbr_unit(metallic, "metallic")
        self.roughness = _pbr_unit(roughness, "roughness")
        self.specular = _pbr_unit(specular, "specular")
        self.emission = np.zeros(3) if emission is None else _pbr_rgb(emission)
        strength = float(emission_strength)
        if not np.isfinite(strength) or strength < 0:
            raise ValueError("PBR emission strength must be finite and non-negative")
        self.emission_strength = strength
        self.base_color = base_color
        self.name = name
        self.transmission = _pbr_unit(transmission, "transmission")
        self.ior = _pbr_ior(ior)
        self.abbe = _pbr_nonnegative(abbe, "abbe")
        self.absorption = _pbr_nonnegative(absorption, "absorption")
        self.spectral_samples = (
            None
            if spectral_samples is None
            else int(min(max(round(float(spectral_samples)), 1), 16))
        )
        self.grating_spacing = _pbr_nonnegative(grating_spacing, "grating spacing")
        self.grating_orders = int(min(max(round(float(grating_orders)), 0), 3))
        self.grating_efficiency = _pbr_unit(grating_efficiency, "grating efficiency")
        self.thin_film_thickness = _pbr_nonnegative(
            thin_film_thickness, "thin film thickness"
        )
        self.thin_film_ior = _pbr_ior(thin_film_ior)
        self.grating_direction = _pbr_direction(grating_direction)
        # None leaves the mobject's own setting alone
        self.cast_light = None if cast_light is None else bool(cast_light)
        self.cast_shadows = None if cast_shadows is None else bool(cast_shadows)

    def apply(self, mob: Mobject) -> Mobject:
        """Write this material into one mobject's uniforms."""
        if self.base_color is not None:
            mob.set_color(self.base_color, recurse=False)
        mob.set_pbr(
            metallic=self.metallic,
            roughness=self.roughness,
            specular=self.specular,
            transmission=self.transmission,
            ior=self.ior,
            enabled=True,
            recurse=False,
        )
        mob.set_pbr(
            emission=self.emission,
            emission_strength=self.emission_strength,
            recurse=False,
        )
        mob.set_pbr(
            abbe=self.abbe,
            absorption=self.absorption,
            spectral_samples=self.spectral_samples,
            grating_spacing=self.grating_spacing,
            grating_orders=self.grating_orders,
            grating_efficiency=self.grating_efficiency,
            thin_film_thickness=self.thin_film_thickness,
            thin_film_ior=self.thin_film_ior,
            grating_direction=self.grating_direction,
            cast_light=self.cast_light,
            cast_shadows=self.cast_shadows,
            recurse=False,
        )
        return mob

    def copy(self) -> PBRMaterial:
        # Clone through the instance dictionary instead of the constructor, so a
        # subclass copy keeps its own type and defaults.
        clone = object.__new__(type(self))
        clone.__dict__.update(
            (name, value.copy() if isinstance(value, np.ndarray) else value)
            for name, value in self.__dict__.items()
        )
        return clone

    def interpolate(self, other: PBRMaterial, alpha: float) -> PBRMaterial:
        """A material part of the way from this one to another."""
        alpha = float(alpha)
        if self.base_color is not None and other.base_color is not None:
            base_color = interpolate(
                _pbr_rgb(self.base_color), _pbr_rgb(other.base_color), alpha
            )
        else:
            base_color = self.base_color if alpha < 0.5 else other.base_color
        direction = interpolate(
            self.grating_direction, other.grating_direction, alpha
        )
        # Opposite directions meet at zero, and spread the orders alike
        if np.linalg.norm(direction) < 1e-6:
            direction = self.grating_direction
        return PBRMaterial(
            metallic=interpolate(self.metallic, other.metallic, alpha),
            roughness=interpolate(self.roughness, other.roughness, alpha),
            specular=interpolate(self.specular, other.specular, alpha),
            emission=interpolate(self.emission, other.emission, alpha),
            emission_strength=interpolate(
                self.emission_strength, other.emission_strength, alpha
            ),
            base_color=base_color,
            name=self.name if alpha < 0.5 else other.name,
            transmission=interpolate(self.transmission, other.transmission, alpha),
            ior=interpolate(self.ior, other.ior, alpha),
            abbe=interpolate(self.abbe, other.abbe, alpha),
            absorption=interpolate(self.absorption, other.absorption, alpha),
            spectral_samples=(
                self.spectral_samples if alpha < 0.5 else other.spectral_samples
            ),
            grating_spacing=interpolate(
                self.grating_spacing, other.grating_spacing, alpha
            ),
            grating_orders=round(
                interpolate(self.grating_orders, other.grating_orders, alpha)
            ),
            grating_efficiency=interpolate(
                self.grating_efficiency, other.grating_efficiency, alpha
            ),
            thin_film_thickness=interpolate(
                self.thin_film_thickness, other.thin_film_thickness, alpha
            ),
            thin_film_ior=interpolate(
                self.thin_film_ior, other.thin_film_ior, alpha
            ),
            grating_direction=direction,
            cast_light=self.cast_light if alpha < 0.5 else other.cast_light,
            cast_shadows=self.cast_shadows if alpha < 0.5 else other.cast_shadows,
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, PBRMaterial):
            return NotImplemented
        return (
            self.metallic == other.metallic
            and self.roughness == other.roughness
            and self.specular == other.specular
            and np.array_equal(self.emission, other.emission)
            and self.emission_strength == other.emission_strength
            and _pbr_same_color(self.base_color, other.base_color)
            and self.transmission == other.transmission
            and self.ior == other.ior
            and self.abbe == other.abbe
            and self.absorption == other.absorption
            and self.spectral_samples == other.spectral_samples
            and self.grating_spacing == other.grating_spacing
            and self.grating_orders == other.grating_orders
            and self.grating_efficiency == other.grating_efficiency
            and self.thin_film_thickness == other.thin_film_thickness
            and self.thin_film_ior == other.thin_film_ior
            and np.array_equal(self.grating_direction, other.grating_direction)
            and self.cast_light == other.cast_light
            and self.cast_shadows == other.cast_shadows
        )

    def __repr__(self) -> str:
        return (
            f"PBRMaterial(metallic={self.metallic}, roughness={self.roughness}, "
            f"specular={self.specular}, emission={self.emission.tolist()}, "
            f"emission_strength={self.emission_strength}, name={self.name!r}, "
            f"transmission={self.transmission}, ior={self.ior}, "
            f"abbe={self.abbe}, absorption={self.absorption}, "
            f"spectral_samples={self.spectral_samples}, "
            f"grating_spacing={self.grating_spacing}, "
            f"grating_orders={self.grating_orders}, "
            f"grating_efficiency={self.grating_efficiency}, "
            f"thin_film_thickness={self.thin_film_thickness}, "
            f"thin_film_ior={self.thin_film_ior}, "
            f"grating_direction={self.grating_direction.tolist()}, "
            f"cast_light={self.cast_light}, cast_shadows={self.cast_shadows})"
        )


class DispersionMaterial(PBRMaterial):
    """A transmissive glass preset with spectral dispersion.

    It is a ``PBRMaterial`` with transmission on and an Abbe number set, so a
    ray-traced surface splits transmitted light into wavelength bands. ``abbe``
    is the reciprocal dispersion: a lower number spreads the bands more, and 0
    disables the split. ``absorption`` attenuates light with distance and
    ``spectral_samples`` (1..16) is the number of bands.
    """

    def __init__(
        self,
        ior: float = 1.5,
        abbe: float = 30.0,
        absorption: float = 0.0,
        spectral_samples: int | None = 8,
        **kwargs,
    ):
        kwargs.setdefault("transmission", 1.0)
        super().__init__(
            ior=ior,
            abbe=abbe,
            absorption=absorption,
            spectral_samples=spectral_samples,
            **kwargs,
        )


class ThinFilmMaterial(PBRMaterial):
    """A thin-film interference coating.

    ``thickness`` is the film thickness in nanometres and ``ior`` the film's
    index of refraction. The analytic Airy reflectance tints the reflected
    light per wavelength; it is an approximation (air above, one film layer,
    no roughness), not a wave simulation.
    """

    def __init__(
        self,
        thickness: float = 500.0,
        ior: float = 1.4,
        **kwargs,
    ):
        super().__init__(
            thin_film_thickness=thickness,
            thin_film_ior=ior,
            **kwargs,
        )


class GratingMaterial(PBRMaterial):
    """A diffraction grating.

    ``spacing`` is the groove spacing in nanometres (default 1000, the visible
    scale), ``orders`` the highest diffraction order per side (0..3) and
    ``efficiency`` how much light leaves the zero order for the diffracted
    ones (0..1). The orders spread along ``direction``, a scene vector
    projected onto the surface; the grooves run across it and do not turn
    with the object. Each propagating order
    follows ``m * lambda = d * (sin(theta_i) - sin(theta_m))``; this is an
    approximation, not a wave simulation.
    """

    def __init__(
        self,
        spacing: float = 1000.0,
        orders: int = 1,
        efficiency: float = 0.5,
        direction: Vect3 = RIGHT,
        **kwargs,
    ):
        # Only transmitted orders are simulated, so a bare grating transmits.
        kwargs.setdefault("transmission", 1.0)
        super().__init__(
            grating_spacing=spacing,
            grating_orders=orders,
            grating_efficiency=efficiency,
            grating_direction=direction,
            **kwargs,
        )


class RayTracingSettings:
    """Ray-tracing quality options a PBRGroup applies to its 3D members.

    The fields mirror the ray-traced options of ``Mobject.set_pbr``: which
    secondary rays run (``shadows``, ``ao``, ``reflections``), the ray hash
    ``sample_seed`` and the sample counts for soft shadows, ambient occlusion,
    rough reflections and light from emissive surfaces. A group applies its settings after its default
    material, to every eligible member, including members added later. A field
    a member sets itself with ``set_pbr`` overrides the group default for that
    member; ``Mobject.clear_ray_tracing_settings`` drops the override.

    Like ``PBRMaterial``, changing a field after the settings were applied
    does not reach the members; call ``PBRGroup.set_ray_tracing_settings``
    again. The settings are inert unless the group's ``ray_tracing`` mode
    resolves to on.
    """

    MAX_SAMPLES = 32
    FIELDS = (
        "shadows",
        "ao",
        "reflections",
        "sample_seed",
        "shadow_samples",
        "ao_samples",
        "reflection_samples",
        "emissive_samples",
    )
    FIELD_BITS = {name: 1 << index for index, name in enumerate(FIELDS)}

    def __init__(
        self,
        shadows: bool = True,
        ao: bool = False,
        reflections: bool = False,
        sample_seed: float = 0.0,
        shadow_samples: int = 16,
        ao_samples: int = 16,
        reflection_samples: int = 16,
        emissive_samples: int = 16,
    ):
        self.shadows = bool(shadows)
        self.ao = bool(ao)
        self.reflections = bool(reflections)
        seed = float(sample_seed)
        if not np.isfinite(seed):
            raise ValueError("Ray tracing sample_seed must be finite")
        self.sample_seed = seed
        self.shadow_samples = self._sample_count(shadow_samples, "shadow_samples")
        self.ao_samples = self._sample_count(ao_samples, "ao_samples")
        self.reflection_samples = self._sample_count(
            reflection_samples, "reflection_samples"
        )
        # Zero receives no light from emissive surfaces
        self.emissive_samples = self._sample_count(
            emissive_samples, "emissive_samples", minimum=0
        )

    @classmethod
    def _sample_count(cls, value, name: str, minimum: int = 1) -> int:
        count = float(value)
        if not np.isfinite(count):
            raise ValueError(f"Ray tracing {name} must be finite")
        return int(min(max(round(count), minimum), cls.MAX_SAMPLES))

    def apply(self, mob: Mobject) -> Mobject:
        """Write these options into one mobject's uniforms.

        This writes the uniforms directly instead of going through
        ``set_pbr``, so a group default never marks the child's fields as
        explicit overrides.
        """
        if mob.is_fixed_in_frame():
            return mob
        options = mob.uniforms["pbr_options"].copy()
        options[0] = 1.0 if self.shadows else 0.0
        options[1] = 1.0 if self.ao else 0.0
        options[2] = 1.0 if self.reflections else 0.0
        options[3] = self.sample_seed
        samples = mob.uniforms["pbr_rt_samples"].copy()
        samples[0] = float(self.shadow_samples)
        samples[1] = float(self.ao_samples)
        transmission = mob.uniforms["pbr_transmission"].copy()
        transmission[2] = float(self.reflection_samples)
        light = mob.uniforms["pbr_light_options"].copy()
        light[2] = float(self.emissive_samples)
        mob.set_uniform(
            pbr_options=options,
            pbr_rt_samples=samples,
            pbr_transmission=transmission,
            pbr_light_options=light,
            recurse=False,
        )
        return mob

    def get_params(self) -> dict:
        return {
            "shadows": self.shadows,
            "ao": self.ao,
            "reflections": self.reflections,
            "sample_seed": self.sample_seed,
            "shadow_samples": self.shadow_samples,
            "ao_samples": self.ao_samples,
            "reflection_samples": self.reflection_samples,
            "emissive_samples": self.emissive_samples,
        }

    def copy(self) -> RayTracingSettings:
        return RayTracingSettings(**self.get_params())

    def __eq__(self, other) -> bool:
        if not isinstance(other, RayTracingSettings):
            return NotImplemented
        return self.get_params() == other.get_params()

    def __repr__(self) -> str:
        params = ", ".join(f"{name}={value!r}" for name, value in self.get_params().items())
        return f"RayTracingSettings({params})"


def _mark_rt_explicit(mob: Mobject, fields) -> None:
    """Remember which RT fields this mobject set by itself."""
    mask = int(getattr(mob, "_rt_explicit", 0))
    for name in fields:
        mask |= RayTracingSettings.FIELD_BITS[name]
    mob._rt_explicit = mask


def _rt_explicit_values(mob: Mobject) -> dict:
    """The RT values this mobject set explicitly, read from its uniforms."""
    mask = int(getattr(mob, "_rt_explicit", 0))
    if not mask:
        return {}
    bits = RayTracingSettings.FIELD_BITS
    options = mob.uniforms["pbr_options"]
    samples = mob.uniforms["pbr_rt_samples"]
    transmission = mob.uniforms["pbr_transmission"]
    values = {}
    if mask & bits["shadows"]:
        values["shadows"] = bool(options[0] > 0.5)
    if mask & bits["ao"]:
        values["ao"] = bool(options[1] > 0.5)
    if mask & bits["reflections"]:
        values["reflections"] = bool(options[2] > 0.5)
    if mask & bits["sample_seed"]:
        values["sample_seed"] = float(options[3])
    if mask & bits["shadow_samples"]:
        values["shadow_samples"] = int(round(float(samples[0])))
    if mask & bits["ao_samples"]:
        values["ao_samples"] = int(round(float(samples[1])))
    if mask & bits["reflection_samples"]:
        values["reflection_samples"] = int(round(float(transmission[2])))
    if mask & bits["emissive_samples"]:
        values["emissive_samples"] = int(
            round(float(mob.uniforms["pbr_light_options"][2]))
        )
    return values


def _write_rt_values(mob: Mobject, values: dict) -> None:
    """Write only the given RT fields, keeping everything else untouched."""
    if not values or mob.is_fixed_in_frame():
        return
    options = mob.uniforms["pbr_options"].copy()
    samples = mob.uniforms["pbr_rt_samples"].copy()
    transmission = mob.uniforms["pbr_transmission"].copy()
    light = mob.uniforms["pbr_light_options"].copy()
    for name, value in values.items():
        if name == "shadows":
            options[0] = 1.0 if value else 0.0
        elif name == "ao":
            options[1] = 1.0 if value else 0.0
        elif name == "reflections":
            options[2] = 1.0 if value else 0.0
        elif name == "sample_seed":
            options[3] = float(value)
        elif name == "shadow_samples":
            samples[0] = float(value)
        elif name == "ao_samples":
            samples[1] = float(value)
        elif name == "reflection_samples":
            transmission[2] = float(value)
        elif name == "emissive_samples":
            light[2] = float(value)
    mob.set_uniform(
        pbr_options=options,
        pbr_rt_samples=samples,
        pbr_transmission=transmission,
        pbr_light_options=light,
        recurse=False,
    )


def _capture_rt_state(mob: Mobject):
    """The RT uniforms a group binding replaces (transmission keeps x/y)."""
    return (
        mob.uniforms["pbr_options"].copy(),
        mob.uniforms["pbr_rt_samples"].copy(),
        float(mob.uniforms["pbr_transmission"][2]),
        float(mob.uniforms["pbr_light_options"][2]),
    )


def _restore_rt_state(mob: Mobject, state) -> None:
    # Only the fields RayTracingSettings owns are restored: transmission,
    # IOR, spectral settings and the other reserved slots are material state.
    transmission = mob.uniforms["pbr_transmission"].copy()
    transmission[2] = state[2]
    samples = mob.uniforms["pbr_rt_samples"].copy()
    samples[0] = state[1][0]
    samples[1] = state[1][1]
    light = mob.uniforms["pbr_light_options"].copy()
    light[2] = state[3]
    mob.set_uniform(
        pbr_options=state[0].copy(),
        pbr_rt_samples=samples,
        pbr_transmission=transmission,
        pbr_light_options=light,
        recurse=False,
    )


def _refresh_rt_member(mob: Mobject) -> None:
    """Resolve a member's RT fields from its group stack and explicit values."""
    stack = getattr(mob, "_rt_stack", None)
    original = getattr(mob, "_rt_original", None)
    if not stack or original is None:
        return
    explicit = _rt_explicit_values(mob)
    _restore_rt_state(mob, original)
    settings = None
    for ref in reversed(stack):
        group = ref()
        if group is None:
            continue
        candidate = getattr(group, "ray_tracing_settings", None)
        if candidate is not None:
            settings = candidate
            break
    if settings is not None:
        settings.apply(mob)
    _write_rt_values(mob, explicit)


def _release_rt_member(mob: Mobject) -> None:
    """Restore a member's pre-group RT state once its last group leaves."""
    original = getattr(mob, "_rt_original", None)
    if original is not None:
        _restore_rt_state(mob, original)
        del mob._rt_original
    if hasattr(mob, "_rt_stack"):
        del mob._rt_stack


class Mobject(object):
    """
    Mathematical Object
    """
    dim: int = 3
    # What draws this kind of mobject, see drawing.Drawing
    drawing_class: type = Drawing
    # Whether PBR and ray tracing may shade this kind. None asks the drawing
    # class: surface drawings are eligible, vector and generic ones are not.
    pbr_eligible: bool | None = None
    shader_file: str = ""
    # No shader is handed vertex attributes. Each reads the records of the buffer they
    # are gathered in itself, see inserts/read_data.wgsl.
    verts_per_record: int = 0
    # Total vertices to draw for one drawing when that is not verts_per_record times the
    # record count, as for a shader that expands several records into fewer vertices.
    vertices: int | None = None
    # The offsets a shader indexes its records by are generated from this,
    # so the two cannot disagree. See shader_source.data_layout_code, 
    data_dtype: np.dtype = np.dtype([
        ('point', np.float32, (3,)),
        ('rgba', np.float32, (4,)),
    ])
    # How its images are read between their pixels, see renderer.gpu.Gpu.sampler
    texture_filter: str = "linear"
    # One value each for the whole mobject, as opposed to one per point
    uniform_dtype: np.dtype = uniform_block_dtype(*COMMON_UNIFORMS)
    # Data holding a point, which transforms act on, and which a blend of two mobjects
    # sends along a path rather than straight from one to the other.
    pointlike_data_keys = ['point']
    # The field which holds the points
    point_key: str = "point"
    # Whether transforms go into a matrix which places the points in the world, the
    # `model` uniform, instead of into the points. Its shaders have to apply it with
    # world_point, as surface_mesh.wgsl does.
    keeps_transform: bool = False
    # Values saying how the points are grouped rather than where they are.
    # See VMobject.set_subpath_range.
    structural_data_keys: list[str] = []
    # Uniforms holding a point, which transforms act on just as they do on the points
    pointlike_uniform_keys: list[str] = []

    def __init__(
        self,
        color: ManimColor = DEFAULT_MOBJECT_COLOR,
        opacity: float = 1.0,
        shading: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        textures: dict[str, TextureSource] | None = None,
        texture_filter: str | None = None,
        # If true, the mobject will not get rotated according to camera position
        is_fixed_in_frame: bool = False,
        depth_test: bool = False,
        z_index: int = 0,
    ):
        object.__setattr__(self, "_engine_handle", _engine_storage.new_handle(self))
        self.color = color
        self.opacity = opacity
        self.shading = shading
        self.textures = textures or dict()
        if texture_filter is not None:
            self.set_texture_filter(texture_filter, recurse=False)
        self.depth_test = depth_test
        self.z_index = z_index
        self.is_static = False
        # Internal state
        self.submobjects: list[Mobject] = []
        self.parents: list[Mobject] = []
        self.saved_state = None
        self.target = None
        self.bounding_box: Vect3Array = np.zeros((3, 3))
        # Whether the box is the same at both ends of an animation, and so wants no blending,
        # see prepare_interpolation
        self.skip_box_interpolation: bool = False
        self._is_animating: bool = False
        self._needs_new_bounding_box: bool = True
        self.shader_code_replacements: dict[str, str] = dict()

        self.init_data()
        self.init_uniforms()
        self.init_updaters()
        self.init_event_listners()
        self.init_points()
        self.init_colors()

        if self.depth_test:
            self.apply_depth_test()
        if is_fixed_in_frame:
            self.fix_in_frame()

    def __str__(self):
        return self.__class__.__name__

    def __setattr__(self, name, value):
        if name in _ENGINE_ATTRS:
            self._set_engine_attr(name, value)
        else:
            object.__setattr__(self, name, value)
        if name not in _UNTRACKED_ATTRS:
            self._note_changed_attributes()

    def __delattr__(self, name):
        object.__delattr__(self, name)
        self._note_changed_attributes()

    def _note_changed_attributes(self) -> None:
        """Have the timeline and the renderer look at the attributes again.

        Assignments do this by themselves. Call it after writing into `__dict__` or
        changing a value in place, arrays aside.
        """
        try:
            handle = self._engine_handle
        except AttributeError:
            # Not set up yet, or a copy held by a recorded state
            return
        for changed in _engine_storage.attribute_watchers:
            changed.add(handle)

    def _set_engine_attr(self, name, value):
        if name in ("data", "uniforms"):
            handle = self.__dict__.get("_engine_handle")
            if handle is not None and hasattr(value, "_attach_to_engine"):
                value._attach_to_engine(handle, 0 if name == "data" else 1)
            object.__setattr__(self, name, value)
            return
        if name == "z_index":
            handle = self.__dict__.get("_engine_handle")
            if handle is not None:
                _engine_storage.core().storage_set_z_index(handle, float(value))
            object.__setattr__(self, name, value)
            return
        if name == "is_static":
            handle = self.__dict__.get("_engine_handle")
            if handle is not None:
                _engine_storage.core().storage_set_static(handle, bool(value))
            object.__setattr__(self, name, bool(value))
            return
        if name in ("submobjects", "parents"):
            handle = self.__dict__.get("_engine_handle")
            if handle is not None:
                child_links = name == "submobjects"
                existing = self.__dict__.get(name)
                if isinstance(existing, _engine_storage._TreeProxy):
                    existing[:] = list(value)
                else:
                    proxy = _engine_storage._TreeProxy(handle, child_links)
                    proxy[:] = list(value)
                    object.__setattr__(self, name, proxy)
                return
        # Before the mobject has a handle
        object.__setattr__(self, name, value)

    def __copy__(self):
        cls = type(self)
        result = cls.__new__(cls)
        handle = _engine_storage.new_handle(result)
        new_dict = dict(self.__dict__)
        new_dict.pop("submobjects", None)
        new_dict.pop("parents", None)
        new_dict["_engine_handle"] = handle
        result.__dict__.update(new_dict)
        if "z_index" in new_dict:
            _engine_storage.core().storage_set_z_index(handle, float(new_dict["z_index"]))
        _engine_storage.core().storage_set_static(handle, new_dict.get("is_static", False))
        object.__setattr__(result, "submobjects", _engine_storage._TreeProxy(handle, True))
        object.__setattr__(result, "parents", _engine_storage._TreeProxy(handle, False))
        return result

    def __deepcopy__(self, memo):
        cls = type(self)
        result = cls.__new__(cls)
        memo[id(self)] = result
        handle = _engine_storage.new_handle(result)
        result.__dict__["_engine_handle"] = handle
        if "z_index" in self.__dict__:
            _engine_storage.core().storage_set_z_index(handle, float(self.__dict__["z_index"]))
        _engine_storage.core().storage_set_static(handle, self.__dict__.get("is_static", False))
        for attr, value in self.__dict__.items():
            if attr in ("_engine_handle", "submobjects", "parents", "family"):
                continue
            if attr in ("_pbr_stack", "_rt_stack"):
                # Bindings belong to the live groups, not to the copy.
                result.__dict__[attr] = []
                continue
            if attr in ("_pbr_original", "_pbr_override_original"):
                result.__dict__[attr] = tuple(
                    None if v is None else v.copy() for v in value
                )
                continue
            if attr in ("data", "uniforms"):
                setattr(result, attr, copy.deepcopy(value, memo))
            else:
                result.__dict__[attr] = copy.deepcopy(value, memo)
        children = copy.deepcopy(list(self.submobjects), memo)
        parents = copy.deepcopy(list(self.parents), memo)
        setattr(result, "submobjects", children)
        setattr(result, "parents", parents)
        return result

    @property
    def family(self):
        return self.get_family()

    @family.setter
    def family(self, value):
        # Family order lives in the Rust store; assignments only mark intent.
        pass

    def __add__(self, other: Mobject) -> Mobject:
        assert isinstance(other, Mobject)
        return self.get_group_class()(self, other)

    def __mul__(self, other: int) -> Mobject:
        assert isinstance(other, int)
        return self.replicate(other)

    def init_data(self, length: int = 0):
        self.data: StructuredArray = StructuredArray(self.data_dtype, length)

    def init_uniforms(self):
        # Anything left unmentioned starts at zero, as with data
        self.uniforms: Uniforms = Uniforms(self.uniform_dtype)
        self.uniforms["shading"] = self.shading
        self.uniforms["model"] = transforms.IDENTITY
        self.uniforms["style_params"] = np.zeros(4)
        # Zero model keeps the legacy lighting path. Roughness starts in the
        # middle so enabling PBR without other settings gives a plausible
        # material rather than a perfect mirror.
        self.uniforms["pbr_params"] = np.array([0.0, 0.5, 0.5, 0.0])
        self.uniforms["pbr_emission"] = np.zeros(4)
        # (rt_shadows, rt_ao, rt_reflections, sample_seed). RT groups trace
        # shadows by default; AO and reflections stay opt-in.
        self.uniforms["pbr_options"] = np.array([1.0, 0.0, 0.0, 0.0])
        # (transmission, ior, reflection samples, abbe). Raster shaders
        # ignore the last two.
        self.uniforms["pbr_transmission"] = np.array([0.0, 1.5, 16.0, 0.0])
        # (shadow samples, AO samples, spectral bands, absorption). Raster
        # shaders ignore all but the last. Shadow and AO default to 16 samples.
        self.uniforms["pbr_rt_samples"] = np.array([16.0, 16.0, 0.0, 0.0])
        # (grating spacing, grating orders, grating efficiency, film thickness).
        # Zero spacing disables the grating and zero thickness the film.
        self.uniforms["pbr_optics"] = np.zeros(4)
        # (thin-film ior, reserved, reserved, reserved).
        self.uniforms["pbr_optics_extra"] = np.array([1.5, 1.0, 0.0, 0.0])
        # (cast_light, cast_shadows, emissive samples, set by the engine)
        self.uniforms["pbr_light_options"] = np.array([1.0, 1.0, 16.0, 0.0])

    def init_colors(self):
        self.set_color(self.color, self.opacity)

    def init_points(self):
        # Typically implemented in subclass, unlpess purposefully left blank
        pass

    def set_uniforms(self, uniforms: Uniforms) -> Self:
        self.uniforms.match(uniforms)
        # Its points are in the world, so a matrix taken along would mean nothing
        if not self.keeps_transform and not transforms.is_identity(self.uniforms["model"]):
            self.uniforms["model"] = transforms.IDENTITY
        return self

    @property
    def animate(self) -> _AnimationBuilder | Self:
        """
        Methods called with Mobject.animate.method() can be passed
        into a Scene.play call, as if you were calling
        ApplyMethod(mobject.method)

        Borrowed from https://github.com/ManimCommunity/manim/
        """
        return _AnimationBuilder(self)

    @property
    def always(self) -> _UpdaterBuilder:
        """
        Methods called with mobject.always.method(*args, **kwargs)
        will result in the call mobject.method(*args, **kwargs)
        on every frame
        """
        return _UpdaterBuilder(self)

    @property
    def f_always(self) -> _FunctionalUpdaterBuilder:
        """
        Similar to Mobject.always, but with the intent that arguments
        are functions returning the corresponding type fit for the method
        Methods called with
        mobject.f_always.method(
            func1, func2, ...,
            kwarg1=kw_func1,
            kwarg2=kw_func2,
            ...
        )
        will result in the call
        mobject.method(
            func1(), func2(), ...,
            kwarg1=kw_func1(),
            kwarg2=kw_func2(),
            ...
        )
        on every frame
        """
        return _FunctionalUpdaterBuilder(self)

    # Only these methods should directly affect points
    def set_data(self, data: np.ndarray | StructuredArray) -> Self:
        array = data.array if isinstance(data, StructuredArray) else data
        assert array.dtype == self.data.dtype
        self.resize_points(len(array))
        self.data[:] = array
        return self

    def resize_points(
        self,
        new_length: int,
        resize_func: Callable[[np.ndarray, int], np.ndarray] = resize_array
    ) -> Self:
        self.data.resize(new_length, resize_func)
        self.refresh_bounding_box()
        return self

    def set_points(self, points: Vect3Array | list[Vect3]) -> Self:
        self._bake_transform()
        self.resize_points(len(points), resize_func=resize_preserving_order)
        self.data[self.point_key] = points
        return self

    # Transforms kept apart from the points, see keeps_transform

    def get_transform(self) -> np.ndarray:
        """
        The 3x4 matrix which places the points in the world: rows for x, y and z, with the
        translation in the last column. The identity for kinds which apply every transform
        to their points at once, and for groups, whose members each have their own.
        """
        return np.array(self.uniforms["model"], dtype=float)

    def set_transform(self, matrix: npt.ArrayLike) -> Self:
        """Place the mesh by this matrix, 3x4 or an affine 4x4, in place of its own."""
        if not self.keeps_transform:
            raise TypeError(f"{type(self).__name__} keeps no transform of its own")
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape == (4, 4) and np.array_equal(matrix[3], [0, 0, 0, 1]):
            matrix = matrix[:3]
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise ValueError("A transform is a finite 3x4 or affine 4x4 matrix")
        self.uniforms["model"] = matrix
        self.refresh_bounding_box()
        return self

    def _is_moved(self) -> bool:
        return self.keeps_transform and not transforms.is_identity(self.uniforms["model"])

    def _bake_transform(self) -> None:
        """Apply the matrix to the points and normals, leaving the world as it is."""
        if not self._is_moved():
            return
        model = self.uniforms["model"].copy()
        if len(self.data):
            self.data[self.point_key] = transforms.place(self.data[self.point_key], model)
            if "normal" in self.data:
                self.data["normal"] = transforms.place_normals(self.data["normal"], model)
        self.uniforms["model"] = transforms.IDENTITY

    def _same_mesh(self, mobject: Mobject) -> bool:
        return self.data.same_field(self.point_key, mobject.data, mobject.point_key)

    def _blends_by_transform(
        self, mobject1: Mobject, mobject2: Mobject, path_func: Callable
    ) -> bool:
        """
        Settles how a blend between two states moves the points. True where their matrices
        are to be blended along the path and the mesh left alone. Where only blending points
        is right, the matrices are first applied to the points of all three.
        """
        if not (mobject1._is_moved() or mobject2._is_moved()):
            return False
        if self.keeps_transform:
            # Both ends placed alike, a straight blend of their meshes is right
            if path_func is straight_path and np.array_equal(
                mobject1.uniforms["model"], mobject2.uniforms["model"]
            ):
                return False
            if is_affine_path(path_func) and mobject1._same_mesh(mobject2):
                return True
        for mob in (self, mobject1, mobject2):
            mob._bake_transform()
        return False

    def append_points(self, new_points: Vect3Array) -> Self:
        self._bake_transform()
        n = self.get_num_points()
        self.resize_points(n + len(new_points))
        # Have most data default to the last value
        self.data[n:] = self.data[n - 1]
        # Then read in the new points
        with self.data.being_written() as data:
            data[self.point_key][n:] = new_points
        self.refresh_bounding_box()
        return self

    def reverse_points(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.data[:] = mob.data[::-1]
        return self

    def _apply_affine_points(
        self,
        matrix: np.ndarray,
        offset: np.ndarray,
        about_point: Vect3 | None = None,
        about_edge: Vect3 = ORIGIN,
        works_on_bounding_box: bool = False,
    ) -> Self | None:
        """Apply an affine map through the Rust geometry kernel.

        Returns None when the kernel is unavailable or an array is outside the
        float64 fast path, so the caller keeps the Python reference path.
        """
        from phanimlib._engine import geometry

        if not geometry.enabled():
            return None
        if about_point is None and about_edge is not None:
            about_point = self.get_bounding_box_point(about_edge)
        matrix = np.asarray(matrix, dtype=np.float64)
        offset = np.asarray(offset, dtype=np.float64)
        about = None if about_point is None else np.asarray(about_point, dtype=np.float64)

        def moved(points: np.ndarray) -> np.ndarray:
            transformed = geometry.transform_points(points, matrix, offset, about)
            if transformed is not None:
                return transformed
            points = np.asarray(points, dtype=np.float64)
            if about is not None:
                points = points - about
            return np.dot(points, matrix.T) + offset + (about if about is not None else 0.0)

        for mob in self.get_family():
            box = mob.get_bounding_box() if works_on_bounding_box else None
            if mob.has_points():
                if mob.keeps_transform:
                    mob.uniforms["model"] = transforms.compose(
                        matrix, offset, about, mob.uniforms["model"]
                    )
                else:
                    for key in mob.pointlike_data_keys:
                        mob.data[key] = moved(mob.data[key])
            for key in mob.pointlike_uniform_keys:
                mob.uniforms.apply(key, moved)
            if box is not None:
                corners = moved(box[::2].copy())
                box[0], box[2] = corners.min(0), corners.max(0)
                box[1] = (box[0] + box[2]) / 2

        if not works_on_bounding_box:
            self.refresh_bounding_box(recurse_down=True)
        else:
            for parent in self.parents:
                parent.refresh_bounding_box()
        return self

    def apply_points_function(
        self,
        func: Callable[[np.ndarray], np.ndarray],
        about_point: Vect3 | None = None,
        about_edge: Vect3 = ORIGIN,
        works_on_bounding_box: bool = False
    ) -> Self:
        if about_point is None and about_edge is not None:
            about_point = self.get_bounding_box_point(about_edge)

        def moved(points: Vect3Array) -> Vect3Array:
            if about_point is None:
                return func(points)
            return func(points - about_point) + about_point

        for mob in self.get_family():
            # Asked for before the points move, since a stale one is worked out from
            # them, and moving it is only right for the box the points had
            box = mob.get_bounding_box() if works_on_bounding_box else None
            if mob.has_points():
                # Not known to be affine, so it needs the points themselves
                mob._bake_transform()
                for key in mob.pointlike_data_keys:
                    mob.data[key] = moved(mob.data[key])
            for key in mob.pointlike_uniform_keys:
                mob.uniforms.apply(key, moved)
            if box is not None:
                # Re-derive the corners, since a negative factor swaps which is which
                corners = moved(box[::2].copy())
                box[0], box[2] = corners.min(0), corners.max(0)
                box[1] = (box[0] + box[2]) / 2

        if not works_on_bounding_box:
            self.refresh_bounding_box(recurse_down=True)
        else:
            for parent in self.parents:
                parent.refresh_bounding_box()
        return self

    def match_points(self, mobject: Mobject) -> Self:
        if self.keeps_transform != mobject.keeps_transform:
            return self.set_points(mobject.get_points())
        self.resize_points(len(mobject.data), resize_func=resize_preserving_order)
        for key, other_key in zip(self.pointlike_data_keys, mobject.pointlike_data_keys):
            self.data[key] = mobject.data[other_key]
        if self.keeps_transform:
            if "normal" in self.data and "normal" in mobject.data:
                self.data["normal"] = mobject.data["normal"]
            self._match_transform(mobject)
        return self

    def _match_transform(self, mobject: Mobject) -> None:
        model = mobject.uniforms["model"]
        # A write would count as a change of the uniforms
        if not np.array_equal(self.uniforms["model"], model):
            self.uniforms["model"] = model
            self.refresh_bounding_box()

    # Others related to points

    def get_points(self) -> Vect3Array:
        """
        The points in the world, read-only: change them with set_points. Where a transform
        is kept, data holds the mesh in its own coordinates instead.
        """
        if self._is_moved():
            return self.data.placed(self.point_key, self.uniforms["model"])
        points = self.data[self.point_key]
        points.flags.writeable = False
        return points

    def clear_points(self) -> Self:
        self.resize_points(0)
        return self

    def get_num_points(self) -> int:
        return len(self.data)

    def get_all_points(self) -> Vect3Array:
        if self.submobjects:
            return np.vstack([sm.get_points() for sm in self.get_family()])
        else:
            return self.get_points()

    def has_points(self) -> bool:
        return len(self.data) > 0

    def get_bounding_box(self) -> Vect3Array:
        if self._needs_new_bounding_box:
            self.bounding_box[:] = self.compute_bounding_box()
            self._needs_new_bounding_box = False
        return self.bounding_box

    def _points_to_bound(self) -> Vect3Array:
        """The points, or for a moved mesh two corners around them."""
        if not (self._is_moved() and len(self.data)):
            return self.get_points()
        from phanimlib import _phanim
        offset = self.data.dtype.fields[self.point_key][1]
        return np.asarray(_phanim.geometry_transformed_bounds(
            self.data.bytes, self.data.dtype.itemsize, offset,
            np.ascontiguousarray(self.uniforms["model"]).ravel(),
        ), dtype=np.float32).reshape((2, 3))

    def compute_bounding_box(self) -> Vect3Array:
        all_points = np.vstack([
            self._points_to_bound(),
            *(
                mob.get_bounding_box()
                for mob in self.get_family()[1:]
                if mob.has_points()
            )
        ])
        if len(all_points) == 0:
            return np.zeros((3, self.dim))
        from phanimlib._engine import geometry
        result = geometry.bounds(all_points)
        if result is not None:
            mins, maxs = result
            mids = (mins + maxs) / 2
            return np.array([mins, mids, maxs])
        # Lower left and upper right corners
        mins = all_points.min(0)
        maxs = all_points.max(0)
        mids = (mins + maxs) / 2
        return np.array([mins, mids, maxs])

    def refresh_bounding_box(
        self,
        recurse_down: bool = False,
        recurse_up: bool = True
    ) -> Self:
        for mob in self.get_family(recurse_down):
            mob._needs_new_bounding_box = True
        if recurse_up:
            for parent in self.parents:
                parent.refresh_bounding_box()
        return self

    def are_points_touching(
        self,
        points: Vect3Array,
        buff: float = 0
    ) -> np.ndarray:
        bb = self.get_bounding_box()
        mins = (bb[0] - buff)
        maxs = (bb[2] + buff)
        return ((points >= mins) * (points <= maxs)).all(1)

    def is_point_touching(
        self,
        point: Vect3,
        buff: float = 0
    ) -> bool:
        return self.are_points_touching(np.array(point, ndmin=2), buff)[0]

    def is_touching(self, mobject: Mobject, buff: float = 1e-2) -> bool:
        bb1 = self.get_bounding_box()
        bb2 = mobject.get_bounding_box()
        return not any((
            (bb2[2] < bb1[0] - buff).any(),  # E.g. Right of mobject is left of self's left
            (bb2[0] > bb1[2] + buff).any(),  # E.g. Left of mobject is right of self's right
        ))

    # Family matters

    def __getitem__(self, value: int | slice) -> Mobject:
        if isinstance(value, slice):
            GroupClass = self.get_group_class()
            return GroupClass(*self.split().__getitem__(value))
        return self.split().__getitem__(value)

    def __iter__(self) -> Iterator[Self]:
        return iter(self.split())

    def __len__(self) -> int:
        return len(self.split())

    def split(self) -> list[Self]:
        return self.submobjects

    def note_changed_family(self, only_changed_order=False) -> Self:
        handle = self.__dict__.get("_engine_handle")
        if handle is not None:
            _engine_storage.core().storage_touch_tree()
        if not only_changed_order:
            self.refresh_has_updater_status()
            self.refresh_bounding_box()
        for parent in self.parents:
            parent.note_changed_family()
        if handle is not None and not only_changed_order and isinstance(self, PBRGroup):
            self._sync()
        return self

    def get_family(self, recurse: bool = True) -> list[Mobject]:
        if not recurse:
            return [self]
        handle = self.__dict__.get("_engine_handle")
        if handle is None:
            snapshot_family = self.__dict__.get("_snapshot_family")
            if snapshot_family is not None:
                return list(snapshot_family)
            return [self]
        ids = _engine_storage.core().storage_family(handle, True) or [handle]
        result = []
        for member_handle in ids:
            if member_handle == handle:
                result.append(self)
            else:
                member = _engine_storage.resolve(member_handle)
                if member is not None:
                    result.append(member)
        return result

    def family_members_with_points(self) -> list[Mobject]:
        return [m for m in self.get_family() if len(m.data) > 0]

    def get_ancestors(self, extended: bool = False) -> list[Mobject]:
        """
        Returns parents, grandparents, etc.
        Order of result should be from higher members of the hierarchy down.

        If extended is set to true, it includes the ancestors of all family members,
        e.g. any other parents of a submobject
        """
        ancestors = []
        to_process = list(self.get_family(recurse=extended))
        excluded = set(to_process)
        while to_process:
            for p in to_process.pop().parents:
                if p not in excluded:
                    ancestors.append(p)
                    to_process.append(p)
        # Ensure mobjects highest in the hierarchy show up first
        ancestors.reverse()
        # Remove list redundancies while preserving order
        return list(dict.fromkeys(ancestors))

    def add(self, *mobjects: Mobject) -> Self:
        if self in mobjects:
            raise Exception("Mobject cannot contain self")
        for mobject in mobjects:
            if mobject not in self.submobjects:
                self.submobjects.append(mobject)
            if self not in mobject.parents:
                mobject.parents.append(self)
        self.note_changed_family()
        return self

    def remove(
        self,
        *to_remove: Mobject,
        reassemble: bool = True,
        recurse: bool = True
    ) -> Self:
        for parent in self.get_family(recurse):
            for child in to_remove:
                if child in parent.submobjects:
                    parent.submobjects.remove(child)
                if parent in child.parents:
                    child.parents.remove(parent)
            if reassemble:
                parent.note_changed_family()
        return self

    def clear(self) -> Self:
        self.remove(*self.submobjects, recurse=False)
        return self

    def add_to_back(self, *mobjects: Mobject) -> Self:
        self.set_submobjects(list_update(mobjects, self.submobjects))
        return self

    def replace_submobject(self, index: int, new_submob: Mobject) -> Self:
        # The engine's replace_child moves both links; removing the old parent
        # first would drop the child from submobjects and shift the index.
        self.submobjects[index] = new_submob
        self.note_changed_family()
        return self

    def insert_submobject(self, index: int, new_submob: Mobject) -> Self:
        self.submobjects.insert(index, new_submob)
        self.note_changed_family()
        return self

    def set_submobjects(self, submobject_list: list[Mobject]) -> Self:
        if self.submobjects == submobject_list:
            return self
        self.clear()
        self.add(*submobject_list)
        return self

    def digest_mobject_attrs(self) -> Self:
        """
        Ensures all attributes which are mobjects are included
        in the submobjects list.
        """
        mobject_attrs = [x for x in list(self.__dict__.values()) if isinstance(x, Mobject)]
        self.set_submobjects(list_update(self.submobjects, mobject_attrs))
        return self

    # Submobject organization

    def arrange(
        self,
        direction: Vect3 = RIGHT,
        center: bool = True,
        **kwargs
    ) -> Self:
        for m1, m2 in zip(self.submobjects, self.submobjects[1:]):
            m2.next_to(m1, direction, **kwargs)
        if center:
            self.center()
        return self

    def arrange_in_grid(
        self,
        n_rows: int | None = None,
        n_cols: int | None = None,
        buff: float | None = None,
        h_buff: float | None = None,
        v_buff: float | None = None,
        buff_ratio: float | None = None,
        h_buff_ratio: float = 0.5,
        v_buff_ratio: float = 0.5,
        aligned_edge: Vect3 = ORIGIN,
        fill_rows_first: bool = True
    ) -> Self:
        submobs = self.submobjects
        n_submobs = len(submobs)
        if n_rows is None:
            n_rows = int(np.sqrt(n_submobs)) if n_cols is None else -(-n_submobs // n_cols)
        if n_cols is None:
            n_cols = -(-n_submobs // n_rows)  # Rounded up, so as to need no further row

        if buff is not None:
            h_buff = buff
            v_buff = buff
        else:
            if buff_ratio is not None:
                v_buff_ratio = buff_ratio
                h_buff_ratio = buff_ratio
            if h_buff is None:
                h_buff = h_buff_ratio * self[0].get_width()
            if v_buff is None:
                v_buff = v_buff_ratio * self[0].get_height()

        x_unit = h_buff + max([sm.get_width() for sm in submobs])
        y_unit = v_buff + max([sm.get_height() for sm in submobs])

        for index, sm in enumerate(submobs):
            if fill_rows_first:
                x, y = index % n_cols, index // n_cols
            else:
                x, y = index // n_rows, index % n_rows
            sm.move_to(ORIGIN, aligned_edge)
            sm.shift(x * x_unit * RIGHT + y * y_unit * DOWN)
        self.center()
        return self

    def arrange_to_fit_dim(self, length: float, dim: int, about_edge=ORIGIN) -> Self:
        ref_point = self.get_bounding_box_point(about_edge)
        n_submobs = len(self.submobjects)
        if n_submobs <= 1:
            return self
        total_length = sum(sm.length_over_dim(dim) for sm in self.submobjects)
        buff = (length - total_length) / (n_submobs - 1)
        vect = np.zeros(self.dim)
        vect[dim] = 1
        x = 0
        for submob in self.submobjects:
            submob.set_coord(x, dim, -vect)
            x += submob.length_over_dim(dim) + buff
        self.move_to(ref_point, about_edge)
        return self

    def arrange_to_fit_width(self, width: float, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(width, 0, about_edge)

    def arrange_to_fit_height(self, height: float, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(height, 1, about_edge)

    def arrange_to_fit_depth(self, depth: float, about_edge=ORIGIN) -> Self:
        return self.arrange_to_fit_dim(depth, 2, about_edge)

    def sort(
        self,
        point_to_num_func: Callable[[np.ndarray], float] = lambda p: p[0],
        submob_func: Callable[[Mobject]] | None = None
    ) -> Self:
        if submob_func is not None:
            self.submobjects.sort(key=submob_func)
        else:
            self.submobjects.sort(key=lambda m: point_to_num_func(m.get_center()))
        self.note_changed_family(only_changed_order=True)
        return self

    def shuffle(self, recurse: bool = False) -> Self:
        if recurse:
            for submob in self.submobjects:
                submob.shuffle(recurse=True)
        random.shuffle(self.submobjects)
        self.note_changed_family(only_changed_order=True)
        return self

    def reverse_submobjects(self) -> Self:
        self.submobjects.reverse()
        self.note_changed_family(only_changed_order=True)
        return self

    # Copying and serialization

    # Snapshot protocol hooks. Types that keep extra state in Python or need
    # special handling during a snapshot copy override these.
    _snapshot_native_shell = True

    def _snapshot_extra_equal(self, snapshot_mob: Mobject) -> bool:
        """Whether Python-only state matches a previous snapshot shell."""
        if not isinstance(snapshot_mob, Mobject):
            return False
        left = self.__dict__
        right = snapshot_mob.__dict__
        skip = _SNAPSHOT_SKIP_ATTRS
        simple = (str, int, float, bool, type(None))
        missing = object()
        seen = set()
        for attr, left_value in left.items():
            if attr in skip:
                continue
            if isinstance(left_value, np.ndarray):
                right_value = right.get(attr, missing)
                if not isinstance(right_value, np.ndarray):
                    return False
                if left_value.dtype != right_value.dtype:
                    return False
                if left_value.shape != right_value.shape:
                    return False
                if not np.array_equal(left_value, right_value):
                    return False
                seen.add(attr)
            elif isinstance(left_value, simple):
                if right.get(attr, missing) != left_value:
                    return False
                seen.add(attr)
        for attr, right_value in right.items():
            if attr in skip or attr in seen:
                continue
            if isinstance(right_value, np.ndarray) or isinstance(right_value, simple):
                return False
        return True

    # What the timeline records of a type beyond its buffers and plain attributes, see
    # _engine/frames.py. A type with such state overrides all of these.

    def _timeline_extra(self):
        """A copy of that state, or None where there is none."""
        return None

    def _timeline_extra_is(self, extra) -> bool:
        """Whether the state is still what `_timeline_extra` gave."""
        return self._timeline_extra() == extra

    def _timeline_extra_restore(self, extra) -> None:
        """Put the state back."""

    def _timeline_extra_for(self, extra, partner: Callable[[int], Mobject | None]):
        """
        The state of a mobject from before a reload, as this one would have it, or None if
        it has no such state. `partner` gives the mobject which stands for the one with
        that engine handle. Override this where the state names other mobjects.
        """
        return extra

    def _timeline_extra_to_copy(self, extra, copies: dict[int, Mobject]) -> None:
        """Give the state to this read-only copy of a recorded mobject.

        `copies` are the copies made of the whole tree, by the engine handle of
        what they were made from.
        """

    @staticmethod
    def stash_mobject_pointers(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            uncopied_attrs = ["parents", "target", "saved_state"]
            stash = dict()
            for attr in uncopied_attrs:
                if hasattr(self, attr):
                    value = getattr(self, attr)
                    stash[attr] = value
                    # parents is a tree proxy backed by the engine, not a list: it is
                    # replaced in the instance dict so that neither __setattr__ nor a
                    # slice assignment touches the real parent links.
                    null_value = [] if attr == "parents" else None
                    object.__setattr__(self, attr, null_value)
            try:
                return func(self, *args, **kwargs)
            finally:
                for attr, value in stash.items():
                    object.__setattr__(self, attr, value)
        return wrapper

    @stash_mobject_pointers
    def serialize(self) -> bytes:
        return pickle.dumps(self)

    def deserialize(self, data: bytes) -> Self:
        self.become(pickle.loads(data))
        return self

    @stash_mobject_pointers
    def deepcopy(self) -> Self:
        return copy.deepcopy(self)

    def copy(self, deep: bool = False) -> Self:
        if deep:
            return self.deepcopy()

        result = copy.copy(self)

        result.parents = []
        result.target = None
        result.saved_state = None

        # copy.copy is only a shallow copy, so the internal
        # data which are numpy arrays or other mobjects still
        # need to be further copied.
        result.data = self.data.copy()
        result.uniforms = self.uniforms.copy()
        result.textures = {name: src.copy() for name, src in self.textures.items()}
        # A PBR binding belongs to the live group that made it, so a copy
        # starts with no bindings and keeps only the pre-PBR values to restore.
        if hasattr(self, "_pbr_stack"):
            result._pbr_stack = []
        if hasattr(self, "_pbr_original"):
            result._pbr_original = tuple(
                None if value is None else value.copy()
                for value in self._pbr_original
            )
        if hasattr(self, "_pbr_override_original"):
            result._pbr_override_original = tuple(
                None if value is None else value.copy()
                for value in self._pbr_override_original
            )
        if hasattr(self, "_rt_stack"):
            result._rt_stack = []
        if hasattr(self, "_rt_original"):
            result._rt_original = (
                self._rt_original[0].copy(),
                self._rt_original[1].copy(),
                self._rt_original[2],
                self._rt_original[3],
            )
        if hasattr(self, "_shader_style_slots"):
            result._shader_style_slots = set(self._shader_style_slots)
        if hasattr(self, "_shader_style_owners"):
            result._shader_style_owners = dict(self._shader_style_owners)
        if hasattr(self, "_applied_style_modifiers"):
            result._applied_style_modifiers = list(self._applied_style_modifiers)

        # Instead of adding using result.add, which does some checks for updating
        # updater statues and bounding box, just directly modify the family-related
        # lists. Setting submobjects already links each child's parents and the
        # family list in the engine store, so neither is redone here.
        result.submobjects = [sm.copy() for sm in self.submobjects]

        # Similarly, instead of calling match_updaters, since we know the status
        # won't have changed, just directly match.
        result.updaters = list(self.updaters)

        # Listeners call back with the mobject they were added to, so a copy has none
        result.event_listners = []

        family = self.get_family()
        for attr, value in self.__dict__.items():
            if isinstance(value, Mobject) and value is not self:
                if value in family:
                    setattr(result, attr, result.family[family.index(value)])
            elif isinstance(value, np.ndarray):
                setattr(result, attr, value.copy())
        return result

    def generate_target(self, use_deepcopy: bool = False) -> Self:
        self.target = self.copy(deep=use_deepcopy)
        self.target.saved_state = self.saved_state
        return self.target

    def save_state(self, use_deepcopy: bool = False) -> Self:
        self.saved_state = self.copy(deep=use_deepcopy)
        self.saved_state.target = self.target
        return self

    def restore(self) -> Self:
        if not hasattr(self, "saved_state") or self.saved_state is None:
            raise Exception("Trying to restore without having saved")
        self.become(self.saved_state)
        return self

    def _adopt_submobject_order(self, source: Mobject) -> None:
        """
        Puts the children in the order the source has them, matching by the live
        node each snapshot shell was taken from rather than by position. A plain
        copy carries no such identity, and keeps the positional order.
        """
        source_children = source.submobjects
        target_children = self.submobjects
        if not source_children or len(source_children) != len(target_children):
            return
        remaining = {id(child): child for child in target_children}
        ordered = []
        for source_child in source_children:
            ref = source_child.__dict__.get("_snapshot_source")
            live = ref() if ref is not None else None
            if live is None or remaining.pop(id(live), None) is None:
                # Identity is incomplete, so there is no defined reorder
                return
            ordered.append(live)
        if ordered != list(target_children):
            self.set_submobjects(ordered)
        for live_child, source_child in zip(ordered, source_children):
            live_child._adopt_submobject_order(source_child)

    def become(self, mobject: Mobject, match_updaters=False) -> Self:
        """
        Edit all data and submobjects to be idential
        to another mobject
        """
        self._adopt_submobject_order(mobject)
        self.align_family(mobject)
        family1 = self.get_family()
        family2 = mobject.get_family()
        from phanimlib._engine.frames import restore_array

        for sm1, sm2 in zip(family1, family2):
            if getattr(sm2.data, "_snapshot_blob_id", None) is not None:
                if not restore_array(sm1, sm2.data, uniforms=False):
                    sm1._become_data(sm2)
            else:
                sm1._become_data(sm2)
            if getattr(sm2.uniforms, "_snapshot_blob_id", None) is not None:
                if not restore_array(sm1, sm2.uniforms, uniforms=True):
                    sm1.set_uniforms(sm2.uniforms)
            else:
                sm1.set_uniforms(sm2.uniforms)
            sm1.bounding_box[:] = sm2.bounding_box
            sm1.pointlike_uniform_keys = sm2.pointlike_uniform_keys
            sm1.shader_file = sm2.shader_file
            sm1.textures = {name: src.copy() for name, src in sm2.textures.items()}
            sm1.texture_filter = sm2.texture_filter
            sm1.depth_test = sm2.depth_test
            if sm1.shader_code_replacements != sm2.shader_code_replacements:
                sm1.shader_code_replacements = dict(sm2.shader_code_replacements)
            if hasattr(sm2, "shader_code_target"):
                sm1.shader_code_target = sm2.shader_code_target
            elif hasattr(sm1, "shader_code_target"):
                del sm1.shader_code_target
            sm1._needs_new_bounding_box = sm2._needs_new_bounding_box
            if hasattr(sm2, "_applied_style_modifiers"):
                sm1._applied_style_modifiers = list(sm2._applied_style_modifiers)
            if hasattr(sm2, "_shader_style_slots"):
                sm1._shader_style_slots = set(sm2._shader_style_slots)
            elif hasattr(sm1, "_shader_style_slots"):
                del sm1._shader_style_slots
            if hasattr(sm2, "_shader_style_owners"):
                sm1._shader_style_owners = dict(sm2._shader_style_owners)
            elif hasattr(sm1, "_shader_style_owners"):
                del sm1._shader_style_owners
            if getattr(sm2, "_is_style_decoration", False):
                sm1._is_style_decoration = True
            if (
                hasattr(sm1, "_pbr_override")
                and not hasattr(sm2, "_pbr_override")
            ):
                del sm1._pbr_override
                if hasattr(sm1, "_pbr_override_original"):
                    del sm1._pbr_override_original
            if hasattr(sm1, "_rt_explicit") and not hasattr(sm2, "_rt_explicit"):
                del sm1._rt_explicit
            # Restore extra Python state captured by copy(): ndarray attributes
            # and simple immutable values (custom subclasses rely on these for
            # timeline snapshots and restore).
            for attr, value in sm2.__dict__.items():
                if attr in _SNAPSHOT_SKIP_ATTRS:
                    continue
                if isinstance(value, np.ndarray):
                    current = getattr(sm1, attr, None)
                    if (
                        isinstance(current, np.ndarray)
                        and current.shape == value.shape
                        and current.dtype == value.dtype
                    ):
                        current[...] = value
                    else:
                        setattr(sm1, attr, value.copy())
                elif isinstance(value, (str, int, float, bool, type(None))):
                    # Most are the very object already held, and assigning costs
                    if attr not in sm1.__dict__ or sm1.__dict__[attr] is not value:
                        setattr(sm1, attr, value)
        # Make sure named family members carry over
        for attr, value in list(mobject.__dict__.items()):
            if isinstance(value, Mobject) and value in family2:
                setattr(self, attr, family1[family2.index(value)])
        if match_updaters:
            self.match_updaters(mobject)
        return self

    def _become_data(self, mobject: Mobject) -> None:
        if self.point_key == mobject.point_key:
            self.set_data(mobject.data)
            return
        # A plain mobject standing in for a surface, or the other way about
        self.resize_points(len(mobject.data))
        if not len(mobject.data):
            return
        for key in mobject.data.keys():
            if key != mobject.point_key and key in self.data:
                self.data[key] = mobject.data[key]
        self.data[self.point_key] = (
            mobject.data[mobject.point_key] if self.keeps_transform
            else mobject.get_points()
        )

    def looks_identical(self, mobject: Mobject) -> bool:
        if not self._snapshot_extra_equal(mobject):
            return False
        fam1 = self.family_members_with_points()
        fam2 = mobject.family_members_with_points()
        if len(fam1) != len(fam2):
            return False
        from phanimlib._engine import geometry
        for m1, m2 in zip(fam1, fam2):
            if m1.get_num_points() != m2.get_num_points():
                return False
            if not m1.data.dtype == m2.data.dtype:
                return False
            if getattr(m2.data, "_snapshot_blob_id", None) is not None:
                equal = m2.data.holds(m1.data.bytes)
            else:
                equal = geometry.arrays_equal_f32(m1.data.floats, m2.data.floats)
                if equal is None:
                    equal = np.array_equal(m1.data.floats, m2.data.floats)
            if not equal:
                return False
            if not m1.uniforms.array.dtype == m2.uniforms.array.dtype:
                return False
            if getattr(m2.uniforms, "_snapshot_blob_id", None) is not None:
                equal = m2.uniforms.holds(m1.uniforms.bytes)
            else:
                equal = geometry.arrays_equal_f32(m1.uniforms.floats, m2.uniforms.floats)
                if equal is None:
                    equal = np.array_equal(m1.uniforms.floats, m2.uniforms.floats)
            if not equal:
                return False
        return True

    def has_same_shape_as(self, mobject: Mobject) -> bool:
        # Normalize both point sets by centering and making height 1
        points1, points2 = (
            (m.get_all_points() - m.get_center()) / m.get_height()
            for m in (self, mobject)
        )
        if len(points1) != len(points2):
            return False
        return bool(np.isclose(points1, points2, atol=self.get_width() * 1e-2).all())

    # Creating new Mobjects from this one

    def replicate(self, n: int) -> Self:
        group_class = self.get_group_class()
        return group_class(*(self.copy() for _ in range(n)))

    def get_grid(
        self,
        n_rows: int,
        n_cols: int,
        height: float | None = None,
        width: float | None = None,
        group_by_rows: bool = False,
        group_by_cols: bool = False,
        **kwargs
    ) -> Self:
        """
        Returns a new mobject containing multiple copies of this one
        arranged in a grid
        """
        total = n_rows * n_cols
        grid = self.replicate(total)
        if group_by_cols:
            kwargs["fill_rows_first"] = False
        grid.arrange_in_grid(n_rows, n_cols, **kwargs)
        if height is not None:
            grid.set_height(height)
        if width is not None:
            grid.set_width(width)

        group_class = self.get_group_class()
        if group_by_rows:
            return group_class(*(grid[n:n + n_cols] for n in range(0, total, n_cols)))
        elif group_by_cols:
            return group_class(*(grid[n:n + n_rows] for n in range(0, total, n_rows)))
        else:
            return grid

    # Updating

    def init_updaters(self):
        self.updaters: list[Updater] = list()
        self._has_updaters_in_family: Optional[bool] = False
        self._has_time_based_updaters_in_family: Optional[bool] = False
        self.updating_suspended: bool = False

    def update(
        self,
        dt: float = 0,
        recurse: bool = True,
        frame_rate: float | None = None
    ) -> Self:
        """
        Calls all updaters in the family. Passing in a frame_rate accounts for
        the possibility that dt spans multiple frames, as happens when
        animations are being skipped, in which case time based updaters are
        called once for each frame that dt stands in for.
        """
        if not self.has_updaters() or self.updating_suspended:
            return self
        if recurse:
            for submob in self.submobjects:
                submob.update(dt, recurse, frame_rate)
        if _profiler.active is not None:
            _profiler.run_updaters(_profiler.active, self, dt, frame_rate)
            return self
        for updater in self.updaters:
            updater(self, dt, frame_rate)
        return self

    def get_updaters(self) -> list[UpdateFunction]:
        return [updater.func for updater in self.updaters]

    def add_updater(self, update_func: UpdateFunction, call: bool = True) -> Self:
        self.updaters.append(Updater(update_func))
        self._note_changed_attributes()
        self.refresh_has_updater_status()
        if call:
            self.update(dt=0)
        return self

    def insert_updater(self, update_func: UpdateFunction, index=0):
        self.updaters.insert(index, Updater(update_func))
        self._note_changed_attributes()
        self.refresh_has_updater_status()
        return self

    def remove_updater(self, update_func: UpdateFunction) -> Self:
        self.updaters = [
            updater for updater in self.updaters
            if updater.func is not update_func
        ]
        self.refresh_has_updater_status()
        return self

    def clear_updaters(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.updaters = []
            mob._has_updaters_in_family = None
            mob._has_time_based_updaters_in_family = None
        # Note this also propagates up to any ancestors, which may
        # still have other descendants with updaters
        self.refresh_has_updater_status()
        return self

    def match_updaters(self, mobject: Mobject) -> Self:
        self.updaters = list(mobject.updaters)
        self.refresh_has_updater_status()
        return self

    def suspend_updating(self, recurse: bool = True) -> Self:
        self.updating_suspended = True
        if recurse:
            for submob in self.submobjects:
                submob.suspend_updating(recurse)
        return self

    def resume_updating(self, recurse: bool = True, call_updater: bool = True) -> Self:
        self.updating_suspended = False
        if recurse:
            for submob in self.submobjects:
                # Its updaters are called along with this one's below
                submob.resume_updating(recurse, call_updater=False)
        for parent in self.parents:
            parent.resume_updating(recurse=False, call_updater=False)
        if call_updater:
            self.update(dt=0, recurse=recurse)
        return self

    def has_updaters(self) -> bool:
        if self._has_updaters_in_family is None:
            # Recompute and save
            self._has_updaters_in_family = bool(self.updaters) or any(
                sm.has_updaters() for sm in self.submobjects
            )
        return self._has_updaters_in_family

    def has_time_based_updaters(self) -> bool:
        if self._has_time_based_updaters_in_family is None:
            # Recompute and save
            self._has_time_based_updaters_in_family = any(
                updater.takes_dt
                for mob in self.get_family()
                for updater in mob.updaters
            )
        return self._has_time_based_updaters_in_family

    def refresh_has_updater_status(self) -> Self:
        self._has_updaters_in_family = None
        self._has_time_based_updaters_in_family = None
        for parent in self.parents:
            parent.refresh_has_updater_status()
        return self

    # Check if mark as static or not for camera

    def is_changing(self) -> bool:
        return self._is_animating or self.has_updaters()

    def set_animating_status(self, is_animating: bool, recurse: bool = True) -> Self:
        for mob in (*self.get_family(recurse), *self.get_ancestors()):
            mob._is_animating = is_animating
        return self

    # Transforming operations

    def shift(self, vector: Vect3) -> Self:
        from phanimlib._engine import geometry
        if geometry.enabled():
            matrix = np.eye(self.dim)
            offset = np.asarray(vector, dtype=np.float64)
            if len(offset) == self.dim and self._apply_affine_points(
                matrix, offset, about_edge=None, works_on_bounding_box=True,
            ) is not None:
                return self
        self.apply_points_function(
            lambda points: points + vector,
            about_edge=None,
            works_on_bounding_box=True,
        )
        return self

    def scale(
        self,
        scale_factor: float | npt.ArrayLike,
        min_scale_factor: float = 1e-8,
        about_point: Vect3 | None = None,
        about_edge: Vect3 = ORIGIN
    ) -> Self:
        """
        Default behavior is to scale about the center of the mobject.
        The argument about_edge can be a vector, indicating which side of
        the mobject to scale about, e.g., mob.scale(about_edge = RIGHT)
        scales about mob.get_right().

        Otherwise, if about_point is given a value, scaling is done with
        respect to that point.
        """
        if isinstance(scale_factor, numbers.Number):
            scale_factor = max(scale_factor, min_scale_factor)
        else:
            scale_factor = np.array(scale_factor).clip(min=min_scale_factor)
        from phanimlib._engine import geometry
        if geometry.enabled():
            factor = np.ones(self.dim)
            raw = np.asarray(scale_factor, dtype=np.float64)
            if raw.ndim == 0:
                factor *= float(raw)
            elif raw.shape == (self.dim,):
                factor = raw
            else:
                factor = None
            if factor is not None and self._apply_affine_points(
                np.diag(factor),
                np.zeros(self.dim),
                about_point=about_point,
                about_edge=about_edge,
                works_on_bounding_box=True,
            ) is not None:
                for mob in self.get_family():
                    mob._handle_scale_side_effects(scale_factor)
                return self
        self.apply_points_function(
            lambda points: scale_factor * points,
            about_point=about_point,
            about_edge=about_edge,
            works_on_bounding_box=True,
        )
        for mob in self.get_family():
            mob._handle_scale_side_effects(scale_factor)
        return self

    def _handle_scale_side_effects(self, scale_factor):
        # In case subclasses, such as DecimalNumber, need to make
        # any other changes when the size gets altered
        pass

    def stretch(self, factor: float, dim: int, **kwargs) -> Self:
        factors = np.ones(self.dim)
        factors[dim] = factor
        if kwargs.keys() <= {"about_point", "about_edge"} and self._apply_affine_points(
            np.diag(factors),
            np.zeros(self.dim),
            works_on_bounding_box=True,
            **kwargs,
        ) is not None:
            return self

        def func(points):
            return points * factors
        self.apply_points_function(func, works_on_bounding_box=True, **kwargs)
        return self

    def rotate_about_origin(self, angle: float, axis: Vect3 = OUT) -> Self:
        return self.rotate(angle, axis, about_point=ORIGIN)

    def rotate(
        self,
        angle: float,
        axis: Vect3 = OUT,
        about_point: Vect3 | None = None,
        **kwargs
    ) -> Self:
        rot_matrix_T = rotation_matrix_transpose(angle, axis)
        from phanimlib._engine import geometry
        if geometry.enabled() and kwargs.keys() <= {"about_edge", "works_on_bounding_box"}:
            about_edge = kwargs.get("about_edge", ORIGIN)
            works = kwargs.get("works_on_bounding_box", False)
            if self._apply_affine_points(
                np.asarray(rot_matrix_T, dtype=np.float64).T,
                np.zeros(self.dim),
                about_point=about_point,
                about_edge=about_edge,
                works_on_bounding_box=works,
            ) is not None:
                return self
        self.apply_points_function(
            lambda points: np.dot(points, rot_matrix_T),
            about_point,
            **kwargs
        )
        return self

    def flip(self, axis: Vect3 = UP, **kwargs) -> Self:
        return self.rotate(TAU / 2, axis, **kwargs)

    def apply_function(self, function: Callable[[np.ndarray], np.ndarray], **kwargs) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if len(kwargs) == 0:
            kwargs["about_point"] = ORIGIN
        self.apply_points_function(
            lambda points: np.array([function(p) for p in points]),
            **kwargs
        )
        return self

    def apply_function_to_position(self, function: Callable[[np.ndarray], np.ndarray]) -> Self:
        self.move_to(function(self.get_center()))
        return self

    def apply_function_to_submobject_positions(
        self,
        function: Callable[[np.ndarray], np.ndarray]
    ) -> Self:
        for submob in self.submobjects:
            submob.apply_function_to_position(function)
        return self

    def apply_matrix(self, matrix: npt.ArrayLike, **kwargs) -> Self:
        # Default to applying matrix about the origin, not mobjects center
        if ("about_point" not in kwargs) and ("about_edge" not in kwargs):
            kwargs["about_point"] = ORIGIN
        full_matrix = np.identity(self.dim)
        matrix = np.array(matrix)
        full_matrix[:matrix.shape[0], :matrix.shape[1]] = matrix
        from phanimlib._engine import geometry
        if geometry.enabled() and kwargs.keys() <= {"about_point", "about_edge", "works_on_bounding_box"}:
            if self._apply_affine_points(
                full_matrix,
                np.zeros(self.dim),
                about_point=kwargs.get("about_point"),
                about_edge=kwargs.get("about_edge", ORIGIN),
                works_on_bounding_box=kwargs.get("works_on_bounding_box", False),
            ) is not None:
                return self
        self.apply_points_function(
            lambda points: np.dot(points, full_matrix.T),
            **kwargs
        )
        return self

    def apply_complex_function(self, function: Callable[[complex], complex], **kwargs) -> Self:
        def R3_func(point):
            x, y, z = point
            xy_complex = function(complex(x, y))
            return [
                xy_complex.real,
                xy_complex.imag,
                z
            ]
        return self.apply_function(R3_func, **kwargs)

    def wag(
        self,
        direction: Vect3 = RIGHT,
        axis: Vect3 = DOWN,
        wag_factor: float = 1.0
    ) -> Self:
        for mob in self.family_members_with_points():
            alphas = np.dot(mob.get_points(), np.transpose(axis))
            alphas -= min(alphas)
            alphas /= max(alphas)
            alphas = alphas**wag_factor
            mob.set_points(mob.get_points() + np.dot(
                alphas.reshape((len(alphas), 1)),
                np.array(direction).reshape((1, mob.dim))
            ))
        return self

    # Positioning methods

    def center(self) -> Self:
        self.shift(-self.get_center())
        return self

    def align_on_border(
        self,
        direction: Vect3,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        """
        Direction just needs to be a vector pointing towards side or
        corner in the 2d plane.
        """
        target_point = np.sign(direction) * (FRAME_X_RADIUS, FRAME_Y_RADIUS, 0)
        point_to_align = self.get_bounding_box_point(direction)
        shift_val = target_point - point_to_align - buff * np.array(direction)
        shift_val = shift_val * abs(np.sign(direction))
        self.shift(shift_val)
        return self

    def to_corner(
        self,
        corner: Vect3 = LEFT + DOWN,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        return self.align_on_border(corner, buff)

    def to_edge(
        self,
        edge: Vect3 = LEFT,
        buff: float = DEFAULT_MOBJECT_TO_EDGE_BUFF
    ) -> Self:
        return self.align_on_border(edge, buff)

    def next_to(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = RIGHT,
        buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFF,
        aligned_edge: Vect3 = ORIGIN,
        submobject_to_align: Mobject | None = None,
        index_of_submobject_to_align: int | slice | None = None,
        coor_mask: Vect3 = np.array([1, 1, 1]),
    ) -> Self:
        if isinstance(mobject_or_point, Mobject):
            mob = mobject_or_point
            if index_of_submobject_to_align is not None:
                target_aligner = mob[index_of_submobject_to_align]
            else:
                target_aligner = mob
            target_point = target_aligner.get_bounding_box_point(
                aligned_edge + direction
            )
        else:
            target_point = mobject_or_point
        if submobject_to_align is not None:
            aligner = submobject_to_align
        elif index_of_submobject_to_align is not None:
            aligner = self[index_of_submobject_to_align]
        else:
            aligner = self
        point_to_align = aligner.get_bounding_box_point(aligned_edge - direction)
        self.shift((target_point - point_to_align + buff * direction) * coor_mask)
        return self

    def shift_onto_screen(self, **kwargs) -> Self:
        space_lengths = [FRAME_X_RADIUS, FRAME_Y_RADIUS]
        for vect in UP, DOWN, LEFT, RIGHT:
            dim = np.argmax(np.abs(vect))
            buff = kwargs.get("buff", DEFAULT_MOBJECT_TO_EDGE_BUFF)
            max_val = space_lengths[dim] - buff
            edge_center = self.get_edge_center(vect)
            if np.dot(edge_center, vect) > max_val:
                self.to_edge(vect, **kwargs)
        return self

    def is_off_screen(self) -> bool:
        if self.get_left()[0] > FRAME_X_RADIUS:
            return True
        if self.get_right()[0] < -FRAME_X_RADIUS:
            return True
        if self.get_bottom()[1] > FRAME_Y_RADIUS:
            return True
        if self.get_top()[1] < -FRAME_Y_RADIUS:
            return True
        return False

    def stretch_about_point(self, factor: float, dim: int, point: Vect3) -> Self:
        return self.stretch(factor, dim, about_point=point)

    def stretch_in_place(self, factor: float, dim: int) -> Self:
        # Now redundant with stretch
        return self.stretch(factor, dim)

    def rescale_to_fit(self, length: float, dim: int, stretch: bool = False, **kwargs) -> Self:
        old_length = self.length_over_dim(dim)
        if old_length == 0:
            return self
        if stretch:
            self.stretch(length / old_length, dim, **kwargs)
        else:
            self.scale(length / old_length, **kwargs)
        return self

    def stretch_to_fit_width(self, width: float, **kwargs) -> Self:
        return self.rescale_to_fit(width, 0, stretch=True, **kwargs)

    def stretch_to_fit_height(self, height: float, **kwargs) -> Self:
        return self.rescale_to_fit(height, 1, stretch=True, **kwargs)

    def stretch_to_fit_depth(self, depth: float, **kwargs) -> Self:
        return self.rescale_to_fit(depth, 2, stretch=True, **kwargs)

    def set_width(self, width: float, stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(width, 0, stretch=stretch, **kwargs)

    def set_height(self, height: float, stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(height, 1, stretch=stretch, **kwargs)

    def set_depth(self, depth: float, stretch: bool = False, **kwargs) -> Self:
        return self.rescale_to_fit(depth, 2, stretch=stretch, **kwargs)

    def set_max_width(self, max_width: float, **kwargs) -> Self:
        if self.get_width() > max_width:
            self.set_width(max_width, **kwargs)
        return self

    def set_max_height(self, max_height: float, **kwargs) -> Self:
        if self.get_height() > max_height:
            self.set_height(max_height, **kwargs)
        return self

    def set_max_depth(self, max_depth: float, **kwargs) -> Self:
        if self.get_depth() > max_depth:
            self.set_depth(max_depth, **kwargs)
        return self

    def set_min_width(self, min_width: float, **kwargs) -> Self:
        if self.get_width() < min_width:
            self.set_width(min_width, **kwargs)
        return self

    def set_min_height(self, min_height: float, **kwargs) -> Self:
        if self.get_height() < min_height:
            self.set_height(min_height, **kwargs)
        return self

    def set_min_depth(self, min_depth: float, **kwargs) -> Self:
        if self.get_depth() < min_depth:
            self.set_depth(min_depth, **kwargs)
        return self

    def set_shape(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        depth: Optional[float] = None,
        **kwargs
    ) -> Self:
        if width is not None:
            self.set_width(width, stretch=True, **kwargs)
        if height is not None:
            self.set_height(height, stretch=True, **kwargs)
        if depth is not None:
            self.set_depth(depth, stretch=True, **kwargs)
        return self

    def set_coord(self, value: float, dim: int, direction: Vect3 = ORIGIN) -> Self:
        curr = self.get_coord(dim, direction)
        shift_vect = np.zeros(self.dim)
        shift_vect[dim] = value - curr
        self.shift(shift_vect)
        return self

    def set_x(self, x: float, direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(x, 0, direction)

    def set_y(self, y: float, direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(y, 1, direction)

    def set_z(self, z: float, direction: Vect3 = ORIGIN) -> Self:
        return self.set_coord(z, 2, direction)

    def set_z_index(self, z_index: int, recurse=True) -> Self:
        for mob in self.get_family(recurse):
            mob.z_index = z_index
        return self

    def space_out_submobjects(self, factor: float = 1.5, **kwargs) -> Self:
        self.scale(factor, **kwargs)
        for submob in self.submobjects:
            submob.scale(1. / factor)
        return self

    def move_to(
        self,
        point_or_mobject: Mobject | Vect3,
        aligned_edge: Vect3 = ORIGIN,
        coor_mask: Vect3 = np.array([1, 1, 1])
    ) -> Self:
        if isinstance(point_or_mobject, Mobject):
            target = point_or_mobject.get_bounding_box_point(aligned_edge)
        else:
            target = point_or_mobject
        point_to_align = self.get_bounding_box_point(aligned_edge)
        self.shift((target - point_to_align) * coor_mask)
        return self

    def replace(self, mobject: Mobject, dim_to_match: int = 0, stretch: bool = False) -> Self:
        if not mobject.get_num_points() and not mobject.submobjects:
            self.scale(0)
            return self
        if stretch:
            for i in range(self.dim):
                self.rescale_to_fit(mobject.length_over_dim(i), i, stretch=True)
        else:
            self.rescale_to_fit(
                mobject.length_over_dim(dim_to_match),
                dim_to_match,
                stretch=False
            )
        self.shift(mobject.get_center() - self.get_center())
        return self

    def surround(
        self,
        mobject: Mobject,
        dim_to_match: int = 0,
        stretch: bool = False,
        buff: float = MED_SMALL_BUFF
    ) -> Self:
        self.replace(mobject, dim_to_match, stretch)
        length = mobject.length_over_dim(dim_to_match)
        self.scale((length + buff) / length)
        return self

    def put_start_on(self, point: Vect3) -> Self:
        self.shift(point - self.get_start())
        return self

    def put_end_on(self, point: Vect3) -> Self:
        self.shift(point - self.get_end())
        return self

    def put_start_and_end_on(self, start: Vect3, end: Vect3) -> Self:
        curr_start, curr_end = self.get_start_and_end()
        curr_vect = curr_end - curr_start
        if np.all(curr_vect == 0):
            raise Exception("Cannot position endpoints of closed loop")
        target_vect = end - start
        self.scale(
            get_norm(target_vect) / get_norm(curr_vect),
            about_point=curr_start,
        )
        self.rotate(
            angle_of_vector(target_vect) - angle_of_vector(curr_vect),
        )
        self.rotate(
            np.arctan2(curr_vect[2], get_norm(curr_vect[:2])) - np.arctan2(target_vect[2], get_norm(target_vect[:2])),
            axis=np.array([-target_vect[1], target_vect[0], 0]),
        )
        self.shift(start - self.get_start())
        return self

    # Color functions

    def set_rgba_array(
        self,
        rgba_array: npt.ArrayLike,
        name: str = "rgba",
        recurse: bool = False
    ) -> Self:
        for mob in self.get_family(recurse):
            with mob.data.being_written() as data:
                data[name] = rgba_array
        return self

    def set_color_by_rgba_func(
        self,
        func: Callable[[Vect3Array], Vect4Array],
        recurse: bool = True
    ) -> Self:
        """
        Func should accept an (N, 3) array and return an (N, 4) array of RGB values in [0,1]
        """
        for mob in self.get_family(recurse):
            if mob.has_points():
                mob._color_own_points(func)
        return self

    def _color_own_points(self, func: Callable[[Vect3Array], Vect4Array]) -> None:
        self.set_rgba_array(func(self.get_points()))

    def set_color_by_rgb_func(
        self,
        func: Callable[[Vect3Array], Vect3Array],
        opacity: float = 1,
        recurse: bool = True
    ) -> Self:
        """
        Func should accept an (N, 3) array and return an (N, 3) array of RGB values in [0,1]
        """
        def rgba_func(points):
            return np.hstack((func(points), np.full((len(points), 1), opacity)))

        return self.set_color_by_rgba_func(rgba_func, recurse)

    def set_rgba_array_by_color(
        self,
        color: ManimColor | Iterable[ManimColor] | None = None,
        opacity: float | Iterable[float] | None = None,
        name: str = "rgba",
        recurse: bool = True
    ) -> Self:
        for mob in self.get_family(recurse):
            with mob.data.being_written() as data:
                if color is not None:
                    rgbs = np.array(list(map(color_to_rgb, listify(color))))
                    if 1 < len(rgbs):
                        rgbs = resize_with_interpolation(rgbs, len(data))
                    data[name][:, :3] = rgbs
                if opacity is not None:
                    if not isinstance(opacity, (float, int, np.floating)):
                        opacity = resize_with_interpolation(np.array(opacity), len(data))
                    data[name][:, 3] = opacity
        return self

    def set_color(
        self,
        color: ManimColor | Iterable[ManimColor] | None,
        opacity: float | Iterable[float] | None = None,
        recurse: bool = True
    ) -> Self:
        self.set_rgba_array_by_color(color, opacity, recurse=False)
        # Recurse to submobjects differently from how set_rgba_array_by_color
        # in case they implement set_color differently
        if recurse:
            for submob in self.submobjects:
                submob.set_color(color, recurse=True)
        return self

    def set_opacity(
        self,
        opacity: float | Iterable[float] | None,
        recurse: bool = True
    ) -> Self:
        self.set_rgba_array_by_color(color=None, opacity=opacity, recurse=False)
        if recurse:
            for submob in self.submobjects:
                submob.set_opacity(opacity, recurse=True)
        return self

    def set_texture_filter(self, texture_filter: str, recurse: bool = True) -> Self:
        """
        How the images this is drawn with are read between their pixels. The default is
        "linear", but "nearest" can be used to take the nearest pixel, e.g. for scaled
        up pixel art. With "linear", 3D surfaces that are far away read smaller versions
        of their images (mipmaps), so that these do not shimmer.
        """
        check_texture_filter(texture_filter)
        for mob in self.get_family(recurse):
            mob.texture_filter = texture_filter
        return self

    def get_color(self) -> str:
        return _rgb_to_hex_or_color(self.data["rgba"][0, :3])

    def get_opacity(self) -> float:
        return float(self.data["rgba"][0, 3])

    def get_opacities(self) -> float:
        return self.data["rgba"][:, 3]

    def set_color_by_gradient(self, *colors: ManimColor) -> Self:
        if self.has_points():
            self.set_color(colors)
        else:
            self.set_submobject_colors_by_gradient(*colors)
        return self

    def set_submobject_colors_by_gradient(self, *colors: ManimColor, interp_by_hsl=False) -> Self:
        if len(colors) == 0:
            raise Exception("Need at least one color")
        elif len(colors) == 1:
            return self.set_color(*colors)

        # mobs = self.family_members_with_points()
        mobs = self.submobjects
        new_colors = color_gradient(colors, len(mobs), interp_by_hsl=interp_by_hsl)

        for mob, color in zip(mobs, new_colors):
            mob.set_color(color)
        return self

    def fade(self, darkness: float = 0.5, recurse: bool = True) -> Self:
        self.set_opacity(1.0 - darkness, recurse=recurse)
        return self

    def get_shading(self) -> np.ndarray:
        return self.uniforms["shading"]

    def set_shading(
        self,
        reflectiveness: float | None = None,
        gloss: float | None = None,
        shadow: float | None = None,
        recurse: bool = True
    ) -> Self:
        """Set legacy direct-light response: diffuse tint, specular gloss, and back-face darkening."""
        for mob in self.get_family(recurse):
            shading = mob.uniforms["shading"]
            for i, value in enumerate([reflectiveness, gloss, shadow]):
                if value is not None:
                    shading[i] = value
            mob.set_uniform(shading=shading, recurse=False)
        return self

    def get_reflectiveness(self) -> float:
        return self.get_shading()[0]

    def get_gloss(self) -> float:
        return self.get_shading()[1]

    def get_shadow(self) -> float:
        return self.get_shading()[2]

    def set_reflectiveness(self, reflectiveness: float, recurse: bool = True) -> Self:
        self.set_shading(reflectiveness=reflectiveness, recurse=recurse)
        return self

    def set_gloss(self, gloss: float, recurse: bool = True) -> Self:
        self.set_shading(gloss=gloss, recurse=recurse)
        return self

    def set_shadow(self, shadow: float, recurse: bool = True) -> Self:
        self.set_shading(shadow=shadow, recurse=recurse)
        return self

    def get_pbr(self) -> np.ndarray:
        """The PBR material fields: (metallic, roughness, specular, model)."""
        return self.uniforms["pbr_params"]

    def set_pbr(
        self,
        metallic: float | None = None,
        roughness: float | None = None,
        specular: float | None = None,
        enabled: bool | None = None,
        emission: ManimColor | Vect3 | None = None,
        emission_strength: float | None = None,
        recurse: bool = True,
        rt_shadows: bool | None = None,
        rt_ao: bool | None = None,
        rt_reflections: bool | None = None,
        sample_seed: float | None = None,
        transmission: float | None = None,
        ior: float | None = None,
        rt_reflection_samples: int | None = None,
        rt_shadow_samples: int | None = None,
        rt_ao_samples: int | None = None,
        abbe: float | None = None,
        absorption: float | None = None,
        spectral_samples: int | None = None,
        grating_spacing: float | None = None,
        grating_orders: int | None = None,
        grating_efficiency: float | None = None,
        thin_film_thickness: float | None = None,
        thin_film_ior: float | None = None,
        grating_direction: Vect3 | None = None,
        cast_light: bool | None = None,
        cast_shadows: bool | None = None,
        rt_emissive_samples: int | None = None,
    ) -> Self:
        """Set the PBR material fields used instead of the legacy lighting.

        Giving any material field without ``enabled`` turns the PBR path on;
        pass ``enabled=False`` to return the mobject to the legacy path.
        ``specular`` scales the dielectric reflectance from 0 to 0.08, so 0.5
        is the usual glass-like 0.04. ``emission`` is a color (or RGB vector)
        added after the reflected light, scaled by ``emission_strength``.
        ``transmission`` (0 to 1) and ``ior`` (at least 1.0) make glass, which
        bends and tints what is seen through it.

        ``rt_shadows``, ``rt_ao``, ``rt_reflections`` and ``sample_seed`` set
        ``pbr_options`` for ray-traced materials. ``rt_reflection_samples``
        (clamped to 1..32, default 16) sets how many reflection rays a rough
        surface averages; smooth surfaces use one ray. ``rt_shadow_samples``
        and ``rt_ao_samples`` (clamped to 1..32, default 16) set the soft
        shadow and ambient occlusion ray counts. These options do not change
        the PBR model on their own; ray-traced shadows are on by default and
        AO and reflections are opt-in. ``sample_seed`` seeds the deterministic
        ray hash.

        ``abbe`` enables spectral refraction for ray-traced transmission: the
        IOR follows a Cauchy curve derived from the d-line ``ior`` and the Abbe
        number (0 disables it). ``spectral_samples`` (clamped to 1..16, default
        8) is the number of wavelength bands per ray, and ``absorption``
        attenuates transmitted light with distance. These are inert without
        transmission, and the first two also without ray tracing.

        ``grating_spacing`` (nanometres) turns the surface into a diffraction
        grating: transmitted rays spawn into orders following
        ``m * lambda = d * (sin(theta_i) - sin(theta_m))``, with
        ``grating_orders`` (clamped to 0..3) the highest order per side and
        ``grating_efficiency`` (0..1) the share of light moved out of the zero
        order, and ``grating_direction`` the scene vector the orders spread
        along. ``thin_film_thickness`` (nanometres) and ``thin_film_ior`` add a
        thin-film interference coating to the surface reflection. All of these
        are inert without ray tracing; they are approximations, not wave
        optics.

        ``cast_shadows=False`` lets light pass through the mobject, in both
        ray-traced and shadow-map shadows, and leaves it out of ray-traced
        ambient occlusion; mirrors still show it. ``cast_light`` sets whether
        its emission lights other surfaces, and ``rt_emissive_samples``
        (clamped to 0..32, default 16) how many rays the mobject spends on
        the light it receives from emissive surfaces. None of these turns the
        PBR path on.
        """
        # Validate every value before writing, so a rejected call leaves the
        # mobject exactly as it was.
        metallic_value = None if metallic is None else _pbr_unit(metallic, "metallic")
        roughness_value = None if roughness is None else _pbr_unit(roughness, "roughness")
        specular_value = None if specular is None else _pbr_unit(specular, "specular")
        emission_rgb = None if emission is None else _pbr_rgb(emission)
        transmission_value = (
            None if transmission is None else _pbr_unit(transmission, "transmission")
        )
        ior_value = None if ior is None else _pbr_ior(ior)
        strength_value = None
        if emission_strength is not None:
            strength_value = float(emission_strength)
            if not np.isfinite(strength_value) or strength_value < 0:
                raise ValueError(
                    "PBR emission strength must be finite and non-negative"
                )
        seed_value = None
        if sample_seed is not None:
            seed_value = float(sample_seed)
            if not np.isfinite(seed_value):
                raise ValueError("PBR sample_seed must be finite")
        reflection_samples_value = None
        if rt_reflection_samples is not None:
            reflection_samples = float(rt_reflection_samples)
            if not np.isfinite(reflection_samples):
                raise ValueError("PBR rt_reflection_samples must be finite")
            reflection_samples_value = int(
                min(max(round(reflection_samples), 1), 32)
            )
        shadow_samples_value = None
        if rt_shadow_samples is not None:
            shadow_samples = float(rt_shadow_samples)
            if not np.isfinite(shadow_samples):
                raise ValueError("PBR rt_shadow_samples must be finite")
            shadow_samples_value = int(min(max(round(shadow_samples), 1), 32))
        ao_samples_value = None
        if rt_ao_samples is not None:
            ao_samples = float(rt_ao_samples)
            if not np.isfinite(ao_samples):
                raise ValueError("PBR rt_ao_samples must be finite")
            ao_samples_value = int(min(max(round(ao_samples), 1), 32))
        emissive_samples_value = None
        if rt_emissive_samples is not None:
            emissive_samples = float(rt_emissive_samples)
            if not np.isfinite(emissive_samples):
                raise ValueError("PBR rt_emissive_samples must be finite")
            emissive_samples_value = int(min(max(round(emissive_samples), 0), 32))
        light_options_given = (
            cast_light is not None
            or cast_shadows is not None
            or emissive_samples_value is not None
        )
        abbe_value = None
        if abbe is not None:
            abbe_value = float(abbe)
            if not np.isfinite(abbe_value) or abbe_value < 0:
                raise ValueError("PBR abbe must be finite and non-negative")
        absorption_value = None
        if absorption is not None:
            absorption_value = float(absorption)
            if not np.isfinite(absorption_value) or absorption_value < 0:
                raise ValueError("PBR absorption must be finite and non-negative")
        spectral_samples_value = None
        if spectral_samples is not None:
            bands = float(spectral_samples)
            if not np.isfinite(bands):
                raise ValueError("PBR spectral_samples must be finite")
            spectral_samples_value = int(min(max(round(bands), 1), 16))
        grating_spacing_value = (
            None
            if grating_spacing is None
            else _pbr_nonnegative(grating_spacing, "grating spacing")
        )
        grating_orders_value = None
        if grating_orders is not None:
            orders = float(grating_orders)
            if not np.isfinite(orders):
                raise ValueError("PBR grating_orders must be finite")
            grating_orders_value = int(min(max(round(orders), 0), 3))
        grating_efficiency_value = (
            None
            if grating_efficiency is None
            else _pbr_unit(grating_efficiency, "grating efficiency")
        )
        thin_film_thickness_value = (
            None
            if thin_film_thickness is None
            else _pbr_nonnegative(thin_film_thickness, "thin film thickness")
        )
        thin_film_ior_value = (
            None if thin_film_ior is None else _pbr_ior(thin_film_ior)
        )
        grating_direction_value = (
            None
            if grating_direction is None
            else _pbr_direction(grating_direction)
        )
        options_given = any(
            value is not None
            for value in (
                rt_shadows,
                rt_ao,
                rt_reflections,
                reflection_samples_value,
                shadow_samples_value,
                ao_samples_value,
                seed_value,
            )
        )
        explicit_fields = []
        for name, value in (
            ("shadows", rt_shadows),
            ("ao", rt_ao),
            ("reflections", rt_reflections),
            ("sample_seed", seed_value),
            ("shadow_samples", shadow_samples_value),
            ("ao_samples", ao_samples_value),
            ("reflection_samples", reflection_samples_value),
            ("emissive_samples", emissive_samples_value),
        ):
            if value is not None:
                explicit_fields.append(name)
        material_given = (
            any(
                value is not None
                for value in (metallic, roughness, specular, emission, transmission, ior)
            )
            or (strength_value is not None and strength_value > 0)
        )
        inert_options_given = (
            options_given
            or light_options_given
            or abbe_value is not None
            or absorption_value is not None
            or spectral_samples_value is not None
            or grating_spacing_value is not None
            or grating_orders_value is not None
            or grating_efficiency_value is not None
            or thin_film_thickness_value is not None
            or thin_film_ior_value is not None
            or grating_direction_value is not None
        )
        if enabled is None and not inert_options_given:
            enabled = material_given
        elif enabled is None and material_given:
            enabled = True
        for mob in self.get_family(recurse):
            # PBR is world-space lighting, so a fixed-in-frame mobject stays
            # on the legacy path even if it has a surface drawing class.
            if mob.is_fixed_in_frame():
                continue
            params = mob.uniforms["pbr_params"].copy()
            if metallic_value is not None:
                params[0] = metallic_value
            if roughness_value is not None:
                params[1] = roughness_value
            if specular_value is not None:
                params[2] = specular_value
            if enabled is not None:
                params[3] = 1.0 if enabled else 0.0
            mob.set_uniform(pbr_params=params, recurse=False)

            if emission_rgb is not None or strength_value is not None:
                values = mob.uniforms["pbr_emission"].copy()
                if emission_rgb is not None:
                    values[:3] = _written_to_linear(emission_rgb)
                if strength_value is not None:
                    values[3] = strength_value
                mob.set_uniform(pbr_emission=values, recurse=False)

            if (
                transmission_value is not None
                or ior_value is not None
                or reflection_samples_value is not None
                or abbe_value is not None
            ):
                values = mob.uniforms["pbr_transmission"].copy()
                if transmission_value is not None:
                    values[0] = transmission_value
                if ior_value is not None:
                    values[1] = ior_value
                if reflection_samples_value is not None:
                    values[2] = float(reflection_samples_value)
                if abbe_value is not None:
                    values[3] = abbe_value
                mob.set_uniform(pbr_transmission=values, recurse=False)

            needs_samples = (
                shadow_samples_value is not None
                or ao_samples_value is not None
                or spectral_samples_value is not None
                or absorption_value is not None
                or (
                    abbe_value is not None
                    and abbe_value > 0.0
                    and mob.uniforms["pbr_rt_samples"][2] < 1.0
                )
            )
            if needs_samples:
                values = mob.uniforms["pbr_rt_samples"].copy()
                if shadow_samples_value is not None:
                    values[0] = float(shadow_samples_value)
                if ao_samples_value is not None:
                    values[1] = float(ao_samples_value)
                if spectral_samples_value is not None:
                    values[2] = float(spectral_samples_value)
                elif (
                    abbe_value is not None
                    and abbe_value > 0.0
                    and values[2] < 1.0
                ):
                    values[2] = 8.0
                if absorption_value is not None:
                    values[3] = absorption_value
                mob.set_uniform(pbr_rt_samples=values, recurse=False)

            if (
                grating_spacing_value is not None
                or grating_orders_value is not None
                or grating_efficiency_value is not None
                or thin_film_thickness_value is not None
            ):
                values = mob.uniforms["pbr_optics"].copy()
                if grating_spacing_value is not None:
                    values[0] = grating_spacing_value
                if grating_orders_value is not None:
                    values[1] = float(grating_orders_value)
                if grating_efficiency_value is not None:
                    values[2] = grating_efficiency_value
                if thin_film_thickness_value is not None:
                    values[3] = thin_film_thickness_value
                mob.set_uniform(pbr_optics=values, recurse=False)
            if (
                thin_film_ior_value is not None
                or grating_direction_value is not None
            ):
                values = mob.uniforms["pbr_optics_extra"].copy()
                if thin_film_ior_value is not None:
                    values[0] = thin_film_ior_value
                if grating_direction_value is not None:
                    values[1:] = grating_direction_value
                mob.set_uniform(pbr_optics_extra=values, recurse=False)

            if options_given:
                values = mob.uniforms["pbr_options"].copy()
                if rt_shadows is not None:
                    values[0] = 1.0 if rt_shadows else 0.0
                if rt_ao is not None:
                    values[1] = 1.0 if rt_ao else 0.0
                if rt_reflections is not None:
                    values[2] = 1.0 if rt_reflections else 0.0
                if seed_value is not None:
                    values[3] = seed_value
                mob.set_uniform(pbr_options=values, recurse=False)
            if light_options_given:
                values = mob.uniforms["pbr_light_options"].copy()
                if cast_light is not None:
                    values[0] = 1.0 if cast_light else 0.0
                if cast_shadows is not None:
                    values[1] = 1.0 if cast_shadows else 0.0
                if emissive_samples_value is not None:
                    values[2] = float(emissive_samples_value)
                mob.set_uniform(pbr_light_options=values, recurse=False)
            if explicit_fields:
                _mark_rt_explicit(mob, explicit_fields)
        return self

    def clear_ray_tracing_settings(self, fields=None, recurse: bool = True) -> Self:
        """Drop explicit RT fields so a surrounding group default applies.

        ``fields`` is one field name, an iterable of names, or None for every
        field. Without a surrounding group the current uniform values stay;
        there is no earlier state to restore them from.
        """
        if fields is None:
            names = list(RayTracingSettings.FIELDS)
        elif isinstance(fields, str):
            names = [fields]
        else:
            names = [str(name) for name in fields]
        unknown = sorted(set(names) - set(RayTracingSettings.FIELDS))
        if unknown:
            raise ValueError(
                "Unknown ray tracing field(s): " + ", ".join(unknown)
            )
        mask = 0
        for name in names:
            mask |= RayTracingSettings.FIELD_BITS[name]
        for mob in self.get_family(recurse):
            current = getattr(mob, "_rt_explicit", None)
            if current is None:
                continue
            remaining = int(current) & ~mask
            if remaining:
                mob._rt_explicit = remaining
            else:
                del mob._rt_explicit
            _refresh_rt_member(mob)
        return self

    def set_pbr_material(
        self,
        material: PBRMaterial,
        recurse: bool = True,
        override: bool = True,
    ) -> Self:
        """Apply a PBRMaterial to this mobject's eligible 3D family members.

        An override wins over a surrounding PBRGroup's default material until
        clear_pbr_material is called. PBRGroup applies its own material with
        override=False.
        """
        for mob in self.get_family(recurse):
            if not _pbr_eligible(mob):
                continue
            if override and not hasattr(mob, "_pbr_override"):
                # Remember the state before the override, so clearing it
                # without a surrounding group restores the legacy path.
                mob._pbr_override_original = _pbr_capture_state(mob)
            material.apply(mob)
            if override:
                mob._pbr_override = True
        return self

    def clear_pbr_material(self, recurse: bool = True) -> Self:
        """Drop the per-object PBR override, returning to the group default."""
        family = self.get_family(recurse)
        for mob in family:
            # Delete the flag instead of setting it False, so a cleared mobject
            # matches a fresh one in snapshot comparison.
            if hasattr(mob, "_pbr_override"):
                del mob._pbr_override
            original = getattr(mob, "_pbr_override_original", None)
            if original is not None:
                mob.set_uniform(
                    pbr_params=original[0],
                    pbr_emission=original[1],
                    pbr_transmission=original[2],
                    pbr_rt_samples=original[3],
                    pbr_options=original[5],
                    pbr_optics=original[6],
                    pbr_optics_extra=original[7],
                    pbr_light_options=_original_light_options(mob, original),
                    recurse=False,
                )
                _restore_pbr_color(mob, original)
                del mob._pbr_override_original
            _refresh_pbr_member(mob)
        # A surrounding group skipped this member while the override existed,
        # so ask it to bind again now that it is gone.
        groups = {}
        for mob in family:
            for ancestor in mob.get_ancestors():
                if isinstance(ancestor, PBRGroup):
                    groups[id(ancestor)] = ancestor
        for group in groups.values():
            group._sync()
        return self

    # Background rectangle

    def add_background_rectangle(
        self,
        color: ManimColor | None = None,
        opacity: float = 1.0,
        **kwargs
    ) -> Self:
        from phanimlib.mobject.shape_matchers import BackgroundRectangle
        self.background_rectangle = BackgroundRectangle(
            self, color=color,
            fill_opacity=opacity,
            **kwargs
        )
        self.add_to_back(self.background_rectangle)
        return self

    def add_background_rectangle_to_submobjects(self, **kwargs) -> Self:
        for submobject in self.submobjects:
            submobject.add_background_rectangle(**kwargs)
        return self

    def add_background_rectangle_to_family_members_with_points(self, **kwargs) -> Self:
        for mob in self.family_members_with_points():
            mob.add_background_rectangle(**kwargs)
        return self

    # Getters

    def get_bounding_box_point(self, direction: Vect3) -> Vect3:
        bb = self.get_bounding_box()
        indices = (np.sign(direction) + 1).astype(int)
        return np.array([
            bb[indices[i]][i]
            for i in range(3)
        ])

    def get_edge_center(self, direction: Vect3) -> Vect3:
        return self.get_bounding_box_point(direction)

    def get_corner(self, direction: Vect3) -> Vect3:
        return self.get_bounding_box_point(direction)

    def get_all_corners(self):
        bb = self.get_bounding_box()
        return np.array([
            [bb[indices[-i + 1]][i] for i in range(3)]
            for indices in it.product([0, 2], repeat=3)
        ])

    def get_center(self) -> Vect3:
        return self.get_bounding_box()[1]

    def get_center_of_mass(self) -> Vect3:
        return self.get_all_points().mean(0)

    def get_boundary_point(self, direction: Vect3) -> Vect3:
        all_points = self.get_all_points()
        boundary_directions = all_points - self.get_center()
        norms = np.linalg.norm(boundary_directions, axis=1)
        boundary_directions /= np.where(norms > 0, norms, 1)[:, np.newaxis]
        index = np.argmax(np.dot(boundary_directions, np.array(direction).T))
        return all_points[index]

    def get_continuous_bounding_box_point(self, direction: Vect3) -> Vect3:
        dl, center, ur = self.get_bounding_box()
        corner_vect = (ur - center)
        return center + direction / np.max(np.abs(np.true_divide(
            direction, corner_vect,
            out=np.zeros(len(direction)),
            where=((corner_vect) != 0)
        )))

    def get_top(self) -> Vect3:
        return self.get_edge_center(UP)

    def get_bottom(self) -> Vect3:
        return self.get_edge_center(DOWN)

    def get_right(self) -> Vect3:
        return self.get_edge_center(RIGHT)

    def get_left(self) -> Vect3:
        return self.get_edge_center(LEFT)

    def get_zenith(self) -> Vect3:
        return self.get_edge_center(OUT)

    def get_nadir(self) -> Vect3:
        return self.get_edge_center(IN)

    def length_over_dim(self, dim: int) -> float:
        bb = self.get_bounding_box()
        return abs((bb[2] - bb[0])[dim])

    def get_width(self) -> float:
        return self.length_over_dim(0)

    def get_height(self) -> float:
        return self.length_over_dim(1)

    def get_depth(self) -> float:
        return self.length_over_dim(2)

    def get_shape(self) -> Tuple[float]:
        return tuple(self.length_over_dim(dim) for dim in range(3))

    def get_coord(self, dim: int, direction: Vect3 = ORIGIN) -> float:
        """
        Meant to generalize get_x, get_y, get_z
        """
        return self.get_bounding_box_point(direction)[dim]

    def get_x(self, direction=ORIGIN) -> float:
        return self.get_coord(0, direction)

    def get_y(self, direction=ORIGIN) -> float:
        return self.get_coord(1, direction)

    def get_z(self, direction=ORIGIN) -> float:
        return self.get_coord(2, direction)

    def get_start(self) -> Vect3:
        self.throw_error_if_no_points()
        return self.get_points()[0].copy()

    def get_end(self) -> Vect3:
        self.throw_error_if_no_points()
        return self.get_points()[-1].copy()

    def get_start_and_end(self) -> tuple[Vect3, Vect3]:
        self.throw_error_if_no_points()
        points = self.get_points()
        return (points[0].copy(), points[-1].copy())

    def point_from_proportion(self, alpha: float) -> Vect3:
        points = self.get_points()
        i, subalpha = integer_interpolate(0, len(points) - 1, alpha)
        return interpolate(points[i], points[i + 1], subalpha)

    def pfp(self, alpha):
        """Abbreviation for point_from_proportion"""
        return self.point_from_proportion(alpha)

    def get_pieces(self, n_pieces: int) -> Group:
        template = self.copy()
        template.set_submobjects([])
        alphas = np.linspace(0, 1, n_pieces + 1)
        return Group(*[
            template.copy().pointwise_become_partial(
                self, a1, a2
            )
            for a1, a2 in zip(alphas[:-1], alphas[1:])
        ])

    # Match other mobject properties

    def match_color(self, mobject: Mobject) -> Self:
        return self.set_color(mobject.get_color())

    def match_style(self, mobject: Mobject) -> Self:
        self.set_color(mobject.get_color())
        self.set_opacity(mobject.get_opacity())
        self.set_shading(*mobject.get_shading())
        return self

    def match_dim_size(self, mobject: Mobject, dim: int, **kwargs) -> Self:
        return self.rescale_to_fit(
            mobject.length_over_dim(dim), dim,
            **kwargs
        )

    def match_width(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 0, **kwargs)

    def match_height(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 1, **kwargs)

    def match_depth(self, mobject: Mobject, **kwargs) -> Self:
        return self.match_dim_size(mobject, 2, **kwargs)

    def match_coord(
        self,
        mobject_or_point: Mobject | Vect3,
        dim: int,
        direction: Vect3 = ORIGIN
    ) -> Self:
        if isinstance(mobject_or_point, Mobject):
            coord = mobject_or_point.get_coord(dim, direction)
        else:
            coord = mobject_or_point[dim]
        return self.set_coord(coord, dim=dim, direction=direction)

    def match_x(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 0, direction)

    def match_y(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 1, direction)

    def match_z(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        return self.match_coord(mobject_or_point, 2, direction)

    def align_to(
        self,
        mobject_or_point: Mobject | Vect3,
        direction: Vect3 = ORIGIN
    ) -> Self:
        """
        Examples:
        mob1.align_to(mob2, UP) moves mob1 vertically so that its
        top edge lines ups with mob2's top edge.

        mob1.align_to(mob2, alignment_vect = RIGHT) moves mob1
        horizontally so that it's center is directly above/below
        the center of mob2
        """
        if isinstance(mobject_or_point, Mobject):
            point = mobject_or_point.get_bounding_box_point(direction)
        else:
            point = mobject_or_point

        for dim in range(self.dim):
            if direction[dim] != 0:
                self.set_coord(point[dim], dim, direction)
        return self

    def get_group_class(self):
        return Group

    # Alignment

    def is_aligned_with(self, mobject: Mobject) -> bool:
        if len(self.data) != len(mobject.data):
            return False
        if len(self.submobjects) != len(mobject.submobjects):
            return False
        return all(
            sm1.is_aligned_with(sm2)
            for sm1, sm2 in zip(self.submobjects, mobject.submobjects)
        )

    def align_data_and_family(self, mobject: Mobject) -> Self:
        self.align_family(mobject)
        self.align_data(mobject)
        return self

    def align_data(self, mobject: Mobject) -> Self:
        for mob1, mob2 in zip(self.get_family(), mobject.get_family()):
            mob1.align_points(mob2)
        return self

    def align_points(self, mobject: Mobject) -> Self:
        max_len = max(self.get_num_points(), mobject.get_num_points())
        for mob in (self, mobject):
            mob.resize_points(max_len, resize_func=resize_preserving_order)
        return self

    def align_family(self, mobject: Mobject) -> Self:
        mob1 = self
        mob2 = mobject
        n1 = len(mob1)
        n2 = len(mob2)
        if n1 != n2:
            mob1.add_n_more_submobjects(max(0, n2 - n1))
            mob2.add_n_more_submobjects(max(0, n1 - n2))
        # Recurse
        for sm1, sm2 in zip(mob1.submobjects, mob2.submobjects):
            sm1.align_family(sm2)
        return self

    def push_self_into_submobjects(self) -> Self:
        copy = self.copy()
        copy.set_submobjects([])
        self.resize_points(0)
        self.add(copy)
        return self

    def add_n_more_submobjects(self, n: int) -> Self:
        if n == 0:
            return self

        curr = len(self.submobjects)
        if curr == 0:
            # If empty, simply add n point mobjects
            null_mob = self.copy()
            null_mob.set_points([self.get_center()])
            self.set_submobjects([
                null_mob.copy()
                for k in range(n)
            ])
            return self
        target = curr + n
        repeat_indices = (np.arange(target) * curr) // target
        split_factors = [
            (repeat_indices == i).sum()
            for i in range(curr)
        ]
        new_submobs = []
        for submob, sf in zip(self.submobjects, split_factors):
            new_submobs.append(submob)
            for k in range(1, sf):
                new_submobs.append(submob.invisible_copy())
        self.set_submobjects(new_submobs)
        return self

    def invisible_copy(self) -> Self:
        return self.copy().set_opacity(0)

    # Interpolate

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[[np.ndarray, np.ndarray, float], np.ndarray] = straight_path
    ) -> Self:
        by_transform = self._blends_by_transform(mobject1, mobject2, path_func)
        # Maps from keys to what to write over a blend of them with, none where a plain
        # blend is right for every field, which for most mobjects going straight it is
        data_keys_to_alt_func = None
        uniform_keys_to_alt_func = None
        along_a_path = path_func is not straight_path
        if along_a_path or self.structural_data_keys:
            data_keys_to_alt_func = {
                key: keep_larger
                for key in self.structural_data_keys
            }
        if along_a_path:
            # Where the matrices carry the motion, the path is theirs and not the mesh's
            if not by_transform:
                data_keys_to_alt_func.update({
                    key: path_func
                    for key in self.pointlike_data_keys
                })
            uniform_keys_to_alt_func = {
                key: path_func
                for key in self.pointlike_uniform_keys
            }

        self.data.interpolate(mobject1.data, mobject2.data, alpha, data_keys_to_alt_func)
        self.uniforms.interpolate(
            mobject1.uniforms, mobject2.uniforms, alpha, uniform_keys_to_alt_func,
        )
        # A blend between kinds which name their points differently passes them over
        if not mobject1.point_key == mobject2.point_key == self.point_key:
            self.data[self.point_key] = path_func(
                mobject1.data[mobject1.point_key], mobject2.data[mobject2.point_key], alpha,
            )
        if by_transform and along_a_path:
            ends = mobject1.uniforms["model"], mobject2.uniforms["model"]
            if not np.array_equal(*ends):
                self.uniforms["model"] = transforms.blend_along(path_func, *ends, alpha)
        if not self.skip_box_interpolation:
            self.bounding_box[:] = path_func(
                mobject1.bounding_box, mobject2.bounding_box, alpha,
            )
        return self

    def pointwise_become_partial(self, mobject, a, b) -> Self:
        """
        Set points in such a way as to become only
        part of mobject.
        Inputs 0 <= a < b <= 1 determine what portion
        of mobject to become.
        """
        # To be implemented in subclass
        return self

    # Settling what an interpolation comes to before it is made

    def prepare_interpolation(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        path_func: Callable = straight_path,
    ) -> Self:
        """
        Tells every submobject's arrays what a blend between the two ends of an animation
        comes to, before any of it is made, see StructuredArray.prepare_interpolation.

        A submobject holding the same values at both ends is left alone for the length of the
        animation: blending would only write back what is already there, at the cost of
        sending the array to the gpu again for nothing. One whose ends are laid out
        differently, as two kinds of mobject are, is blended a field at a time instead.

        The bounding box goes the same way, kept apart from the arrays only because it is no
        part of what a shader reads.
        """
        fam1 = mobject1.get_family()
        fam2 = mobject2.get_family()
        for sm, sm1, sm2 in zip(self.get_family(), fam1, fam2):
            # First, since it may apply the matrices to the points
            sm._blends_by_transform(sm1, sm2, path_func)
            sm.data.prepare_interpolation(sm1.data, sm2.data)
            sm.uniforms.prepare_interpolation(sm1.uniforms, sm2.uniforms)
            sm.skip_box_interpolation = arrays_match(
                sm1.get_bounding_box(), sm2.get_bounding_box(),
            )
        return self

    def turn_off_interpolation_skip(self) -> Self:
        for mob in self.get_family():
            for arr in [mob.data, mob.uniforms]:
                arr.turn_off_interpolation_skip()
            mob.skip_box_interpolation = False
        return self

    # Operations touching shader uniforms

    def set_uniform(self, recurse: bool = True, **new_uniforms) -> Self:
        for mob in self.get_family(recurse):
            mob.uniforms.update(new_uniforms)
        return self

    def fix_in_frame(self, recurse: bool = True) -> Self:
        self.set_uniform(recurse, is_fixed_in_frame=1.0)
        return self

    def unfix_from_frame(self, recurse: bool = True) -> Self:
        self.set_uniform(recurse, is_fixed_in_frame=0.0)
        return self

    def is_fixed_in_frame(self) -> bool:
        return bool(self.uniforms["is_fixed_in_frame"])

    def apply_depth_test(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.depth_test = True
        return self
    def set_static(self, is_static: bool = True, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.is_static = is_static
        return self

    def deactivate_depth_test(self, recurse: bool = True) -> Self:
        for mob in self.get_family(recurse):
            mob.depth_test = False
        return self

    def set_clip_plane(self, vect: Vect3, threshold: float, recurse=True) -> Self:
        for submob in self.get_family(recurse):
            submob.uniforms["clip_plane0"] = np.array([*vect, threshold])
        return self

    def set_clip_planes(
        self,
        *vect_threshold_pairs: Iterable[Tuple[Vect3, float]],
        recurse=True
    ) -> Self:
        for submob in self.get_family(recurse):
            for n in range(4):
                submob.uniforms[f"clip_plane{n}"] = np.zeros(4)
            for n, (vect, threshold) in enumerate(vect_threshold_pairs):
                submob.uniforms[f"clip_plane{n}"] = np.array([*vect, threshold])
        return self

    def deactivate_clip_plane(self, recurse=True) -> Self:
        for submob in self.get_family(recurse):
            for n in range(4):
                submob.uniforms[f"clip_plane{n}"] = np.zeros(4)
        return self

    def clip_to_box(self, box: Mobject, recurse=True) -> Self:
        return self.set_clip_planes(
            (RIGHT, -box.get_x(LEFT)),   # keep x >= left edge
            (LEFT, box.get_x(RIGHT)),    # keep x <= right edge
            (UP, -box.get_y(DOWN)),      # keep y >= bottom edge
            (DOWN, box.get_y(UP)),       # keep y <= top edge
            recurse=recurse,
        )

    # Shader code manipulation

    def replace_shader_code(self, old: str, new: str) -> Self:
        for mob in self.get_family():
            # A new dict rather than a write into the old one, so that whatever is drawing
            # this mobject can see that its shaders have changed, see Renderer.resolve
            mob.shader_code_replacements = {**mob.shader_code_replacements, old: new}
        return self

    def set_color_by_code(self, wgsl_code: str) -> Self:
        """
        Takes a snippet of code and inserts it into a context which has the following
        variables: color: vec4f, point: vec3f, normal: vec3f. The code should assign to
        color, which being a vec4f has to be assigned to whole, WGSL having no way to
        write to part of one.

        The color is linear light. Wrap one picked by eye in srgb_to_linear.
        """
        self.replace_shader_code(
            "///// INSERT COLOR FUNCTION HERE /////",
            color_function_code(wgsl_code)
        )
        return self

    def set_color_by_xyz_func(
        self,
        wgsl_snippet: str,
        min_value: float = -5.0,
        max_value: float = 5.0,
        colormap: str = "viridis"
    ) -> Self:
        """
        Pass in a wgsl expression in terms of x, y and z which returns
        a float.
        """
        # TODO, add a version of this which changes the point data instead
        # of the shader code
        wgsl_snippet = re.sub(r"(?<![\w.])([xyz])\b", r"point.\1", wgsl_snippet)
        rgb_list = get_colormap_list(colormap)
        self.set_color_by_code(
            "color = vec4f(written_to_linear(float_to_color({}, {}, {}, {})), color.a);".format(
                wgsl_snippet,
                float(min_value),
                float(max_value),
                get_colormap_code(rgb_list)
            )
        )
        return self

    def get_uniforms(self):
        return self.uniforms

    # Event Handlers
    """
        Event handling follows the Event Bubbling model of DOM in javascript.
        Return false to stop the event bubbling.
        To learn more visit https://www.quirksmode.org/js/events_order.html

        Event Callback Argument is a callable function taking two arguments:
            1. Mobject
            2. EventData
    """

    def init_event_listners(self):
        self.event_listners: list[EventListener] = []

    def add_event_listner(
        self,
        event_type: EventType,
        event_callback: Callable[[Mobject, dict[str]]]
    ):
        event_listner = EventListener(self, event_type, event_callback)
        self.event_listners.append(event_listner)
        EVENT_DISPATCHER.add_listner(event_listner)
        return self

    def remove_event_listner(
        self,
        event_type: EventType,
        event_callback: Callable[[Mobject, dict[str]]]
    ):
        event_listner = EventListener(self, event_type, event_callback)
        while event_listner in self.event_listners:
            self.event_listners.remove(event_listner)
        EVENT_DISPATCHER.remove_listner(event_listner)
        return self

    def clear_event_listners(self, recurse: bool = True):
        for event_listner in self.event_listners:
            if event_listner.mobject is self:
                EVENT_DISPATCHER.remove_listner(event_listner)
        self.event_listners = []
        if recurse:
            for submob in self.submobjects:
                submob.clear_event_listners(recurse=recurse)
        return self

    def get_event_listners(self):
        return self.event_listners

    def get_family_event_listners(self):
        return list(it.chain(*[sm.get_event_listners() for sm in self.get_family()]))

    def get_has_event_listner(self):
        return any(
            mob.get_event_listners()
            for mob in self.get_family()
        )

    def add_mouse_motion_listner(self, callback):
        self.add_event_listner(EventType.MouseMotionEvent, callback)

    def remove_mouse_motion_listner(self, callback):
        self.remove_event_listner(EventType.MouseMotionEvent, callback)

    def add_mouse_press_listner(self, callback):
        self.add_event_listner(EventType.MousePressEvent, callback)

    def remove_mouse_press_listner(self, callback):
        self.remove_event_listner(EventType.MousePressEvent, callback)

    def add_mouse_release_listner(self, callback):
        self.add_event_listner(EventType.MouseReleaseEvent, callback)

    def remove_mouse_release_listner(self, callback):
        self.remove_event_listner(EventType.MouseReleaseEvent, callback)

    def add_mouse_drag_listner(self, callback):
        self.add_event_listner(EventType.MouseDragEvent, callback)

    def remove_mouse_drag_listner(self, callback):
        self.remove_event_listner(EventType.MouseDragEvent, callback)

    def add_mouse_scroll_listner(self, callback):
        self.add_event_listner(EventType.MouseScrollEvent, callback)

    def remove_mouse_scroll_listner(self, callback):
        self.remove_event_listner(EventType.MouseScrollEvent, callback)

    def add_key_press_listner(self, callback):
        self.add_event_listner(EventType.KeyPressEvent, callback)

    def remove_key_press_listner(self, callback):
        self.remove_event_listner(EventType.KeyPressEvent, callback)

    def add_key_release_listner(self, callback):
        self.add_event_listner(EventType.KeyReleaseEvent, callback)

    def remove_key_release_listner(self, callback):
        self.remove_event_listner(EventType.KeyReleaseEvent, callback)

    # Errors

    def throw_error_if_no_points(self):
        if not self.has_points():
            message = "Cannot call Mobject.{} " +\
                      "for a Mobject with no points"
            caller_name = sys._getframe(1).f_code.co_name
            raise Exception(message.format(caller_name))


class Group(Mobject, Generic[SubmobjectType]):
    def __init__(self, *mobjects: SubmobjectType | Iterable[SubmobjectType], **kwargs):
        super().__init__(**kwargs)
        self._ingest_args(*mobjects)

    def _ingest_args(self, *args: Mobject | Iterable[Mobject]):
        if len(args) == 0:
            return
        if all(isinstance(mob, Mobject) for mob in args):
            self.add(*args)
        elif isinstance(args[0], Iterable):
            self.add(*args[0])
        else:
            raise Exception(f"Invalid argument to Group of type {type(args[0])}")

    def __add__(self, other: Mobject | Group) -> Self:
        assert isinstance(other, Mobject)
        return self.add(other)

    # This is just here to make linters happy with references to things like Group(...)[0]
    def __getitem__(self, index) -> SubmobjectType:
        return super().__getitem__(index)


def _family_members(mobjects) -> list[Mobject]:
    """Every family member of each mobject once, in tree order."""
    seen = set()
    result = []
    for mobject in mobjects:
        for member in mobject.get_family():
            if id(member) in seen:
                continue
            seen.add(id(member))
            result.append(member)
    return result


def _restore_pbr_color(member: Mobject, original) -> None:
    """Put back the color a PBR material's base_color overwrote, if saved."""
    rgba = original[4]
    if rgba is None or "rgba" not in member.data.dtype.names:
        return
    if member.data["rgba"].shape == rgba.shape:
        member.set_rgba_array(rgba, recurse=False)


def _pbr_capture_state(member: Mobject):
    """The PBR uniforms and color a binding or override replaces."""
    has_rgba = "rgba" in member.data.dtype.names
    return (
        member.uniforms["pbr_params"].copy(),
        member.uniforms["pbr_emission"].copy(),
        member.uniforms["pbr_transmission"].copy(),
        member.uniforms["pbr_rt_samples"].copy(),
        member.data["rgba"].copy() if has_rgba else None,
        member.uniforms["pbr_options"].copy(),
        member.uniforms["pbr_optics"].copy(),
        member.uniforms["pbr_optics_extra"].copy(),
        member.uniforms["pbr_light_options"][:2].copy(),
    )


def _original_light_options(member: Mobject, original) -> np.ndarray:
    """The light options with the saved switches; the sample count is RT state."""
    values = member.uniforms["pbr_light_options"].copy()
    values[:2] = original[8]
    return values


def _refresh_pbr_member(member: Mobject) -> None:
    """Re-apply the top binding of one member, or restore its original state."""
    _refresh_rt_member(member)
    if getattr(member, "_pbr_override", False):
        return
    original = getattr(member, "_pbr_original", None)
    stack = getattr(member, "_pbr_stack", None)
    if stack is not None:
        stack[:] = [group for group in stack if group() is not None]
    if stack:
        # Start from the pre-PBR color so a material without base_color does
        # not inherit the color of the group that was just removed.
        if original is not None:
            _restore_pbr_color(member, original)
        group = stack[-1]()
        group.default_material.apply(member)
        return
    if original is not None:
        member.set_uniform(
            pbr_params=original[0],
            pbr_emission=original[1],
            pbr_transmission=original[2],
            pbr_rt_samples=original[3],
            pbr_options=original[5],
            pbr_optics=original[6],
            pbr_optics_extra=original[7],
            pbr_light_options=_original_light_options(member, original),
            recurse=False,
        )
        _restore_pbr_color(member, original)
        del member._pbr_original
    if stack is not None:
        del member._pbr_stack


class PBRGroup(Group):
    """A shading scope: eligible 3D members inside it use PBR materials.

    The group applies its default material to its 3D surface descendants and
    restores what was there when they leave it. A member with its own material
    (``Mobject.set_pbr_material``) keeps it. Nested and overlapping groups form
    a stack, the last one applied winning.

    Only 3D surfaces which are not fixed in frame take part. Vector paths,
    text, images and videos keep the legacy lighting; they still write depth as
    usual. ``ray_tracing`` is ``"auto"``, ``"on"`` or ``"off"``; when hardware
    ray queries are available, eligible surfaces use the ray-traced lighting
    path (see ``set_pbr`` for the RT options).

    ``ray_tracing_settings`` is an optional ``RayTracingSettings`` (or a dict
    of its fields) with the group-wide RT quality options. It is applied after
    the default material to every eligible member, including members added
    later and members with a material override. A field a member sets itself
    with ``set_pbr`` overrides the group default for that member;
    ``Mobject.clear_ray_tracing_settings`` drops those overrides again.
    """

    # Whether there has been any group yet, so that other scenes need not look for one
    _was_used = False
    # Changes whenever a member is bound or unbound, which can decide between two groups
    # (see `_pbr_ray_tracing_group`) without a change to the tree
    _binding_revision = 0

    def __init__(
        self,
        *mobjects,
        default_material=None,
        ray_tracing="auto",
        ray_tracing_settings=None,
        **kwargs,
    ):
        PBRGroup._was_used = True
        self.default_material = (
            PBRMaterial() if default_material is None else default_material
        )
        self.ray_tracing = self._check_ray_tracing(ray_tracing)
        self.ray_tracing_settings = self._coerce_ray_tracing_settings(
            ray_tracing_settings
        )
        self._bound = weakref.WeakSet()
        self._rt_bound = weakref.WeakSet()
        super().__init__(**kwargs)
        if mobjects:
            self.add(*mobjects)

    @staticmethod
    def _coerce_ray_tracing_settings(value):
        if value is None:
            return None
        if isinstance(value, RayTracingSettings):
            return value.copy()
        if isinstance(value, dict):
            return RayTracingSettings(**value)
        raise TypeError(
            "ray_tracing_settings must be a RayTracingSettings, a dict or None"
        )

    def set_ray_tracing_settings(
        self, settings=None, **kwargs
    ) -> PBRGroup:
        """Replace or update the group-wide RT quality options.

        ``settings`` is a ``RayTracingSettings`` or a dict of its fields;
        keyword arguments update individual fields on top of the current
        settings. Every eligible member is re-applied at once, and members
        added later receive the same settings.
        """
        if settings is not None:
            self.ray_tracing_settings = self._coerce_ray_tracing_settings(settings)
        if kwargs:
            base = self.ray_tracing_settings or RayTracingSettings()
            params = base.get_params()
            unknown = sorted(set(kwargs) - set(params))
            if unknown:
                raise TypeError(
                    "Unknown ray tracing setting(s): " + ", ".join(unknown)
                )
            params.update(kwargs)
            self.ray_tracing_settings = RayTracingSettings(**params)
        for member in list(self._rt_bound):
            _refresh_rt_member(member)
        return self

    def set_pbr(self, *args, **kwargs):
        """Set material fields, with the RT options treated as group defaults.

        The ray-traced keywords (``rt_shadows``, ``rt_ao``,
        ``rt_reflections``, ``sample_seed`` and the four sample counts)
        update ``ray_tracing_settings`` instead of marking every member as an
        explicit override. Material keywords keep ``Mobject.set_pbr``
        behaviour.
        """
        rt_names = {
            "rt_shadows": "shadows",
            "rt_ao": "ao",
            "rt_reflections": "reflections",
            "sample_seed": "sample_seed",
            "rt_shadow_samples": "shadow_samples",
            "rt_ao_samples": "ao_samples",
            "rt_reflection_samples": "reflection_samples",
            "rt_emissive_samples": "emissive_samples",
        }
        updates = {}
        for keyword, name in rt_names.items():
            if keyword in kwargs:
                value = kwargs.pop(keyword)
                if value is not None:
                    updates[name] = value
        if updates:
            self.set_ray_tracing_settings(**updates)
        if args or kwargs:
            return super().set_pbr(*args, **kwargs)
        return self

    @staticmethod
    def _check_ray_tracing(value) -> str:
        value = str(value)
        if value not in ("auto", "on", "off"):
            raise ValueError("ray_tracing must be 'auto', 'on' or 'off'")
        return value

    def _wants_ray_tracing(self, supported: bool) -> bool:
        """Whether this group uses RT given the device's hardware support."""
        if self.ray_tracing == "off":
            return False
        return bool(supported)

    def _bind_rt(self, member: Mobject) -> None:
        """Bind this group's RT settings, even around a material override."""
        stack = getattr(member, "_rt_stack", None)
        if stack is None:
            stack = []
            member._rt_stack = stack
        if not hasattr(member, "_rt_original"):
            member._rt_original = _capture_rt_state(member)
        stack[:] = [
            group for group in stack
            if group() is not None and group() is not self
        ]
        stack.append(weakref.ref(self))
        self._rt_bound.add(member)
        _refresh_rt_member(member)

    def _unbind_rt(self, member: Mobject) -> None:
        stack = getattr(member, "_rt_stack", None)
        if stack is None:
            return
        stack[:] = [
            group for group in stack
            if group() is not None and group() is not self
        ]
        self._rt_bound.discard(member)
        if stack:
            _refresh_rt_member(member)
        else:
            _release_rt_member(member)

    def _bind(self, members) -> None:
        PBRGroup._binding_revision += 1
        for member in members:
            if not _pbr_eligible(member):
                continue
            if _pbr_group_eligible(member):
                stack = getattr(member, "_pbr_stack", None)
                if stack is None:
                    stack = []
                    member._pbr_stack = stack
                if not hasattr(member, "_pbr_original"):
                    # Capture before the RT settings write anything, so the
                    # material restore also restores the pre-group RT state.
                    member._pbr_original = _pbr_capture_state(member)
                stack[:] = [
                    group for group in stack
                    if group() is not None and group() is not self
                ]
                stack.append(weakref.ref(self))
                self._bound.add(member)
                _refresh_pbr_member(member)
            self._bind_rt(member)

    def _unbind(self, members) -> None:
        PBRGroup._binding_revision += 1
        for member in members:
            self._unbind_rt(member)
            stack = getattr(member, "_pbr_stack", None)
            if stack is not None:
                stack[:] = [
                    group for group in stack
                    if group() is not None and group() is not self
                ]
            self._bound.discard(member)
            _refresh_pbr_member(member)

    def _sync(self) -> None:
        """Make the bindings match the current subtree."""
        if self.__dict__.get("_engine_handle") is None:
            return
        if self.__dict__.get("_pbr_syncing", False):
            return
        self._pbr_syncing = True
        try:
            family = self.get_family()
            inside = {id(member) for member in family}
            for member in list(self._rt_bound):
                if id(member) not in inside:
                    self._unbind_rt(member)
            for member in list(self._bound):
                if id(member) not in inside:
                    self._unbind([member])
            for member in family:
                stack = getattr(member, "_pbr_stack", ())
                if any(group() is self for group in stack):
                    # Bindings copied with the tree (for example by copy(deep=True))
                    # are already on the member's stack; make sure _bound knows too.
                    self._bound.add(member)
                elif _pbr_group_eligible(member):
                    self._bind([member])
                rt_stack = getattr(member, "_rt_stack", ())
                if any(group() is self for group in rt_stack):
                    self._rt_bound.add(member)
                elif _pbr_eligible(member):
                    self._bind_rt(member)
        finally:
            self._pbr_syncing = False

    def add(self, *mobjects: Mobject) -> PBRGroup:
        # note_changed_family would sync the whole family on every add; bind
        # only the new members here so building a group one add at a time is
        # linear in its size.
        was_syncing = self.__dict__.get("_pbr_syncing", False)
        self._pbr_syncing = True
        try:
            super().add(*mobjects)
        finally:
            self._pbr_syncing = was_syncing
        if not was_syncing:
            self._bind(_family_members(mobjects))
        return self

    def remove(
        self,
        *to_remove: Mobject,
        reassemble: bool = True,
        recurse: bool = True,
    ) -> PBRGroup:
        self._unbind(_family_members(to_remove))
        was_syncing = self.__dict__.get("_pbr_syncing", False)
        self._pbr_syncing = True
        try:
            super().remove(*to_remove, reassemble=reassemble, recurse=recurse)
        finally:
            self._pbr_syncing = was_syncing
        return self

    def replace_submobject(self, index: int, new_submob: Mobject) -> PBRGroup:
        old = self.submobjects[index]
        if old is not new_submob:
            self._unbind(_family_members([old]))
        was_syncing = self.__dict__.get("_pbr_syncing", False)
        self._pbr_syncing = True
        try:
            super().replace_submobject(index, new_submob)
        finally:
            self._pbr_syncing = was_syncing
        if not was_syncing:
            self._bind(_family_members([new_submob]))
        return self

    def insert_submobject(self, index: int, new_submob: Mobject) -> PBRGroup:
        was_syncing = self.__dict__.get("_pbr_syncing", False)
        self._pbr_syncing = True
        try:
            super().insert_submobject(index, new_submob)
        finally:
            self._pbr_syncing = was_syncing
        if not was_syncing:
            self._bind(_family_members([new_submob]))
        return self

    def set_material(self, material: PBRMaterial) -> PBRGroup:
        """Change the default material, updating every member it bound."""
        self.default_material = material
        self._sync()
        for member in list(self._bound):
            _refresh_pbr_member(member)
        return self

    def copy(self, deep: bool = False) -> PBRGroup:
        result = super().copy(deep=deep)
        result.default_material = self.default_material.copy()
        result.ray_tracing = self.ray_tracing
        result.ray_tracing_settings = (
            None
            if self.ray_tracing_settings is None
            else self.ray_tracing_settings.copy()
        )
        result._bound = weakref.WeakSet()
        result._rt_bound = weakref.WeakSet()
        result._sync()
        return result

    def __deepcopy__(self, memo) -> PBRGroup:
        result = super().__deepcopy__(memo)
        result._bound = weakref.WeakSet()
        result._rt_bound = weakref.WeakSet()
        result._sync()
        return result

    def _snapshot_extra_equal(self, snapshot_mob: Mobject) -> bool:
        if not super()._snapshot_extra_equal(snapshot_mob):
            return False
        if not isinstance(snapshot_mob, PBRGroup):
            return False
        return (
            self.default_material == snapshot_mob.default_material
            and self.ray_tracing == snapshot_mob.ray_tracing
            and self.ray_tracing_settings
            == getattr(snapshot_mob, "ray_tracing_settings", None)
        )

    def _timeline_extra(self):
        settings = self.ray_tracing_settings
        return self.default_material.copy(), None if settings is None else settings.copy()

    def _timeline_extra_is(self, extra) -> bool:
        return (self.default_material, self.ray_tracing_settings) == extra

    def _timeline_extra_restore(self, extra) -> None:
        self._timeline_extra_to_copy(extra, {})
        self._sync()

    def _timeline_extra_to_copy(self, extra, copies) -> None:
        material, settings = extra
        self.default_material = material.copy()
        self.ray_tracing_settings = None if settings is None else settings.copy()
        self._bound = weakref.WeakSet()
        self._rt_bound = weakref.WeakSet()

    def become(self, mobject: Mobject, match_updaters: bool = False) -> PBRGroup:
        super().become(mobject, match_updaters=match_updaters)
        if isinstance(mobject, PBRGroup):
            self.default_material = mobject.default_material.copy()
            self.ray_tracing = mobject.ray_tracing
            self.ray_tracing_settings = (
                None
                if mobject.ray_tracing_settings is None
                else mobject.ray_tracing_settings.copy()
            )
            self._bound = weakref.WeakSet()
            self._rt_bound = weakref.WeakSet()
            self._sync()
        return self


class Point(Mobject):
    def __init__(
        self,
        location: Vect3 = ORIGIN,
        artificial_width: float = 1e-6,
        artificial_height: float = 1e-6,
        **kwargs
    ):
        self.artificial_width = artificial_width
        self.artificial_height = artificial_height
        super().__init__(**kwargs)
        self.set_location(location)

    def get_width(self) -> float:
        return self.artificial_width

    def get_height(self) -> float:
        return self.artificial_height

    def get_location(self) -> Vect3:
        return self.get_points()[0].copy()

    def get_bounding_box_point(self, *args, **kwargs) -> Vect3:
        return self.get_location()

    def set_location(self, new_loc: npt.ArrayLike) -> Self:
        self.set_points(np.array(new_loc, ndmin=2, dtype=float))
        return self


def _rotation_angle_axis(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """The angle and unit axis of a 3x3 rotation matrix (Rodrigues inverse)."""
    angle = float(np.arccos(np.clip(0.5 * (float(np.trace(matrix)) - 1.0), -1.0, 1.0)))
    if angle < 1e-6:
        return 0.0, np.array([0.0, 0.0, 1.0])
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ])
    length = np.linalg.norm(axis)
    if length < 1e-6:
        # Half turn: the skew part vanishes, so read the axis off the diagonal.
        column = int(np.argmax(np.diag(matrix)))
        axis = matrix[:, column] + np.eye(3)[column]
        length = np.linalg.norm(axis)
    return angle, axis / length


class _AnimationBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject
        self.overridden_animation = None
        self.mobject.generate_target()
        self.is_chaining = False
        self.methods: list[Callable] = []
        self.anim_args = {}
        self.can_pass_args = True
        # Chained rotations are accumulated so the transform can follow the arc
        # between the ends instead of the chord, which would shrink the mobject.
        self.rotation = np.identity(3)

    def __getattr__(self, method_name: str):
        method = getattr(self.mobject.target, method_name)
        self.methods.append(method)
        has_overridden_animation = hasattr(method, "_override_animate")

        if (self.is_chaining and has_overridden_animation) or self.overridden_animation:
            raise NotImplementedError(
                "Method chaining is currently not supported for " + \
                "overridden animations"
            )

        def update_target(*method_args, **method_kwargs):
            if has_overridden_animation:
                self.overridden_animation = method._override_animate(
                    self.mobject, *method_args, **method_kwargs
                )
            else:
                method(*method_args, **method_kwargs)
                name = getattr(method, "__name__", "")
                if name == "rotate":
                    angle = (
                        method_args[0]
                        if method_args
                        else method_kwargs.get("angle", 0.0)
                    )
                    axis = method_args[1] if len(method_args) > 1 else method_kwargs.get("axis", OUT)
                    self.rotation = _rotation_matrix(angle, axis) @ self.rotation
                elif name == "flip":
                    axis = method_args[0] if method_args else method_kwargs.get("axis", UP)
                    self.rotation = _rotation_matrix(TAU / 2, axis) @ self.rotation
            return self

        self.is_chaining = True
        return update_target

    def __call__(self, **kwargs):
        return self.set_anim_args(**kwargs)

    def __dir__(self) -> list[str]:
        """
        Extend attribute list of _AnimationBuilder object to include mobject attributes
        for better autocompletion in the IPython terminal when using interactive mode.
        """
        methods = super().__dir__()
        mobject_methods = [
            attr for attr in dir(self.mobject)
            if not attr.startswith('_')
        ]
        return sorted(set(methods+mobject_methods))

    def set_anim_args(self, **kwargs):
        '''
        You can change the args of :class:`~phanimlib.animation.transform.Transform`, such as

        - ``run_time``
        - ``time_span``
        - ``rate_func``
        - ``lag_ratio``
        - ``path_arc``
        - ``path_func``

        and so on.
        '''

        if not self.can_pass_args:
            raise ValueError(
                "Animation arguments can only be passed by calling ``animate`` " + \
                "or ``set_anim_args`` and can only be passed once",
            )

        self.anim_args = kwargs
        self.can_pass_args = False
        return self

    def build(self):
        from phanimlib.animation.transform import _MethodAnimation

        if self.overridden_animation:
            return self.overridden_animation

        args = dict(self.anim_args)
        if "path_arc" not in args and "path_func" not in args:
            angle, axis = _rotation_angle_axis(self.rotation)
            if angle > 1e-3:
                args["path_arc"] = angle
                args["path_arc_axis"] = axis
        return _MethodAnimation(self.mobject, self.methods, **args)


def override_animate(method):
    def decorator(animation_method):
        method._override_animate = animation_method
        return animation_method

    return decorator


class Updater(object):
    """
    Light wrapper for a function meant to be called on a mobject every frame.
    Such a function may take in a second argument, which is passed the change
    in time since the last frame. This way users need not think about which of
    the two forms they've written, and the distinction is only worked out once,
    rather than on every call.
    """

    def __init__(self, func: UpdateFunction):
        self.func = func
        self.takes_dt = self.func_takes_dt(func)
        # What the profiler calls it, once it has
        self.label: str | None = None

    @staticmethod
    def func_takes_dt(func: UpdateFunction) -> bool:
        try:
            signature = inspect.signature(func)
            signature.bind(None, None)
            second = list(signature.parameters.values())[1:2]
            # A default marks a value of the function's own, as in lambda m, i=i: ...
            return not second or second[0].name == "dt" or second[0].default is second[0].empty
        except (TypeError, ValueError):
            # Either it takes no second argument, or it's one of the
            # rare callables which cannot be inspected, like some builtins
            return False

    def __call__(self, mobject: Mobject, dt: float = 0, frame_rate: float | None = None) -> None:
        if not self.takes_dt:
            self.func(mobject)
            return
        # When animations are skipped, dt can span many frames at once. Time
        # based updaters are written as if called once per frame, and often
        # accumulate state in a way which depends on the size of the steps they
        # take, so given a frame rate, such a jump is broken back up into the
        # number of frames it stands in for.
        n_steps = 1 if frame_rate is None else max(int(dt * frame_rate), 1)
        for _ in range(n_steps):
            self.func(mobject, dt / n_steps)


class _UpdaterBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject

    def __getattr__(self, method_name: str):
        def add_updater(*method_args, **method_kwargs):
            self.mobject.add_updater(
                lambda m: getattr(m, method_name)(*method_args, **method_kwargs)
            )
            return self
        return add_updater


class _FunctionalUpdaterBuilder:
    def __init__(self, mobject: Mobject):
        self.mobject = mobject

    def __getattr__(self, method_name: str):
        def add_updater(*method_args, **method_kwargs):
            self.mobject.add_updater(
                lambda m: getattr(m, method_name)(
                    *(arg() for arg in method_args),
                    **{
                        key: value()
                        for key, value in method_kwargs.items()
                    }
                )
            )
            return self
        return add_updater
