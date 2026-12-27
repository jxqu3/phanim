from __future__ import annotations

import numpy as np

from phanimlib.animation.animation import Animation
from phanimlib.animation.transform import Transform
from phanimlib.constants import ORIGIN
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.mobject.mobject import Group
from phanimlib.renderer.shader_source import DISPLAY_EXPONENT
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.color import _written_to_linear
from phanimlib.utils.rate_functions import there_and_back

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from phanimlib.mobject.mobject import Mobject
    from phanimlib.scene.scene import Scene
    from phanimlib.typing import Vect3
    from phanimlib.utils.structured_array import StructuredArray


def _fade_opacity(progress: float, brightness: float) -> float:
    """
    How opaque something is part of the way through fading in. Opacity blends light, which
    looks uneven when it changes at a steady rate, so this bends it as display_coverage in
    color_space.wgsl bends the edges of shapes.
    """
    if not 0 < progress < 1:
        return progress
    dark = 1 - (1 - progress)**DISPLAY_EXPONENT
    return interpolate(dark, progress**DISPLAY_EXPONENT, brightness)


def _brightness(rgbs: np.ndarray) -> float:
    """From 0 for black to 1 for white, on average, about as it looks on a display."""
    luminance = _written_to_linear(np.mean(rgbs, axis=0)) @ (0.2126, 0.7152, 0.0722)
    return min(float(luminance)**(1 / DISPLAY_EXPONENT), 1.0)


class _BlendsOpacity(Transform):
    """
    A transform whose mobjects have no opacity at one of its two ends. That opacity follows
    _fade_opacity, while whatever else changes keeps to the plain progress.
    """

    def prepare_interpolation(self) -> None:
        super().prepare_interpolation()
        self._fading_fields: dict[Mobject, list[tuple[str, bool, float]]] = {}

    def interpolate_submobject(
        self,
        submob: Mobject,
        start: Mobject,
        target_copy: Mobject,
        alpha: float
    ):
        super().interpolate_submobject(submob, start, target_copy, alpha)
        if not 0 < alpha < 1:
            return self
        fields = self._fading_fields.get(submob)
        if fields is None:
            fields = self._find_fading_fields(submob, start, target_copy)
            self._fading_fields[submob] = fields
        for values, key, fades_in, brightness in fields:
            # What is the same at both ends is not blended again, see prepare_interpolation
            if values.skip_interpolation:
                continue
            progress = alpha if fades_in else 1 - alpha
            with values.being_written() as array:
                field = array[key]
                opacity = field if key == "opacity" else field[:, 3]
                opacity *= _fade_opacity(progress, brightness) / progress
        return self

    @staticmethod
    def _find_fading_fields(
        submob: Mobject, start: Mobject, end: Mobject
    ) -> list[tuple[StructuredArray, str, bool, float]]:
        """The opacities which are zero at one end, whether it is the start, and how bright"""
        fields = []
        for name in ("data", "uniforms"):
            values, *ends = (getattr(mob, name) for mob in (submob, start, end))
            for key in ("rgba", "stroke_rgba", "fill_rgba", "fill_rgba_end", "opacity"):
                if not all(key in array and len(array) for array in (values, *ends)):
                    continue
                colors = [array.array[key] for array in ends]
                shown = [
                    bool(np.any(color if key == "opacity" else color[:, 3]))
                    for color in colors
                ]
                if shown[0] == shown[1]:
                    continue
                # A picture has no single color, and is taken to be on a dark background
                brightness = 1.0
                if key != "opacity":
                    brightness = _brightness(colors[shown.index(True)][:, :3])
                fields.append((values, key, shown[1], brightness))
        return fields


class Fade(_BlendsOpacity):
    def __init__(
        self,
        mobject: Mobject,
        shift: np.ndarray = ORIGIN,
        scale: float = 1,
        **kwargs
    ):
        self.shift_vect = shift
        self.scale_factor = scale
        super().__init__(mobject, **kwargs)


class FadeIn(Fade):
    def create_target(self) -> Mobject:
        return self.mobject.copy()

    def create_starting_mobject(self) -> Mobject:
        start = super().create_starting_mobject()
        start.set_opacity(0)
        start.scale(1.0 / self.scale_factor)
        start.shift(-self.shift_vect)
        return start


class FadeOut(Fade):
    def __init__(
        self,
        mobject: Mobject,
        shift: Vect3 = ORIGIN,
        remover: bool = True,
        final_alpha_value: float = 0.0,  # Put it back in original state when done,
        **kwargs
    ):
        super().__init__(
            mobject, shift,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )

    def create_target(self) -> Mobject:
        result = self.mobject.copy()
        result.set_opacity(0)
        result.shift(self.shift_vect)
        result.scale(self.scale_factor)
        return result


class FadeInFromPoint(FadeIn):
    def __init__(self, mobject: Mobject, point: Vect3, **kwargs):
        super().__init__(
            mobject,
            shift=mobject.get_center() - point,
            scale=np.inf,
            **kwargs,
        )


class FadeOutToPoint(FadeOut):
    def __init__(self, mobject: Mobject, point: Vect3, **kwargs):
        super().__init__(
            mobject,
            shift=point - mobject.get_center(),
            scale=0,
            **kwargs,
        )


class FadeTransform(_BlendsOpacity):
    def __init__(
        self,
        mobject: Mobject,
        target_mobject: Mobject,
        stretch: bool = True,
        dim_to_match: int = 1,
        **kwargs
    ):
        self.to_add_on_completion = target_mobject
        self.stretch = stretch
        self.dim_to_match = dim_to_match

        self.mobject_before = mobject.copy()
        super().__init__(Group(mobject, target_mobject.copy()), **kwargs)

    def begin(self) -> None:
        self.ending_mobject = self.mobject.copy()
        Animation.begin(self)
        # Both 'start' and 'end' consists of the source and target mobjects.
        # At the start, the traget should be faded replacing the source,
        # and at the end it should be the other way around.
        start, end = self.starting_mobject, self.ending_mobject
        for m0, m1 in ((start[1], start[0]), (end[0], end[1])):
            self.ghost_to(m0, m1)
        # The two ends only became what they are here, so what a blend between them comes to
        # has to be settled again, having been settled over what they held a moment ago
        self.prepare_interpolation()

    def ghost_to(self, source: Mobject, target: Mobject) -> None:
        source.replace(target, stretch=self.stretch, dim_to_match=self.dim_to_match)
        # All but where the target is and how its mesh is laid out, which are its own
        uniforms = target.get_uniforms()
        source.set_uniform(**{
            key: uniforms[key] for key in uniforms
            if key not in ("model", "resolution", "closed_axes")
        })
        source.set_opacity(0)

    def get_all_mobjects(self) -> list[Mobject]:
        return [
            self.mobject,
            self.starting_mobject,
            self.ending_mobject,
        ]

    def get_all_families_zipped(self) -> zip[tuple[Mobject]]:
        return Animation.get_all_families_zipped(self)

    def get_interpolation_ends(self) -> tuple[Mobject, Mobject]:
        # Its own pair rather than Transform's, this one never having made a target_copy
        return self.starting_mobject, self.ending_mobject

    def clean_up_from_scene(self, scene: Scene) -> None:
        Animation.clean_up_from_scene(self, scene)
        scene.remove(self.mobject)
        self.mobject[0].become(self.mobject_before)
        if not self.remover:
            scene.add(self.to_add_on_completion)


class FadeTransformPieces(FadeTransform):
    def begin(self) -> None:
        self.mobject[0].align_family(self.mobject[1])
        super().begin()

    def ghost_to(self, source: Mobject, target: Mobject) -> None:
        for sm0, sm1 in zip(source.get_family(), target.get_family()):
            super().ghost_to(sm0, sm1)


class VFadeIn(Animation):
    """
    VFadeIn and VFadeOut only work for VMobjects,
    """
    def __init__(self, vmobject: VMobject, suspend_mobject_updating: bool = False, **kwargs):
        super().__init__(
            vmobject,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def interpolate_submobject(
        self,
        submob: VMobject,
        start: VMobject,
        alpha: float
    ) -> None:
        rgbas = start.data.rows_or_defaults["stroke_rgba"]
        submob.set_stroke(
            opacity=start.get_stroke_opacity() * _fade_opacity(alpha, _brightness(rgbas[:, :3]))
        )
        fill_rgb = start.uniforms.array["fill_rgba"][:, :3]
        submob.set_fill(
            opacity=start.get_fill_opacity() * _fade_opacity(alpha, _brightness(fill_rgb))
        )


class VFadeOut(VFadeIn):
    def __init__(
        self,
        vmobject: VMobject,
        remover: bool = True,
        final_alpha_value: float = 0.0,
        **kwargs
    ):
        super().__init__(
            vmobject,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )

    def interpolate_submobject(
        self,
        submob: VMobject,
        start: VMobject,
        alpha: float
    ) -> None:
        super().interpolate_submobject(submob, start, 1 - alpha)


class VFadeInThenOut(VFadeIn):
    def __init__(
        self,
        vmobject: VMobject,
        rate_func: Callable[[float], float] = there_and_back,
        remover: bool = True,
        final_alpha_value: float = 0.5,
        **kwargs
    ):
        super().__init__(
            vmobject,
            rate_func=rate_func,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )
