from __future__ import annotations
from functools import lru_cache

import numpy as np

from phanimlib.constants import DOWN, LEFT, RIGHT, UP
from phanimlib.constants import DEFAULT_MOBJECT_COLOR
from phanimlib.mobject.svg.tex_mobject import Tex
from phanimlib.mobject.svg.text_mobject import Text
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.paths import straight_path
from phanimlib.utils.bezier import interpolate

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import TypeVar, Callable
    from phanimlib.mobject.mobject import Mobject
    from phanimlib.typing import ManimColor, Vect3, Self

    T = TypeVar("T", bound=VMobject)


@lru_cache()
def _char_to_cached_mob(char: str, config_items: tuple):
    return _make_char_to_mob(char, dict(config_items))


def _make_char_to_mob(char: str, text_config: dict):
    if "\\" in char or char == "i":
        # This is for when the "character" is a LaTeX command
        # like ^\circ or \dots
        return Tex(char, **text_config)
    else:
        return Text(char, **text_config)


def char_to_cached_mob(char: str, **text_config):
    items = []
    for key, value in text_config.items():
        try:
            hash(value)
        except TypeError as error:
            raise TypeError(
                f"char_to_cached_mob() text_config[{key!r}] must be hashable, "
                f"got {type(value).__name__}"
            ) from error
        items.append((key, value))
    return _char_to_cached_mob(char, tuple(sorted(items)))


class DecimalNumber(VMobject):
    def __init__(
        self,
        number: float | complex = 0,
        color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: float = 0,
        fill_opacity: float = 1.0,
        fill_border_width: float = 0.5,
        num_decimal_places: int = 2,
        min_total_width: Optional[int] = 0,
        include_sign: bool = False,
        group_with_commas: bool = True,
        digit_buff_per_font_unit: float = 0.001,
        show_ellipsis: bool = False,
        unit: str | None = None,  # Aligned to bottom unless it starts with "^"
        include_background_rectangle: bool = False,
        hide_zero_components_on_complex: bool = True,
        edge_to_fix: Vect3 = LEFT,
        font_size: float = 48,
        text_config: dict = dict(),  # Do not pass in font_size here
        **kwargs
    ):
        self.num_decimal_places = num_decimal_places
        self.include_sign = include_sign
        self.group_with_commas = group_with_commas
        self.min_total_width = min_total_width
        self.digit_buff_per_font_unit = digit_buff_per_font_unit
        self.show_ellipsis = show_ellipsis
        self.unit = unit
        self.include_background_rectangle = include_background_rectangle
        self.hide_zero_components_on_complex = hide_zero_components_on_complex
        self.edge_to_fix = edge_to_fix
        self.font_size = font_size
        self.text_config = dict(text_config)

        super().__init__(
            color=color,
            stroke_width=stroke_width,
            fill_opacity=fill_opacity,
            fill_border_width=fill_border_width,
            **kwargs
        )

        self.set_submobjects_from_number(number)
        self.init_colors()
        self.draw_fills_together_if_disjoint()

    def set_submobjects_from_number(self, number: float | complex) -> None:
        # Create the submobject list
        self.number = number
        self.num_string = self.get_num_string(number)

        # Submob_templates will be a list of cached Tex and Text mobjects,
        # with the intent of calling .copy or .become on them
        submob_templates = list(map(self.char_to_mob, self.num_string))
        if self.show_ellipsis:
            dots = self.char_to_mob("...")
            dots.arrange(RIGHT, buff=2 * dots[0].get_width())
            submob_templates.append(dots)
        if self.unit is not None:
            submob_templates.append(self.char_to_mob(self.unit))

        # Set internals
        font_size = self.get_font_size()
        if len(submob_templates) == len(self.submobjects):
            for sm, smt in zip(self.submobjects, submob_templates):
                sm.become(smt)
                sm.scale(font_size / smt.font_size)
        else:
            self.set_submobjects([
                smt.copy().scale(font_size / smt.font_size)
                for smt in submob_templates
            ])

        self._layout_submobjects()

        if self.include_background_rectangle:
            self.add_background_rectangle()

    def _layout_submobjects(self) -> None:
        digit_buff = self.digit_buff_per_font_unit * self.get_font_size()
        self.arrange(RIGHT, buff=digit_buff, aligned_edge=DOWN)

        # Handle alignment of special characters
        for i, c in enumerate(self.num_string):
            if c == "–" and len(self.num_string) > i + 1:
                self[i].align_to(self[i + 1], UP)
                self[i].shift(self[i + 1].get_height() * DOWN / 2)
            elif c == ",":
                self[i].shift(self[i].get_height() * DOWN / 2)
        if self.unit and self.unit.startswith("^"):
            self[-1].align_to(self, UP)

    def get_num_string(self, number: float | complex) -> str:
        if isinstance(number, complex):
            if self.hide_zero_components_on_complex and number.imag == 0:
                number = number.real
                formatter = self.get_formatter()
            elif self.hide_zero_components_on_complex and number.real == 0:
                number = number.imag
                formatter = self.get_formatter() + "i"
            else:
                formatter = self.get_complex_formatter()
        else:
            formatter = self.get_formatter()
        if self.num_decimal_places == 0 and isinstance(number, (float, np.floating)):
            number = int(np.round(number))
        num_string = formatter.format(number)

        rounded_num = np.round(number, self.num_decimal_places)
        if num_string.startswith("-") and rounded_num == 0:
            if self.include_sign:
                num_string = "+" + num_string[1:]
            else:
                num_string = num_string[1:]
        num_string = num_string.replace("-", "–")
        return num_string

    def char_to_mob(self, char: str) -> Text:
        return char_to_cached_mob(char, **self.text_config)

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[[np.ndarray, np.ndarray, float], np.ndarray] = straight_path
    ) -> Self:
        super().interpolate(mobject1, mobject2, alpha, path_func)
        if hasattr(mobject1, "font_size") and hasattr(mobject2, "font_size"):
            self.font_size = interpolate(mobject1.font_size, mobject2.font_size, alpha)
        return self

    def get_font_size(self) -> float:
        return self.font_size

    def get_formatter(self, **kwargs) -> str:
        """
        Configuration is based first off instance attributes,
        but overwritten by any kew word argument.  Relevant
        key words:
        - include_sign
        - group_with_commas
        - num_decimal_places
        - field_name (e.g. 0 or 0.real)
        - whole_format (without decimals, "d" being for integers only)
        """
        config = dict([
            (attr, getattr(self, attr))
            for attr in [
                "include_sign",
                "group_with_commas",
                "num_decimal_places",
                "min_total_width",
            ]
        ])
        config.update(kwargs)
        ndp = config["num_decimal_places"]
        return "".join([
            "{",
            config.get("field_name", ""),
            ":",
            "+" if config["include_sign"] else "",
            "0" + str(config.get("min_total_width", "")) if config.get("min_total_width") else "",
            "," if config["group_with_commas"] else "",
            f".{ndp}f" if ndp > 0 else config.get("whole_format", "d"),
            "}",
        ])

    def get_complex_formatter(self, **kwargs) -> str:
        return "".join([
            self.get_formatter(field_name="0.real", whole_format=".0f"),
            self.get_formatter(field_name="0.imag", include_sign=True, whole_format=".0f"),
            "i"
        ])

    def get_tex(self):
        return self.num_string

    def _update_digits_in_place(
        self,
        number: float | complex,
        new_num_string: str,
    ) -> list[Mobject] | None:
        old_num_string = self.num_string
        if (
            len(new_num_string) != len(old_num_string)
            or len(self.submobjects) < len(old_num_string)
            or self.include_background_rectangle
        ):
            return None

        self.number = number
        self.num_string = new_num_string
        font_size = self.get_font_size()
        changed: list[Mobject] = []
        for i, (old_char, new_char) in enumerate(zip(old_num_string, new_num_string)):
            if old_char == new_char:
                continue
            sm = self.submobjects[i]
            template = self.char_to_mob(new_char)
            flags = [(m.depth_test, m.z_index) for m in sm.get_family()]
            sm.become(template)
            sm.scale(font_size / template.font_size)
            for m, (depth_test, z_index) in zip(sm.get_family(), flags):
                m.depth_test = depth_test
                m.z_index = z_index
            changed.append(sm)
        return changed

    def _layout_number_in_place(self, anchor_point: Vect3) -> None:
        """Place every glyph as arrange() and move_to() would, moving only glyphs that change."""
        submobjects = self.submobjects
        count = len(submobjects)
        if count == 0:
            return

        widths = [sm.get_width() for sm in submobjects]
        heights = [sm.get_height() for sm in submobjects]
        digit_buff = self.digit_buff_per_font_unit * self.get_font_size()
        lefts: list[float] = []
        cursor = 0.0
        for width in widths:
            lefts.append(cursor)
            cursor += width + digit_buff
        total_width = cursor - digit_buff
        max_height = max(heights)

        x_centers = [
            left + 0.5 * width - 0.5 * total_width
            for left, width in zip(lefts, widths)
        ]
        y_centers = [
            -0.5 * max_height + 0.5 * height
            for height in heights
        ]

        # Match the manual alignment of special characters in _layout_submobjects.
        num_len = len(self.num_string)
        for i, char in enumerate(self.num_string):
            if i >= count:
                break
            if char == "–" and num_len > i + 1:
                y_centers[i] = y_centers[i + 1] - 0.5 * heights[i]
            elif char == ",":
                y_centers[i] -= 0.5 * heights[i]
        if self.unit and self.unit.startswith("^") and count > num_len:
            top = max(y + 0.5 * height for y, height in zip(y_centers, heights))
            y_centers[-1] = top - 0.5 * heights[-1]

        min_x = min(x - 0.5 * width for x, width in zip(x_centers, widths))
        max_x = max(x + 0.5 * width for x, width in zip(x_centers, widths))
        min_y = min(y - 0.5 * height for y, height in zip(y_centers, heights))
        max_y = max(y + 0.5 * height for y, height in zip(y_centers, heights))

        def edge_coord(sign: float, low: float, high: float) -> float:
            if sign < 0:
                return low
            if sign > 0:
                return high
            return 0.5 * (low + high)

        dx = anchor_point[0] - edge_coord(float(self.edge_to_fix[0]), min_x, max_x)
        dy = anchor_point[1] - edge_coord(float(self.edge_to_fix[1]), min_y, max_y)
        target_z = anchor_point[2]

        for sm, x, y in zip(submobjects, x_centers, y_centers):
            center = sm.get_center()
            delta = np.array([
                x + dx - center[0],
                y + dy - center[1],
                target_z - center[2],
            ])
            if np.any(np.abs(delta) > 1e-12):
                sm.shift(delta)

    def set_value(self, number: float | complex) -> Self:
        move_to_point = self.get_edge_center(self.edge_to_fix)
        new_num_string = self.get_num_string(number)
        if new_num_string == self.num_string:
            self.number = number
            return self

        style = self.family_members_with_points()[0].get_style()
        changed = self._update_digits_in_place(number, new_num_string)
        if changed is None:
            self.set_submobjects_from_number(number)
            self.move_to(move_to_point, self.edge_to_fix)
            self.set_style(**style)
            for submob in self.get_family():
                submob.uniforms.update(self.uniforms)
        else:
            self._layout_number_in_place(move_to_point)
            self.set_style(**style, recurse=False)
            for sm in changed:
                sm.set_style(**style)
                for submob in sm.get_family():
                    submob.uniforms.update(self.uniforms)
        # Digits are laid out in a row a buff apart, so they usually share a draw
        self.draw_fills_together_if_disjoint()
        return self

    def _handle_scale_side_effects(self, scale_factor: float) -> Self:
        self.font_size *= scale_factor
        return self

    def get_value(self) -> float | complex:
        return self.number

    def increment_value(self, delta_t: float | complex = 1) -> Self:
        self.set_value(self.get_value() + delta_t)
        return self


class Integer(DecimalNumber):
    def __init__(
        self,
        number: int = 0,
        num_decimal_places: int = 0,
        **kwargs,
    ):
        super().__init__(number, num_decimal_places=num_decimal_places, **kwargs)

    def get_value(self) -> int:
        return int(np.round(super().get_value()))
