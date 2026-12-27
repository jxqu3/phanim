from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from phanimlib.constants import BLUE_B, BLUE_D, BLUE_E, GREY_BROWN, DEFAULT_MOBJECT_COLOR
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.bezier import approx_smooth_quadratic_bezier_handles
from phanimlib.utils.rate_functions import smooth

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, List
    from phanimlib.typing import ManimColor, Vect3, Self


class AnimatedBoundary(VGroup):
    def __init__(
        self,
        vmobject: VMobject,
        colors: List[ManimColor] = [BLUE_D, BLUE_B, BLUE_E, GREY_BROWN],
        max_stroke_width: float = 3.0,
        cycle_rate: float = 0.5,
        back_and_forth: bool = True,
        draw_rate_func: Callable[[float], float] = smooth,
        fade_rate_func: Callable[[float], float] = smooth,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vmobject: VMobject = vmobject
        self.colors = colors
        self.max_stroke_width = max_stroke_width
        self.cycle_rate = cycle_rate
        self.back_and_forth = back_and_forth
        self.draw_rate_func = draw_rate_func
        self.fade_rate_func = fade_rate_func

        self.boundary_copies: list[VMobject] = [
            vmobject.copy().set_style(
                stroke_width=0,
                fill_opacity=0
            )
            for x in range(2)
        ]
        self.add(*self.boundary_copies)
        self.total_time: float = 0
        self.add_updater(
            lambda m, dt: self.update_boundary_copies(dt)
        )

    def update_boundary_copies(self, dt: float) -> Self:
        # Not actual time, but something which passes at
        # an altered rate to make the implementation below
        # cleaner
        time = self.total_time * self.cycle_rate
        growing, fading = self.boundary_copies
        colors = self.colors
        msw = self.max_stroke_width
        vmobject = self.vmobject

        index = int(time % len(colors))
        alpha = time % 1
        draw_alpha = self.draw_rate_func(alpha)
        fade_alpha = self.fade_rate_func(alpha)

        if self.back_and_forth and int(time) % 2 == 1:
            bounds = (1 - draw_alpha, 1)
        else:
            bounds = (0, draw_alpha)
        self.full_family_become_partial(growing, vmobject, *bounds)
        growing.set_stroke(colors[index], width=msw)

        if time >= 1:
            self.full_family_become_partial(fading, vmobject, 0, 1)
            fading.set_stroke(
                color=colors[index - 1],
                width=(1 - fade_alpha) * msw
            )

        self.total_time += dt
        return self

    def full_family_become_partial(
        self,
        mob1: VMobject,
        mob2: VMobject,
        a: float,
        b: float
    ) -> Self:
        family1 = mob1.family_members_with_points()
        family2 = mob2.family_members_with_points()
        for sm1, sm2 in zip(family1, family2):
            sm1.pointwise_become_partial(sm2, a, b)
        return self


class TracedPath(VMobject):
    # How many trailing anchors are re-solved when one is appended. A handle
    # depends on the four anchors around it, so only the last few handles can
    # change, and the middle of this window is exact.
    smoothing_window: int = 8

    def __init__(
        self,
        traced_point_func: Callable[[], Vect3],
        time_traced: float = np.inf,
        time_per_anchor: float = 1.0 / 15,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: float | Iterable[float] = 2.0,
        stroke_opacity: float = 1.0,
        **kwargs
    ):
        self.stroke_config = dict(
            color=stroke_color,
            width=stroke_width,
            opacity=stroke_opacity,
        )

        super().__init__(**kwargs)
        self.traced_point_func = traced_point_func
        self.time_traced = time_traced
        self.time_per_anchor = time_per_anchor
        self.time: float = 0
        self.traced_points: list[np.ndarray] = []
        self._last_anchor_time: float = -np.inf
        self.add_updater(lambda m, dt: m.update_path(dt))

    def update_path(self, dt: float) -> Self:
        if dt == 0:
            return self
        self.time += dt
        # Recording every frame makes the history grow at the frame rate for no
        # visible gain; anchors are what the spline is solved through.
        if self.time - self._last_anchor_time < self.time_per_anchor:
            return self
        if self._last_anchor_time < 0 or self.time_per_anchor <= 0:
            self._last_anchor_time = self.time
        else:
            # Advance by the stride rather than to now, so frame quantisation
            # cannot slowly stretch the interval.
            self._last_anchor_time += self.time_per_anchor
        point = self.traced_point_func().copy()
        self.traced_points.append(point)

        if self.time_traced < np.inf:
            self._rebuild_bounded_window(dt)
        else:
            self._append_smooth_tail()
        return self

    def _rebuild_bounded_window(self, dt: float) -> None:
        # The trail is already bounded by time_traced, so rebuilding this
        # window is constant work.
        period = self.time_per_anchor if self.time_per_anchor > 0 else max(dt, 1e-9)
        n_relevant_points = max(2, int(self.time_traced / period + 0.5))
        n_tps = len(self.traced_points)
        # Every now and then refresh the list
        if n_tps > 10 * n_relevant_points:
            self.traced_points = self.traced_points[-n_relevant_points:]
            n_tps = n_relevant_points
        if n_tps < n_relevant_points:
            points = self.traced_points + [self.traced_points[-1]] * (
                n_relevant_points - n_tps
            )
        else:
            points = self.traced_points[n_tps - n_relevant_points:]

        self.set_points_smoothly(points)
        self.set_stroke(**self.stroke_config)

    def _append_smooth_tail(self) -> None:
        points = self.traced_points
        n = len(points)
        if n == 1:
            self.set_points(points[0][np.newaxis, :])
            self.set_stroke(**self.stroke_config)
            return
        if (
            n < self.smoothing_window
            or np.allclose(points[0], points[-1], atol=self.tolerance_for_point_equality)
        ):
            # Too short to have left context, or a closed path whose first
            # handle depends on the end: rebuild exactly as before.
            self.set_points_smoothly(points)
            self.set_stroke(**self.stroke_config)
            return

        window_start = n - self.smoothing_window
        window = np.array(points[window_start:n])
        handles = approx_smooth_quadratic_bezier_handles(window)

        # The handle between the last two old anchors changes with the new
        # one; the new handle and anchor are appended below.
        last_old_handle = n - 3
        with self.data.being_written() as data:
            data["point"][2 * last_old_handle + 1] = handles[
                last_old_handle - window_start
            ]
        self.append_points(np.array([
            handles[n - 2 - window_start],
            points[-1],
        ]))
        # Values which vary along the path are spread over all of it again
        if any(
            isinstance(self.stroke_config[key], Iterable) for key in ("width", "opacity")
        ):
            self.set_stroke(**self.stroke_config)


class TracingTail(TracedPath):
    def __init__(
        self,
        mobject_or_func: Mobject | Callable[[], np.ndarray],
        time_traced: float = 1.0,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_width: float | Iterable[float] = (0, 3),
        stroke_opacity: float | Iterable[float] = (0, 1),
        **kwargs
    ):
        if isinstance(mobject_or_func, Mobject):
            func = mobject_or_func.get_center
        else:
            func = mobject_or_func

        super().__init__(
            func,
            time_traced=time_traced,
            stroke_color=stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
            **kwargs
        )
        curr_point = self.traced_point_func()
        n_points = int(self.time_traced / self.time_per_anchor)
        self.traced_points: list[np.ndarray] = [curr_point.copy() for _ in range(n_points)]
