from __future__ import annotations

from phanimlib.animation.animation import Animation
from phanimlib.animation.animation import prepare_animation
from phanimlib.mobject.mobject import _AnimationBuilder
from phanimlib.mobject.mobject import Group
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.iterables import remove_list_redundancies
from phanimlib.utils.rate_functions import linear
from phanimlib.utils.simple_functions import clip

from typing import TYPE_CHECKING, Union, Iterable
AnimationType = Union[Animation, _AnimationBuilder]

if TYPE_CHECKING:
    from typing import Callable, Optional

    from phanimlib.mobject.mobject import Mobject
    from phanimlib.scene.scene import Scene


DEFAULT_LAGGED_START_LAG_RATIO = 0.05


class AnimationGroup(Animation):
    def __init__(
        self,
        *args: AnimationType | Iterable[AnimationType],
        run_time: Optional[float] = None,  # If None, default to sum of inputed animation runtimes
        lag_ratio: float = 0.0,
        group: Optional[Mobject] = None,
        group_type: Optional[type] = None,
        time_span: tuple[float, float] | None = None,
        # On top of the rate functions which the animations have themselves
        rate_func: Callable[[float], float] = linear,
        **kwargs
    ):
        animations = args[0] if args and isinstance(args[0], Iterable) else args
        self.animations = [prepare_animation(anim) for anim in animations]
        self.build_animations_with_timings(lag_ratio)
        self.run_time = self.max_end_time if run_time is None else run_time
        # Whether the run time follows from those of the animations
        self.has_natural_run_time = run_time is None
        if time_span is not None:
            # The contents are laid out over their own natural stretch of time, and it is
            # time_spanned_alpha which fits that stretch into the span, see interpolate. So
            # the run_time here is what the scene plays for, which has to reach the span's end.
            self.run_time = max(self.run_time, time_span[1])
        self.lag_ratio = lag_ratio
        mobs = remove_list_redundancies([a.mobject for a in self.animations])
        if group is not None:
            self.group = group
        elif group_type is not None:
            self.group = group_type(*mobs)
        elif all(isinstance(anim.mobject, VMobject) for anim in self.animations):
            self.group = VGroup(*mobs)
        else:
            self.group = Group(*mobs)

        super().__init__(
            self.group,
            run_time=self.run_time,
            lag_ratio=lag_ratio,
            time_span=time_span,
            rate_func=rate_func,
            **kwargs
        )

    def get_all_mobjects(self) -> Mobject:
        return self.group

    def begin(self) -> None:
        self.group.set_animating_status(True)
        for anim in self.animations:
            anim.begin()
        # self.init_run_time()

    def finish(self) -> None:
        self.group.set_animating_status(False)
        for anim in self.animations:
            anim.finish()
        self.settle()

    def settle(self) -> None:
        """
        The animations have all finished by now, which is not where a rate function like
        there_and_back ends.
        """
        if abs(self.rate_func(1) - 1) > 1e-9:
            self.interpolate(1)

    def update_rate_info(
        self,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ):
        super().update_rate_info(run_time, rate_func, lag_ratio)
        if run_time is not None:
            self.has_natural_run_time = False
        if lag_ratio is not None:
            self.build_animations_with_timings(lag_ratio)
            if self.has_natural_run_time:
                span_end = 0 if self.time_span is None else self.time_span[1]
                self.run_time = max(self.max_end_time, span_end)
        return self

    def set_run_time(self, run_time: float):
        self.has_natural_run_time = False
        return super().set_run_time(run_time)

    def clean_up_from_scene(self, scene: Scene) -> None:
        for anim in self.animations:
            anim.clean_up_from_scene(scene)
        super().clean_up_from_scene(scene)

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        for anim in self.animations:
            anim.update_reference_mobjects(dt, frame_rate)

    def build_animations_with_timings(self, lag_ratio: float) -> None:
        """
        Creates a list of triplets of the form
        (anim, start_time, end_time)
        """
        self.anims_with_timings = []
        curr_time = 0
        for anim in self.animations:
            start_time = curr_time
            end_time = start_time + anim.get_run_time()
            self.anims_with_timings.append(
                (anim, start_time, end_time)
            )
            # Start time of next animation is based on the lag_ratio
            curr_time = interpolate(
                start_time, end_time, lag_ratio
            )
        self.max_end_time = max((awt[2] for awt in self.anims_with_timings), default=0)

    def get_inner_time(self, alpha: float) -> float:
        """Where in the timings of the animations the group is"""
        return self.rate_func(self.time_spanned_alpha(alpha)) * self.max_end_time

    def interpolate(self, alpha: float) -> None:
        # Note, if the run_time of AnimationGroup has been
        # set to something other than its default, these
        # times might not correspond to actual times,
        # e.g. of the surrounding scene.  Instead they'd
        # be a rescaled version.  But that's okay!
        time = self.get_inner_time(alpha)
        for anim, start_time, end_time in self.anims_with_timings:
            anim_time = end_time - start_time
            if anim_time == 0:
                sub_alpha = 0
            else:
                sub_alpha = clip((time - start_time) / anim_time, 0, 1)
            anim.interpolate(sub_alpha)


class Succession(AnimationGroup):
    # Each animation begins from what the one before it left
    needs_every_frame = True

    def __init__(
        self,
        *animations: Animation,
        lag_ratio: float = 1.0,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)

    def begin(self) -> None:
        assert len(self.animations) > 0
        self.active_index = 0
        self.n_begun = 1
        self.active_animation = self.animations[0]
        self.active_animation.begin()

    def finish(self) -> None:
        self.active_animation.finish()
        self.settle()

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        # Only the active animation, since the rest are yet to begin, and so
        # have no starting_mobject or target to speak of
        self.active_animation.update_reference_mobjects(dt, frame_rate)

    def interpolate(self, alpha: float) -> None:
        time = self.get_inner_time(alpha)
        # The last one which has started by now
        index = max(
            (i for i, awt in enumerate(self.anims_with_timings) if awt[1] <= time),
            default=0,
        )
        # A long step may pass over whole animations, which still have to happen
        while self.active_index < index:
            self.active_animation.finish()
            self.active_index += 1
            self.active_animation = self.animations[self.active_index]
            if self.active_index == self.n_begun:
                self.active_animation.begin()
                self.n_begun += 1
        # A rate function may also go back, over animations which have begun already
        while self.active_index > index:
            self.active_animation.interpolate(0)
            self.active_index -= 1
            self.active_animation = self.animations[self.active_index]

        animation, start_time, end_time = self.anims_with_timings[index]
        anim_time = end_time - start_time
        animation.interpolate(clip((time - start_time) / anim_time, 0, 1) if anim_time else 1)


class LaggedStart(AnimationGroup):
    def __init__(
        self,
        *animations,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)


class LaggedStartMap(LaggedStart):
    def __init__(
        self,
        anim_func: Callable[[Mobject], Animation],
        group: Mobject,
        run_time: float = 2.0,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        time_span: tuple[float, float] | None = None,
        **kwargs
    ):
        # Named rather than left in kwargs, which are handed to each member rather than
        # to the group, and a span belongs to the group
        anim_kwargs = dict(kwargs)
        anim_kwargs.pop("lag_ratio", None)
        super().__init__(
            *(anim_func(submob, **anim_kwargs) for submob in group),
            run_time=run_time,
            lag_ratio=lag_ratio,
            group=group,
            time_span=time_span,
        )
