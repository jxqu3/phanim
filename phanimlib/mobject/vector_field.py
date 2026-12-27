from __future__ import annotations

import itertools as it
import linecache
import math

import numpy as np
from scipy.integrate import solve_ivp

from phanimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
from phanimlib.constants import RIGHT
from phanimlib.constants import DEFAULT_MOBJECT_COLOR
from phanimlib.animation.indication import VShowPassingFlash
from phanimlib.mobject.types.vectorized_mobject import VGroup
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.bezier import interpolate
from phanimlib.utils.bezier import inverse_interpolate
from phanimlib.config import manim_config
from phanimlib.utils.color import color_to_rgba
from phanimlib.utils.color import get_colormap_list
from phanimlib.utils.color import get_color_map
from phanimlib.utils.iterables import cartesian_product
from phanimlib.utils.rate_functions import linear
from phanimlib.utils.space_ops import get_norm


def _resolve_quality(quality: str) -> str:
    """Pick the solver mode. Auto uses fast only in a live preview window."""
    if quality not in ("auto", "fast", "accurate"):
        raise ValueError(
            f"quality must be 'auto', 'fast' or 'accurate', not {quality!r}"
        )
    if quality != "auto":
        return quality
    scene = getattr(manim_config.run, "current_scene", None)
    if scene is not None and getattr(scene, "window", None) is not None:
        writer = getattr(scene, "file_writer", None)
        if writer is not None and not writer.write_to_movie:
            return "fast"
    return "accurate"






_ARROW_OPAQUE_FILL = np.array([1.0, 1.0, 1.0, 1.0])
_ARROW_FILL_SHADER = {
    "fill_color_at(point)": "read_vec4(record, DATA_OFFSET_stroke_rgba)",
}

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Iterable, Sequence, TypeVar, Tuple, Optional
    from phanimlib.typing import ManimColor, Vect3, VectN, VectArray, Vect3Array, Vect4Array

    from phanimlib.mobject.coordinate_systems import CoordinateSystem
    from phanimlib.mobject.mobject import Mobject

    T = TypeVar("T")


#### Delete these two ###
def get_vectorized_rgb_gradient_function(
    min_value: T,
    max_value: T,
    color_map: str
) -> Callable[[VectN], Vect3Array]:
    rgbs = np.array(get_colormap_list(color_map))

    def func(values):
        alphas = inverse_interpolate(
            min_value, max_value, np.array(values)
        )
        alphas = np.clip(alphas, 0, 1)
        scaled_alphas = alphas * (len(rgbs) - 1)
        indices = scaled_alphas.astype(int)
        next_indices = np.clip(indices + 1, 0, len(rgbs) - 1)
        inter_alphas = scaled_alphas % 1
        inter_alphas = inter_alphas.repeat(3).reshape((len(indices), 3))
        result = interpolate(rgbs[indices], rgbs[next_indices], inter_alphas)
        return result

    return func


def get_rgb_gradient_function(
    min_value: T,
    max_value: T,
    color_map: str
) -> Callable[[float], Vect3]:
    vectorized_func = get_vectorized_rgb_gradient_function(min_value, max_value, color_map)
    return lambda value: vectorized_func(np.array([value]))[0]
####


def ode_solution_points(function, state0, time, dt=0.01):
    solution = solve_ivp(
        lambda t, state: function(state),
        t_span=(0, time),
        y0=state0,
        t_eval=np.arange(0, time, dt)
    )
    return solution.y.T


def move_along_vector_field(
    mobject: Mobject,
    func: Callable[[Vect3], Vect3]
) -> Mobject:
    mobject.add_updater(
        lambda m, dt: m.shift(
            func(m.get_center()) * dt
        )
    )
    return mobject


def move_submobjects_along_vector_field(
    mobject: Mobject,
    func: Callable[[Vect3], Vect3]
) -> Mobject:
    def apply_nudge(mob, dt):
        for submob in mob:
            x, y = submob.get_center()[:2]
            if abs(x) < FRAME_WIDTH and abs(y) < FRAME_HEIGHT:
                submob.shift(func(submob.get_center()) * dt)

    mobject.add_updater(apply_nudge)
    return mobject


def move_points_along_vector_field(
    mobject: Mobject,
    func: Callable[[float, float], Iterable[float]],
    coordinate_system: CoordinateSystem
) -> Mobject:
    cs = coordinate_system
    origin = cs.get_origin()

    def apply_nudge(mob, dt):
        mob.apply_function(
            lambda p: p + (cs.c2p(*func(*cs.p2c(p))) - origin) * dt
        )
    mobject.add_updater(apply_nudge)
    return mobject


def get_sample_coords(
    coordinate_system: CoordinateSystem,
    density: float = 1.0
) -> it.product[tuple[Vect3, ...]]:
    ranges = []
    for range_args in coordinate_system.get_all_ranges():
        _min, _max, step = range_args
        step /= density
        ranges.append(np.arange(_min, _max + step, step))
    return np.array(list(it.product(*ranges)))


def vectorize(pointwise_function: Callable[[Tuple], Tuple]):
    def v_func(coords_array: VectArray) -> VectArray:
        return np.array([pointwise_function(*coords) for coords in coords_array])

    return v_func


# Mobjects


class VectorField(VMobject):
    def __init__(
        self,
        # Vectorized function: Takes in an array of coordinates, returns an array of outputs.
        func: Callable[[VectArray], VectArray],
        # Typically a set of Axes or NumberPlane
        coordinate_system: CoordinateSystem,
        sample_coords: Optional[VectArray] = None,
        density: float = 2.0,
        magnitude_range: Optional[Tuple[float, float]] = None,
        color: Optional[ManimColor] = None,
        color_map_name: Optional[str] = "3b1b_colormap",
        color_map: Optional[Callable[[Sequence[float]], Vect4Array]] = None,
        stroke_opacity: float = 1.0,
        stroke_width: float = 3,
        tip_width_ratio: float = 4,
        tip_len_to_width: float = 0.01,
        max_vect_len: float | None = None,
        max_vect_len_to_step_size: float = 0.8,
        flat_stroke: bool = False,
        norm_to_opacity_func=None,  # TODO, check on this
        **kwargs
    ):
        self.func = func
        self.coordinate_system = coordinate_system
        self.stroke_width = stroke_width
        self.tip_width_ratio = tip_width_ratio
        self.tip_len_to_width = tip_len_to_width
        self.norm_to_opacity_func = norm_to_opacity_func

        # Search for sample_points
        if sample_coords is not None:
            self.sample_coords = sample_coords
        else:
            self.sample_coords = get_sample_coords(coordinate_system, density)
        self.update_sample_points()

        if max_vect_len is None:
            points = self.sample_points
            step_size = get_norm(points[1] - points[0]) if len(points) > 1 else 1.0
            self.max_displayed_vect_len = max_vect_len_to_step_size * step_size
        else:
            self.max_displayed_vect_len = max_vect_len * coordinate_system.x_axis.get_unit_size()

        # Prepare the color map
        if magnitude_range is None:
            # A field which is zero everywhere still needs a range
            max_value = max(map(get_norm, func(self.sample_coords))) or 1.0
            magnitude_range = (0, max_value)

        self.magnitude_range = magnitude_range

        if color is not None:
            self.color_map = None
        else:
            self.color_map = color_map or get_color_map(color_map_name)

        self.init_base_stroke_width_array(len(self.sample_coords))

        super().__init__(
            stroke_opacity=stroke_opacity,
            flat_stroke=flat_stroke,
            **kwargs
        )
        self.set_stroke(color, stroke_width)
        self.update_vectors()

    def init_points(self):
        n_samples = len(self.sample_coords)
        self.set_points(np.zeros((8 * n_samples - 1, 3)))

    def get_sample_points(
        self,
        center: np.ndarray,
        width: float,
        height: float,
        depth: float,
        x_density: float,
        y_density: float,
        z_density: float
    ) -> np.ndarray:
        to_corner = np.array([width / 2, height / 2, depth / 2])
        spacings = 1.0 / np.array([x_density, y_density, z_density])
        to_corner = spacings * (to_corner / spacings).astype(int)
        lower_corner = center - to_corner
        upper_corner = center + to_corner + spacings
        return cartesian_product(*(
            np.arange(low, high, space)
            for low, high, space in zip(lower_corner, upper_corner, spacings)
        ))

    def init_base_stroke_width_array(self, n_sample_points):
        arr = np.ones(8 * n_sample_points - 1)
        arr[4::8] = self.tip_width_ratio
        arr[5::8] = self.tip_width_ratio * 0.5
        arr[6::8] = 0
        arr[7::8] = 0
        self.base_stroke_width_array = arr

    def set_sample_coords(self, sample_coords: VectArray):
        self.sample_coords = sample_coords
        return self

    def set_stroke(self, color=None, width=None, opacity=None, behind=None, flat=None, recurse=True):
        super().set_stroke(color, None, opacity, behind, flat, recurse)
        if width is not None:
            self.set_stroke_width(float(width))
        return self

    def set_stroke_width(self, width: float):
        if self.get_num_points() > 0:
            self.data['stroke_width'] = width * self.base_stroke_width_array[:, np.newaxis]
            self.stroke_width = width
        return self

    def update_sample_points(self):
        self.sample_points = self.coordinate_system.c2p(*self.sample_coords.T)

    def get_outputs(self) -> VectArray:
        return self.func(self.sample_coords)

    def update_vectors(self):
        tip_width = self.tip_width_ratio * self.stroke_width
        tip_len = self.tip_len_to_width * tip_width

        # Outputs in the coordinate system
        outputs = self.get_outputs()
        output_norms = np.linalg.norm(outputs, axis=1)[:, np.newaxis]

        # Corresponding vector values in global coordinates
        out_vects = self.coordinate_system.c2p(*outputs.T) - self.coordinate_system.get_origin()
        out_vect_norms = np.linalg.norm(out_vects, axis=1)[:, np.newaxis]
        unit_outputs = np.zeros_like(out_vects)
        np.true_divide(out_vects, out_vect_norms, out=unit_outputs, where=(out_vect_norms > 0))

        # How long should the arrows be drawn, in global coordinates
        max_len = self.max_displayed_vect_len
        if max_len < np.inf:
            drawn_norms = max_len * np.tanh(out_vect_norms / max_len)
        else:
            drawn_norms = out_vect_norms

        # What's the distance from the base of an arrow to
        # the base of its head?
        dist_to_head_base = np.clip(drawn_norms - tip_len, 0, np.inf)  # Mixing units!

        # Everything below writes through views onto the data rather than replacing fields
        with self.data.being_written():
            # Set all points
            points = self.data["point"]
            points[0::8] = self.sample_points
            points[2::8] = self.sample_points + dist_to_head_base * unit_outputs
            points[4::8] = points[2::8]
            points[6::8] = self.sample_points + drawn_norms * unit_outputs
            for i in (1, 3, 5):
                points[i::8] = 0.5 * (points[i - 1::8] + points[i + 1::8])
            points[7::8] = points[6:-1:8]

            # Adjust stroke widths
            width_arr = self.stroke_width * self.base_stroke_width_array
            width_scalars = np.clip(drawn_norms / tip_len, 0, 1)
            width_scalars = np.repeat(width_scalars, 8)[:-1]
            self.get_stroke_widths()[:] = width_scalars * width_arr

            # Potentially adjust opacity and color
            if self.color_map is not None:
                self.get_stroke_colors()  # Ensures the array is updated to appropriate length
                low, high = self.magnitude_range
                self.data['stroke_rgba'][:, :3] = self.color_map(
                    inverse_interpolate(low, high, np.repeat(output_norms, 8)[:-1])
                )[:, :3]

            if self.norm_to_opacity_func is not None:
                self.get_stroke_opacities()[:] = self.norm_to_opacity_func(
                    np.repeat(output_norms, 8)[:-1]
                )
        return self


class TimeVaryingVectorField(VectorField):
    def __init__(
        self,
        # Takes in an array of points and a float for time
        time_func: Callable[[VectArray, float], VectArray],
        coordinate_system: CoordinateSystem,
        **kwargs
    ):
        self.time = 0
        self.time_func = time_func
        super().__init__(lambda coords: time_func(coords, 0), coordinate_system, **kwargs)
        self.add_updater(lambda m, dt: m.increment_time(dt))
        self.always.update_vectors()

    def get_outputs(self) -> VectArray:
        # From the time of this very mobject, which a copy has one of its own of
        return self.time_func(self.sample_coords, self.time)

    def increment_time(self, dt):
        self.time += dt


class StreamLines(VGroup):
    def __init__(
        self,
        func: Callable[[VectArray], VectArray],
        coordinate_system: CoordinateSystem,
        density: float = 1.0,
        n_repeats: int = 1,
        noise_factor: float | None = None,
        # Config for drawing lines
        solution_time: float = 3,
        dt: float = 0.05,
        arc_len: float = 3,
        max_time_steps: int = 200,
        n_samples_per_line: int = 10,
        cutoff_norm: float = 15,
        # Style info
        stroke_width: float = 1.0,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_opacity: float = 1,
        color_by_magnitude: bool = True,
        magnitude_range: Tuple[float, float] = (0, 2.0),
        taper_stroke_width: bool = False,
        color_map: str = "3b1b_colormap",
        **kwargs
    ):
        super().__init__(**kwargs)
        self.func = func
        self.coordinate_system = coordinate_system
        self.density = density
        self.n_repeats = n_repeats
        self.noise_factor = noise_factor
        self.solution_time = solution_time
        self.dt = dt
        self.arc_len = arc_len
        self.max_time_steps = max_time_steps
        self.n_samples_per_line = n_samples_per_line
        self.cutoff_norm = cutoff_norm
        self.stroke_width = stroke_width
        self.stroke_color = stroke_color
        self.stroke_opacity = stroke_opacity
        self.color_by_magnitude = color_by_magnitude
        self.magnitude_range = magnitude_range
        self.taper_stroke_width = taper_stroke_width
        self.color_map = color_map

        self.draw_lines()
        self.init_style()

    def point_func(self, points: Vect3Array) -> Vect3:
        in_coords = np.array(self.coordinate_system.p2c(points)).T
        out_coords = self.func(in_coords)
        origin = self.coordinate_system.get_origin()
        return self.coordinate_system.c2p(*out_coords.T) - origin

    def draw_lines(self) -> None:
        lines = []

        # Todo, it feels like coordinate system should just have
        # the ODE solver built into it, no?
        lines = []

        def velocity(coords):
            # The solver moves one point at a time, the function takes an array of them
            return self.func(coords[np.newaxis, :])[0]

        for coords in self.get_sample_coords():
            solution_coords = ode_solution_points(velocity, coords, self.solution_time, self.dt)
            line = VMobject()
            line.set_points_smoothly(self.coordinate_system.c2p(*solution_coords.T))
            # TODO, account for arc length somehow?
            line.virtual_time = self.solution_time
            lines.append(line)
        self.set_submobjects(lines)

    def get_sample_coords(self):
        cs = self.coordinate_system
        sample_coords = get_sample_coords(cs, self.density)

        noise_factor = self.noise_factor
        if noise_factor is None:
            noise_factor = (cs.x_axis.get_unit_size() / self.density) * 0.5

        return np.array([
            coords + noise_factor * np.random.random(coords.shape)
            for n in range(self.n_repeats)
            for coords in sample_coords
        ])

    def init_style(self) -> None:
        if self.color_by_magnitude:
            values_to_rgbs = get_vectorized_rgb_gradient_function(
                *self.magnitude_range, self.color_map,
            )
            cs = self.coordinate_system
            for line in self.submobjects:
                coords = np.array(cs.p2c(line.get_points())).T
                norms = np.linalg.norm(self.func(coords), axis=1)
                rgbs = values_to_rgbs(norms)
                rgbas = np.zeros((len(rgbs), 4))
                rgbas[:, :3] = rgbs
                rgbas[:, 3] = self.stroke_opacity
                line.set_rgba_array(rgbas, "stroke_rgba")
        else:
            self.set_stroke(self.stroke_color, opacity=self.stroke_opacity)

        if self.taper_stroke_width:
            width = [0, self.stroke_width, 0]
        else:
            width = self.stroke_width
        self.set_stroke(width=width)


class FieldLines(VGroup):
    """Curves that follow a vector field.

    Each curve starts at a seed point and moves along the field, so it shows
    where a particle would go. The solver is deterministic and has no
    randomness, so the same input and solver mode always draw the same picture.
    That keeps timeline seeking and repeated renders identical.

    The field follows the `VectorField` convention: `func` takes an array of
    coordinates in the coordinate system and returns an array of vectors in the
    same units.

    Parameters
    ----------
    func
        Field function. Takes an array of shape `(n, dimension)` and returns
        an array of the same shape.
    coordinate_system
        The system the field lives in, for example `Axes` or `ThreeDAxes`.
        Its ranges also bound the curves.
    density
        Seed density when `seeds` is None.
    seeds
        Optional seed coordinates, one row per line. A function with no
        arguments is also accepted; it is called again on each `refresh()`,
        so the seeds can follow a moving field.
    seed_filter
        Optional function that takes the seed coordinates and returns a bool
        mask. Use it to start lines only in part of the plane.
    step_size
        Length of one integration step, in frame units.
    max_steps
        Largest number of steps in each direction. Each step costs field calls,
        so a large value makes a scene slower.
    max_length
        Largest arc length of a curve, in frame units. None means no limit.
        With `bidirectional`, this is the budget for each direction.
    min_magnitude_ratio
        A curve stops where the field is weaker than this fraction of the
        strongest seed value. It stops lines that fall into a point.
    bidirectional
        Also integrate backwards from the seed, so the curve crosses the seed.
    arrow_spacing
        Distance between direction arrows, in frame units. None draws no
        arrows.
    quality
        Solver mode: "auto" (default), "fast" or "accurate". "auto" uses
        the adaptive fast solver only in a live preview window that is not
        writing a movie. Final renders and headless use stay accurate.
    batched
        Pack all lines into one mobject and all arrows into one mobject
        (default True) so they use at most two GPU draws. Set False to keep
        one mobject per line slot and per arrow for compatibility.

    Call `refresh()` to retrace the field and update the existing lines and
    arrows in place when the field changes, for example from an updater.
    """

    def __init__(
        self,
        func: Callable[[VectArray], VectArray],
        coordinate_system: CoordinateSystem,
        density: float = 1.0,
        seeds: Optional[VectArray] = None,
        seed_filter: Optional[Callable[[VectArray], np.ndarray]] = None,
        step_size: float = 0.05,
        max_steps: int = 300,
        max_length: Optional[float] = None,
        min_magnitude_ratio: float = 1e-3,
        bidirectional: bool = True,
        max_points_per_line: int = 80,
        quality: str = "auto",
        # Style info
        stroke_width: float = 1.5,
        stroke_color: ManimColor = DEFAULT_MOBJECT_COLOR,
        stroke_opacity: float = 1.0,
        color_by_magnitude: bool = True,
        magnitude_range: Optional[Tuple[float, float]] = None,
        color_map: str = "3b1b_colormap",
        taper_stroke_width: bool = False,
        arrow_spacing: Optional[float] = None,
        arrow_size: float = 0.15,
        arrow_thickness: float = 1.5,
        arrow_color: Optional[ManimColor] = None,
        batched: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.func = func
        self.coordinate_system = coordinate_system
        self.density = density
        self.step_size = step_size
        self.max_steps = max_steps
        self.max_length = max_length
        self.min_magnitude_ratio = min_magnitude_ratio
        self.bidirectional = bidirectional
        self.max_points_per_line = max_points_per_line
        self.quality = _resolve_quality(quality)
        self.stroke_width = stroke_width
        self.stroke_color = stroke_color
        self.stroke_opacity = stroke_opacity
        self.color_by_magnitude = color_by_magnitude
        self.color_map = color_map
        self.taper_stroke_width = taper_stroke_width
        self.arrow_spacing = arrow_spacing
        self.arrow_size = arrow_size
        self.arrow_thickness = arrow_thickness
        self.arrow_color = arrow_color
        self.batched = bool(batched)

        ranges = coordinate_system.get_all_ranges()
        if len(ranges) == 0:
            raise ValueError(
                "FieldLines needs a coordinate system with ranges, "
                f"but {type(coordinate_system).__name__} has none"
            )
        self.range_low = np.array([r[0] for r in ranges], dtype=float)
        self.range_high = np.array([r[1] for r in ranges], dtype=float)
        self.origin = coordinate_system.get_origin()
        self._affine_mapping = self._build_affine_mapping()
        if self._affine_mapping is None:
            raise ValueError(
                "FieldLines needs a coordinate system with an affine mapping "
                "(linear axes and a fixed origin), but "
                f"{type(coordinate_system).__name__} is not one"
            )

        self._seed_source = seeds if callable(seeds) else None
        self._seed_filter = seed_filter
        self.seed_coords = self.get_seed_coords(seeds, seed_filter)
        self.seed_points = self.coords_to_points(self.seed_coords)

        self._auto_magnitude_range = magnitude_range is None
        if magnitude_range is None:
            self.magnitude_range = (0.0, 0.0)
        else:
            self.magnitude_range = magnitude_range
        self.min_magnitude = 0.0

        # Caches, pool state and reusable buffers. Buffers live in a dict so
        # timeline copies do not copy the scratch arrays.
        self._colormap_rgbs = None
        self._color_key = None
        self._values_to_rgbs = None
        self._fixed_line_rgba = None
        self._arrow_template = None
        self._fixed_arrow_rgba = None
        self._arrow_visible: list[bool] = []
        self._line_visible: list[bool] = []
        self._line_width_len: list[int] = []
        self._line_slots: list = []
        self._arrow_slots: list = []
        self._batched_line = None
        self._batched_arrow = None
        self._batched_arrow_visible = False
        self._buffers: dict = {}
        self._max_line_points = 2 * max(2, int(max_points_per_line)) - 1
        self._drawing_signature_cache = None

        self.lines = VGroup()
        self.arrows = VGroup()
        self.add(self.lines, self.arrows)

        from phanimlib._engine.expr import try_lower_function

        self._rust_state = None
        self._lowered_for = func
        self._lowered_field = try_lower_function(func, expected_arity=1)

        self._paths_cache: list[np.ndarray] | None = []
        self._magnitudes_cache: list[np.ndarray] | None = []
        self.draw_lines()

    @property
    def paths(self) -> list[np.ndarray]:
        if self._paths_cache is None:
            paths, magnitudes = self.line_paths()
            self._paths_cache = paths
            self._magnitudes_cache = magnitudes
        return self._paths_cache

    @paths.setter
    def paths(self, value: list[np.ndarray]) -> None:
        self._paths_cache = value

    @property
    def magnitudes(self) -> list[np.ndarray]:
        if self._magnitudes_cache is None:
            paths, magnitudes = self.line_paths()
            self._paths_cache = paths
            self._magnitudes_cache = magnitudes
        return self._magnitudes_cache

    @magnitudes.setter
    def magnitudes(self, value: list[np.ndarray]) -> None:
        self._magnitudes_cache = value

    # Seed handling

    def get_seed_coords(
        self,
        seeds: Optional[VectArray],
        seed_filter: Optional[Callable[[VectArray], np.ndarray]],
    ) -> np.ndarray:
        if callable(seeds):
            seeds = seeds()
        if seeds is None:
            coords = np.asarray(get_sample_coords(self.coordinate_system, self.density))
        else:
            coords = np.asarray(seeds, dtype=float)
            if coords.ndim == 1:
                coords = coords[np.newaxis, :]
        if seed_filter is not None and len(coords) > 0:
            mask = np.asarray(seed_filter(coords), dtype=bool)
            coords = coords[mask]
        return coords

    # Field evaluation

    def _build_affine_mapping(self):
        """Cache a fast affine coordinate map when the system is linear."""
        try:
            dim = len(self.range_low)
            spans = self.range_high - self.range_low
            base = self.range_low.copy()
            deltas = np.where(np.abs(spans) > 0, spans * 0.25, 1.0)
            cs = self.coordinate_system

            def c2p(coords):
                result = np.asarray(cs.c2p(*np.asarray(coords).T), dtype=float)
                if result.ndim == 1:
                    result = result[np.newaxis, :]
                return result

            base_point = c2p(base[np.newaxis, :])[0]
            basis = np.empty((3, dim), dtype=float)
            for axis in range(dim):
                probe = base.copy()
                probe[axis] += deltas[axis]
                basis[:, axis] = (c2p(probe[np.newaxis, :])[0] - base_point) / deltas[axis]

            test_coords = np.vstack([
                base + 0.5 * spans,
                base + spans * np.linspace(0.2, 0.8, dim) + 0.1 * deltas,
            ])
            predicted_points = base_point + (test_coords - base) @ basis.T
            actual_points = c2p(test_coords)
            if not np.allclose(predicted_points, actual_points, rtol=1e-7, atol=1e-7):
                return None

            pinv = np.linalg.pinv(basis)
            predicted_coords = base + (actual_points - base_point) @ pinv.T
            raw_coords = cs.p2c(actual_points)
            if isinstance(raw_coords, tuple):
                actual_coords = np.stack(
                    [np.asarray(column, dtype=float) for column in raw_coords],
                    axis=-1,
                )
            else:
                actual_coords = np.asarray(raw_coords, dtype=float)
                if actual_coords.shape == (dim, len(actual_points)):
                    actual_coords = actual_coords.T
            if actual_coords.shape != predicted_coords.shape:
                return None
            if not np.allclose(predicted_coords, actual_coords, rtol=1e-7, atol=1e-7):
                return None
            basis_t = basis.T.copy()
            pinv_t = pinv.T.copy()
            point_offset = base_point - base @ basis_t
            coord_offset = base - base_point @ pinv_t
            return basis_t, pinv_t, point_offset, coord_offset
        except Exception:
            return None

    def coords_to_points(self, coords: np.ndarray) -> np.ndarray:
        """Convert an array of coordinates into an array of points."""
        if len(coords) == 0:
            return np.zeros((0, 3))
        array = np.asarray(coords, dtype=float)
        if array.ndim == 1:
            array = array[np.newaxis, :]
        basis_t, _, point_offset, _ = self._affine_mapping
        return array @ basis_t + point_offset

    def field_at_points(
        self,
        points: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return unit directions, speeds and coordinates at the given points."""
        basis_t, pinv_t, _, coord_offset = self._affine_mapping
        coords = points @ pinv_t + coord_offset
        out = np.asarray(self.func(coords), dtype=float)
        if out.ndim == 1:
            out = out[np.newaxis, :]
        vectors = out @ basis_t
        speeds = np.sqrt((vectors * vectors).sum(axis=1))
        units = np.zeros_like(vectors)
        np.true_divide(
            vectors,
            speeds[:, np.newaxis],
            out=units,
            where=speeds[:, np.newaxis] > 0,
        )
        return units, speeds, coords

    def field_speeds(self, points: np.ndarray) -> np.ndarray:
        if len(points) == 0:
            return np.zeros(0)
        return self.field_at_points(points)[1]

    def _trace_rows(
        self,
        initial_points: np.ndarray,
        signs: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        from phanimlib._engine.field_lines import trace_rows_rust

        return trace_rows_rust(self, initial_points, signs)

    def integrate(self, step: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Move all seeds along the field with one fixed step size."""
        n_seeds = len(self.seed_points)
        if n_seeds == 0:
            return [], []
        from phanimlib._engine.field_lines import trace_rows_rust

        sign = 1.0 if step >= 0 else -1.0
        signs = np.full(n_seeds, sign)
        return trace_rows_rust(
            self, self.seed_points, signs, step_abs_override=abs(step),
        )

    def _trace_slot_paths(self) -> tuple[list[int], list[np.ndarray], list[np.ndarray]]:
        self._ensure_lowered_field()
        n_seeds = len(self.seed_points)
        if n_seeds == 0:
            return [], [], []
        if not self.bidirectional:
            traced, traced_values = self._trace_rows(
                self.seed_points, np.ones(n_seeds),
            )
            slots = [i for i, path in enumerate(traced) if len(path) > 0]
            return (
                slots,
                [traced[i] for i in slots],
                [traced_values[i] for i in slots],
            )

        if self._lowered_field is not None:
            from phanimlib._engine.field_lines import trace_bidirectional_rust

            return trace_bidirectional_rust(self)
        initial_points = np.vstack([self.seed_points, self.seed_points])
        signs = np.concatenate([np.ones(n_seeds), -np.ones(n_seeds)])
        all_paths, all_magnitudes = self._trace_rows(initial_points, signs)
        forward_paths = all_paths[:n_seeds]
        forward_magnitudes = all_magnitudes[:n_seeds]
        back_paths = all_paths[n_seeds:]
        back_magnitudes = all_magnitudes[n_seeds:]
        slots, paths, magnitudes = [], [], []
        for i in range(n_seeds):
            forward = forward_paths[i]
            forward_values = forward_magnitudes[i]
            back = back_paths[i]
            back_values = back_magnitudes[i]
            # The seed point is the first point of both runs, so drop one copy
            path = np.vstack([back[::-1][:-1], forward]) if len(back) > 1 else forward
            values = np.concatenate([back_values[::-1][:-1], forward_values])
            if len(path) > 1:
                slots.append(i)
                paths.append(path)
                magnitudes.append(values)
        return slots, paths, magnitudes

    def line_paths(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        _, paths, magnitudes = self._trace_slot_paths()
        return paths, magnitudes

    def _update_field_scale(self) -> None:
        speeds = self.field_speeds(self.seed_points)
        max_speed = float(np.max(speeds)) if len(speeds) > 0 else 0.0
        self.min_magnitude = self.min_magnitude_ratio * max_speed
        if self._auto_magnitude_range:
            self.magnitude_range = (0.0, max_speed)

    def _drawing_signature(self) -> tuple:
        explicit_range = None
        if not self._auto_magnitude_range:
            explicit_range = (float(self.magnitude_range[0]), float(self.magnitude_range[1]))
        return (
            self.max_points_per_line,
            self.arrow_spacing,
            self.arrow_size,
            self.arrow_thickness,
            self.arrow_color,
            self.stroke_width,
            self.stroke_color,
            self.stroke_opacity,
            self.color_by_magnitude,
            self.color_map,
            self.taper_stroke_width,
            explicit_range,
            self.step_size,
            self.max_steps,
            self.max_length,
            self.min_magnitude_ratio,
            self.bidirectional,
            self.batched,
        )

    def _get_values_to_rgbs(self):
        low, high = self.magnitude_range
        key = (float(low), float(high))
        if self._values_to_rgbs is not None and self._color_key == key:
            return self._values_to_rgbs
        if self._colormap_rgbs is None:
            self._colormap_rgbs = np.asarray(
                get_colormap_list(self.color_map), dtype=float,
            )
        rgbs = self._colormap_rgbs
        low, high = self.magnitude_range

        def values_to_rgbs(values):
            alphas = inverse_interpolate(low, high, np.asarray(values))
            alphas = np.clip(alphas, 0, 1)
            scaled_alphas = alphas * (len(rgbs) - 1)
            indices = scaled_alphas.astype(int)
            next_indices = np.clip(indices + 1, 0, len(rgbs) - 1)
            inter_alphas = scaled_alphas % 1
            inter_alphas = inter_alphas.repeat(3).reshape((len(indices), 3))
            return interpolate(rgbs[indices], rgbs[next_indices], inter_alphas)

        self._values_to_rgbs = values_to_rgbs
        self._color_key = key
        return values_to_rgbs

    def _mark_boxes_dirty(self) -> None:
        self._needs_new_bounding_box = True
        self.lines._needs_new_bounding_box = True
        self.arrows._needs_new_bounding_box = True
        for slot in self._line_slots:
            slot._needs_new_bounding_box = True
        for arrow in self._arrow_slots:
            arrow._needs_new_bounding_box = True
        if self._batched_line is not None:
            self._batched_line._needs_new_bounding_box = True
        if self._batched_arrow is not None:
            self._batched_arrow._needs_new_bounding_box = True

    def draw_lines(self) -> None:
        """Build the line slots, arrow pool and arrows from the current field."""
        self._ensure_lowered_field()
        self._update_field_scale()
        self.lines.clear()
        self.arrows.clear()
        self._buffers = {}
        self._colormap_rgbs = None
        self._color_key = None
        self._values_to_rgbs = None
        self.paths = []
        self.magnitudes = []
        self._arrow_visible = []

        n_seeds = len(self.seed_points)
        n_points = self._max_line_points
        self._line_visible = [False] * n_seeds
        self._line_width_len = [-1] * n_seeds
        line_slots = []
        self._line_slots = line_slots
        self._arrow_slots = []
        self._batched_line = None
        self._batched_arrow = None
        self._batched_arrow_visible = False

        if self.batched:
            if n_seeds > 0:
                line = VMobject()
                # One row per line shorter than a full (n_points + 1)-row slot:
                # a VMobject path must have 2 * curves + 1 points.
                line.data.resize(n_seeds * (n_points + 1) - 1)
                with line.data.being_written() as data:
                    data["point"][:] = self.seed_points[0]
                    data["stroke_rgba"][:] = 0.0
                    data["stroke_width"][:, 0] = 0.0 if self.taper_stroke_width else float(self.stroke_width)
                line._needs_new_bounding_box = True
                line.refresh_unit_normal()
                self._batched_line = line
                self.lines.add(line)
        else:
            ranges_index = np.arange(n_points, dtype=np.float32)
            subpath_ranges = np.empty((n_points, 2), dtype=np.float32)
            subpath_ranges[:, 0] = ranges_index
            subpath_ranges[:, 1] = (n_points - 1) - ranges_index

            for seed_point in self.seed_points:
                line = VMobject()
                line.data.resize(n_points)
                with line.data.being_written() as data:
                    data["point"][:] = seed_point
                    data["stroke_rgba"][:] = 0.0
                    if self.taper_stroke_width:
                        data["stroke_width"][:, 0] = 0.0
                    else:
                        data["stroke_width"][:, 0] = float(self.stroke_width)
                    data["subpath_range"][:] = subpath_ranges
                line._needs_new_bounding_box = True
                line.refresh_unit_normal()
                line_slots.append(line)
                self.lines.add(line)

        self._fixed_line_rgba = None
        if not self.color_by_magnitude:
            self._fixed_line_rgba = color_to_rgba(
                self.stroke_color, self.stroke_opacity,
            )

        self._arrow_template = None
        self._fixed_arrow_rgba = None
        if self.arrow_spacing is not None and self.arrow_spacing > 0:
            from phanimlib.mobject.geometry import Arrow

            template_color = self.arrow_color or self.stroke_color
            self._arrow_template = Arrow(
                np.zeros(3),
                RIGHT * self.arrow_size,
                buff=0,
                fill_color=template_color,
                thickness=self.arrow_thickness,
            )
            # The fill color of each arrow travels in its per-point stroke
            # color, so all arrows can share uniforms and draw in one run.
            self._arrow_template.shader_code_replacements = dict(_ARROW_FILL_SHADER)
            self._arrow_template.fill_group = self.arrows
            if not self.color_by_magnitude:
                self._fixed_arrow_rgba = color_to_rgba(template_color, 1.0)
            template_points = self._arrow_template.get_points()
            self._buffers["arrow_local_x"] = (
                template_points[:, 0] - 0.5 * self.arrow_size
            )
            self._buffers["arrow_local_y"] = template_points[:, 1].copy()
            if self.batched:
                batched_arrow = self._arrow_template.copy()
                batched_arrow.fill_group = self.arrows
                arrow_pts = len(template_points)
                initial_arrows = max(256, n_seeds * 6)
                batched_arrow.data.resize(initial_arrows * (arrow_pts + 1) - 1)
                with batched_arrow.data.being_written() as data:
                    data["point"][:] = 0.0
                    data["stroke_rgba"][:] = 0.0
                uniforms_array = batched_arrow.uniforms.array
                uniforms_array["fill_rgba"][0, 3] = 0.0
                uniforms_array["fill_rgba_end"][0, 3] = 0.0
                batched_arrow.uniforms.note_change()
                self._batched_arrow = batched_arrow
                self._batched_arrow_visible = False
                self.arrows.add(batched_arrow)

        self._paths_cache = None
        self._magnitudes_cache = None
        self._refresh_rust_compiled()
        self._mark_boxes_dirty()
        self._drawing_signature_cache = self._drawing_signature()

    def _sync_dynamic_seeds(self) -> bool:
        """Re-evaluate callable seeds. Return False when the count changed."""
        if self._seed_source is None:
            return True
        coords = self.get_seed_coords(self._seed_source(), self._seed_filter)
        points = self.coords_to_points(coords)
        same_count = len(points) == len(self.seed_points)
        self.seed_coords = coords
        self.seed_points = points
        return same_count

    def _ensure_lowered_field(self) -> None:
        """Re-lower after ``func`` was replaced, as ImplicitSurface does."""
        if self._lowered_for is self.func:
            return
        from phanimlib._engine.expr import try_lower_function

        self._lowered_for = self.func
        self._lowered_field = try_lower_function(self.func, expected_arity=1)

    def refresh(self) -> "FieldLines":
        """Retrace the field and update the existing lines and arrows in place."""
        self._ensure_lowered_field()
        # Transform animations (ShowCreation, FadeIn, FadeOut and others)
        # blend points and opacity of the field mobjects. Writing the traced
        # field here would overwrite them and make the animation jump to the
        # end state.
        if self._is_animating or getattr(self, "_is_animation_reference", False):
            return self
        if not self._sync_dynamic_seeds():
            self.draw_lines()
            return self
        if self._drawing_signature() != self._drawing_signature_cache:
            self.draw_lines()
            return self
        if not self.batched:
            if len(self._line_slots) != len(self.lines.submobjects):
                self._line_slots = list(self.lines.submobjects)
            self._arrow_slots = list(self.arrows.submobjects)
        self._paths_cache = None
        self._magnitudes_cache = None
        self._refresh_rust_compiled()
        self._mark_boxes_dirty()
        return self

    def copy(self, deep: bool = False) -> "FieldLines":
        result = super().copy(deep)
        family = self.get_family()
        copied_family = result.get_family()

        def remap(items):
            return [
                copied_family[family.index(item)] if item in family else item
                for item in items
            ]

        result._line_slots = remap(self._line_slots)
        result._arrow_slots = remap(self._arrow_slots)
        result._arrow_visible = list(self._arrow_visible)
        result._line_visible = list(self._line_visible)
        result._line_width_len = list(self._line_width_len)
        return result

    def _field_callback(self):
        func = self.func

        def callback(coords):
            out = np.asarray(func(coords), dtype=np.float64)
            if out.ndim == 1:
                out = out[np.newaxis, :]
            return out

        return callback

    def _rust_common_args(self):
        n_lines = len(self._line_slots)
        if len(self._line_visible) != n_lines:
            self._line_visible = [False] * n_lines
        gradient = bool(self.color_by_magnitude)
        if gradient:
            if self._colormap_rgbs is None:
                self._colormap_rgbs = np.asarray(
                    get_colormap_list(self.color_map), dtype=float,
                )
            colormap = np.ascontiguousarray(self._colormap_rgbs, dtype=float)
        else:
            colormap = np.zeros((1, 3), dtype=float)
        fixed_line = (
            None if self._fixed_line_rgba is None
            else tuple(float(v) for v in self._fixed_line_rgba)
        )
        fixed_arrow = (
            None if self._fixed_arrow_rgba is None
            else tuple(float(v) for v in self._fixed_arrow_rgba)
        )
        line_handles = [int(slot._engine_handle) for slot in self._line_slots]
        arrow_handles = [int(arrow._engine_handle) for arrow in self._arrow_slots]
        seed_points = np.ascontiguousarray(self.seed_points, dtype=np.float64)
        template = self._arrow_template
        if template is not None and self.arrow_spacing is not None:
            arrow_spacing = float(self.arrow_spacing)
            local_x = np.ascontiguousarray(
                self._buffers["arrow_local_x"], dtype=np.float64,
            )
            local_y = np.ascontiguousarray(
                self._buffers["arrow_local_y"], dtype=np.float64,
            )
        else:
            arrow_spacing = None
            local_x = np.empty(0, dtype=np.float64)
            local_y = np.empty(0, dtype=np.float64)
        dtype = VMobject.data_dtype
        fields = dtype.fields
        return (
            line_handles,
            seed_points,
            arrow_handles,
            gradient,
            colormap,
            fixed_line,
            fixed_arrow,
            arrow_spacing,
            local_x,
            local_y,
            int(dtype.itemsize),
            int(fields["point"][1] // 4),
            int(fields["stroke_rgba"][1] // 4),
            int(fields["stroke_width"][1] // 4),
        )

    def _refresh_rust_compiled(self) -> None:
        from phanimlib._engine.field_lines import _configure_state

        if self.batched:
            if self._batched_line is None:
                self._update_field_scale()
                return
            state = _configure_state(self)
            (
                _line_handles,
                seed_points,
                _arrow_handles,
                gradient,
                colormap,
                fixed_line,
                fixed_arrow,
                arrow_spacing,
                local_x,
                local_y,
                itemsize,
                point_offset,
                stroke_offset,
                width_offset,
            ) = self._rust_common_args()
            subpath_offset = int(VMobject.data_dtype.fields["subpath_range"][1] // 4)
            low, high = self.magnitude_range
            lowered = self._lowered_field
            arrow_handle = (
                int(self._batched_arrow._engine_handle)
                if self._batched_arrow is not None
                else None
            )
            if lowered is None:
                result = state.refresh_batched_callback(
                    self._field_callback(),
                    seed_points,
                    bool(self.bidirectional),
                    float(self.min_magnitude_ratio),
                    bool(self._auto_magnitude_range),
                    float(low),
                    float(high),
                    int(self._batched_line._engine_handle),
                    arrow_handle,
                    int(self.max_points_per_line),
                    gradient,
                    float(self.stroke_width),
                    float(self.stroke_opacity),
                    bool(self.taper_stroke_width),
                    colormap,
                    fixed_line,
                    fixed_arrow,
                    arrow_spacing,
                    local_x,
                    local_y,
                    itemsize,
                    point_offset,
                    stroke_offset,
                    width_offset,
                    subpath_offset,
                )
            else:
                bindings = lowered.evaluate_bindings()
                result = state.refresh_batched_compiled(
                    lowered.program,
                    bindings,
                    seed_points,
                    bool(self.bidirectional),
                    float(self.min_magnitude_ratio),
                    bool(self._auto_magnitude_range),
                    float(low),
                    float(high),
                    int(self._batched_line._engine_handle),
                    arrow_handle,
                    int(self.max_points_per_line),
                    gradient,
                    float(self.stroke_width),
                    float(self.stroke_opacity),
                    bool(self.taper_stroke_width),
                    colormap,
                    fixed_line,
                    fixed_arrow,
                    arrow_spacing,
                    local_x,
                    local_y,
                    itemsize,
                    point_offset,
                    stroke_offset,
                    width_offset,
                    subpath_offset,
                )
            min_magnitude, max_speed, arrow_count, needed_rows, overflow = result
            self.min_magnitude = float(min_magnitude)
            if self._auto_magnitude_range:
                self.magnitude_range = (0.0, float(max_speed))
            self._apply_batched_rust_result(
                arrow_count,
                needed_rows,
                overflow,
                len(local_x),
                itemsize,
                point_offset,
                stroke_offset,
                width_offset,
                subpath_offset,
            )
            return

        n_lines = len(self._line_slots)
        if n_lines == 0:
            self._update_field_scale()
            return
        state = _configure_state(self)
        (
            line_handles,
            seed_points,
            arrow_handles,
            gradient,
            colormap,
            fixed_line,
            fixed_arrow,
            arrow_spacing,
            local_x,
            local_y,
            itemsize,
            point_offset,
            stroke_offset,
            width_offset,
        ) = self._rust_common_args()
        low, high = self.magnitude_range
        lowered = self._lowered_field
        if lowered is None:
            result = state.refresh_callback(
                self._field_callback(),
                seed_points,
                bool(self.bidirectional),
                float(self.min_magnitude_ratio),
                bool(self._auto_magnitude_range),
                float(low),
                float(high),
                line_handles,
                list(self._line_visible),
                arrow_handles,
                int(self.max_points_per_line),
                int(self._max_line_points),
                gradient,
                float(self.stroke_width),
                float(self.stroke_opacity),
                bool(self.taper_stroke_width),
                colormap,
                fixed_line,
                fixed_arrow,
                arrow_spacing,
                local_x,
                local_y,
                itemsize,
                point_offset,
                stroke_offset,
                width_offset,
            )
        else:
            bindings = lowered.evaluate_bindings()
            result = state.refresh_compiled(
                lowered.program,
                bindings,
                seed_points,
                bool(self.bidirectional),
                float(self.min_magnitude_ratio),
                bool(self._auto_magnitude_range),
                float(low),
                float(high),
                line_handles,
                list(self._line_visible),
                arrow_handles,
                int(self.max_points_per_line),
                int(self._max_line_points),
                gradient,
                float(self.stroke_width),
                float(self.stroke_opacity),
                bool(self.taper_stroke_width),
                colormap,
                fixed_line,
                fixed_arrow,
                arrow_spacing,
                local_x,
                local_y,
                itemsize,
                point_offset,
                stroke_offset,
                width_offset,
            )
        min_magnitude, max_speed, slot_indices, arrow_count, extra = result
        self.min_magnitude = float(min_magnitude)
        if self._auto_magnitude_range:
            self.magnitude_range = (0.0, float(max_speed))
        self._apply_rust_result(n_lines, slot_indices, arrow_count, extra)


    def _apply_batched_rust_result(
        self,
        arrow_count: int,
        needed_rows: int,
        overflow,
        arrow_points: int,
        itemsize: int,
        point_offset: int,
        stroke_offset: int,
        width_offset: int,
        subpath_offset: int,
    ) -> None:
        if self._batched_line is not None:
            self._batched_line.refresh_unit_normal()
            self._batched_line._needs_new_bounding_box = True
        arrow = self._batched_arrow
        if arrow is None:
            return
        if overflow is not None:
            from phanimlib import _phanim

            points, fills = overflow
            if len(arrow.data) != needed_rows:
                arrow.data.resize(needed_rows)
            _phanim.field_lines_write_batched_arrows(
                int(arrow._engine_handle),
                np.ascontiguousarray(points, dtype=np.float32),
                np.ascontiguousarray(fills, dtype=np.float32),
                int(arrow_count),
                int(arrow_points),
                itemsize,
                point_offset,
                stroke_offset,
                width_offset,
                subpath_offset,
            )
        visible = int(arrow_count) > 0 and int(arrow_points) > 0
        if visible != self._batched_arrow_visible:
            uniforms_array = arrow.uniforms.array
            if visible:
                uniforms_array["fill_rgba"][0] = _ARROW_OPAQUE_FILL
                uniforms_array["fill_rgba_end"][0] = _ARROW_OPAQUE_FILL
            else:
                uniforms_array["fill_rgba"][0, 3] = 0.0
                uniforms_array["fill_rgba_end"][0, 3] = 0.0
            arrow.uniforms.note_change()
            self._batched_arrow_visible = visible
        arrow._needs_new_bounding_box = True

    def _apply_rust_result(self, n_lines: int, slot_indices, arrow_count: int, extra) -> None:
        active = set(slot_indices)
        self._line_visible = [i in active for i in range(n_lines)]
        for slot_index in active:
            self._line_slots[slot_index].refresh_unit_normal()

        template = self._arrow_template
        if template is None:
            return
        count = int(arrow_count)
        pool_len = len(self._arrow_slots)
        visibility = self._arrow_visible
        if len(visibility) > pool_len:
            del visibility[pool_len:]
        elif len(visibility) < pool_len:
            visibility.extend([False] * (pool_len - len(visibility)))
        if extra is not None:
            extra_points, extra_fills = extra
            new_count = len(extra_points)
            if new_count:
                new_arrows = [template.copy() for _ in range(new_count)]
                self.arrows.add(*new_arrows)
                self._arrow_slots.extend(new_arrows)
                visibility.extend([True] * new_count)
                for j, arrow in enumerate(new_arrows):
                    arrow.fill_group = self.arrows
                    uniforms_array = arrow.uniforms.array
                    uniforms_array["fill_rgba"][0] = _ARROW_OPAQUE_FILL
                    uniforms_array["fill_rgba_end"][0] = _ARROW_OPAQUE_FILL
                    arrow.uniforms.note_change()
                    with arrow.data.being_written() as data:
                        data["point"][:] = extra_points[j]
                        data["stroke_rgba"][:] = extra_fills[j]
                pool_len = len(self._arrow_slots)
        active_visible = min(count, pool_len)
        for i in range(active_visible):
            if not visibility[i]:
                arrow = self._arrow_slots[i]
                uniforms_array = arrow.uniforms.array
                uniforms_array["fill_rgba"][0] = _ARROW_OPAQUE_FILL
                uniforms_array["fill_rgba_end"][0] = _ARROW_OPAQUE_FILL
                arrow.uniforms.note_change()
                visibility[i] = True
        for i in range(count, pool_len):
            if not visibility[i]:
                continue
            arrow = self._arrow_slots[i]
            uniforms_array = arrow.uniforms.array
            uniforms_array["fill_rgba"][0, 3] = 0.0
            uniforms_array["fill_rgba_end"][0, 3] = 0.0
            arrow.uniforms.note_change()
            visibility[i] = False

    def decimate(
        self,
        path: np.ndarray,
        values: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep at most `max_points_per_line` points of a path."""
        limit = max(2, int(self.max_points_per_line))
        if len(path) <= limit:
            return path, values
        indices = np.linspace(0, len(path) - 1, limit).astype(int)
        return path[indices], values[indices]






_SOURCE_FIELD_COUNTER = 0


class _SourceValue:
    """Mutable number read by lowered field bindings on each refresh."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = float(value)

    def get_value(self):
        return self.value


def _make_point_source_field(position_values, strength_values, softening, toward):
    """Build a field function for point sources that the expression IR lowers.

    The generated function has only simple local assignments and a final
    `np.stack`, so `FieldLines` uses the fast compiled Rust evaluator. Source
    positions and strengths are read through mutable carriers, so
    `set_source_positions` only needs a `refresh()`, not a rebuild.
    """
    global _SOURCE_FIELD_COUNTER
    _SOURCE_FIELD_COUNTER += 1
    dim = len(position_values[0])
    axes_names = ("x", "y", "z")
    soft2 = float(softening) * float(softening)
    source = ["def field(coords):"]
    for axis in range(dim):
        source.append(f"    {axes_names[axis]} = coords[:, {axis}]")
    namespace = {"np": np, "__name__": __name__}
    for i, (row, strength) in enumerate(zip(position_values, strength_values)):
        parts = []
        for axis in range(dim):
            name = f"pos_{i}_{axis}"
            namespace[name] = row[axis]
            if toward:
                source.append(
                    f"    d{i}{axes_names[axis]} = {name}.get_value() - {axes_names[axis]}"
                )
            else:
                source.append(
                    f"    d{i}{axes_names[axis]} = {axes_names[axis]} - {name}.get_value()"
                )
            parts.append(f"d{i}{axes_names[axis]} * d{i}{axes_names[axis]}")
        source.append(f"    r2_{i} = " + " + ".join(parts) + f" + {soft2!r}")
        source.append(f"    inv_{i} = 1.0 / (r2_{i} * np.sqrt(r2_{i}))")
        strength_name = f"str_{i}"
        namespace[strength_name] = strength
        for axis in range(dim):
            source.append(
                f"    f{i}{axes_names[axis]} = {strength_name}.get_value() "
                f"* d{i}{axes_names[axis]} * inv_{i}"
            )
    components = []
    for axis in range(dim):
        term = f"f0{axes_names[axis]}"
        for i in range(1, len(strength_values)):
            term += f" + f{i}{axes_names[axis]}"
        components.append(term)
    source.append(
        "    return np.stack([" + ", ".join(components) + "], axis=-1)"
    )
    source_text = "\n".join(source) + "\n"
    filename = f"<phanim-point-source-{_SOURCE_FIELD_COUNTER}>"
    linecache.cache[filename] = (
        len(source_text), None, source_text.splitlines(True), filename,
    )
    exec(compile(source_text, filename, "exec"), namespace)
    return namespace["field"]


def _parse_sources(sources, dim, kind):
    rows = []
    for entry in sources:
        try:
            position, strength = entry
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Each {kind} must be a (position, strength) pair"
            ) from error
        coords = np.asarray(position, dtype=float).ravel()
        if coords.shape != (dim,):
            raise ValueError(
                f"Each {kind} position must have {dim} coordinates, "
                f"got {coords.shape[0]}"
            )
        rows.append((coords, float(strength)))
    if not rows:
        raise ValueError(f"At least one {kind} is needed")
    centers = np.array([row[0] for row in rows], dtype=float)
    strengths = np.array([row[1] for row in rows], dtype=float)
    return centers, strengths


def _source_seeds(centers, dim, ranges, count, radius):
    if int(count) < 1:
        raise ValueError("seeds_per_source must be at least 1")
    n = int(count)
    if radius is None:
        spans = [abs(high - low) for low, high, _step in ranges]
        positive_spans = [span for span in spans if span > 0]
        radius = 0.06 * min(positive_spans) if positive_spans else 0.5
        if len(centers) > 1:
            delta = centers[:, np.newaxis, :] - centers[np.newaxis, :, :]
            distance = np.linalg.norm(delta, axis=-1)
            np.fill_diagonal(distance, np.inf)
            nearest = float(distance.min())
            if nearest > 0:
                radius = min(radius, 0.25 * nearest)
        radius = max(radius, 1e-6)
    else:
        radius = float(radius)
        if radius <= 0:
            raise ValueError("seed_radius must be positive")

    if dim == 2:
        angles = np.linspace(0.0, math.tau, n, endpoint=False)
        offsets = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * radius
    elif dim == 3:
        index = np.arange(n, dtype=float) + 0.5
        z = 1.0 - 2.0 * index / n
        r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        theta = math.pi * (3.0 - math.sqrt(5.0)) * index
        offsets = np.stack(
            [r * np.cos(theta), r * np.sin(theta), z], axis=-1,
        ) * radius
    elif dim == 1:
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        offsets = (side * radius).reshape(-1, 1)
    else:
        raise ValueError("FieldLines templates support 1 to 3 dimensions")
    return (
        centers[:, np.newaxis, :] + offsets[np.newaxis, :, :]
    ).reshape(-1, dim)


class _PointSourceFieldLines(FieldLines):
    """Shared point source field logic for the public template classes."""

    def __init__(
        self,
        sources,
        coordinate_system,
        *,
        kind,
        toward,
        emitting_sign,
        softening=0.05,
        seeds_per_source=16,
        seed_radius=None,
        **kwargs,
    ):
        ranges = coordinate_system.get_all_ranges()
        if len(ranges) == 0:
            raise ValueError(
                f"{type(self).__name__} needs a coordinate system with ranges"
            )
        if len(ranges) > 3:
            raise ValueError(
                f"{type(self).__name__} supports at most 3 dimensions"
            )
        if float(softening) <= 0:
            raise ValueError("softening must be positive")
        dim = len(ranges)
        centers, strengths = _parse_sources(sources, dim, kind)
        self._source_dim = dim
        self._position_values = [
            [_SourceValue(value) for value in row] for row in centers
        ]
        self._strength_values = [_SourceValue(value) for value in strengths]
        field = _make_point_source_field(
            self._position_values,
            self._strength_values,
            softening=softening,
            toward=toward,
        )
        if kwargs.get("seeds") is None:
            emit = strengths * emitting_sign > 0
            if not emit.any():
                emit = strengths * emitting_sign < 0
            if not emit.any():
                raise ValueError(f"At least one nonzero {kind} is needed")
            emit_indices = np.flatnonzero(emit)

            def source_seeds():
                current = np.array(
                    [[value.value for value in row] for row in self._position_values],
                    dtype=float,
                )
                return _source_seeds(
                    current[emit_indices], dim, ranges,
                    seeds_per_source, seed_radius,
                )

            kwargs["seeds"] = source_seeds
        super().__init__(field, coordinate_system, **kwargs)

    @property
    def source_positions(self) -> np.ndarray:
        """Current source positions in coordinate-system coordinates."""
        return np.array(
            [[value.value for value in row] for row in self._position_values],
            dtype=float,
        )

    def set_source_positions(self, positions) -> "_PointSourceFieldLines":
        """Move the sources to new positions, then call `refresh()` to retrace.

        The number and order of sources stay the same. Default seeds follow
        the moving sources on the next `refresh()`.
        """
        array = np.asarray(positions, dtype=float)
        if array.shape != (len(self._position_values), self._source_dim):
            raise ValueError(
                f"positions must have shape ({len(self._position_values)}, "
                f"{self._source_dim}), got {array.shape}"
            )
        for row, new_row in zip(self._position_values, array):
            for value, new_value in zip(row, new_row):
                value.value = float(new_value)
        return self


class ElectrostaticFieldLines(_PointSourceFieldLines):
    """Field lines for a set of point charges.

    Parameters
    ----------
    charges
        Sequence of `(position, charge)` pairs. A position has one value per
        axis of `coordinate_system`, in its coordinates. Positive charges push
        field lines out; negative charges pull them in.
    coordinate_system
        The system the field lives in, for example `Axes` or `ThreeDAxes`.
    softening
        Small length that keeps the field finite at each charge (default 0.05).
    seeds_per_source
        Number of seed curves around each source charge (default 16). In 2D
        they sit at equal angles on a circle, so one curve lies on the axis
        between two opposite charges. In 3D they are spread on a sphere.
    seed_radius
        Radius of the seed circle or sphere in coordinate units. `None` picks
        a radius from the coordinate ranges and the distance between sources.
    **kwargs
        Passed to `FieldLines`, such as `color_by_magnitude`, `arrow_spacing`,
        `stroke_width`, `quality`, or `seeds` to use your own seeds.

    The field is the sum of `charge * (r - position) / |r - position|^3`.
    """

    def __init__(
        self,
        charges,
        coordinate_system,
        *,
        softening: float = 0.05,
        seeds_per_source: int = 16,
        seed_radius: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(
            charges,
            coordinate_system,
            kind="charge",
            toward=False,
            emitting_sign=1.0,
            softening=softening,
            seeds_per_source=seeds_per_source,
            seed_radius=seed_radius,
            **kwargs,
        )


class GravitationalFieldLines(_PointSourceFieldLines):
    """Field lines for a set of point masses.

    Parameters
    ----------
    masses
        Sequence of `(position, mass)` pairs. A position has one value per axis
        of `coordinate_system`, in its coordinates. A positive mass pulls field
        lines toward it; a negative mass pushes them away.
    coordinate_system
        The system the field lives in, for example `Axes` or `ThreeDAxes`.
    softening
        Small length that keeps the field finite at each mass (default 0.05).
    seeds_per_source
        Number of seed curves around each source mass (default 16). In 2D
        they sit at equal angles on a circle; in 3D they are spread on a
        sphere.
    seed_radius
        Radius of the seed circle or sphere in coordinate units. `None` picks
        a radius from the coordinate ranges and the distance between sources.
    **kwargs
        Passed to `FieldLines`, such as `color_by_magnitude`, `arrow_spacing`,
        `stroke_width`, `quality`, or `seeds` to use your own seeds.

    The field is the sum of `mass * (position - r) / |r - position|^3`.
    """

    def __init__(
        self,
        masses,
        coordinate_system,
        *,
        softening: float = 0.05,
        seeds_per_source: int = 16,
        seed_radius: Optional[float] = None,
        **kwargs,
    ):
        super().__init__(
            masses,
            coordinate_system,
            kind="mass",
            toward=True,
            emitting_sign=-1.0,
            softening=softening,
            seeds_per_source=seeds_per_source,
            seed_radius=seed_radius,
            **kwargs,
        )


class AnimatedStreamLines(VGroup):
    def __init__(
        self,
        stream_lines: StreamLines,
        lag_range: float = 4,
        rate_multiple: float = 1.0,
        line_anim_config: dict = dict(
            rate_func=linear,
            time_width=1.0,
        ),
        **kwargs
    ):
        super().__init__(**kwargs)
        self.stream_lines = stream_lines

        for line in stream_lines:
            line.anim = VShowPassingFlash(
                line,
                run_time=line.virtual_time / rate_multiple,
                **line_anim_config,
            )
            line.anim.begin()
            line.time = -lag_range * np.random.random()
            self.add(line.anim.mobject)

        self.add_updater(lambda m, dt: m.advance_lines(dt))

    def advance_lines(self, dt: float) -> None:
        stream_lines = self.stream_lines
        for line in stream_lines:
            line.time += dt
            adjusted_time = max(line.time, 0) % line.anim.run_time
            line.anim.update(adjusted_time / line.anim.run_time)
