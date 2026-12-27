from __future__ import annotations

from xml.etree import ElementTree as ET

import numpy as np
import io
from collections import OrderedDict
from pathlib import Path

from phanimlib.constants import RIGHT
from phanimlib.constants import TAU
from phanimlib.logger import log
from phanimlib.mobject.geometry import Circle
from phanimlib.mobject.geometry import Line
from phanimlib.mobject.geometry import Polygon
from phanimlib.mobject.geometry import Polyline
from phanimlib.mobject.geometry import Rectangle
from phanimlib.mobject.geometry import RoundedRectangle
from phanimlib.mobject.types.vectorized_mobject import VMobject
from phanimlib.utils.bezier import get_quadratic_approximation_of_cubic
from phanimlib.utils.bezier import quadratic_bezier_points_for_arc
from phanimlib.utils.images import get_full_vector_image_path
from phanimlib.utils.iterables import hash_obj
from phanimlib.utils.space_ops import rotation_about_z

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from phanimlib.typing import ManimColor, Vect3Array


# A stroke_width of 100 spans one unit of a default scale frame, see
# STROKE_WIDTH_CONVERSION in shaders/stroke.wgsl
STROKE_WIDTHS_PER_UNIT: float = 100.0

SVG_HASH_TO_MOB_MAP: OrderedDict[int, list[VMobject]] = OrderedDict()
PATH_TO_POINTS: OrderedDict[str, Vect3Array] = OrderedDict()
RAW_PATH_TO_POINTS: OrderedDict[str, Vect3Array] = OrderedDict()

# Cached SVG parses can hold a whole copied mobject tree, so they are kept to
# a bounded window and dropped entirely when the scene reloads.
SVG_CACHE_LIMIT: int = 256


def _cache_get(cache: OrderedDict, key):
    if key not in cache:
        return None
    value = cache[key]
    cache.move_to_end(key)
    return value


def _cache_set(cache: OrderedDict, key, value) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > SVG_CACHE_LIMIT:
        cache.popitem(last=False)


def clear_svg_caches() -> None:
    """Drop parsed SVG/path data, e.g. when the scene source reloads."""
    SVG_HASH_TO_MOB_MAP.clear()
    PATH_TO_POINTS.clear()
    RAW_PATH_TO_POINTS.clear()


def _svg_path_to_points(path_d: str) -> np.ndarray | None:
    """Convert an SVG path to VMobject points through the Rust importer."""
    from phanimlib._engine import import_engine

    return import_engine.raw_path_points(path_d)


def _raw_svg_path_points(raw_d: str) -> Vect3Array | None:
    points = _cache_get(RAW_PATH_TO_POINTS, raw_d)
    if points is None:
        points = _svg_path_to_points(raw_d)
        if points is None:
            raise ValueError(f"Could not parse SVG path data: {raw_d!r}")
        _cache_set(RAW_PATH_TO_POINTS, raw_d, points)
    return points


def get_svg_content_height(svg_string: str) -> float:
    from phanimlib._engine import import_engine

    return import_engine.svg_content_height(svg_string)


def _convert_point_to_3d(x: float, y: float) -> np.ndarray:
    return np.array([x, y, 0.0])


class SVGMobject(VMobject):
    file_name: str = ""
    height: float | None = 2.0
    width: float | None = None
    # When true, cache path points before SVG transforms so repeated glyphs and
    # paths can share them across different SVGs. Typst glyphs benefit most.
    cache_raw_svg_paths: bool = False

    def __init__(
        self,
        file_name: str = "",
        svg_string: str = "",
        should_center: bool = True,
        height: float | None = None,
        width: float | None = None,
        # Style that overrides the original svg
        color: ManimColor = None,
        fill_color: ManimColor = None,
        fill_opacity: float | None = None,
        stroke_width: float | None = None,
        stroke_color: ManimColor = None,
        stroke_opacity: float | None = None,
        # Style that fills only when not specified
        # If None, regarded as default values from svg standard
        svg_default: dict = dict(
            color=None,
            opacity=None,
            fill_color=None,
            fill_opacity=None,
            stroke_width=None,
            stroke_color=None,
            stroke_opacity=None,
        ),
        path_string_config: dict = dict(),
        **kwargs
    ):
        if svg_string != "":
            self.svg_string = svg_string
        elif file_name != "":
            self.svg_string = self.file_name_to_svg_string(file_name)
        elif self.file_name != "":
            self.svg_string = self.file_name_to_svg_string(self.file_name)
        else:
            raise Exception("Must specify either a file_name or svg_string SVGMobject")

        self.svg_default = dict(svg_default)
        self.path_string_config = dict(path_string_config)

        super().__init__(**kwargs)
        self.init_svg_mobject()
        self.ensure_positive_orientation()

        # Initialize position
        height = height or self.height
        width = width or self.width

        initial_height = self.get_height()

        if should_center:
            self.center()
        if height is not None:
            self.set_height(height)
        if width is not None:
            self.set_width(width)

        # Widths read from the file are in the svg's own user units, while the geometry
        # above has just been resized to the requested height or width. Converting them
        # keeps a stroke the thickness it looks in the file, whatever units that file
        # happens to be drawn in.
        if initial_height > 0:
            units_per_user_unit = self.get_height() / initial_height
            self.scale_stroke_widths(STROKE_WIDTHS_PER_UNIT * units_per_user_unit)

        # Rather than passing style into super().__init__
        # do it after svg has been taken in. Left until last so that a width asked for
        # here is the width drawn, rather than something the resizing above has scaled.
        self.set_style(
            fill_color=color or fill_color,
            fill_opacity=fill_opacity,
            stroke_color=color or stroke_color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
        )

    def scale_stroke_widths(self, factor: float) -> None:
        if factor == 1:
            return
        for mob in self.get_family():
            # The group holding the shapes carries no points of its own, so no widths either
            if len(mob.data) == 0:
                continue
            mob.set_stroke(width=factor * mob.get_stroke_widths(), recurse=False)

    def init_svg_mobject(self) -> None:
        hash_val = hash_obj(self.hash_seed)
        cached = _cache_get(SVG_HASH_TO_MOB_MAP, hash_val)
        if cached is not None:
            submobs = [sm.copy() for sm in cached]
        else:
            submobs = self.mobjects_from_svg_string(self.svg_string)
            _cache_set(SVG_HASH_TO_MOB_MAP, hash_val, [sm.copy() for sm in submobs])

        self.add(*submobs)
        self.flip(RIGHT)  # Flip y

    @property
    def hash_seed(self) -> tuple:
        # Returns data which can uniquely represent the result of `init_points`.
        # The hashed value of it is stored as a key in `SVG_HASH_TO_MOB_MAP`.
        return (
            self.__class__.__name__,
            self.svg_default,
            self.path_string_config,
            self.svg_string
        )

    def _mobjects_from_records(self, records) -> list[VMobject]:
        result = []
        for record in records:
            kind = record["kind"]
            params = record["params"]
            if kind == "path":
                mob = VMobjectFromSVGPath._from_points(record["points"])
            elif kind == "line":
                mob = Line(
                    start=_convert_point_to_3d(params[0], params[1]),
                    end=_convert_point_to_3d(params[2], params[3]),
                )
            elif kind == "rect":
                x, y, width, height, rx, ry = [float(value) for value in params[:6]]
                if rx == 0 or ry == 0:
                    mob = Rectangle(width=width, height=height)
                else:
                    mob = RoundedRectangle(
                        width=width,
                        height=height * rx / ry,
                        corner_radius=rx,
                    )
                    mob.stretch_to_fit_height(height)
                mob.shift(_convert_point_to_3d(x + width / 2, y + height / 2))
            elif kind == "ellipse":
                cx, cy, rx, ry = [float(value) for value in params[:4]]
                mob = Circle(radius=rx)
                mob.stretch_to_fit_height(2 * ry)
                mob.shift(_convert_point_to_3d(cx, cy))
            elif kind == "polygon":
                points = [
                    _convert_point_to_3d(float(params[i]), float(params[i + 1]))
                    for i in range(0, len(params), 2)
                ]
                mob = Polygon(*points)
            elif kind == "polyline":
                points = [
                    _convert_point_to_3d(float(params[i]), float(params[i + 1]))
                    for i in range(0, len(params), 2)
                ]
                mob = Polyline(*points)
            else:
                continue
            if not mob.has_points():
                continue
            fill = record["fill"]
            stroke = record["stroke"]
            mob.set_style(
                fill_color=fill,
                fill_opacity=record["fill_opacity"] if fill is not None else 0.0,
                stroke_color=stroke if stroke is not None else None,
                stroke_opacity=record["stroke_opacity"] if stroke is not None else None,
                stroke_width=record["stroke_width"] if stroke is not None else 0.0,
            )
            a, b, c, d, e, f = record["transform"]
            if (a, b, c, d, e, f) != (1.0, 0.0, 0.0, 1.0, 0.0, 0.0):
                mob.apply_matrix(np.array([[a, c], [b, d]], dtype=float))
                mob.shift(np.array([e, f, 0.0], dtype=float))
            result.append(mob)
        return result

    def mobjects_from_svg_string(
        self, svg_string: str, *, vmobject_f32_points: bool = True
    ) -> list[VMobject]:
        from phanimlib._engine import import_engine

        element_tree = ET.ElementTree(ET.fromstring(svg_string))
        new_tree = self.modify_xml_tree(element_tree)

        # New svg based on tree contents
        data_stream = io.BytesIO()
        new_tree.write(data_stream)
        records = import_engine.svg_records(
            data_stream.getvalue().decode("utf-8"),
            bool(self.path_string_config.get("use_simple_quadratic_approx", False)),
            vmobject_f32_points,
        )
        data_stream.close()
        return self._mobjects_from_records(records)

    def file_name_to_svg_string(self, file_name: str) -> str:
        return Path(get_full_vector_image_path(file_name)).read_text(encoding="utf-8")

    def modify_xml_tree(self, element_tree: ET.ElementTree) -> ET.ElementTree:
        config_style_attrs = self.generate_config_style_dict()
        style_keys = (
            "fill",
            "fill-opacity",
            "stroke",
            "stroke-opacity",
            "stroke-width",
            "style"
        )
        root = element_tree.getroot()
        style_attrs = {
            k: v
            for k, v in root.attrib.items()
            if k in style_keys
        }

        SVG_XMLNS = "{http://www.w3.org/2000/svg}"
        new_root = ET.Element("svg")
        config_style_node = ET.SubElement(new_root, f"{SVG_XMLNS}g", config_style_attrs)
        root_style_node = ET.SubElement(config_style_node, f"{SVG_XMLNS}g", style_attrs)
        root_style_node.extend(root)
        return ET.ElementTree(new_root)

    def generate_config_style_dict(self) -> dict[str, str]:
        keys_converting_dict = {
            "fill": ("color", "fill_color"),
            "fill-opacity": ("opacity", "fill_opacity"),
            "stroke": ("color", "stroke_color"),
            "stroke-opacity": ("opacity", "stroke_opacity"),
            "stroke-width": ("stroke_width",)
        }
        svg_default_dict = self.svg_default
        result = {}
        for svg_key, style_keys in keys_converting_dict.items():
            for style_key in style_keys:
                if svg_default_dict[style_key] is None:
                    continue
                result[svg_key] = str(svg_default_dict[style_key])
        return result


class VMobjectFromSVGPath(VMobject):
    @classmethod
    def _from_points(cls, points: np.ndarray) -> VMobjectFromSVGPath:
        mob = cls.__new__(cls)
        mob.transform_cache = None
        mob.use_raw_points_cache = False
        mob.path_obj = None
        mob._precomputed_points = points
        VMobject.__init__(mob)
        return mob

    def __init__(
        self,
        path_obj=None,
        use_raw_points_cache: bool = False,
        **kwargs
    ):
        self.transform_cache = None
        self.use_raw_points_cache = use_raw_points_cache
        self.path_obj = path_obj
        self._precomputed_points = None
        super().__init__(**kwargs)

    def init_points(self) -> None:
        precomputed = getattr(self, "_precomputed_points", None)
        if precomputed is not None:
            self.set_points(precomputed)
            return
        path_string = self.path_obj.d() if hasattr(self.path_obj, "d") else None
        if path_string is None:
            raise TypeError("VMobjectFromSVGPath needs SVG path data")
        if self.use_raw_points_cache and path_string:
            points = _raw_svg_path_points(path_string)
            self.set_points(points.copy())
            return
        cached = _cache_get(PATH_TO_POINTS, path_string)
        if cached is None:
            from phanimlib._engine import import_engine

            points = import_engine.raw_path_points(path_string)
            if points is None:
                raise ValueError(f"Could not parse SVG path data: {path_string!r}")
            self.set_points(points)
            _cache_set(PATH_TO_POINTS, path_string, self.get_points().copy())
        else:
            self.set_points(cached)
