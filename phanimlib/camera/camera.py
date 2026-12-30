from __future__ import annotations

import copy
import math
from contextlib import contextmanager

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from phanimlib._engine.frames import describe
from phanimlib.camera.camera_frame import CameraFrame
from phanimlib.camera.render_state import RenderState as _RenderState
from phanimlib.constants import ASPECT_RATIO as _ASPECT_RATIO
from phanimlib.constants import BLACK
from phanimlib.constants import DEFAULT_RESOLUTION
from phanimlib.constants import FRAME_HEIGHT
from phanimlib.mobject.mobject import Mobject
from phanimlib.mobject.mobject import Point
from phanimlib._presenter import FrameView as _FrameView
from phanimlib.renderer.lighting import Light, shadow_view_projection  # noqa: F401 (public)
from phanimlib.renderer.pbr_quality import check_pbr_quality
from phanimlib.renderer.postprocess import Bloom, PostProcessingEffect
from phanimlib.renderer.shader_source import tone_mapping_index
from phanimlib.renderer.uniform_block import Uniforms, uniform_block_dtype
from phanimlib.scene import profiler as _profiler
from phanimlib.utils.color import color_to_rgba

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Optional
    from phanimlib.mobject.types.image_mobject import Skybox
    from phanimlib.typing import ManimColor, Vect3
    from phanimlib._presenter import Presenter
    from phanimlib.scene.scene import SceneState


# The camera's uniforms travel as one block for the whole frame, read by every shader from the
# same buffer, see inserts/frame_uniforms.wgsl.
FRAME_UNIFORMS = (
    ("view", 16),
    ("frame_rescale_factors", 3),
    ("frame_scale", 1),
    ("camera_position", 3),
    ("pixel_size", 1),
    ("light_position", 3),
    ("fovy", 1),
    ("time", 1),
    ("exposure", 1),
    ("ambient_color", 3),
    ("ambient_intensity", 1),
    ("key_color", 4),
    ("fill_position", 3),
    ("fill_intensity", 1),
    ("fill_color", 4),
    ("rim_position", 3),
    ("rim_intensity", 1),
    ("rim_color", 4),
    ("shadow_view_proj", 16),
    ("shadow_enabled", 1),
    ("shadow_bias", 1),
    ("shadow_softness", 1),
    ("sample_frame", 1),
    ("light_radii", 4),
)
FRAME_DTYPE = uniform_block_dtype(*FRAME_UNIFORMS)

# How the light of the surroundings reaches PBR surfaces, see inserts/lighting_uniforms.wgsl,
# whose struct is generated from this.
LIGHTING_UNIFORMS = (
    # What the light of the sky is multiplied by, 0 without one
    ("sky_light", 1),
    # How much of the built-in studio reflection the sky takes the place of
    ("sky_cover", 1),
    # What the ambient light is multiplied by
    ("ambient_share", 1),
    # How much ambient occlusion darkens, 0 on frames without it
    ("ao_strength", 1),
    # 1 on frames where light bounces, see voxel_cones.wgsl
    ("has_gi", 1),
    # The key, fill and rim light as linear light, with their intensities
    ("light_colors", 4, 3),
    # The shadow maps of the key, fill and rim light: the columns of their matrices, and
    # the settings and depth of lighting._ShadowView. The first setting is 0 without a map.
    ("shadow_columns", 4, 12),
    ("shadow_settings", 4, 3),
    ("shadow_depth", 4, 3),
)
LIGHTING_DTYPE = uniform_block_dtype(*LIGHTING_UNIFORMS)

# How many ray-tracing patterns a preview with a frame history goes through before
# repeating, few enough for the shader's 32-bit floats to tell them apart.
_SAMPLE_FRAMES = 1024


class _FrameState:
    """CPU-side frame uniforms and sample count for the Rust renderer."""

    def __init__(self):
        self.frame_uniforms = Uniforms(FRAME_DTYPE)
        self.lighting_uniforms = Uniforms(LIGHTING_DTYPE)
        self.samples = 1

    def drop_images(self) -> None:
        return None

    def new_generation(self) -> None:
        return None

    def send_frame_uniforms(self) -> None:
        return None


class FrameStream(object):
    """
    Frames off the gpu and into somewhere they are being written, staying a frame behind so
    that the copy of one happens while the next is being drawn.

    Getting a frame back means copying the texture into a buffer the cpu can read, which the
    gpu cannot do until it has finished drawing, so asking and reading in one breath waits, as
    Camera.get_frame_bytes does. Here the copy is only asked for, and what gets written is the
    frame before it, whose copy has had a whole frame's drawing to finish.

    Frames still go to the same place in the same order. Whoever is writing them has only to
    close the stream, which drains what is in flight before releasing the ring's gpu
    buffers, see SceneFileWriter.close_movie_pipe.
    """

    def __init__(self, camera: Camera, sink, behind: int = 1):
        self.camera = camera
        self.sink = sink
        self.behind = behind
        # Settled here rather than read afresh, since whatever is being written was opened
        # expecting frames of one size
        self.width, self.height = camera.get_pixel_shape()
        self._rust_engine = camera._rust_renderer
        self._rust_ring = self._rust_engine.create_readback_ring(
            self.width, self.height, behind
        )

    def send(self) -> None:
        """Asks for the frame as it stands, and writes whichever one is ready"""
        if self._rust_ring is None:
            return
        frame = self._rust_engine.readback_send(self._rust_ring)
        if frame is not None:
            self.sink.write(frame)

    def drain(self) -> None:
        """Writes every frame still in flight."""
        if self._rust_ring is None:
            return
        for frame in self._rust_engine.readback_drain(self._rust_ring):
            self.sink.write(frame)

    def close(self) -> None:
        """Writes every frame still in flight, then releases the ring's gpu buffers."""
        if self._rust_ring is None:
            return
        self.drain()
        self._rust_engine.drop_readback_ring(self._rust_ring)
        self._rust_ring = None


def _render_setting(name: str) -> property:
    """An attribute of the camera which lives in its RenderState."""
    def get(self):
        return getattr(self.render_state, name)

    def set(self, value):
        setattr(self.render_state, name, value)

    return property(get, set)


def _ambient_setting(name: str) -> property:
    """A render setting which, once set, is kept beside the light of a sky."""
    def set_ambient(self, value):
        setattr(self.render_state, name, value)
        self.render_state.use_default_ambient = False

    return property(_render_setting(name).fget, set_ambient)


def _shadow_setting(name: str, in_effect: str) -> property:
    """A render setting which, once set, is no longer decided by the PBR quality."""
    def get_shadows(self):
        return getattr(self.render_state, in_effect)()

    def set_shadows(self, value):
        state = self.render_state
        # What the quality had decided about the other settings stays
        shown = (state.shadows_on(), state.shadow_size())
        state.shadows_enabled, state.shadow_resolution = shown
        setattr(state, name, value)
        state.use_default_shadows = False

    return property(get_shadows, set_shadows)


class Camera(object):
    light_source = _render_setting("light_source")
    key_light = _render_setting("key_light")
    fill_light = _render_setting("fill_light")
    rim_light = _render_setting("rim_light")
    background_rgba = _render_setting("background_rgba")
    ambient_color = _ambient_setting("ambient_color")
    ambient_intensity = _ambient_setting("ambient_intensity")
    environment = _render_setting("environment")
    shadows_enabled = _shadow_setting("shadows_enabled", "shadows_on")
    shadow_resolution = _shadow_setting("shadow_resolution", "shadow_size")
    shadow_softness = _render_setting("shadow_softness")
    pbr_quality = _render_setting("pbr_quality")
    tone_mapping = _render_setting("tone_mapping")
    exposure = _render_setting("exposure")

    def __init__(
        self,
        window: Optional[Presenter] = None,
        frame_config: dict = dict(),
        # The frame takes this aspect ratio, unless frame_config has a frame_shape
        resolution=DEFAULT_RESOLUTION,
        fps: int = 30,
        background_color: ManimColor = BLACK,
        background_opacity: float = 1.0,
        light_source_position: Vect3 = np.array([-10, 10, 10]),
        bundle_draws: bool = True,
        draw_together: bool = True,
        # Although vector graphics handle antialiasing fine
        # without multisampling, for 3d scenes one might want
        # to set samples to be greater than 0.
        samples: int = 0,
        render_scale: float = 1.0,
        tone_mapping: str = "standard",
        exposure: float = 1.0,
        pbr_quality: str = "off",
    ):
        self.window = window
        # Called before a frame is drawn, by a scene which does not have the window yet
        self._before_capture: Optional[Callable[[], None]] = None
        scale = float(render_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Camera render_scale must be greater than 0")
        # Frames are drawn at render_scale times the output resolution and
        # scaled back when written, so the output keeps its full size.
        self.render_scale = scale
        self.default_pixel_shape = resolution  # Rename?
        self.fps = fps
        self.light_source_position = light_source_position
        self.render_state = _RenderState(
            light_source=Point(light_source_position),
            key_light=Light(light_source_position, intensity=1.0),
            fill_light=Light([10, 4, 5], intensity=0.18),
            rim_light=Light([0, -10, 5], intensity=0.28),
            background_rgba=list(color_to_rgba(background_color, background_opacity)),
        )
        self.set_tone_mapping(tone_mapping)
        self.set_exposure(exposure)
        self.set_pbr_quality(pbr_quality)
        self.animation_time = 0.0
        # Whether ray-traced preview frames vary their noise and are averaged with the
        # ones before them, which lets them trace fewer samples. Written frames never do.
        self.temporal_history = True
        self.history_epoch = 0
        self._sample_frame = 0
        self.samples = samples
        self.bundle_draws = bundle_draws
        self.draw_together = draw_together

        # Where a window is showing the scene, frames are drawn at its size rather than at
        # the resolution they are written at, since drawing 4k to shrink into a small window
        # costs more than it shows. See at_output_resolution for the exception.
        self.draw_at_window_size = window is not None
        self.pixel_shape = (0, 0)
        self.init_frame(**frame_config)
        # Mouse navigation changes this separate preview frame, never the canonical
        # camera frame stored in timeline snapshots.
        self._preview_frame = self.frame.copy() if window is not None else None
        self._preview_view_offset = np.identity(4)
        # Where the camera was in the recorded state on screen, if there is one. The scene's
        # own frame stays where it is meanwhile, see capture_state.
        self._recorded_frame: Optional[CameraFrame] = None
        self._recorded_pose = None
        self._recorded_settings: tuple[dict, _RenderState] | None = None
        self._recorded_skies: dict[Mobject, Mobject] = {}
        self._preview_frame_source_version = self._get_frame_version()
        self.init_renderer()
        self.post_processing_effects: list[PostProcessingEffect] = []
        # Kept as a compatibility handle for callers that inspect the former bloom slot.
        self.bloom_effect: Bloom | None = None
        self.init_target()
        self.init_light_source()

    def init_frame(self, **config) -> None:
        width, height = self.default_pixel_shape
        # The default shape already has the default aspect, without any rounding
        if "frame_shape" not in config and width / height != _ASPECT_RATIO:
            config["frame_shape"] = (FRAME_HEIGHT * width / height, FRAME_HEIGHT)
        self.frame = CameraFrame(**config)

    def _get_shown_frame(self) -> CameraFrame:
        """Where the scene's camera is in the picture on screen."""
        return self.frame if self._recorded_pose is None else self._recorded_frame

    def _get_frame_version(self) -> tuple:
        frame = self._get_shown_frame()
        return (frame is self.frame, frame.data.version, frame.uniforms.version)

    def get_preview_frame(self) -> CameraFrame:
        """Return the live-view camera, separated from the timeline camera state."""
        shown_frame = self._get_shown_frame()
        if self._preview_frame is None:
            return shown_frame

        source_version = self._get_frame_version()
        if source_version != self._preview_frame_source_version:
            self._preview_frame.become(shown_frame, match_updaters=False)
            self._preview_frame.euler_axes = shown_frame.euler_axes
            self._preview_frame.default_orientation = shown_frame.default_orientation
            if not np.allclose(self._preview_view_offset, np.identity(4), atol=1e-12):
                view = self._preview_view_offset @ shown_frame.get_view_matrix().copy()
                self._set_frame_from_view_matrix(self._preview_frame, view)
            self._preview_frame_source_version = source_version
        return self._preview_frame

    def update_preview_view_offset(self, preview_frame: CameraFrame | None = None) -> None:
        """Save a live camera gesture as a view-only transform."""
        if self._preview_frame is None:
            return
        if preview_frame is None:
            preview_frame = self._preview_frame
        try:
            base_view = self._get_shown_frame().get_view_matrix().copy()
            preview_view = preview_frame.get_view_matrix().copy()
            self._preview_view_offset = preview_view @ np.linalg.inv(base_view)
        except np.linalg.LinAlgError:
            self._preview_view_offset = np.identity(4)
        self._preview_frame_source_version = self._get_frame_version()

    def get_preview_view_offset(self) -> np.ndarray:
        """Return a copy of the live camera-navigation transform."""
        return self._preview_view_offset.copy()

    def set_preview_view_offset(self, offset: np.ndarray) -> None:
        """Restore a live camera-navigation transform, without changing timeline state."""
        matrix = np.asarray(offset, dtype=float)
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError("Preview view offset must be a finite 4x4 matrix")
        self._preview_view_offset = matrix.copy()
        self._preview_frame_source_version = None
        self.reset_history()

    def reset_preview_view(self) -> None:
        """Clear live-view navigation without changing the animated camera state."""
        self._preview_view_offset = np.identity(4)
        self._preview_frame_source_version = None
        self.reset_history()

    @staticmethod
    def _set_frame_from_view_matrix(frame: CameraFrame, view: np.ndarray) -> None:
        linear = view[:3, :3]
        left, singular_values, right = np.linalg.svd(linear)
        view_rotation = left @ right
        if np.linalg.det(view_rotation) < 0:
            left[:, -1] *= -1
            view_rotation = left @ right
        scale = 1.0 / float(np.mean(singular_values))
        center = -np.linalg.solve(linear, view[:3, 3])
        if not np.isfinite(scale) or scale <= 0 or not np.all(np.isfinite(center)):
            return
        frame.set_orientation(Rotation.from_matrix(view_rotation.T))
        frame.set_height(FRAME_HEIGHT * scale)
        frame.move_to(center)

    def init_renderer(self) -> None:
        from phanimlib.renderer.rust_backend import RustEngineRenderer

        self.gpu = _FrameState()
        self._rust_renderer = RustEngineRenderer(self)
        self.renderer = self._rust_renderer

    def _engine_drop_images(self) -> None:
        self._rust_renderer.drop_images()

    def _engine_assets_changed(self) -> bool:
        """Whether a cached image file changed on disk since it was loaded."""
        return self._rust_renderer.assets_changed()

    def get_target_shape(self) -> tuple[int, int]:
        if self.draw_at_window_size and self.window is not None:
            width, height = self.window.get_size()
            if width > 0 and height > 0:
                # Supersampling is for written frames; a preview has to be fast.
                return self._scale_pixel_shape(
                    (width, height), self._preview_render_scale()
                )
            # A minimized window can report a zero-sized drawable. Keep the last
            # valid target (or the configured resolution during initial setup).
            if all(size > 0 for size in self.pixel_shape):
                return self.pixel_shape
        return self.get_render_pixel_shape()

    def get_output_pixel_shape(self) -> tuple[int, int]:
        """The configured output resolution frames are scaled to when written."""
        return tuple(self.default_pixel_shape)

    @staticmethod
    def _scale_pixel_shape(shape: tuple[int, int], scale: float) -> tuple[int, int]:
        """Apply a render scale to a drawable size."""
        width, height = shape
        if scale == 1.0:
            return width, height
        return (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )

    def get_render_pixel_shape(self) -> tuple[int, int]:
        """The size the renderer draws at: the output resolution times render_scale."""
        return self._scale_pixel_shape(self.default_pixel_shape, self.render_scale)

    def resize_target(self) -> None:
        """
        Makes what a frame is drawn into the size it ought to be, which changes when the
        window is resized or when a frame is wanted at the resolution it will be written at.
        """
        if (
            self.get_target_shape() != self.pixel_shape
            or self.gpu.samples != max(1, self.samples)
        ):
            self.init_target()

    @contextmanager
    def at_output_resolution(self):
        """
        Draws at the resolution frames are written at rather than at the window's size, for
        as long as the block lasts. Without a window the two are already the same.

        The target is resized here rather than at the next capture, since whatever the block
        does may well ask how big a frame is before drawing one, as opening a movie pipe does.
        """
        was_at_window_size = self.draw_at_window_size
        self.draw_at_window_size = False
        self.resize_target()
        try:
            yield
        finally:
            self.draw_at_window_size = was_at_window_size
            self.resize_target()

    def init_target(self) -> None:
        """Record the target size and sample count for the Rust renderer."""
        shape = self.get_target_shape()
        if not self.renderer.native.frame_fits(*shape):
            raise ValueError(
                f"This GPU cannot draw frames of {shape[0]}x{shape[1]} pixels; "
                "lower the resolution or render_scale"
            )
        self.pixel_shape = shape
        self.gpu.samples = max(1, self.samples)
        # Retained as compatibility attributes; the Rust engine owns GPU targets.
        self.color_texture = None
        self.output_texture = None
        self.post_processing_textures = []
        self.multisample_texture = None
        self.depth_stencil_texture = None
        self.color_view = None
        self.resolve_view = None
        self.depth_stencil_view = None
        self.frame_view = None

    def init_light_source(self) -> None:
        self.light_source = Point(self.light_source_position)

    def set_lighting(
        self,
        *,
        ambient_intensity: float | None = None,
        ambient_color=None,
        key: Light | None = None,
        fill: Light | None = None,
        rim: Light | None = None,
    ) -> Camera:
        """Set scene-wide ambient, key, fill, and rim lighting.

        Pass a :class:`Light` for any light to replace it. A light with zero
        intensity is disabled. Omitting an argument leaves that setting alone.
        ``ambient_intensity`` is between 0 and 1. The original
        ``light_source_position`` remains the default key light. ``light_source`` is a
        mobject which is always where the key light is, and moves it when it is moved.

        A :class:`Skybox` lights PBR surfaces in place of the default ambient
        light. One that is set here is added to the light of the sky.
        """
        from phanimlib.utils.color import color_to_rgb

        if ambient_intensity is not None:
            value = float(ambient_intensity)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Ambient intensity must be between 0 and 1")
            self.ambient_intensity = value
        if ambient_color is not None:
            if isinstance(ambient_color, (tuple, list, np.ndarray)):
                color = np.asarray(ambient_color, dtype=float).reshape(3)
            else:
                color = np.asarray(color_to_rgb(ambient_color), dtype=float)
            if not np.all(np.isfinite(color)) or np.any(color < 0):
                raise ValueError("Ambient color must contain finite, non-negative RGB values")
            self.ambient_color = color.copy()
        for name, value in (("key", key), ("fill", fill), ("rim", rim)):
            if value is not None:
                if not isinstance(value, Light):
                    raise TypeError(f"{name} must be a Light instance")
                setattr(self, f"{name}_light", value)
        return self

    def set_environment(self, skybox: Skybox | None) -> Camera:
        """Light PBR surfaces with a skybox that the scene does not have to show.

        It takes the place of a skybox in the scene as far as light and reflections
        go. ``None`` returns to the one in the scene, if any.
        """
        from phanimlib.mobject.types.image_mobject import Skybox

        if skybox is not None and not isinstance(skybox, Skybox):
            raise TypeError("The environment must be a Skybox or None")
        self.environment = skybox
        return self

    def set_pbr_quality(
        self,
        level: str,
        *,
        gi: bool = True,
        gi_intensity: float = 1.0,
        gi_bounds: tuple[Vect3, float] | None = None,
        ao: bool | float = True,
        ao_radius: float | None = None,
        reflections: bool = True,
    ) -> Camera:
        """Choose how much to spend on realistic light on PBR surfaces.

        ``"low"``, ``"medium"`` and ``"high"`` turn on soft shadows from the key, fill and
        rim light, light that bounces between surfaces and comes from glowing ones, and
        ambient occlusion, which darkens corners and the places where things touch.
        ``"off"`` is the default. Ray-traced surfaces have their own settings.

        ``gi`` turns bounced light off, and ``gi_intensity`` scales it. It is found around
        what the camera looks at, or in a fixed cube with ``gi_bounds=(center, size)``. A
        cube which fits a room closely shows more detail, and does not change with the camera.

        ``ao`` turns ambient occlusion off, or scales it by a number from 0 to 1.
        ``ao_radius`` is how far away things darken a place, in scene units. By default it is
        15% of the frame's height, or far less with ``gi``, which darkens larger corners.
        With ``gi``, no ambient light gets into closed rooms.

        ``reflections`` turns off that opaque surfaces reflect their surroundings on
        ``"medium"`` and ``"high"``. They always reflect the sky.
        Every call sets all of these.

        ``enable_shadows`` takes precedence over the shadows chosen here, and so does a
        light's own ``radius``, also if it is 0.
        """
        check_pbr_quality(level)
        strength = float(ao)
        if not 0 <= strength <= 1:
            raise ValueError("Ambient occlusion must be True, False or between 0 and 1")
        if ao_radius is not None:
            ao_radius = float(ao_radius)
            if not np.isfinite(ao_radius) or ao_radius <= 0:
                raise ValueError("The radius of ambient occlusion must be positive")
        gi_intensity = float(gi_intensity)
        if not np.isfinite(gi_intensity) or gi_intensity < 0:
            raise ValueError("The intensity of bounced light must be finite and not negative")
        bounds = None
        if gi_bounds is not None:
            center, size = gi_bounds
            bounds = [*np.asarray(center, dtype=float).reshape(3).tolist(), float(size)]
            if not np.all(np.isfinite(bounds)) or bounds[3] <= 0:
                raise ValueError("gi_bounds must be a center and a positive size")
        state = self.render_state
        state.pbr_quality, state.ao, state.ao_radius = level, strength, ao_radius
        state.gi, state.gi_intensity, state.gi_bounds = bool(gi), gi_intensity, bounds
        state.reflections = bool(reflections)
        return self

    def enable_shadows(
        self,
        enabled: bool = True,
        *,
        resolution: int = 2048,
        softness: float = 1.0,
    ) -> Camera:
        """Turn raster shadows from the key, fill and rim light on or off.

        Off by default, unless ``set_pbr_quality`` turns them on. Calling this
        decides about shadows whatever the quality is. Each light's
        ``shadow_angle``, ``shadow_distance``, ``shadow_bias`` and
        ``shadow_target`` shape its shadow map. ``resolution`` is the square
        shadow map size in pixels, and ``softness`` widens the PCF kernel of
        lights with hard shadows.
        """
        resolution = int(resolution)
        if resolution < 1:
            raise ValueError("Shadow resolution must be at least 1")
        softness = float(softness)
        if not np.isfinite(softness) or softness < 0:
            raise ValueError("Shadow softness must be a finite, non-negative value")
        self.shadows_enabled = bool(enabled)
        self.shadow_resolution = resolution
        self.shadow_softness = softness
        return self

    def _shadows_active(self) -> bool:
        return self.render_state.shadows_active()

    def set_tone_mapping(self, name: str) -> Camera:
        """Choose the curve which brings the light of a frame into the range of a display.

        ``"standard"`` clips and leaves every other color as written. ``"khronos"`` keeps
        colors close to how they were written and rolls off highlights. ``"agx"``,
        ``"agx_punchy"``, ``"agx_golden"`` and ``"aces"`` give a film look. It applies
        to everything in the frame, also to what is fixed in frame.
        """
        tone_mapping_index(name)
        self.tone_mapping = name
        return self

    def set_exposure(self, exposure: float) -> Camera:
        """Multiply the light of the scene by this before tone mapping."""
        value = float(exposure)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Camera exposure must be a finite, non-negative value")
        self.exposure = value
        return self

    def get_attachments(self) -> dict:
        """Compatibility no-op; the Rust renderer owns its attachments."""
        return {}

    def get_frame_bytes(self) -> memoryview:
        """The finished frame as top-down RGBA bytes."""
        return memoryview(self._rust_renderer.get_frame_bytes())

    def get_image(self) -> Image.Image:
        return Image.frombytes("RGBA", self.pixel_shape, self.get_frame_bytes())

    # Getting camera attributes
    def get_pixel_size(self) -> float:
        width = self.get_preview_frame().get_width() * self._get_view_expansion()[0]
        return width / self.get_pixel_shape()[0]

    def get_pixel_shape(self) -> tuple[int, int]:
        return self.pixel_shape

    def get_pixel_width(self) -> int:
        return self.get_pixel_shape()[0]

    def get_pixel_height(self) -> int:
        return self.get_pixel_shape()[1]

    def get_aspect_ratio(self):
        pw, ph = self.get_pixel_shape()
        return pw / ph

    def _get_view_expansion(self) -> tuple[float, float]:
        """
        How many times wider and taller than the camera frame the drawn view is.

        A preview window of another aspect than the output shows more of the scene
        around the frame, rather than a stretched or cropped picture. This only ever
        applies to the frame being drawn: writing it into the camera frame would let
        a restored timeline state undo it.
        """
        if not self._is_interactive_preview():
            return (1.0, 1.0)
        width, height = self.pixel_shape
        output_width, output_height = self.default_pixel_shape
        ratio = (width * output_height) / (height * output_width)
        return (max(ratio, 1.0), max(1.0 / ratio, 1.0))

    def get_frame_height(self) -> float:
        return self.frame.get_height()

    def get_frame_width(self) -> float:
        return self.frame.get_width()

    def get_frame_shape(self) -> tuple[float, float]:
        return (self.get_frame_width(), self.get_frame_height())

    def get_frame_center(self) -> np.ndarray:
        return self.frame.get_center()

    def get_location(self) -> tuple[float, float, float]:
        return self.get_preview_frame().get_implied_camera_location()

    def resize_frame_shape(
        self,
        fixed_dimension: bool = False,
        aspect_ratio: float | None = None,
    ) -> None:
        """
        Changes frame_shape to match the aspect ratio
        of the pixels, where fixed_dimension determines
        whether frame_height or frame_width
        remains fixed while the other changes accordingly.
        """
        if aspect_ratio is None:
            aspect_ratio = self.get_aspect_ratio()
        frame_height = self.get_frame_height()
        frame_width = self.get_frame_width()
        if not fixed_dimension:
            frame_height = frame_width / aspect_ratio
        else:
            frame_width = aspect_ratio * frame_height
        self.frame.set_height(frame_height, stretch=True)
        self.frame.set_width(frame_width, stretch=True)

    def _present_rust_frame(self) -> None:
        """Present the Rust renderer's finished frame through the presenter."""
        if self.window is None:
            return
        if self._rust_renderer.present_to(self.window):
            # The frame never left the GPU; mirror the bookkeeping Window.show
            # does for the RGBA path.
            self.window.note_frame_presented()
            return
        width, height = self.pixel_shape
        with _profiler.section("reading back"):
            frame = self._rust_renderer.get_frame_bytes()
        self.window.show(_FrameView(width, height, frame))

    # Rendering
    def capture(self, *mobjects: Mobject) -> None:
        with _profiler.section("camera"):
            self._begin_capture()
            self._recorded_pose = None
            self.refresh_uniforms()
        self.renderer.draw(mobjects, None)
        if self.window is not None:
            self._present_rust_frame()

    def capture_state(self, state: SceneState) -> None:
        """
        Draw a state the timeline recorded, as the scene would look if it was restored to
        it. Neither its mobjects nor the settings of this camera change.
        """
        with _profiler.section("camera"):
            self._begin_capture()
            self._place_recorded_frame(state)
        with self._using_settings_of(state):
            with _profiler.section("camera"):
                self.refresh_uniforms()
            self.renderer.draw_state(state)
        # Handles events, which should find the scene's own settings
        if self.window is not None:
            self._present_rust_frame()

    def _begin_capture(self) -> None:
        if self._before_capture is not None:
            self._before_capture()
        self.resize_target()
        if self._temporal_active():
            self._sample_frame = self._sample_frame % _SAMPLE_FRAMES + 1

    def _place_recorded_frame(self, state: SceneState) -> None:
        node = state.find_node(self.frame)
        if node is self._recorded_pose:
            return
        self._recorded_pose = node
        if node is None:
            # The scene did not hold the camera frame then, so it was not recorded
            return
        if self._recorded_frame is None:
            self._recorded_frame = self.frame.copy()
            self._recorded_frame.clear_updaters()
        frame, recorded = self._recorded_frame, describe(node)
        frame.set_points(recorded.data["point"])
        frame.uniforms.match(recorded.uniforms)
        frame.euler_axes = recorded.euler_axes
        frame.default_orientation = recorded.default_orientation

    @contextmanager
    def _using_settings_of(self, state: SceneState):
        """Give this camera the settings and effects of a recorded state for a block."""
        known = self._recorded_settings
        if known is None or known[0] is not state.render_state:
            known = self._recorded_settings = (
                state.render_state,
                _RenderState.recorded(state.render_state, self._recorded_skies),
            )
        own = (self.render_state, self.post_processing_effects, self.animation_time)
        self.render_state = known[1]
        self.post_processing_effects = self._get_recorded_effects(state)
        self.animation_time = state.time
        try:
            yield
        finally:
            self.render_state, self.post_processing_effects, self.animation_time = own

    def _get_recorded_effects(self, state: SceneState) -> list[PostProcessingEffect]:
        effects = []
        for effect, settings in state.effect_states:
            if settings is not None:
                effect = copy.copy(effect)
                effect._restore_timeline_state(settings)
            effects.append(effect)
        return effects

    def _restore_effects(self, state: SceneState) -> None:
        """Put back the effects of a recorded state, with their order and settings."""
        for effect, settings in state.effect_states:
            if settings is not None:
                effect._restore_timeline_state(settings)
        self.post_processing_effects = [effect for effect, _ in state.effect_states]
        self.bloom_effect = next(
            (effect for effect in self.post_processing_effects if isinstance(effect, Bloom)),
            None,
        )

    def add_post_processing_effect(self, effect: PostProcessingEffect) -> PostProcessingEffect:
        """Append an effect to the full-frame post-processing chain."""
        if any(existing is effect for existing in self.post_processing_effects):
            return effect
        self.post_processing_effects.append(effect)
        if isinstance(effect, Bloom) and self.bloom_effect is None:
            self.bloom_effect = effect
        self.init_target()
        return effect

    def remove_post_processing_effect(self, effect: PostProcessingEffect) -> None:
        """Remove an effect from the chain if it is currently installed."""
        remaining_effects = [
            existing for existing in self.post_processing_effects if existing is not effect
        ]
        if len(remaining_effects) == len(self.post_processing_effects):
            return
        self.post_processing_effects = remaining_effects
        if self.bloom_effect is effect:
            self.bloom_effect = next(
                (existing for existing in self.post_processing_effects if isinstance(existing, Bloom)),
                None,
            )
        self.init_target()

    def set_bloom(self, effect: Bloom | None) -> None:
        """Enable, replace, or remove bloom while preserving other effects."""
        if effect is self.bloom_effect:
            return
        old_effect = self.bloom_effect
        if old_effect is not None:
            old_index = next(
                (i for i, existing in enumerate(self.post_processing_effects) if existing is old_effect),
                None,
            )
            if old_index is not None:
                if effect is None:
                    self.post_processing_effects.pop(old_index)
                else:
                    self.post_processing_effects[old_index] = effect
            elif effect is not None:
                self.post_processing_effects.append(effect)
        elif effect is not None and not any(existing is effect for existing in self.post_processing_effects):
            self.post_processing_effects.append(effect)
        self.bloom_effect = effect
        if old_effect is not effect:
            self.init_target()

    def reset_history(self) -> None:
        """
        Makes the next frame ignore the ones before it, for when it does not follow from
        them, as after a seek. A resize or a reload does this by itself.
        """
        self.history_epoch += 1
        self._sample_frame = 0

    def _temporal_active(self) -> bool:
        return self.temporal_history and self._is_interactive_preview()

    def _is_interactive_preview(self) -> bool:
        """True while drawing live preview frames (not recorded output)."""
        return self.window is not None and self.draw_at_window_size

    def _preview_render_scale(self) -> float:
        """The scale of preview frames, which the window's HUD can override."""
        scale = getattr(self.window, "preview_render_scale", None)
        return min(self.render_scale if scale is None else scale, 1.0)

    def _shown_tone_mapping(self) -> str:
        """The curve of this frame: a preview uses the one chosen in the window, if any."""
        chosen = getattr(self.window, "preview_tone_mapping", None)
        return chosen if chosen and self._is_interactive_preview() else self.tone_mapping

    def _shown_pbr_quality(self) -> str:
        """The PBR quality of this frame, which the window's effects toggle turns off."""
        return self.pbr_quality if self._preview_allows("effects_enabled") else "off"

    def _preview_allows(self, toggle: str) -> bool:
        """
        Whether a render toggle of the window's HUD, "ray_tracing_enabled" or
        "effects_enabled", is on. Frames drawn to be written ignore the toggles.
        """
        return not self._is_interactive_preview() or getattr(self.window, toggle, True)

    def refresh_uniforms(self) -> None:
        """
        What every shader reads about where the frame, the camera and the light are,
        written into the block they all share.
        """
        frame = self.get_preview_frame()
        expand_x, expand_y = self._get_view_expansion()
        fovy = frame.get_field_of_view()
        if expand_y > 1:
            fovy = 2 * math.atan(expand_y * math.tan(0.5 * fovy))
        self.gpu.frame_uniforms.update(
            **self.render_state.get_uniforms(self._shown_pbr_quality()),
            view=frame.get_view_matrix().T.flatten(),
            frame_scale=frame.get_scale(),
            frame_rescale_factors=(
                # The frame width in canonical units, i.e. after the view
                # matrix's scale, so x still fills the clip range at any zoom.
                2.0 * frame.get_scale() / (frame.get_width() * expand_x),
                2.0 / (FRAME_HEIGHT * expand_y),
                frame.get_scale() / frame.get_focal_distance(),
            ),
            pixel_size=self.get_pixel_size(),
            camera_position=frame.get_implied_camera_location(),
            fovy=fovy,
            time=self.animation_time,
            sample_frame=self._sample_frame if self._temporal_active() else 0,
            light_radii=(
                self.key_light.radius or 0.0,
                self.fill_light.radius or 0.0,
                self.rim_light.radius or 0.0,
                1.0 if self._is_interactive_preview() else 0.0,
            ),
        )


# Mostly just defined so old scenes don't break
class ThreeDCamera(Camera):
    def __init__(self, samples: int = 4, **kwargs):
        super().__init__(samples=samples, **kwargs)
