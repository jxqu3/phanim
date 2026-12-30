"""Python facade over the Rust wgpu renderer.

The public ``Camera`` keeps its state and frame uniforms in Python (for the
timeline and for API compatibility), and sends a compact display list to the
Rust engine each frame. The Rust engine owns the GPU device, pipelines, shared
buffers, bind groups, render bundles, targets, post-processing and readback.
"""

from __future__ import annotations

import json
import logging
import operator
import os
import time
import weakref

import numpy as np

from phanimlib import _phanim
from phanimlib._engine import hardware_capability
from phanimlib._engine import storage as _storage
from phanimlib._engine.layout import describe_layout
from phanimlib.constants import FRAME_HEIGHT
from phanimlib.mobject.mobject import PBRGroup, _is_3d_surface, _pbr_ray_tracing_group
from phanimlib.renderer.display_list import (
    DrawItem,
    LiveItems,
    RecordedItems,
    _caster_layout,
    _draw_look,
)
from phanimlib.renderer.drawing import SurfaceDrawing, VDrawing
from phanimlib.renderer.lighting import _shadow_view
from phanimlib.renderer.pbr_quality import (
    AUTOMATIC_RADIUS,
    PBR_QUALITIES,
    automatic_ao_radius,
    place_voxels,
)
from phanimlib.renderer.shader_source import MAX_LIGHT
from phanimlib.renderer.shader_source import read_shader_file
from phanimlib.renderer.shader_source import tone_mapping_index
from phanimlib.renderer.uniform_block import uniform_block_code
from phanimlib.renderer.texture import ImageFile, LayeredPixels
from phanimlib.scene import profiler
from phanimlib.utils.color import _written_to_linear
from phanimlib.utils.directories import get_shader_dir

from typing import NamedTuple, TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Iterable
    from phanimlib.camera.camera import Camera
    from phanimlib.mobject.mobject import Mobject
    from phanimlib.scene.scene import SceneState


class _DrawingInfo:
    """Compatibility view for ``camera.renderer.drawings[mobj]``."""

    def __init__(self, native: Any, uid: int):
        self._native = native
        self._uid = uid

    def _info(self) -> tuple[bool, int]:
        info = self._native.drawing_info(self._uid)
        if info is None:
            return (False, 0)
        return (bool(info[0]), int(info[1]))

    @property
    def ordered(self) -> bool:
        return self._info()[0]

    @property
    def order_count(self) -> int:
        return self._info()[1]


class FrameSettings(NamedTuple):
    """What a frame was drawn with, for the debug window."""

    size: tuple[int, int]
    samples: int
    # The PBR quality of the scene, and the one the preview used
    quality: str
    shown_quality: str
    effects: tuple[Any, ...]
    # How many lights have a shadow map
    shadow_maps: int
    shadow_size: int
    has_ao: bool
    has_reflections: bool
    # The size of each cube that light bounces in
    voxel_cubes: tuple[float, ...]
    has_sky: bool
    tone_mapping: str
    exposure: float


class _KnownMaterial(NamedTuple):
    """The material a mobject was last drawn with, and what it was chosen for."""

    key: str
    drawing_class: type
    replacements: dict[str, str]
    shader_file: str
    ray_tracing: bool
    gi_mask: bool

    def fits(self, item: DrawItem, ray_tracing: bool, gi_mask: bool) -> bool:
        mobject = item.source()
        return (
            self.drawing_class is item.drawing_class
            and self.replacements is mobject.shader_code_replacements
            and self.shader_file is mobject.shader_file
            and self.ray_tracing == ray_tracing
            and self.gi_mask == gi_mask
        )


class _PreparedDraws(NamedTuple):
    """A list of items as the engine gets it, which holds until the list or a switch changes."""

    items: list[DrawItem]
    switches: tuple[object, bool, bool]
    # In the order they are drawn
    draws: list[_phanim.Draw]
    textured: list[DrawItem]
    casters: list[DrawItem]
    skies: list[DrawItem]
    drawings: dict[Mobject, _DrawingInfo]
    uses_pbr: bool
    reads_screen_gi: bool
    ray_tracing_wanted: bool
    ray_tracing_active: bool


# How long the preview may show an image after its file was edited
_IMAGE_CHECK_SECONDS = 0.25


class RustEngineRenderer:
    """Display-list and resource bridge between ``Camera`` and ``phanim-render``."""

    def __init__(self, camera: Camera):
        self.camera = camera
        # A window's presenter owns a GPU device; sharing it lets the finished
        # frame be presented directly instead of read back and uploaded again.
        window = getattr(camera, "window", None)
        rust_window = getattr(window, "_rust", None) if window is not None else None
        # The window outlives scenes: it survives reloads and can run several
        # scenes in one process. Reuse the renderer stored on it so shader
        # modules and compiled pipelines carry over instead of being rebuilt.
        native = getattr(window, "_native_renderer", None) if window is not None else None
        if native is None:
            native = _phanim.RustRenderer(
                get_shader_dir(),
                bool(getattr(camera, "bundle_draws", True)),
                rust_window,
            )
            if window is not None:
                window._native_renderer = native
        elif getattr(window, "kept_preview", None) is None:
            # Move the live caches to the previous generation and clear the
            # per-drawing state. The next frame re-registers materials, which
            # then finds their modules and pipelines already compiled. During a
            # reload the old scene still draws, see KeptPreview.hand_over.
            native.new_generation()
        self.native = native
        from phanimlib._engine import set_hardware_capability

        set_hardware_capability("ray_tracing", self.ray_tracing_supported)
        self._next_material = 1
        # For what has no handle of its own, such as a read-only copy
        self._ids: weakref.WeakKeyDictionary[Mobject, int] = weakref.WeakKeyDictionary()
        # Stands for the materials registered since the last `new_generation`
        self._generation = object()
        self._recorded = RecordedItems()
        self._live = LiveItems()
        self._prepared: _PreparedDraws | None = None
        self._material_keys: dict[Any, str] = {}
        self._material_by_uid: dict[int, _KnownMaterial] = {}
        self._infos: dict[int, _DrawingInfo] = {}
        self._resolved_cache: list[tuple[Mobject, type, int, bool]] | None = None
        self._resolved_tops: tuple[Any, ...] = ()
        self._resolved_revision: int | None = None
        # uid -> nearest PBR group, for as long as neither the tree nor a binding changes
        self._pbr_groups: dict[int, PBRGroup | None] = {}
        self._pbr_group_handles: set[int] = set()
        self._pbr_groups_revision: tuple[int, int] | None = None
        # uid -> (uniforms, their version, whether it takes part in PBR, whether it uses it)
        self._pbr_states: dict[int, tuple[Any, int, bool, bool]] = {}
        self._textures_sent: dict[str, tuple[int, int, int, int]] = {}
        # When each image file was last asked for its signature, see `_image_signature`
        self._images_checked: dict[str, float] = {}
        # path -> (file signature, width, height, pixels)
        self._image_cache: dict[
            str, tuple[tuple[int, int] | None, int, int, np.ndarray]
        ] = {}
        self._rt_warned: set[str] = set()
        self._voxels_warned: set[str] = set()
        self._sky_warned: set[str] = set()
        # uid -> (data version, lowest and highest corner) of what cast shadows last
        self._caster_boxes: dict[int, tuple[tuple[int, int], list[float] | None]] = {}
        self._ray_tracing_active = False
        self._ray_tracing_wanted = False
        self.last_frame: FrameSettings | None = None
        self.drawings: dict[Any, _DrawingInfo] = {}

    # -- lifecycle hooks -------------------------------------------------

    @property
    def ray_tracing_supported(self) -> bool:
        """Whether the GPU device has hardware ray queries enabled."""
        return bool(self.native.ray_tracing_supported())

    @property
    def adapter_name(self) -> str:
        """The name of the GPU frames are drawn with."""
        return str(self.native.adapter_name())

    def set_gpu_timing(self, enabled: bool = True) -> bool:
        """Time each frame's GPU sections; False if the device cannot."""
        return bool(self.native.set_gpu_timing(enabled))

    def gpu_timings(self) -> dict[str, float]:
        """Wait for the last frame and return its GPU milliseconds by section."""
        return dict(self.native.gpu_timings())

    def preview_scaled(
        self,
        size: tuple[int, int],
        upscaler: str = "bilinear",
        sharpness: float = 0.5,
    ) -> tuple[np.ndarray, float | None]:
        """The last frame as a window of ``size`` pixels would show it.

        Needs no window. Also returns the GPU milliseconds it took, or None if
        the device cannot time it. Meant for tests and benchmarks.
        """
        width, height = size
        rgba, milliseconds = self.native.preview_scaled(
            read_shader_file("present.wgsl"),
            read_shader_file("upscale.wgsl"),
            upscaler,
            float(sharpness),
            (int(width), int(height)),
        )
        image = np.frombuffer(rgba, dtype=np.uint8).reshape(height, width, 4)
        return image, milliseconds

    def temporal_buffer(self, name: str) -> np.ndarray | None:
        """The last frame's motion data or history, for tests.

        ``name`` is ``"normal_depth"``, ``"velocity"`` or ``"average"``, or
        ``"previous_normal_depth"`` or ``"previous_average"`` for the frame before
        it. The averages hold light divided by its unshadowed color.
        ``"noise"`` and ``"unshadowed"``, which need no history, are what the
        à-trous denoiser was given: the variance of ray-traced colors (one channel),
        and those colors with nothing in the way of the lights. ``"visibility"`` is what
        ambient occlusion lets through, and how much light of the listed lamps arrives (two
        channels), and ``"bounced"`` the light of
        other surfaces, with how much of the sky is seen. None if the frame kept
        no such buffer. See ``Camera.temporal_history``,
        and ``temporal_surface.wgsl`` and ``rt_accumulate.wgsl`` for the channels.
        """
        buffer = self.native.temporal_buffer(name)
        if buffer is None:
            return None
        width, height, data = buffer
        if name == "visibility":
            return np.frombuffer(data, dtype=np.float16).reshape(height, width, 2).astype(np.float32)
        if name == "noise":
            pixels = np.frombuffer(data, dtype=np.float16).reshape(height, -1)
            return pixels[:, :width].astype(np.float32)
        if len(data) == 4 * width * height:
            pixels = np.frombuffer(data, dtype=np.uint8).reshape(height, width, 4)
            return pixels.astype(np.float32) / 255
        wide = len(data) == 16 * width * height
        pixels = np.frombuffer(data, dtype=np.float32 if wide else np.float16)
        return pixels.reshape(height, width, 4).astype(np.float32)

    @property
    def acceleration_info(self) -> dict | None:
        """Acceleration structure counts from the last frame, if ray tracing."""
        info = self.native.acceleration_info()
        if info is None:
            return None
        instances, blas, triangles, skipped, builds, blas_builds, emitters = info
        return {
            "instances": int(instances),
            "blas": int(blas),
            "triangles": int(triangles),
            "skipped": int(skipped),
            "builds": int(builds),
            "blas_builds": int(blas_builds),
            "emitters": int(emitters),
        }

    @property
    def ray_tracing_active(self) -> bool:
        """Whether the last rendered frame used any ray-traced material."""
        return self._ray_tracing_active

    @property
    def ray_tracing_wanted(self) -> bool:
        """Like ``ray_tracing_active``, but also true while the HUD toggle has it off."""
        return self._ray_tracing_wanted

    def _forget_old_pbr_groups(self) -> bool:
        """Called once per frame, before the live mobjects are described. True if it did."""
        revision = (int(_storage.core().storage_tree_revision()), PBRGroup._binding_revision)
        if revision == self._pbr_groups_revision:
            return False
        self._pbr_groups_revision = revision
        self._pbr_groups.clear()
        self._pbr_group_handles.clear()
        self._pbr_states.clear()
        return True

    def _pbr_state(self, mob: Mobject, uid: int, version: int) -> tuple[bool, bool]:
        """Whether a surface takes part in PBR (see `_pbr_eligible`), and whether it uses it."""
        uniforms = mob.uniforms
        known = self._pbr_states.get(uid)
        if known is None or known[0] is not uniforms or known[1] != version:
            is_3d = not mob.is_fixed_in_frame()
            uses_pbr = is_3d and bool(uniforms["pbr_params"][3] > 0.5)
            known = self._pbr_states[uid] = (uniforms, version, is_3d, uses_pbr)
        return known[2], known[3]

    def _in_ray_tracing_scope(self, mob: Mobject, uid: int) -> bool:
        """Whether this mobject belongs to a group which traces rays where the GPU can."""
        if not PBRGroup._was_used:
            return False
        if uid not in self._pbr_groups:
            group = self._pbr_groups[uid] = _pbr_ray_tracing_group(mob)
            if group is not None:
                self._pbr_group_handles.add(self._id_of(group))
        group = self._pbr_groups[uid]
        if group is None:
            return False
        supported = bool(hardware_capability("ray_tracing"))
        if group.ray_tracing == "on" and not supported and "on" not in self._rt_warned:
            self._rt_warned.add("on")
            logging.getLogger(__name__).warning(
                "PBRGroup(ray_tracing='on') was requested but this GPU does not "
                "support hardware ray queries; using the raster path."
            )
        return group._wants_ray_tracing(supported)

    def drop_images(self) -> None:
        self.native.drop_images()
        self._textures_sent.clear()
        self._image_cache.clear()
        self._images_checked.clear()

    @staticmethod
    def _file_signature(path: str) -> tuple[int, int] | None:
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def _image_signature(self, path: str) -> tuple[int, int] | None:
        """
        The signature of an image to draw. Asking the file is slow, so the preview only does
        it now and then. A render always does, or its frames would depend on how fast it is.
        """
        now = time.perf_counter()
        cached = self._image_cache.get(path)
        if (
            self.camera.window is not None and cached is not None
            and now - self._images_checked.get(path, -np.inf) < _IMAGE_CHECK_SECONDS
        ):
            return cached[0]
        self._images_checked[path] = now
        return self._file_signature(path)

    def assets_changed(self) -> bool:
        """Whether a cached image file changed on disk since it was loaded."""
        return any(
            cached[0] != self._file_signature(path)
            for path, cached in self._image_cache.items()
        )

    def new_generation(self) -> None:
        self.native.new_generation()
        # Materials may be rebuilt from edited shader files; drop the Python
        # key table so the next frame registers fresh descriptors. The Rust
        # shader cache reuses unchanged modules and pipelines.
        self._generation = object()
        self._material_keys.clear()
        self._material_by_uid.clear()
        self._prepared = None
        self._resolved_cache = None
        self._resolved_revision = None

    def present_to(self, window) -> bool:
        """Present the finished frame on the window's device without a readback.

        Returns False when the window has no Rust host or this renderer does
        not share its device, so the caller can fall back to RGBA presentation.
        """
        rust_window = getattr(window, "_rust", None)
        if rust_window is None:
            return False
        with profiler.presenting(rust_window):
            return bool(self.native.present_to(rust_window))

    def clear_surface_cache(self) -> None:
        self.native.clear_surface_cache()

    # -- readback --------------------------------------------------------

    def get_frame_bytes(self) -> bytes:
        return bytes(self.native.get_frame_bytes())

    def create_readback_ring(self, width: int, height: int, behind: int) -> int:
        return int(self.native.create_readback_ring(width, height, behind))

    def readback_send(self, ring_id: int) -> bytes | None:
        return self.native.readback_send(ring_id)

    def readback_drain(self, ring_id: int) -> list[bytes]:
        return [bytes(frame) for frame in self.native.readback_drain(ring_id)]

    def drop_readback_ring(self, ring_id: int) -> None:
        self.native.drop_readback_ring(ring_id)

    # -- materials -------------------------------------------------------

    @staticmethod
    def _drawing_kind(drawing_class: type) -> str:
        if issubclass(drawing_class, VDrawing):
            return "vector"
        if issubclass(drawing_class, SurfaceDrawing):
            return "surface"
        return "generic"

    def _material_for(self, item: DrawItem, ray_tracing: bool, gi_mask: bool) -> str:
        if item.look is not None:
            # Attributes decide about the material, so those recorded once share it
            shared = (self._generation, ray_tracing, gi_mask)
            known = item.look.materials.get(shared)
            if known is None:
                known = self._find_material(item, ray_tracing, gi_mask)
                item.look.materials[shared] = known
            return known
        return self._find_material(item, ray_tracing, gi_mask)

    def _find_material(self, item: DrawItem, ray_tracing: bool, gi_mask: bool) -> str:
        mobject, drawing_class, uid = item.source(), item.drawing_class, item.uid
        cached = self._material_by_uid.get(uid)
        if cached is not None and cached.fits(item, ray_tracing, gi_mask):
            return cached.key
        key = (drawing_class.key(mobject, ray_tracing), gi_mask)
        material_key = self._material_keys.get(key)
        if material_key is None:
            material_key = self._register_material(mobject, drawing_class, ray_tracing, gi_mask)
            self._material_keys[key] = material_key
        self._material_by_uid[uid] = _KnownMaterial(
            material_key,
            drawing_class,
            mobject.shader_code_replacements,
            mobject.shader_file,
            ray_tracing,
            gi_mask,
        )
        return material_key

    def _register_material(
        self, mobject: Mobject, drawing_class: type, ray_tracing: bool, gi_mask: bool
    ) -> str:
        material_key = f"m{self._next_material}"
        self._next_material += 1

        data_descriptor = describe_layout(mobject.data.dtype)
        uniform_descriptor = describe_layout(mobject.uniforms.dtype)
        texture_names = tuple(str(name) for name in mobject.textures)
        texture_kinds = tuple(src.kind() for src in mobject.textures.values())
        lighting_block = (
            "// LIGHTING_UNIFORMS",
            uniform_block_code(self.camera.gpu.lighting_uniforms.dtype),
        )
        modules = [
            (
                str(name),
                str(filename),
                [
                    lighting_block,
                    *((str(old), str(new)) for old, new in replacements.items()),
                ],
            )
            for name, filename, replacements in drawing_class.module_specs(mobject)
        ]
        self.native.register_material(
            material_key,
            self._drawing_kind(drawing_class),
            int(mobject.verts_per_record),
            None if mobject.vertices is None else int(mobject.vertices),
            int(mobject.data.dtype.itemsize),
            int(mobject.uniforms.dtype.itemsize),
            json.dumps(data_descriptor, separators=(",", ":")),
            json.dumps(uniform_descriptor, separators=(",", ":")),
            list(texture_names),
            list(texture_kinds),
            bool(getattr(drawing_class, "merges", False)),
            int(getattr(drawing_class, "records_between", 0)),
            modules,
            gi_mask,
            ray_tracing,
        )
        return material_key

    # -- textures --------------------------------------------------------

    @staticmethod
    def _read_image(source: ImageFile) -> tuple[int, int, np.ndarray]:
        """The width, height and pixels of an image file."""
        if source.holds_light():
            with open(source.path, "rb") as file:
                data = file.read()
            try:
                return _phanim.decode_radiance(data)
            except ValueError as error:
                raise ValueError(f"Could not read {source.path}: {error}") from None
        from PIL import Image

        image = Image.open(source.path).convert("RGBA")
        return int(image.width), int(image.height), np.asarray(image, dtype=np.uint8)

    def _describe_texture(
        self, source: Any, uid: int, name: str
    ) -> tuple[str, str, int, int, int, int, np.ndarray | None]:
        if isinstance(source, ImageFile):
            signature = self._image_signature(source.path)
            cached = self._image_cache.get(source.path)
            if cached is None or cached[0] != signature:
                cached = (signature, *self._read_image(source))
                self._image_cache[source.path] = cached
            _, width, height, pixels = cached
            # The version comes from the file itself, so an edited image is
            # uploaded again, also by a new engine which reuses the window's
            # native renderer after a reload.
            version = hash(signature) & 0x7FFFFFFFFFFFFFFF
            return (
                f"shared:image:{source.path}",
                source.kind(),
                version,
                width,
                height,
                1,
                pixels,
            )
        if isinstance(source, LayeredPixels):
            layers = np.asarray(source.layers)
            if layers.ndim == 3:
                layers = layers[np.newaxis]
            count, height, width = (int(v) for v in layers.shape[:3])
            kind = source.kind()
            version = int(getattr(source, "version", 0)) + 1
            key = source.sharing_key()
            if key is not None:
                texture_key = f"shared:layers:{key!r}"
            else:
                texture_key = f"unique:{uid}:{name}"
            pixels = np.ascontiguousarray(layers, dtype=np.uint8).reshape(-1)
            return (texture_key, kind, version, width, height, count, pixels)
        # A custom source that exposes its pixels directly.
        if hasattr(source, "path"):
            return self._describe_texture(ImageFile(source.path), uid, name)
        raise TypeError(
            f"Texture source {type(source).__name__} is not supported by the Rust renderer"
        )

    def _texture_inputs(
        self,
        item: DrawItem,
        pending_textures: dict[str, tuple[int, int, int, int]],
    ) -> list[_phanim.DrawTexture]:
        entries = []
        for name, source in item.textures.items():
            key, kind, version, width, height, layers, pixels = self._describe_texture(
                source, item.uid, str(name)
            )
            signature = (version, width, height, layers)
            last = pending_textures.get(key, self._textures_sent.get(key))
            payload = None
            if pixels is not None and last != signature:
                payload = np.ascontiguousarray(pixels).reshape(-1)
                pending_textures[key] = signature
            entries.append(_phanim.DrawTexture(
                key=key, kind=kind, version=version,
                width=width, height=height, layers=layers, pixels=payload,
            ))
        return entries

    # -- effects and frames ---------------------------------------------

    def _effects(self, denoise_only: bool = False) -> list[_phanim.PostEffect]:
        from phanimlib.renderer.postprocess import (
            Bloom,
            RTDenoise,
            ShaderPostProcessingEffect,
        )

        ordered = list(self.camera.post_processing_effects)
        if denoise_only:
            # The denoiser is part of ray tracing, which has its own toggle.
            ordered = [effect for effect in ordered if isinstance(effect, RTDenoise)]
        effects: list[_phanim.PostEffect] = []
        for effect in ordered:
            if isinstance(effect, RTDenoise):
                effects.append(_phanim.PostEffect.denoise(
                    strength=float(effect.strength) if effect.enabled else 0.0,
                    levels=int(effect.levels),
                    noise_sigma=float(effect.noise_sigma),
                    firefly_clamp=bool(effect.firefly_clamp),
                ))
            elif isinstance(effect, Bloom):
                effects.append(_phanim.PostEffect.bloom(
                    intensity=float(effect.intensity),
                    threshold=float(effect.threshold),
                    radius=float(effect.radius),
                    resolution_scale=int(effect.resolution_scale),
                ))
            elif isinstance(effect, ShaderPostProcessingEffect) or hasattr(
                effect, "wgsl_code"
            ):
                effects.append(_phanim.PostEffect.shader(
                    wgsl_code=str(effect.wgsl_code),
                    helper_functions=str(getattr(effect, "helper_functions", "")),
                    params=[float(value) for value in np.asarray(effect.params).reshape(4)],
                    linear=getattr(effect, "space", "display") == "linear",
                ))
            else:
                raise TypeError(
                    f"Post-processing effect {type(effect).__name__} cannot be run by the Rust renderer"
                )
        return effects

    def _background(self) -> tuple[float, float, float, float]:
        """What the scene is cleared to: linear light, multiplied by alpha."""
        *rgb, alpha = self.camera.background_rgba
        alpha = min(max(float(alpha), 0.0), 1.0)
        light = np.minimum(_written_to_linear(rgb), MAX_LIGHT) * alpha
        return (*light.tolist(), alpha)

    def _id_of(self, mob: Mobject) -> int:
        """
        The number a mobject is drawn under. No two get the same one, also not those of
        another scene or from before a reload, whose frames the window may still show.
        """
        handle = getattr(mob, "_engine_handle", None)
        if handle is not None:
            return handle
        if mob not in self._ids:
            self._ids[mob] = _storage.unused_handle()
        return self._ids[mob]

    def _resolve(self, mobjects: Iterable[Mobject]) -> list[tuple[Mobject, type, int, bool]]:
        tops = mobjects if isinstance(mobjects, tuple) else tuple(mobjects)
        from phanimlib._engine import storage as engine_storage

        revision = int(engine_storage.core().storage_tree_revision())
        cached = self._resolved_cache
        if (
            cached is not None
            and revision == self._resolved_revision
            and len(tops) == len(self._resolved_tops)
            and all(
                top is self._resolved_tops[index]
                for index, top in enumerate(tops)
            )
        ):
            return cached
        resolved: list[tuple[Mobject, type, int, bool]] = []
        for mobject in tops:
            for mob in mobject.get_family():
                drawing_class = mob.drawing_class
                resolved.append(
                    (mob, drawing_class, self._id_of(mob), drawing_class.draws(mob))
                )
        self._resolved_cache = resolved
        self._resolved_tops = tops
        self._resolved_revision = revision
        return resolved

    # -- the sky as light --------------------------------------------------

    @staticmethod
    def _is_sky(item: DrawItem) -> bool:
        from phanimlib.mobject.types.image_mobject import Skybox

        kind = (
            type(item.mobject) if item.node is None
            else item.node.attributes.record.type
        )
        return issubclass(kind, Skybox)

    def _find_sky(self, prepared: _PreparedDraws) -> DrawItem | None:
        """The sky that lights this frame, if any surface can tell."""
        sky = self.camera.environment
        item = None
        if sky is not None:
            item = self._live_item(sky, sky.drawing_class, self._id_of(sky))
        else:
            for candidate in prepared.skies:
                if candidate.source().get_opacity() > 0:
                    item, sky = candidate, candidate.source()
                    break
        if sky is None or sky.get_opacity() * sky.get_light_strength() <= 0:
            return None
        if "fn fs_environment(" not in (read_shader_file(sky.shader_file) or ""):
            if sky.shader_file not in self._sky_warned:
                self._sky_warned.add(sky.shader_file)
                logging.getLogger(__name__).warning(
                    "%s has no fs_environment, so its sky lights nothing. See skybox.wgsl.",
                    sky.shader_file,
                )
            return None
        return item if prepared.uses_pbr else None

    def _environment_input(
        self,
        item: DrawItem | None,
        pending_textures: dict[str, tuple[int, int, int, int]],
    ) -> _phanim.Draw | None:
        """Set the lighting uniforms for a sky, and describe it for the engine."""
        state = self.camera.render_state
        sky = None if item is None else item.source()
        light = 0.0 if sky is None else sky.get_opacity() * sky.get_light_strength()
        cover = min(light, 1.0)
        self.camera.gpu.lighting_uniforms.update(
            sky_light=light,
            sky_cover=cover,
            ambient_share=1.0 - cover if state.use_default_ambient else 1.0,
        )
        if sky is None:
            return None
        # Apart from the draw of the sky itself, which has a material of its own
        draw = item.draw.with_material(self._material_for(item, False, False))
        draw.textures = self._texture_inputs(item, pending_textures)
        return draw

    # -- shadows -----------------------------------------------------------

    def _caster_corners(self, casters: list[DrawItem]) -> np.ndarray:
        """
        The corners of the boxes around everything that casts shadows, as one array of
        points. None at all if a style moves vertices, since only the GPU knows where to.
        """
        boxes = {}
        styled = False
        for item in casters:
            moves_vertices, layout = item.caster
            version = (item.draw.data_version, item.draw.uniform_version)
            known = self._caster_boxes.get(item.uid)
            if known is None or known[0] != version:
                mob = item.mobject
                recorded = item.node is not None
                known = (version, _phanim.shadow_caster_bounds(
                    item.node if recorded else mob.data.bytes,
                    item.node if recorded else mob.uniforms.bytes,
                    layout,
                ))
            boxes[item.uid] = known
            styled = styled or moves_vertices and known[1] is not None
        self._caster_boxes = boxes
        ends = [box for _, box in boxes.values() if box is not None]
        if styled or not ends:
            return np.zeros((0, 3))
        ends = np.array(ends, dtype=float).reshape(-1, 2, 3)
        ends = ends[np.isfinite(ends).all(axis=(1, 2))]
        x, y, z = np.indices((2, 2, 2)).reshape(3, -1)
        return np.stack(
            [ends[:, x, 0], ends[:, y, 1], ends[:, z, 2]], axis=-1
        ).reshape(-1, 3)

    def _set_light_colors(self) -> None:
        """Convert the colors of the three lights once, instead of in every pixel."""
        frame = self.camera.gpu.frame_uniforms
        self.camera.gpu.lighting_uniforms["light_colors"] = [
            [*_written_to_linear(frame[f"{light}_color"][:3]), intensity]
            for light, intensity in (
                ("key", frame["key_color"][3]),
                ("fill", frame["fill_intensity"]),
                ("rim", frame["rim_intensity"]),
            )
        ]

    def _shadow_inputs(
        self, casters: list[DrawItem]
    ) -> list[tuple[int, bytes, int, bool]]:
        """
        Set the uniforms of the shadow maps. Returns, for each light that casts shadows, its
        layer, the frame uniforms to draw it with, a key that changes with its view, and
        whether its shadows are soft.
        """
        camera = self.camera
        quality = camera._shown_pbr_quality()
        automatic_radius = 0.0 if quality == "off" else AUTOMATIC_RADIUS
        taps = PBR_QUALITIES[quality].shadow_taps
        columns, settings, depth = np.zeros((3, 16)), np.zeros((3, 4)), np.zeros((3, 4))
        lights = camera.render_state.shadow_lights(quality)
        corners = self._caster_corners(casters) if lights else None
        inputs = []
        for layer, light, position in lights:
            view = _shadow_view(light, position, corners, automatic_radius, taps)
            columns[layer] = view.matrix.T.flatten()
            settings[layer], depth[layer] = view.settings, view.depth
            frame = camera.gpu.frame_uniforms.array.copy()
            frame["shadow_view_proj"] = columns[layer]
            if layer == 0:
                camera.gpu.frame_uniforms["shadow_view_proj"] = columns[layer]
            # Masked to u64: Python hashes are signed.
            key = hash((columns[layer].tobytes(), view.soft)) & 0xFFFFFFFFFFFFFFFF
            inputs.append((layer, frame.tobytes(), key, view.soft))
        camera.gpu.lighting_uniforms.update(
            shadow_columns=columns.reshape(12, 4),
            shadow_settings=settings,
            shadow_depth=depth,
        )
        return inputs

    # -- light on the screen -------------------------------------------------

    def _screen_gi_input(
        self, reads_it: bool, has_hard_shadows: bool
    ) -> tuple[float, int, int, bool] | None:
        """
        Set the uniforms of ambient occlusion, and describe it for the engine, if this frame
        has any surface that reads it. The last value is ``ScreenGiInput.only_screen``.
        """
        camera = self.camera
        state = camera.render_state
        quality = PBR_QUALITIES[camera._shown_pbr_quality()]
        strength = state.ao if reads_it and quality.ao_slices > 0 else 0.0
        camera.gpu.lighting_uniforms["ao_strength"] = strength
        gi = bool(camera.gpu.lighting_uniforms["has_gi"] > 0)
        if strength <= 0 and not gi:
            return None
        # In the units of the view matrix, where every frame has the same height
        scale = float(camera.gpu.frame_uniforms["frame_scale"])
        radius = state.ao_radius
        if radius is None:
            radius = automatic_ao_radius(quality, FRAME_HEIGHT * scale, state.gi_bounds, gi=gi)
        return (
            float(radius / scale), quality.ao_slices, quality.ao_steps,
            not quality.sharp_shadows and not has_hard_shadows,
        )

    def _voxel_input(self, reads_it: bool) -> dict[str, Any] | None:
        """
        Set the uniforms of light that bounces between voxels, and describe their cubes for
        the engine, see ``VoxelInput`` in voxels.rs. To be called after the sky and the
        shadows have their uniforms.
        """
        camera = self.camera
        state = camera.render_state
        quality = PBR_QUALITIES[camera._shown_pbr_quality()]
        wanted = state.gi and reads_it and quality.voxels > 0
        if wanted and not self.native.voxels_supported():
            self._warn_of_voxels("this GPU cannot fill voxels, so light does not bounce")
            wanted = False
        camera.gpu.lighting_uniforms["has_gi"] = 1.0 if wanted else 0.0
        if not wanted:
            return None
        view = camera.get_preview_frame()
        grid = place_voxels(
            view.get_center(), view.get_height(), quality.voxel_cubes, quality.voxels,
            state.gi_bounds,
        )
        widest = grid.cubes[-1]
        # The light in a cube must not change when the camera moves, so it is seen from far
        # above, and with settings that do not matter there
        frame = camera.gpu.frame_uniforms.array.copy()
        frame["view"] = np.eye(4).flatten()
        frame["camera_position"] = (
            np.array(widest.low) + widest.size / 2 + [0.0, 0.0, 1e4 * widest.size]
        )
        for name in ("frame_rescale_factors", "frame_scale", "fovy", "exposure"):
            frame[name] = 1.0
        frame["sample_frame"] = 0
        # As pbr_ambient_light in pbr.wgsl has it
        ambient = (
            _written_to_linear(state.ambient_color) * np.clip(state.ambient_intensity, 0, 1)
            * camera.gpu.lighting_uniforms["ambient_share"]
        )
        cubes = []
        for cube in grid.cubes:
            frame["pixel_size"] = cube.size / quality.voxels
            cubes.append((*cube, frame.tobytes()))
        return dict(
            cubes=cubes,
            center=grid.center,
            edge=grid.edge,
            count=quality.voxels,
            cones=quality.cones,
            cone_step=quality.cone_step,
            lamps=quality.lamps,
            lamp_cones=quality.lamp_cones,
            height=float(view.get_height()),
            bounces=quality.bounces,
            intensity=state.gi_intensity,
            ambient=ambient.tolist(),
            sky_light=float(camera.gpu.lighting_uniforms["sky_light"]),
        )

    def _warn_of_voxels(self, message: str) -> None:
        if message not in self._voxels_warned:
            self._voxels_warned.add(message)
            logging.getLogger(__name__).warning("Bounced light: %s.", message)

    # -- what there is to draw ------------------------------------------------

    def _live_item(self, mob: Mobject, drawing_class: type, uid: int) -> DrawItem:
        item = DrawItem()
        item.mobject = mob
        item.node = item.look = None
        item.drawing_class = drawing_class
        item.uid = uid
        self._describe(item)
        return item

    def _describe(self, item: DrawItem) -> None:
        """Read everything about the mobject of a live item again."""
        mob, uid = item.mobject, item.uid
        group = getattr(mob, "fill_group", None)
        look = _draw_look(mob, None if group is None else self._id_of(group))
        if getattr(mob, "_engine_handle", None) is not None:
            item.draw = _phanim.Draw.live(uid, look)
        else:
            item.draw = _phanim.Draw.copied(
                uid, look,
                data=mob.data.bytes, data_version=mob.data.version,
                uniforms=mob.uniforms.bytes, uniform_version=mob.uniforms.version,
            )
        item.material_for = None
        item.draws = not item.draw.is_empty
        item.z_index = float(mob.z_index)
        item.textures = mob.textures
        item.caster = _caster_layout(mob, item.drawing_class)
        item.surface = _is_3d_surface(mob)
        item.is_3d = item.uses_pbr = item.ray_traced = False
        self._settle_pbr(item)

    def _settle_pbr(self, item: DrawItem) -> bool:
        """Work out how a live surface takes part in PBR. Returns whether that changed."""
        if not item.surface:
            return False
        before = (item.is_3d, item.uses_pbr, item.ray_traced)
        mob, uid = item.mobject, item.uid
        item.is_3d, item.uses_pbr = self._pbr_state(mob, uid, item.draw.uniform_version)
        item.ray_traced = item.is_3d and self._in_ray_tracing_scope(mob, uid)
        return before != (item.is_3d, item.uses_pbr, item.ray_traced)

    def _collect(self, mobjects: Iterable[Mobject]) -> list[DrawItem]:
        """
        Describe live mobjects as they are now. Those which did not change since the last
        frame cost nothing here, and the list is the same one if all are drawn as before.
        """
        live = self._live
        rescoped = self._forget_old_pbr_groups()
        resolved = self._resolve(mobjects)
        changed = live.changed.intersection(live.by_uid)
        rescoped |= not live.changed.isdisjoint(self._pbr_group_handles)
        ray_tracing = bool(hardware_capability("ray_tracing"))
        rescoped |= ray_tracing != live.ray_tracing
        live.ray_tracing = ray_tracing

        is_new = resolved is not live.resolved
        if is_new:
            before = live.by_uid
            live.items = []
            live.by_uid = {}
            for mob, drawing_class, uid, draws in resolved:
                if not draws:
                    continue
                # A mobject can be in there twice
                item = live.by_uid.get(uid) or before.get(uid)
                if item is None or item.drawing_class is not drawing_class:
                    item = self._live_item(mob, drawing_class, uid)
                live.items.append(item)
                live.by_uid[uid] = item
            live.unwatched = [
                item for item in live.by_uid.values()
                if getattr(item.mobject, "_engine_handle", None) is None
            ]
            live.resolved = resolved
        for item in live.unwatched:
            self._describe(item)
        for uid in changed:
            item = live.by_uid.get(uid)
            if item is not None:
                self._describe(item)
        # Only now, so that none is forgotten if describing one fails
        live.changed.clear()
        is_new = is_new or bool(changed) or bool(live.unwatched)
        if is_new:
            live.draws = [item.draw for item in live.items]

        written, appeared = _phanim.refresh_draws(live.draws)
        is_new = is_new or appeared
        for item in live.items if rescoped else map(live.items.__getitem__, written):
            if self._settle_pbr(item):
                is_new = True
        if is_new:
            live.active = [item for item in live.items if not item.draw.is_empty]
        return live.active

    def _collect_copied(self, root: Mobject) -> list[DrawItem]:
        """Describe a mobject which a recorded state holds a copy of."""
        self._forget_old_pbr_groups()
        return [
            self._live_item(mob, mob.drawing_class, self._id_of(mob))
            for mob in root.get_family()
            if mob.drawing_class.draws(mob) and len(mob.data) > 0
        ]

    def draw(self, mobjects: Iterable[Mobject], attachments: Any = None) -> None:
        with profiler.section("describing mobjects"):
            items = self._collect(mobjects)
        self._submit(items)

    def _render_frame(self, *inputs) -> list[str]:
        measuring = profiler.active
        if measuring is None:
            return self.native.render_frame(*inputs)
        with profiler.section("rendering"):
            self.native.set_frame_number(measuring.frame)
            evicted_textures = self.native.render_frame(*inputs)
            measuring.add_parts(self.native.cpu_timings())
        return evicted_textures

    def draw_state(self, state: SceneState) -> None:
        """Draw a state the timeline recorded, without the mobjects it was taken from."""
        with profiler.section("describing mobjects"):
            items = self._recorded.collect(state, self._collect_copied)
        self._submit(items)

    def _prepare(
        self, active: list[DrawItem], switches: tuple[object, bool, bool]
    ) -> _PreparedDraws:
        """Give these items their materials, and find what the frame has to know of them."""
        _, ray_tracing_supported, ray_tracing_allowed = switches
        items = active
        z_indices = [item.z_index for item in active]
        if any(map(operator.lt, z_indices[1:], z_indices)):
            active = sorted(active, key=operator.attrgetter("z_index"))

        drawings: dict[Mobject, _DrawingInfo] = {}
        infos = self._infos
        ray_tracing_wanted = ray_tracing_active = reads_screen_gi = False
        for item in active:
            # Only eligible 3D PBR surfaces have a TLAS binding to reach. Vectors,
            # images and fixed-in-frame mobjects stay on the raster material.
            ray_tracing = item.ray_traced and item.is_3d and ray_tracing_supported
            if ray_tracing:
                ray_tracing_wanted = True
                ray_tracing = ray_tracing_allowed
            if ray_tracing:
                ray_tracing_active = True
            elif item.uses_pbr:
                reads_screen_gi = True
            material_for = (self._generation, ray_tracing, item.is_3d)
            if item.material_for != material_for:
                item.draw.set_material(
                    self._material_for(item, ray_tracing, item.is_3d), ray_tracing
                )
                item.material_for = material_for
            if item.node is None:
                info = infos.get(item.uid)
                if info is None:
                    info = infos[item.uid] = _DrawingInfo(self.native, item.uid)
                drawings[item.mobject] = info
        return _PreparedDraws(
            items=items,
            switches=switches,
            draws=[item.draw for item in active],
            textured=[item for item in active if item.textures],
            casters=[item for item in active if item.caster is not None],
            skies=[item for item in active if self._is_sky(item)],
            drawings=drawings,
            uses_pbr=any(item.uses_pbr for item in active),
            reads_screen_gi=reads_screen_gi,
            ray_tracing_wanted=ray_tracing_wanted,
            ray_tracing_active=ray_tracing_active,
        )

    @profiler.timed("drawing")
    def _submit(self, active: list[DrawItem]) -> None:
        """
        Draw these items with the camera as it is. What the preview's switches turn off is
        left out here, so that they work on recorded frames as well.
        """
        camera = self.camera
        switches = (
            self._generation,
            bool(hardware_capability("ray_tracing")),
            bool(camera._preview_allows("ray_tracing_enabled")),
        )
        prepared = self._prepared
        if prepared is None or prepared.items is not active or prepared.switches != switches:
            prepared = self._prepared = self._prepare(active, switches)
        # An image can change without its mobject, see `_describe_texture`
        pending_textures: dict[str, tuple[int, int, int, int]] = {}
        for item in prepared.textured:
            item.draw.textures = self._texture_inputs(item, pending_textures)

        environment = self._environment_input(self._find_sky(prepared), pending_textures)

        width, height = camera.pixel_shape
        self._set_light_colors()
        shadow_lights = self._shadow_inputs(prepared.casters)
        reads_screen_gi = prepared.reads_screen_gi
        voxels = self._voxel_input(reads_screen_gi)
        has_hard_shadows = not all(soft for *_, soft in shadow_lights)
        screen_gi = self._screen_gi_input(reads_screen_gi, has_hard_shadows)
        # Ray-traced surfaces have reflections of their own, and leave no room for the targets
        reflections = (
            reads_screen_gi and not prepared.ray_tracing_active and camera.render_state.reflections
            and PBR_QUALITIES[camera._shown_pbr_quality()].reflections
        )
        frame_uniforms = camera.gpu.frame_uniforms.bytes
        evicted_textures = self._render_frame(
            int(width),
            int(height),
            int(camera.gpu.samples),
            self._background(),
            frame_uniforms,
            camera.gpu.lighting_uniforms.bytes,
            uniform_block_code(camera.gpu.lighting_uniforms.dtype),
            environment,
            self._effects(
                denoise_only=not camera._preview_allows("effects_enabled"),
            ),
            prepared.draws,
            bool(camera.bundle_draws),
            bool(camera.draw_together),
            shadow_lights,
            int(camera.render_state.shadow_size(camera._shown_pbr_quality())),
            screen_gi,
            voxels,
            bool(reflections),
            PBR_QUALITIES[camera._shown_pbr_quality()].glass_layers,
            tone_mapping_index(camera._shown_tone_mapping()),
            float(camera.exposure),
            camera.history_epoch
            if prepared.ray_tracing_active and camera._temporal_active()
            else None,
        )

        for message in self.native.take_warnings():
            self._warn_of_voxels(message)

        # Commit only after the frame succeeded.
        self._ray_tracing_active = prepared.ray_tracing_active
        self._ray_tracing_wanted = prepared.ray_tracing_wanted
        self.last_frame = FrameSettings(
            size=(int(width), int(height)),
            samples=int(camera.gpu.samples),
            quality=camera.pbr_quality,
            shown_quality=camera._shown_pbr_quality(),
            effects=tuple(camera.post_processing_effects),
            shadow_maps=len(shadow_lights),
            shadow_size=int(camera.render_state.shadow_size(camera._shown_pbr_quality())),
            has_ao=screen_gi is not None and camera.gpu.lighting_uniforms["ao_strength"] > 0,
            has_reflections=bool(reflections),
            voxel_cubes=() if voxels is None else tuple(cube[1] for cube in voxels["cubes"]),
            has_sky=environment is not None,
            tone_mapping=camera._shown_tone_mapping(),
            exposure=float(camera.exposure),
        )
        self._textures_sent.update(pending_textures)
        for key in evicted_textures:
            self._textures_sent.pop(key, None)
        if len(self._textures_sent) > 4096:
            active_keys = {
                key
                for key in self._textures_sent
                if not key.startswith("unique:") or key.split(":", 2)[1] in {
                    str(item.uid) for item in active
                }
            }
            self._textures_sent = {
                key: value
                for key, value in self._textures_sent.items()
                if key in active_keys
            }
        self.drawings = prepared.drawings
        if len(self._infos) > 4096 or len(self._material_by_uid) > 4096:
            drawn = {item.uid for item in active}
            self._infos = {
                uid: info for uid, info in self._infos.items() if uid in drawn
            }
            self._material_by_uid = {
                uid: material
                for uid, material in self._material_by_uid.items()
                if uid in drawn
            }
