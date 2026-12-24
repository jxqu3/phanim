from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class PostProcessingEffect(ABC):
    """Base class for a full-frame post-processing effect in the camera render chain."""

    @abstractmethod
    def apply(self, camera, source_texture, output_texture) -> None:
        """Compatibility hook; the Rust renderer evaluates registered effects itself."""
        raise NotImplementedError

    def _timeline_state(self):
        """Return a plain snapshot of animatable settings, or None."""
        return None

    def _restore_timeline_state(self, state) -> None:
        """Put settings back to a snapshot from ``_timeline_state``."""
        pass


class ShaderPostProcessingEffect(PostProcessingEffect):
    """A single-pass effect defined by a WGSL fragment snippet.

    The snippet is inserted in a fullscreen fragment shader and can read/write
    ``color`` (the sampled source pixel), ``uv``, ``resolution``, and ``params``
    (a ``vec4f`` supplied by the caller). It may also sample ``source_texture``
    using ``source_sampler``. Optional ``helper_functions`` are inserted at
    module scope for custom WGSL functions.
    """

    def __init__(
        self,
        wgsl_code: str,
        params=(0.0, 0.0, 0.0, 0.0),
        helper_functions: str = "",
    ):
        self.wgsl_code = ""
        self.helper_functions = ""
        self.set_params(params)
        self.set_shader_code(wgsl_code, helper_functions)

    def set_params(self, params) -> ShaderPostProcessingEffect:
        values = np.asarray(params, dtype=np.float32)
        if values.shape != (4,):
            raise ValueError("Shader post-processing params must contain exactly four values")
        self.params = values.copy()
        return self

    def get_params(self) -> tuple[float, float, float, float]:
        return tuple(float(value) for value in self.params)

    def _timeline_state(self):
        return self.get_params()

    def _restore_timeline_state(self, state) -> None:
        if state is None:
            return
        values = np.asarray(state, dtype=np.float32)
        if values.shape == (4,):
            self.params = values.copy()

    def set_shader_code(
        self,
        wgsl_code: str,
        helper_functions: str | None = None,
    ) -> ShaderPostProcessingEffect:
        code = wgsl_code.strip()
        if not code:
            raise ValueError("Shader post-processing WGSL code cannot be empty")
        self.wgsl_code = code
        if helper_functions is not None:
            self.helper_functions = helper_functions.strip()
        return self

    def apply(self, camera, source_texture, output_texture) -> None:
        raise TypeError(
            "Shader post-processing effects are evaluated by the Rust renderer; "
            "direct apply() calls are not supported"
        )


class Bloom(PostProcessingEffect):
    """A bloom pass that extracts bright pixels, blurs them, and adds the glow."""

    def __init__(
        self,
        intensity: float = 0.65,
        threshold: float = 0.84,
        radius: float = 3.0,
        resolution_scale: int = 2,
    ):
        self.intensity = float(intensity)
        self.threshold = float(np.clip(threshold, 0.0, 0.999))
        self.radius = max(0.1, float(radius))
        self.resolution_scale = max(1, int(resolution_scale))

    def set_intensity(self, intensity: float) -> Bloom:
        self.intensity = float(intensity)
        return self

    def set_threshold(self, threshold: float) -> Bloom:
        self.threshold = float(np.clip(threshold, 0.0, 0.999))
        return self

    def set_radius(self, radius: float) -> Bloom:
        self.radius = max(0.1, float(radius))
        return self

    def set_params(
        self,
        intensity: float | None = None,
        threshold: float | None = None,
        radius: float | None = None,
    ) -> Bloom:
        """Update any of the bloom settings without touching the others."""
        if intensity is not None:
            self.set_intensity(intensity)
        if threshold is not None:
            self.set_threshold(threshold)
        if radius is not None:
            self.set_radius(radius)
        return self

    def get_params(self) -> dict[str, float]:
        return {
            "intensity": self.intensity,
            "threshold": self.threshold,
            "radius": self.radius,
        }

    def _timeline_state(self):
        return self.get_params()

    def _restore_timeline_state(self, state) -> None:
        if isinstance(state, dict):
            self.set_params(
                intensity=state.get("intensity"),
                threshold=state.get("threshold"),
                radius=state.get("radius"),
            )

    def apply(self, camera, source_texture, output_texture) -> None:
        raise TypeError(
            "Bloom is evaluated by the Rust renderer; direct apply() calls are not supported"
        )


class _ScreenSpaceGIEffect(PostProcessingEffect):
    """Shared settings for screen-space GI effects (SSGI and SSAO)."""

    def __init__(
        self,
        radius: float = 0.75,
        intensity: float = 1.0,
        sample_count: int = 8,
        half_resolution: bool = True,
        denoise_steps: int = 2,
    ):
        self.radius = max(0.05, float(radius))
        self.intensity = max(0.0, float(intensity))
        self.sample_count = max(1, min(64, int(sample_count)))
        self.half_resolution = bool(half_resolution)
        self.denoise_steps = max(0, min(8, int(denoise_steps)))

    def set_radius(self, radius: float):
        self.radius = max(0.05, float(radius))
        return self

    def set_intensity(self, intensity: float):
        self.intensity = max(0.0, float(intensity))
        return self

    def set_sample_count(self, sample_count: int):
        self.sample_count = max(1, min(64, int(sample_count)))
        return self

    def set_half_resolution(self, half_resolution: bool):
        self.half_resolution = bool(half_resolution)
        return self

    def set_denoise_steps(self, denoise_steps: int):
        self.denoise_steps = max(0, min(8, int(denoise_steps)))
        return self

    def set_params(self, **kwargs):
        """Update any of the screen-space GI settings without touching the others."""
        if kwargs.get("radius") is not None:
            self.set_radius(kwargs["radius"])
        if kwargs.get("intensity") is not None:
            self.set_intensity(kwargs["intensity"])
        if kwargs.get("sample_count") is not None:
            self.set_sample_count(kwargs["sample_count"])
        if kwargs.get("half_resolution") is not None:
            self.set_half_resolution(kwargs["half_resolution"])
        if kwargs.get("denoise_steps") is not None:
            self.set_denoise_steps(kwargs["denoise_steps"])
        return self

    def get_params(self) -> dict[str, float | int | bool]:
        return {
            "radius": self.radius,
            "intensity": self.intensity,
            "sample_count": self.sample_count,
            "half_resolution": self.half_resolution,
            "denoise_steps": self.denoise_steps,
        }

    def _timeline_state(self):
        return self.get_params()

    def _restore_timeline_state(self, state) -> None:
        if not isinstance(state, dict):
            return
        self.set_params(
            radius=state.get("radius"),
            intensity=state.get("intensity"),
            sample_count=state.get("sample_count"),
            half_resolution=state.get("half_resolution"),
            denoise_steps=state.get("denoise_steps"),
        )
        if "ao_intensity" in state and hasattr(self, "set_ao_intensity"):
            if state["ao_intensity"] is not None:
                self.set_ao_intensity(state["ao_intensity"])

    def apply(self, camera, source_texture, output_texture) -> None:
        raise TypeError(
            f"{type(self).__name__} is evaluated by the Rust renderer; direct apply() calls are not supported"
        )


class SSGI(_ScreenSpaceGIEffect):
    """Screen-space global illumination: indirect color bleed and contact AO.

    Reads the scene color and depth after the main pass, traces half-resolution
    rays in screen space, denoises the result with a depth-aware blur, and adds
    it to PBR surfaces before bloom. Only PBR surfaces receive the light; other
    geometry still blocks rays through its depth.
    """

    def __init__(
        self,
        radius: float = 0.75,
        intensity: float = 1.0,
        sample_count: int = 8,
        half_resolution: bool = True,
        denoise_steps: int = 2,
        ao_intensity: float = 0.65,
    ):
        self.ao_intensity = max(0.0, min(1.0, float(ao_intensity)))
        super().__init__(
            radius=radius,
            intensity=intensity,
            sample_count=sample_count,
            half_resolution=half_resolution,
            denoise_steps=denoise_steps,
        )

    def set_ao_intensity(self, ao_intensity: float):
        self.ao_intensity = max(0.0, min(1.0, float(ao_intensity)))
        return self

    def set_params(self, **kwargs):
        super().set_params(**kwargs)
        if kwargs.get("ao_intensity") is not None:
            self.set_ao_intensity(kwargs["ao_intensity"])
        return self

    def get_params(self) -> dict[str, float | int | bool]:
        return {**super().get_params(), "ao_intensity": self.ao_intensity}


class SSAO(_ScreenSpaceGIEffect):
    """Screen-space ambient occlusion sharing the SSGI depth and normal path."""

    def __init__(
        self,
        radius: float = 0.75,
        intensity: float = 0.8,
        sample_count: int = 8,
        half_resolution: bool = True,
        denoise_steps: int = 1,
    ):
        super().__init__(
            radius=radius,
            intensity=intensity,
            sample_count=sample_count,
            half_resolution=half_resolution,
            denoise_steps=denoise_steps,
        )


class RTDenoise(PostProcessingEffect):
    """Settings for the automatic denoiser on ray-traced PBR frames.

    Ray-traced frames run this filter before all other post-processing. Add
    one ``RTDenoise`` to a camera to tune it or set ``enabled=False`` to turn
    the automatic pass off. Non-ray-traced frames ignore the effect.
    ``strength`` (0-1) blends the filtered result with the source.

    ``method`` picks the filter. ``"bilateral"`` (the default) smooths every
    pixel equally. ``"atrous"`` smooths each pixel only as much as its
    ray samples disagree, over a wider area, and keeps the texture under shadows.

    Settings of ``"atrous"``: ``levels`` (1-5) sets the reach, which doubles
    with each level; ``noise_sigma`` is how many noise deviations of color
    difference still count as noise, so higher is smoother; ``firefly_clamp``
    removes single bright specks first.

    Settings of ``"bilateral"``: ``passes`` (1-4) chains bilateral iterations over the image; more passes
    smooth more noise at a higher cost. ``radius`` (1-4) is the kernel radius
    in pixels per pass, ``spatial_sigma`` and ``color_sigma`` control how
    quickly the weight falls with distance and color difference, and
    ``color_floor`` (0-1) is the minimum color weight (0 keeps texture edges
    sharp).
    """

    METHODS = ("bilateral", "atrous")

    def __init__(
        self,
        passes: int = 1,
        radius: int = 2,
        color_sigma: float = 0.15,
        spatial_sigma: float = 1.3,
        color_floor: float = 0.0,
        strength: float = 1.0,
        enabled: bool = True,
        method: str = "bilateral",
        levels: int = 2,
        noise_sigma: float = 3.0,
        firefly_clamp: bool = True,
    ):
        self.enabled = bool(enabled)
        self.method = "bilateral"
        self.levels = 2
        self.noise_sigma = 3.0
        self.firefly_clamp = True
        self.strength = 1.0
        self.passes = 1
        self.radius = 2
        self.color_sigma = 0.15
        self.spatial_sigma = 1.3
        self.color_floor = 0.0
        self.set_params(
            strength=strength,
            passes=passes,
            radius=radius,
            color_sigma=color_sigma,
            spatial_sigma=spatial_sigma,
            color_floor=color_floor,
            method=method,
            levels=levels,
            noise_sigma=noise_sigma,
            firefly_clamp=firefly_clamp,
        )

    @staticmethod
    def _finite(name: str, value) -> float:
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"RTDenoise {name} must be finite")
        return number

    def set_enabled(self, enabled: bool) -> RTDenoise:
        self.enabled = bool(enabled)
        return self

    def set_strength(self, strength: float) -> RTDenoise:
        self.strength = float(np.clip(self._finite("strength", strength), 0.0, 1.0))
        return self

    def set_passes(self, passes: int) -> RTDenoise:
        value = self._finite("passes", passes)
        self.passes = int(np.clip(round(value), 1, 4))
        return self

    def set_radius(self, radius: int) -> RTDenoise:
        value = self._finite("radius", radius)
        self.radius = int(np.clip(round(value), 1, 4))
        return self

    def set_color_sigma(self, color_sigma: float) -> RTDenoise:
        value = self._finite("color_sigma", color_sigma)
        self.color_sigma = float(np.clip(value, 0.005, 2.0))
        return self

    def set_spatial_sigma(self, spatial_sigma: float) -> RTDenoise:
        value = self._finite("spatial_sigma", spatial_sigma)
        self.spatial_sigma = float(np.clip(value, 0.25, 8.0))
        return self

    def set_color_floor(self, color_floor: float) -> RTDenoise:
        value = self._finite("color_floor", color_floor)
        self.color_floor = float(np.clip(value, 0.0, 1.0))
        return self

    def set_method(self, method: str) -> RTDenoise:
        if method not in self.METHODS:
            raise ValueError(
                f"RTDenoise method must be one of {self.METHODS}, got {method!r}"
            )
        self.method = method
        return self

    def set_levels(self, levels: int) -> RTDenoise:
        value = self._finite("levels", levels)
        self.levels = int(np.clip(round(value), 1, 5))
        return self

    def set_noise_sigma(self, noise_sigma: float) -> RTDenoise:
        value = self._finite("noise_sigma", noise_sigma)
        self.noise_sigma = float(np.clip(value, 0.0, 16.0))
        return self

    def set_firefly_clamp(self, firefly_clamp: bool) -> RTDenoise:
        self.firefly_clamp = bool(firefly_clamp)
        return self

    def set_params(self, **kwargs) -> RTDenoise:
        """Update any of the denoiser settings without touching the others."""
        if kwargs.get("enabled") is not None:
            self.set_enabled(kwargs["enabled"])
        if kwargs.get("strength") is not None:
            self.set_strength(kwargs["strength"])
        if kwargs.get("passes") is not None:
            self.set_passes(kwargs["passes"])
        if kwargs.get("radius") is not None:
            self.set_radius(kwargs["radius"])
        if kwargs.get("color_sigma") is not None:
            self.set_color_sigma(kwargs["color_sigma"])
        if kwargs.get("spatial_sigma") is not None:
            self.set_spatial_sigma(kwargs["spatial_sigma"])
        if kwargs.get("color_floor") is not None:
            self.set_color_floor(kwargs["color_floor"])
        if kwargs.get("method") is not None:
            self.set_method(kwargs["method"])
        if kwargs.get("levels") is not None:
            self.set_levels(kwargs["levels"])
        if kwargs.get("noise_sigma") is not None:
            self.set_noise_sigma(kwargs["noise_sigma"])
        if kwargs.get("firefly_clamp") is not None:
            self.set_firefly_clamp(kwargs["firefly_clamp"])
        return self

    def get_params(self) -> dict[str, float | int | bool | str]:
        return {
            "enabled": self.enabled,
            "strength": self.strength,
            "passes": self.passes,
            "radius": self.radius,
            "color_sigma": self.color_sigma,
            "spatial_sigma": self.spatial_sigma,
            "color_floor": self.color_floor,
            "method": self.method,
            "levels": self.levels,
            "noise_sigma": self.noise_sigma,
            "firefly_clamp": self.firefly_clamp,
        }

    def _timeline_state(self):
        return self.get_params()

    def _restore_timeline_state(self, state) -> None:
        if not isinstance(state, dict):
            return
        self.set_params(**state)

    def apply(self, camera, source_texture, output_texture) -> None:
        raise TypeError(
            "RTDenoise is evaluated by the Rust renderer; direct apply() calls "
            "are not supported"
        )


class Posterize(ShaderPostProcessingEffect):
    """Reduce each RGB channel to a fixed number of color levels per pixel."""

    _WGSL = """
    let steps = max(params.x, 1.0);
    color = vec4f(floor(color.rgb * steps + vec3f(0.5)) / steps, color.a);
    """

    def __init__(self, levels: int = 5):
        levels = self._validate_levels(levels)
        self.levels = levels
        super().__init__(self._WGSL, params=(levels - 1, 0.0, 0.0, 0.0))

    @staticmethod
    def _validate_levels(levels: int) -> int:
        levels = int(levels)
        if levels < 2:
            raise ValueError("Posterize levels must be at least 2")
        return levels

    def get_levels(self) -> int:
        return self.levels

    def set_levels(self, levels: int) -> Posterize:
        self.levels = self._validate_levels(levels)
        self.set_params((self.levels - 1, 0.0, 0.0, 0.0))
        return self

    def set_params(self, params) -> Posterize:
        values = np.asarray(params, dtype=np.float32)
        if values.shape != (4,):
            raise ValueError("Shader post-processing params must contain exactly four values")
        self.params = values.copy()
        self.levels = self._validate_levels(int(round(float(values[0]) + 1.0)))
        return self

    def _restore_timeline_state(self, state) -> None:
        if state is None:
            return
        self.set_params(state)
