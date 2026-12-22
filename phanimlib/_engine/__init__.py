"""Rust engine diagnostics.

The engine is implemented in Rust. There is no runtime Python fallback switch
anymore; ``engine_info()`` remains as a diagnostic helper used by tooling.
"""

from __future__ import annotations

from functools import lru_cache

from phanimlib import __version__

SUBSYSTEMS = (
    "field_lines",
    "implicit_surface",
    "import",
    "renderer",
    "timeline",
    "window",
)

# Retained for compatibility with diagnostics and older scripts.
VALID_ENGINES = ("auto", "python", "rust")

RUST_CAPABILITIES: dict[str, bool] = {name: True for name in SUBSYSTEMS}


@lru_cache(maxsize=None)
def _extension():
    try:
        from phanimlib import _phanim
    except ImportError:
        return None
    return _phanim


@lru_cache(maxsize=None)
def extension_available() -> bool:
    """Whether the compiled Rust extension module can be imported."""
    module = _extension()
    return module is not None and bool(module.backend_available())


@lru_cache(maxsize=None)
def core():
    """The compiled extension the core math wrappers call, or None."""
    return _extension() if extension_available() else None


def extension_version() -> str | None:
    """Version string of the compiled extension, or None when missing."""
    module = _extension()
    return None if module is None else module.engine_version()


def requested_engine() -> str:
    """The engine name for diagnostics; the engine is always Rust."""
    return "rust"


def capability_flags() -> dict[str, bool]:
    """Whether each subsystem's Rust implementation is available."""
    return dict(RUST_CAPABILITIES)


# Hardware capabilities learned when a renderer is created. Separate from
# RUST_CAPABILITIES because they depend on the machine's GPU.
_HARDWARE_CAPABILITIES: dict[str, bool] = {}


def set_hardware_capability(name: str, supported: bool) -> None:
    """Record what the current GPU adapter supports."""
    _HARDWARE_CAPABILITIES[str(name)] = bool(supported)


def hardware_capability(name: str) -> bool | None:
    """What the adapter supports, or None before a renderer has been made."""
    return _HARDWARE_CAPABILITIES.get(str(name))


def ray_tracing_status() -> str:
    """`available`, `unavailable`, or `unknown` before a renderer exists."""
    supported = hardware_capability("ray_tracing")
    if supported is None:
        return "unknown"
    return "available" if supported else "unavailable"


def resolve_engines(requested: str | None = None) -> dict[str, str]:
    """Resolve the active engine per subsystem."""
    available = extension_available()
    return {name: "rust" if available else "python" for name in SUBSYSTEMS}


def subsystem_engine(subsystem: str) -> str:
    """Active engine for one subsystem."""
    return resolve_engines().get(subsystem, "rust")


def core_enabled() -> bool:
    """Whether the Rust core math/bezier/color/layout wrappers are active."""
    return core() is not None


def engine_info() -> dict:
    """Describe the extension and the active engine for each subsystem."""
    return {
        "phanim_version": __version__,
        "requested": requested_engine(),
        "extension_available": extension_available(),
        "extension_version": extension_version(),
        "capabilities": capability_flags(),
        "hardware": dict(_HARDWARE_CAPABILITIES),
        "ray_tracing": ray_tracing_status(),
        "engines": resolve_engines(),
    }


__all__ = [
    "SUBSYSTEMS",
    "VALID_ENGINES",
    "RUST_CAPABILITIES",
    "capability_flags",
    "hardware_capability",
    "ray_tracing_status",
    "set_hardware_capability",
    "engine_info",
    "extension_available",
    "extension_version",
    "requested_engine",
    "resolve_engines",
    "subsystem_engine",
    "core_enabled",
]
