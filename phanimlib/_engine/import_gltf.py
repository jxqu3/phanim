"""glTF/GLB import wrapper over the Rust parser."""

from __future__ import annotations


def _core():
    from phanimlib import _phanim

    return _phanim


def gltf_scene(path: str) -> dict:
    """Parse a glTF/GLB file into plain dicts and NumPy arrays."""
    return _core().import_gltf(str(path))


def clear_gltf_cache() -> None:
    core = _core()
    if hasattr(core, "import_clear_gltf_cache"):
        core.import_clear_gltf_cache()


def gltf_cache_size() -> int:
    core = _core()
    if hasattr(core, "import_gltf_cache_size"):
        return int(core.import_gltf_cache_size())
    return 0


__all__ = ["clear_gltf_cache", "gltf_cache_size", "gltf_scene"]
