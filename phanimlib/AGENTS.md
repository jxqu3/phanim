# AGENTS.md

Package-wide Python invariants. Read before changing `phanimlib/window.py` or
the renderer lifecycle. Area-specific notes live in the nearest subdirectory.

- The window keeps one native renderer (`Window._native_renderer`) across
  scenes and reloads. Do not create a second one or call `new_generation()`
  twice before a frame.
- File image textures are versioned from mtime and size, never a constant
  (the renderer outlives reloads). Evicted `unique:` textures must be removed
  from `_textures_sent` so they upload again.
