# Migration notes: phase 6 breaking changes

The move to the mandatory Rust engine removed the Python fallback and changed a
few public shapes. Keep this list in mind when porting older scene code.

- Mobject storage and tree links are engine-owned. `mob.data`/`mob.uniforms`
  are still NumPy structured arrays (with the same fields, views, resize,
  version and interpolation API), but their bytes live in Rust memory. Escaped
  field views keep their allocation alive; `copy()`/`copy.deepcopy()` produce
  independent arrays.
- `mob.submobjects` and `mob.parents` are list-compatible proxies, not exact
  `list` instances; use normal index/slice/list-style operations. `mob.family`
  is a computed property reflecting the Rust-owned family order rather than a
  mutable Python list cache; `get_family()` returns a normal list of mobjects.
  Internal renderer/preview handles are not public API.
- The compiled extension (`phanimlib._phanim`) is required; the pure-Python
  engine fallback is removed.
- Removed internal Python engine modules: `renderer/gpu.py`,
  `renderer/renderer.py`, `renderer/material.py`, `renderer/pipeline.py` and
  `renderer/shared_buffer.py`. `renderer/gpu` exports `Gpu`/`Renderer` are no
  longer available; `CustomQuad`-style mobjects still use drawing descriptors
  from `renderer/drawing.py` and texture sources from `renderer/texture.py`.
- `PHANIM_ENGINE` is ignored; `phanimlib._engine.engine_info()` is diagnostic
  only and reports Rust.
- Dependencies removed: `wgpu`, `rendercanvas`, `svgelements`, and the optional
  Python `typst` extra. Typst compilation is built into the extension.
- `FieldLines` tracing needs an affine coordinate system; the removed Python
  nonlinear integrator fallback no longer exists.
- `ImplicitSurface` uses only the Rust marching-cubes kernel; the Python
  reference table and `_marching_cubes` helper were removed.
- `SVGMobject`/`Typst` import uses only the Rust SVG/Typst importer.
