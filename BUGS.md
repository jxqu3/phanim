# Bugs, bottlenecks and structure
This file is a log of the current unresolved bugs and errors present in the project.
These are divided in three types: 
**Correctness bugs**: those that affect funtionality. (logic errors, crashes, bad visuals...)
**Performance bottlenecks**: those that slow the project down (bad algorithms, wrong approaches...)
**Structure and design debt**: problems with how the code/project is structured,
  files that hold too much responsibility, bad decisions that worsen future code, etc.

## Bug structure
Every reported bug should contain this structure:
### L-XX (L is a letter and XX is a number): (bug title)
The letter gives the type: **B** for correctness bugs, **P** for performance bottlenecks and **S** for structure and design debt. Other letters should not be used and are kept only for historical purposes.
**File(s):** `relative/path/of/the/file/or/files/from/the/project/root`
**Problem:** An explaination of what the problem is
**Cause:** The cause of the problem
**Fix:** A proposed fix. More than one fix can be proposed if considered relevant, but add a recommendation and a reasoning on why it's the recommended fix.
**Size:** How hard to implement or otherwise complex is the fix.
S: Small (a few lines), M: Medium (some restructuring is needed), L: Large (a big refactoring or change is necessary), XL: Extra Large (fixing it requires a big restructuring of an entire core system)
**Severity:** How much the problem affects the user experience/How prioritary is a fix
**Notes:** Other useful information (ej: the bug was found during Phase X of plan Y)

When a bug is fixed, it must be removed from this file and added to `archive/OLD_BUGS.md`.

---

## Suggested order

1. B-77 and B-78.
2. P-30 and the first step of P-27.
3. S-26.

---

## 1. Correctness bugs

Sorted by severity, then by ID.

### B-107: OBJ models cannot be drawn
**File(s):** `phanimlib/mobject/types/surface.py` (`TexturedGeometry`), `phanimlib/shaders/textured_surface.wgsl`
**Problem:** drawing any OBJ `ThreeDModel` raises ``WGSL parse error: no definition in scope for identifier: `DarkTexture` ``. `-s` with animations skipped does not show it for a model which is removed before a frame is drawn.
**Cause:** `TexturedGeometry` gives only `LightTexture`, while the shader always reads `DarkTexture` behind a runtime `num_textures` test, so the binding is never declared.
**Fix:** pass the light image as `DarkTexture` too, as `TexturedSurface` does with one image.
**Size:** S
**Severity:** 7/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-108: OBJ models cannot be copied
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__new__`)
**Problem:** `copy()` raises `TypeError: ThreeDModel.__new__() missing 1 required positional argument`, so `FadeIn`, `Transform`, `.animate` and others fail on an OBJ model.
**Cause:** `Mobject.__copy__` calls `cls.__new__(cls)`, but `__new__` requires `obj_file`.
**Fix:** give `obj_file` a default of `None` and skip the glTF dispatch for it.
**Size:** S
**Severity:** 7/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-109: An OBJ model without `texture.png` needs a file which is not shipped
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__init__`)
**Problem:** loading an OBJ with no `texture.png` beside it raises `OSError: White.png not Found`.
**Cause:** the fallback texture `White.png` is looked up in the user's `raster_images` folder and the package holds no copy.
**Fix:** ship a white pixel with the package, or build it in memory (recommended, no asset to keep).
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-110: An OBJ model without UVs crashes
**File(s):** `phanimlib/mobject/types/surface.py` (`TexturedGeometry.init_points`)
**Problem:** `AttributeError: 'ColorVisuals' object has no attribute 'uv'` for a mesh with no `vt` lines.
**Cause:** trimesh gives `ColorVisuals` for such a mesh, and `visual.uv` is read unchecked.
**Fix:** use zeros when there are no UVs.
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-111: `AnimatedStreamLines` cannot be used
**File(s):** `phanimlib/mobject/vector_field.py` (`AnimatedStreamLines.update`)
**Problem:** the first `play` or `wait` with one raises `TypeError: update() got an unexpected keyword argument 'frame_rate'`.
**Cause:** its `update` overrides `Mobject.update` with an old signature, and `Scene.update_mobjects` passes `frame_rate`.
**Fix:** move the body to an updater added with `add_updater` (recommended), or accept the arguments of `Mobject.update`.
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-112: `StreamLines` does not take an array field
**File(s):** `phanimlib/mobject/vector_field.py` (`StreamLines.draw_lines`, `init_style`)
**Problem:** a function written for arrays of points, as the type hint says and `VectorField` takes, raises `IndexError`.
**Cause:** `solve_ivp` passes one point as a 1D array, and `init_style` passes the tuple from `p2c`.
**Fix:** call the function with a `(1, dim)` array and take the first row, or solve all lines at once.
**Size:** S
**Severity:** 5/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-77: An open glass pane is rendered as an endless block of glass
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_lighting_ex`, `pbr_rt_trace_transmitted`)
**Problem:** behind a single open pane, what is seen is displaced, and absorption runs to the next hit, or over the full 1000 units on a miss.
**Cause:** a secondary hit on an open surface is a thin interface, but the primary surface always refracts and pushes its IOR and absorption as a medium. An open pane has no back face, so the ray never leaves.
**Fix:** give the primary draw the `closed` flag already computed for `RtInstanceMaterial.flags.y`, and use the thin-interface branch when it is open.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced. A stripe behind a tilted pane moved from x=313-326 to 342-352. With nothing behind it, `absorption=0.05` takes a pane from 62 to 17 (black), while a sphere goes from 67 to 64. `USAGE/ray-tracing.md` cites this ID. Contradicts B-98, which describes a single `Square3D` pane as one thin interface.

### B-78: `camera.key_light.set_position(...)` is ignored by default
**File(s):** `phanimlib/camera/camera.py` (`refresh_uniforms`)
**Problem:** moving the key light changes nothing. Its color and intensity do apply, so only the position is dropped, silently.
**Cause:** while `_use_legacy_key_position` is true (the default until `set_lighting(key=...)`), the position comes from `light_source`.
**Fix:** make `light_source` and `key_light` share one position
**Size:** S
**Severity:** 5/10
**Notes:** reproduced: moving the key light changes no pixel.

### B-90: An integrated AMD GPU loses its device with SSGI and ray tracing
**File(s):** unknown; seen through `phanimlib/renderer/postprocess.py` (`SSGI`) and ray-traced scenes
**Problem:** Vulkan reports the device as lost, and every later call fails with "buffer map failed".
**Cause:** unknown. Neither Windows nor wgpu gives a reason.
**Fix:** try a newer driver and the DX12 backend first. SSGI goes away with the plan in `PLANS/RASTER_UPGRADE.md`.
**Size:** ?
**Severity:** 5/10
**Notes:** on "AMD Radeon(TM) Graphics" (driver 24.10.38), `PHANIM_GPU_ADAPTER=amd`: `bench_raster_pbr.py` with SSGI and SSAO fails in most runs, and the ray tracing tests fail after a while. Frames without either were never affected. Not seen on the RTX 4060.

### B-105: An arc does not reach a target which lies along its axis
**File(s):** `crates/phanim-core/src/geometry.rs` (`ArcPath::point`)
**Problem:** an animation with `path_arc` whose points also move along the axis of the arc ends before its target, and stays there.
**Cause:** the part of the way along the axis is treated like the part across it, and is multiplied by `1 - cos(angle)` instead of the progress.
**Fix:** blend the part along the axis in a straight line, which makes the path a helix.
**Size:** S
**Severity:** 5/10
**Notes:** found in phase I of `PLANS/THE_GREAT_OPTIMIZATION.md`; the Python version it replaced did the same. `mob.animate(path_arc=1.0).shift(OUT)` moves by 0.23 instead of 1.

### B-88: Flat glass faces show their triangle edges
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_trace_path`)
**Problem:** a thin dark or colored dotted line crosses the glass, where a refracted path lands on the shared diagonal of two coplanar triangles.
**Cause:** not traced. A ray that hits the second triangle of the same face just after the first is the likely one.
**Fix:** find the cause first. If it is the double hit, step past the face or ignore a second crossing at the same distance.
**Size:** S to M
**Severity:** 4/10
**Notes:** reproduced in the last frame of `RayTracingShowcase` at 1080p, on the `TriangularPrism`; `OpticsShowcase` shows none.

### B-113: `Checkmark` and `Exmark` fail to compile
**File(s):** `phanimlib/mobject/svg/drawings.py`, `phanimlib/tex_templates.yml`
**Problem:** both raise `LatexError: Undefined control sequence` at `\ding`.
**Cause:** `\ding` comes from the `pifont` package, which the configured `neon` template does not load.
**Fix:** give the two classes `additional_preamble` with `\usepackage{pifont}`, or draw them as paths.
**Size:** S
**Severity:** 4/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-114: `Lightbulb`, `VideoIcon` and `VectorizedEarth` have no SVG file
**File(s):** `phanimlib/mobject/svg/drawings.py`
**Problem:** constructing one raises `OSError: ... not Found`.
**Cause:** they name SVG files which the package does not hold.
**Fix:** ship the three drawings, or remove the classes (recommended unless they are wanted).
**Size:** S
**Severity:** 4/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-82: Storage buffer sizes are not checked against device limits
**File(s):** `crates/phanim-render/src/shared_buffer.rs`, `crates/phanim-render/src/acceleration.rs`, `crates/phanim-render/src/renderer.rs`
**Problem:** too large a mesh ends in a wgpu validation panic, not a clear message.
**Cause:** devices without ray queries are created with default limits (128 MB per storage binding), and nothing compares shared data windows or the RT hit-vertex buffer (80 bytes per vertex) with the real limit. The RT memory budget does not count the hit vertices.
**Fix:** check `max_storage_buffer_binding_size` when claiming and return an error naming the mobject; count hit vertices in the RT budget.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-83: Ray and AO offsets are fixed world distances
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl`, `phanimlib/shaders/inserts/pbr.wgsl` (`PBR_SHADOW_NORMAL_OFFSET`)
**Problem:** in a small subzone, contact shadows detach and AO reaches everything; in a very large scene both are too small.
**Cause:** the normal offset of shadow rays (0.02), ray step (0.004) and AO radius (1.5) do not follow scene scale.
**Fix:** scale them by the frame scale or distance to the camera, and expose the AO radius.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run. Phase III of `PLANS/RASTER_UPGRADE.md` settled the raster shadow half; what is left concerns the ray-traced offsets.

### B-84: Edited post-processing shaders are not hot reloaded
**File(s):** `crates/phanim-render/src/renderer.rs` (`new_generation`), `crates/phanim-render/src/postprocess.rs`
**Problem:** edits to `postprocess/*.wgsl` need a restart while material shaders reload. `custom_pipelines` also keeps every variant of a custom effect edited during a session.
**Cause:** `PostProcessCache` reads its WGSL once, in `with_device`. The window keeps one renderer across reloads and `new_generation` does not touch this cache.
**Fix:** rebuild built-in passes when their source changed, and evict unused custom ones.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-86: `ImageMobject` keeps its image file open
**File(s):** `phanimlib/mobject/types/image_mobject.py` (`init_texture`)
**Problem:** on Windows the file cannot be deleted or replaced while the mobject lives, which blocks programs that save by replacing the file.
**Cause:** `Image.open` is lazy and the handle is kept on `self.image` until something reads a pixel.
**Fix:** call `self.image.load()` (recommended, the smaller change), or keep only the size and open the file in `point_to_rgb`.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced: deleting the file raises `PermissionError` (WinError 32).

### B-87: SVG `opacity` is ignored
**File(s):** `crates/phanim-import/src/svg.rs` (style parsing)
**Problem:** faded parts of an SVG import fully opaque.
**Cause:** only `fill-opacity` and `stroke-opacity` are read. A plain `opacity` attribute, on a shape or a group, has no effect.
**Fix:** multiply `opacity` into both values, and through nested groups.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced: shapes in `<g opacity="0.5">` import with fill opacity 1.

### B-89: Some glowing surfaces light nothing
**File(s):** `crates/phanim-render/src/emitters.rs`
**Problem:** some surfaces keep looking emissive but light nothing around them.
**Cause:** the emitter table leaves out glTF surfaces with an emissive texture (their factor alone would make the whole mesh a lamp), the glow `Star` computes in its shader (its `pbr_emission` does count), surfaces outside a ray-traced `PBRGroup`, those skipped by the ray tracing budget, and all but the 64 strongest emitters.
**Fix:** weigh the triangles of a textured emitter by the mean of the texture over them, and read the texture at the sampled point.
**Size:** M
**Severity:** 3/10
**Notes:** the proposed fix covers textured glTF emitters only.

### B-93: glTF `alphaMode: BLEND` is drawn opaque
**File(s):** `phanimlib/mobject/types/three_d_model.py`, `crates/phanim-render/src/renderer.rs`
**Problem:** BLEND materials are drawn opaque, with a warning, and BLEND draw-order sorting is not applied to glTF surfaces.
**Cause:** sorted transparency for glTF surfaces is deferred.
**Fix:** route BLEND materials through the sorted transparent path once it exists.
**Size:** M
**Severity:** 3/10
**Notes:** phase VI of `PLANS/RASTER_UPGRADE.md` settles this.

### B-96: Changes to a glTF model's external files are not picked up
**File(s):** `crates/phanim-import/src/gltf.rs`
**Problem:** a change to only an external `.bin` file keeps showing the old geometry until the main file is saved again or phanim restarts.
**Cause:** the parsed-file cache is keyed by the `.gltf`/`.glb` file's path, size and modification time, and nothing clears it on hot reload.
**Fix:** include the external files in the key (recommended, as unchanged models stay cached), or call `clear_gltf_cache()` on reload.
**Size:** S
**Severity:** 3/10
**Notes:** was a bullet under the phase 4 glTF limitations.

### B-97: Several glTF features are unsupported
**File(s):** `crates/phanim-import/src/gltf.rs`
**Problem:** animation, skinning, morph targets, Draco/KTX2 compression and non-triangle primitive modes are unsupported. Non-triangle primitives are skipped with a warning.
**Cause:** not implemented.
**Fix:** add each when a model needs it; they are independent of each other.
**Size:** XL
**Severity:** 3/10
**Notes:** was a bullet under the phase 4 glTF limitations.

### B-98: Ray-traced refraction is a bounded approximation
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl`
**Problem:** an open surface (a single `Square3D` pane) hit by a secondary ray is one thin interface with no thickness; spectral dispersion, gratings and thin films are evaluated on the primary surface only; a path stops at 8 interfaces / 3 reflection bounces (4 / 1 in live preview).
**Cause:** bounds chosen to limit the cost of a path.
**Fix:** none planned. Raise the bounds or evaluate the effects on secondary hits if a scene needs it.
**Size:** L
**Severity:** 3/10
**Notes:** was part of the pre-Phase 8 rendering limitations. The directly viewed pane is B-77.

### B-99: Vertex-displaced surfaces are ray traced and sorted undisplaced
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl`, `crates/phanim-render/src/acceleration.rs`
**Problem:** a surface displaced by ShaderStyle vertex-stage code (surface and textured-surface fill) takes part in ray tracing, ray-traced shadows included, and depth sorting with its undisplaced shape.
**Cause:** vertices are displaced only on the GPU, while CPU-built RT geometry and `SurfaceOrder` sorting read the raw record positions.
**Fix:** read the displaced positions back from a GPU pass, or apply the same displacement on the CPU. The first is recommended, as arbitrary WGSL cannot be repeated on the CPU.
**Size:** L
**Severity:** 3/10
**Notes:** was part of the pre-Phase 8 rendering limitations. Phase III of `PLANS/RASTER_UPGRADE.md` removed the raster shadow case.

### B-100: Low ray tracing sample counts look noisy
**File(s):** `phanimlib/shaders/postprocess/`, `phanimlib/renderer/postprocess.py` (`RTDenoise`)
**Problem:** very low RT sample counts can still look noisy. In a frame mixing RT and raster PBR groups, the denoise pass also filters the raster PBR pixels.
**Cause:** the denoiser is spatial only (a deterministic variance-guided à-trous filter over PBR pixels), with no temporal history except in live previews (`Camera.temporal_history`). The PBR stencil mask does not tell RT pixels from raster ones.
**Fix:** none planned. As a workaround, raise `rt_shadow_samples`, `rt_ao_samples` or `rt_reflection_samples`, or tune `RTDenoise`.
**Size:** L
**Severity:** 3/10
**Notes:** was part of the pre-Phase 8 rendering limitations. Non-PBR pixels are left untouched.

### B-106: Speckles on the floor where a moving emissive ball nearly touches it
**File(s):** probably `phanimlib/shaders/inserts/pbr_rt.wgsl` (the light of the emitters) or the `RTDenoise` pass
**Problem:** a noisy patch of dark and bright pixels appears on the floor right beside a glowing ball that rests on it and moves or is stretched.
**Cause:** not traced.
**Fix:** render the frame without `RTDenoise` first, to tell the sampling of the emitter from the filter.
**Size:** ?
**Severity:** 3/10
**Notes:** found at gate III of `PLANS/THE_GREAT_OPTIMIZATION.md`, and just as visible in commit 05653353, so older than the matrices. Seen in `EmissiveLightsShowcase` at `-l` with the blue ball stretched by 1.8 along z over 2 seconds.

### B-115: `FunctionGraph` and `ParametricCurve` need a step in their range
**File(s):** `phanimlib/mobject/functions.py` (`ParametricCurve.init_points`)
**Problem:** `x_range=(-4, 4)` raises `ValueError: not enough values to unpack`, while `Axes` takes two values.
**Cause:** the range is unpacked into three values.
**Fix:** use a default step when two are given.
**Size:** S
**Severity:** 2/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.

### B-85: Growing a shared buffer can lose data past the bytes in use
**File(s):** `crates/phanim-render/src/shared_buffer.rs` (`grow_to`)
**Problem:** an unchanged later draw at an unchanged offset could read zeros after the buffer grows.
**Cause:** the new GPU buffer is empty, but only `[0, used)` is marked dirty, where `used` covers the claims made so far in this frame.
**Fix:** mark the whole copied length dirty.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code; no scene was found that triggers it. It needs growth with later offsets unmoved, so it should be very rare.

### B-91: A glTF cargo test fails now and then
**File(s):** `crates/phanim-import/src/gltf.rs` (`loads_a_glb_with_hierarchy_material_and_image`)
**Problem:** the test fails intermittently.
**Cause:** it compares the size of the parsed-file cache, which other tests fill at the same time.
**Fix:** check only the entry of the test's own file (recommended, keeps the tests parallel), or run the cache tests one after another.
**Size:** S
**Severity:** 2/10
**Notes:** seen in 2 of about 9 runs of `cargo test --workspace`.

### B-92: One sampler is shared by all textures of a glTF draw
**File(s):** `phanimlib/mobject/types/three_d_model.py` (`_material_texture_wrap`), `crates/phanim-import/src/gltf.rs`
**Problem:** a material whose texture slots use different wrap modes cannot match every slot: the first used texture's wrap applies and a warning is logged. glTF sampler magFilter/minFilter are ignored in favor of the mobject's `texture_filter`.
**Cause:** each draw has one sampler.
**Fix:** add per-texture sampler bindings if models with mixed samplers need exact handling.
**Size:** M
**Severity:** 2/10
**Notes:** was a bullet under the phase 4 glTF limitations.

### B-94: glTF texture slots share one UV set
**File(s):** `crates/phanim-import/src/gltf.rs`
**Problem:** a material mixing distinct `texCoord` sets logs a warning and uses the first set.
**Cause:** each primitive samples one UV set for all texture slots. The importer reads the set the material's slots use.
**Fix:** store a second UV set and select it per slot.
**Size:** M
**Severity:** 2/10
**Notes:** was a bullet under the phase 4 glTF limitations.

### B-95: glTF `TANGENT` accessors are ignored
**File(s):** `crates/phanim-import/src/gltf.rs`
**Problem:** mirrored or degenerate UVs may not normal-map as authored.
**Cause:** normal mapping always derives its tangent frame from screen-space derivatives.
**Fix:** read tangents and store them when such UVs need the authored frame.
**Size:** M
**Severity:** 2/10
**Notes:** was a bullet under the phase 4 glTF limitations.

### B-101: Wave-optics patterns are limited
**File(s):** `phanimlib/mobject/wave_optics.py` (`SlitPattern`, `AiryPattern`, `WaveSources`)
**Problem:** there are no white-light fringes, `SlitPattern` and `AiryPattern` have no Fresnel near field, and `WaveSources` has no slit barriers.
**Cause:** each pattern uses one wavelength, and the slit and Airy patterns are far-field only.
**Fix:** none planned; extend a pattern when a scene needs it.
**Size:** M
**Severity:** 2/10
**Notes:** was part of the pre-Phase 8 rendering limitations.

---

## 2. Performance bottlenecks

Sorted by severity, then by ID. Timings marked "measured" were run headless on the development GPU; they are medians at 640x360 and show relative cost, not a target.

### P-27: Every mobject is inspected in Python on every frame, even a static one
**File(s):** `phanimlib/renderer/rust_backend.py` (`draw`, `_ray_tracing_for`)
**Problem:** frame time grows with the number of mobjects, even when nothing changes.
**Cause:** the draw list is cached, but each frame still checks material, versions, `_pbr_eligible` and the nearest PBR group for every mobject, and builds a 15-element tuple. The PBR group walk goes through the parent proxies even if the scene has no `PBRGroup`.
**Fix:** first cache the ray-tracing and PBR results by tree revision plus a PBR revision, and skip the walk when no `PBRGroup` exists (S). Then send only changed draws and let Rust keep the rest (M).
**Size:** M
**Severity:** 5/10
**Notes:** measured: 1,000 static squares take 6.9 ms, 2.6 ms of it in Rust. In a profile, `_ray_tracing_for` was about 40% of the frame (profiling inflates small calls). The second step needs S-28.

### P-34: A recorded timeline takes too much memory
**File(s):** `phanimlib/_engine/frames.py`, `crates/phanim-core/` (`timeline`)
**Problem:** a long scene with moving surfaces does not fit in memory, and a reload holds two timelines at once.
**Cause:** moving surfaces give new points for every frame.
**Fix:** compress blobs past a budget, then spill to disk.
**Size:** L
**Severity:** 5/10
**Notes:** planned as phase VIII of `PLANS/TIMELINE_RASTER_UPGRADE.md`. Animations are recorded as recipes since phase I of `PLANS/THE_GREAT_OPTIMIZATION.md`, which takes `PBRGallery` from 882 to 8 MB. Since phase II, surfaces which only move record a matrix. Meshes which change their shape without a blend are still stored in full.

### P-30: Two small changes upload everything between them
**File(s):** `crates/phanim-render/src/shared_buffer.rs`
**Problem:** unchanged data lying between two small changes is uploaded again.
**Cause:** a buffer has a single min/max dirty range.
**Fix:** keep a short sorted list of ranges and merge only nearby ones.
**Size:** S
**Severity:** 4/10
**Notes:** measured: two small moving spheres cost 0.3 ms per frame when adjacent, and 1.6 ms with a static 700x700 surface between them.

### P-36: The cones of raster shadows are fitted again on every frame
**File(s):** `phanimlib/renderer/lighting.py` (`_fitted_shadow_cone`, `_light_axes`)
**Problem:** raster shadows cost several ms of CPU time per frame, even when nothing moves.
**Cause:** up to 16 cones are tried for each of the three lights, with `np.cross` on single vectors, which is slow. The result is not kept, although it only depends on the light and the corners of the casters.
**Fix:** keep the last result per light, by its position, target, angle and the corners (S, recommended). Writing the cross products out would also help scenes that do move.
**Size:** S
**Severity:** 4/10
**Notes:** found in phase 0 of `PLANS/THE_GREAT_OPTIMIZATION.md`. `capture()` of a still helmet at 1080p takes 6 to 10 ms with shadows and 1.4 to 2 ms without. In a profile this function was 3/4 of the frame (profiling inflates small calls).

### P-31: Surfaces over the RT budget are expanded and discarded every frame
**File(s):** `crates/phanim-render/src/acceleration.rs` (`prepare`)
**Problem:** a surface slightly over budget is fully expanded and rejected on every frame.
**Cause:** the cheap check counts triangles only, while the exact one adds vertex and index bytes. A surface between the two is rejected and not remembered.
**Fix:** estimate vertices and indices in the first check, or cache the rejection by data version.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### P-32: Changed vertex data is copied up to four times on its way to the GPU
**File(s):** `crates/phanim-python/src/renderer.rs`, `crates/phanim-render/src/renderer.rs`, `crates/phanim-render/src/shared_buffer.rs`
**Problem:** changed data is copied more often than needed.
**Cause:** it goes from the store to a new `Vec`, to `DrawState.data`, to `SharedBuffer.blocks`, then into wgpu's staging memory.
**Fix:** move the parsed `Vec` into `DrawState` (S); later write from the store straight into the shared block (M).
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### P-33: Rendering, readback and present hold the GIL
**File(s):** `crates/phanim-python/src/renderer.rs`, `crates/phanim-python/src/window.rs`, `crates/phanim-python/src/bridge.rs` (`catch_string`)
**Problem:** audio, file watching and video writing threads stop while the GPU or the window thread is waited for.
**Cause:** these calls do not detach.
**Fix:** use the existing `detach_core` for readback and present, where no Python object is touched.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

---

## 3. Structure and design debt

Sorted by severity, then by ID.

### S-26: `render_frame` is one very long function
**File(s):** `crates/phanim-render/src/renderer.rs` (`render_frame`)
**Problem:** it handles targets, effects, draw state, grouping, uploads, bind groups, acceleration structures, bundling and every pass. Correctness depends on the order in which `stale`, `regroup`, `invalidated` and `any_invalidated` are set and read. The `is_fixed_in_frame` read appears three times, and in a multi-member run `moved = offset != leader.data_offset` is always false, because the member loop has already written the leader's offset.
**Cause:** every stage of a frame was added to the same function.
**Fix:** split it into stages (sync draws, group, upload, bind, select bundle, record) which return explicit change flags.
**Size:** L
**Severity:** 6/10
**Notes:** it was 924 lines at the time of the audit. The fixed B-73 and B-74 both came from the flag ordering.

### D-04: SSGI v1 uses lit color as its albedo proxy and only sees the frame
**File(s):** `crates/phanim-render/src/postprocess.rs`, `phanimlib/shaders/postprocess/ssgi_*.wgsl`
**Problem:** very bright or dark materials can be over- or under-lit, and there are no off-screen light sources or reflections.
**Cause:** the screen-space GI tier has no G-buffer, so indirect light is multiplied by normalized lit color rather than true albedo, and rays only hit visible on-screen surfaces.
**Fix:** replace SSGI as planned in `PLANS/RASTER_UPGRADE.md` (recommended): shaders multiply indirect light by their true albedo, without a G-buffer. The alternative is a G-buffer across every pipeline, which custom shader styles would have to support.
**Size:** L
**Severity:** 4/10
**Notes:** the documented approximation for the non-RT tier, not a regression: GI is off by default.

### S-28: Draws and effects cross the FFI as long positional tuples
**File(s):** `phanimlib/renderer/rust_backend.py`, `crates/phanim-python/src/renderer.rs`
**Problem:** a draw has 15 positions, effects depend on position, and `_material_by_uid` holds seven values while its annotation lists six. Its validity check is written twice (`draw` and `_material_for`).
**Cause:** plain tuples are used as records.
**Fix:** a small `#[pyclass]` draw record and named effect structs, and one validity check.
**Size:** M
**Severity:** 4/10
**Notes:** also enables the second step of P-27.

### S-29: The frame uniform layout is kept by hand in four places
**File(s):** `phanimlib/camera/camera.py` (`FRAME_DTYPE`), `phanimlib/shaders/inserts/frame_uniforms.wgsl`, the `FramePrefix` copies in the GI and denoise shaders, `crates/phanim-render/src/renderer.rs` (`camera_position`, `FRAME_UNIFORM_SIZE`)
**Problem:** two swapped fields of equal size pass unnoticed.
**Cause:** only the total size is checked. Rust reads the camera position from a hardcoded offset.
**Fix:** generate the WGSL and the offsets from `FRAME_DTYPE`, as mobject uniforms already do.
**Size:** M
**Severity:** 4/10
**Notes:** breaks the "one owner per shared constant" rule in `AGENTS.md`.

### S-31: Calls to the window thread wait forever
**File(s):** `crates/phanim-window/src/host.rs` (`present_rgba`, `present_texture`, `render_device`)
**Problem:** if the window thread stalls, Python stalls with it, Ctrl+C does not work and nothing is logged.
**Cause:** each call blocks on `recv()` without a timeout while holding the GIL.
**Fix:** `recv_timeout` with a logged warning naming the command, and release the GIL while waiting (P-33).
**Size:** S
**Severity:** 4/10
**Notes:** might be related to B-102, but that is a guess.

### S-30: Full-screen vertex stage is duplicated across post-processing shaders
**File(s):** `phanimlib/shaders/postprocess/*.wgsl`
**Problem:** eleven post-processing shaders repeat the full-screen vertex stage.
**Cause:** there is no shared insert for it.
**Fix:** an `#INSERT` file for the vertex stage.
**Size:** S
**Severity:** 3/10
**Notes:** the shader count is from the time of the audit.

### S-32: Leftovers of the Python renderer in the frame path
**File(s):** `phanimlib/camera/camera.py` (`_FrameState` no-op methods, always-`None` texture attributes), `crates/phanim-render/src/targets.rs` (`_formats_are_plain`), `crates/phanim-render/src/pipeline.rs` (`_assert_size`)
**Problem:** they look live and make the real path harder to follow.
**Cause:** not removed after the Rust rewrite.
**Fix:** delete the private ones; deprecate the public attributes first.
**Size:** S
**Severity:** 2/10
**Notes:** found during the whole-codebase audit.

### S-33: Python fallbacks of the Rust math are kept beside it
**File(s):** `phanimlib/utils/space_ops.py`, `phanimlib/utils/bezier.py`, `phanimlib/utils/color.py`, `phanimlib/utils/iterables.py`, `phanimlib/_engine/geometry.py`, `phanimlib/_engine/layout.py`
**Problem:** most functions hold two implementations, and no test compares them any more.
**Cause:** left from the port to Rust. The extension is required, so the Python code only runs for inputs which the Rust branch turns down.
**Fix:** let Rust take or refuse those inputs (such as `out` arrays and other dtypes) and delete the Python branches (recommended: one behaviour, much less code). Else keep only the branches which real inputs reach, and test those.
**Size:** M
**Severity:** 3/10
**Notes:** found in the test review; deleting them was left out of the test cleanup plan.

### S-34: `go_to_zone` does not take `camera_direction`
**File(s):** `phanimlib/scene/scene.py` (`Scene.go_to_zone`)
**Problem:** `go_to_zone(name, camera_direction=...)` raises `TypeError`, while `add_slide` and `go_to_subzone` take both `camera_direction` and `direction`.
**Cause:** the alias was not added to this method.
**Fix:** accept `camera_direction` as the others do.
**Size:** S
**Severity:** 2/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
