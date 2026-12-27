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
4. B-116, B-117 and B-128, which decide whether SVG files from other programs work.

---

## 1. Correctness bugs

Sorted by severity, then by ID.

### B-109: An OBJ model without `texture.png` needs a file which is not shipped
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__init__`)
**Problem:** loading an OBJ with no `texture.png` beside it raises `OSError: White.png not Found`.
**Cause:** the fallback texture `White.png` is looked up in the user's `raster_images` folder and the package holds no copy.
**Fix:** ship a white pixel with the package, or build it in memory (recommended, no asset to keep).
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

### B-116: SVG paint which is not a hex or a common name is dropped
**File(s):** `crates/phanim-import/src/svg.rs` (`parse_color`, `named_color`)
**Problem:** `fill="tomato"`, `fill="rgb(255 0 0)"` and `fill="url(#gradient)"` give a shape without a fill, so it is invisible.
**Cause:** only some color names and forms are known, and an unknown one is taken for `none`.
**Fix:** know all CSS names and both `rgb()` forms, draw a gradient with its first stop, and log a warning for anything else instead of hiding the shape.
**Size:** S
**Severity:** 5/10
**Notes:** reproduced.

### B-117: SVG style sheets and `display="none"` are ignored
**File(s):** `crates/phanim-import/src/svg.rs` (`apply_local_style`)
**Problem:** shapes styled by a `<style>` block come out black, and hidden shapes are drawn. Illustrator exports use classes by default.
**Cause:** only attributes and the inline `style` are read.
**Fix:** read simple class, id and tag selectors from `<style>`, and skip nodes with `display: none`.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced.

### B-118: `set_color_by_rgb_func` and `set_color_by_rgba_func` fail on vectorized mobjects
**File(s):** `phanimlib/mobject/mobject.py` (`set_color_by_rgb_func`, `set_color_by_rgba_func`)
**Problem:** `ValueError: no field of name rgba` for any `VMobject` or `VGroup`.
**Cause:** both write a field `rgba`, while a `VMobject` keeps `stroke_rgba` and a fill in its uniforms.
**Fix:** override them in `VMobject` for the stroke, and give the fill the color at the center.
**Size:** S
**Severity:** 5/10
**Notes:** reproduced.

### B-119: Closure numbers of a lowered field are frozen
**File(s):** `phanimlib/_engine/expr.py` (`_Lowerer`)
**Problem:** a field reads `a` from outside; after `a = 5` the drawn field still uses the first value, without a warning.
**Cause:** a plain number found in a closure or in the globals is written into the program as a constant. Only trackers, dicts and such become bindings. The module docstring states it, `USAGE/` does not.
**Fix:** make names from outside bindings too (recommended, a binding costs one read per evaluation), or document that a `ValueTracker` is needed.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced.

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

### B-120: Triangle-list surfaces do not support the grid methods
**File(s):** `phanimlib/mobject/types/surface.py` (`SurfaceMesh`, `uv_to_point`, `get_unit_normals`)
**Problem:** `SurfaceMesh`, `uv_to_point` and `get_unit_normals` raise `cannot reshape array ... into shape (0,0,3)` for an `ImplicitSurface`, a `TriangularPrism`, or an imported model.
**Cause:** they reshape the points to the resolution, which is `(0, 0)` for these.
**Fix:** draw the triangle edges in `SurfaceMesh`, take normals from the triangles, and raise a clear error in `uv_to_point`.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced. `ShowCreation` had the same problem and now reveals triangles in their order.

### B-121: `play(..., lag_ratio=...)` and a group's own `rate_func` do nothing
**File(s):** `phanimlib/animation/composition.py` (`AnimationGroup`)
**Problem:** `AnimationGroup(..., rate_func=there_and_back)` plays as if linear, and `play(group, lag_ratio=0.5)` does not spread the animations.
**Cause:** `interpolate` never applies the group's rate function, and the timings are built once in `__init__`.
**Fix:** apply `rate_func` to alpha in `interpolate`, and build the timings again in `update_rate_info`. The default must stay linear, to keep existing scenes as they are.
**Size:** S
**Severity:** 4/10
**Notes:** the rate function was reproduced, the lag ratio was found by reading the code, not run.

### B-122: `Succession` gives every animation the same time
**File(s):** `phanimlib/animation/composition.py` (`Succession.interpolate`)
**Problem:** an animation of 3 s and one of 1 s get 2 s each.
**Cause:** the active one is chosen by `integer_interpolate` over their count, not by `anims_with_timings`.
**Fix:** find it by the timings which `build_animations_with_timings` has already worked out.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.

### B-123: `FadeTransform` overwrites the saved state of its mobject
**File(s):** `phanimlib/animation/fading.py` (`FadeTransform`)
**Problem:** `Restore` after a `FadeTransform` goes to the wrong state.
**Cause:** it calls `save_state()` on the user's mobject for its own use.
**Fix:** keep its copy in an attribute of the animation.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.

### B-124: A shared submobject leaves a stale bounding box
**File(s):** `phanimlib/mobject/mobject.py`, `phanimlib/_engine/storage.py`
**Problem:** when a mobject is in two groups and is moved through one, the other still gives its old center.
**Cause:** moving a family refreshes the boxes of its own members and ancestors, not the other parents of the members.
**Fix:** walk the parents of every changed member, and measure the cost for large groups first.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced.

### B-125: Copies of a `TimeVaryingVectorField` follow the original
**File(s):** `phanimlib/mobject/vector_field.py` (`TimeVaryingVectorField.__init__`)
**Problem:** a copy has its own clock, but draws the field at the time of the original.
**Cause:** `func` is a closure over the `self` of the original.
**Fix:** pass the time in when the field is evaluated, e.g. by overriding the one method which calls `func`.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.

### B-126: `BackgroundRectangle` ignores its color
**File(s):** `phanimlib/mobject/shape_matchers.py` (`BackgroundRectangle.set_style`)
**Problem:** `BackgroundRectangle(mob, color=RED)` is not red.
**Cause:** `set_style` always writes black, also for the style given to `__init__`.
**Fix:** write `self.fill_color` instead of black. Later calls would still leave the color alone, as intended.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.

### B-127: `Typst` and `Tex` do not keep a requested width or height
**File(s):** `phanimlib/mobject/svg/typst_mobject.py`, `phanimlib/mobject/svg/tex_mobject.py` (`__init__`)
**Problem:** `Typst("x", height=2)` has a height of 0.25 and `width=2` gives 0.0067. `Tex` does the same.
**Cause:** the size is set by `SVGMobject.__init__`, after which the font-size factor is applied.
**Fix:** skip the font scaling when a height or width is given, as `MarkupText` does, and work `font_size` out from the result.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced for `Typst`, read for `Tex`. `Text` is fixed.

### B-128: Compact SVG arc flags are not read
**File(s):** `crates/phanim-import/src/svg.rs` (path parsing)
**Problem:** a path with `a10 10 0 0110 10` disappears. SVGO writes arcs that way.
**Cause:** the flags are read as ordinary numbers, so `0110` is one number.
**Fix:** read a single `0` or `1` for the two flags of an arc.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.

### B-129: Typst packages cannot be imported
**File(s):** `crates/phanim-import/` (Typst world)
**Problem:** `#import "@preview/..."` fails with `file not found (searched at /typst.toml)`.
**Cause:** the world resolves only local files.
**Fix:** read packages from the Typst cache folder and download missing ones, or say in the error and in `USAGE/` that packages are not supported.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced.

### B-130: An exception in a field callback loses its traceback
**File(s):** `crates/phanim-python/src/field_lines.rs`, `implicit.rs`
**Problem:** an error in the user's function comes back as a `ValueError` with only its text, so the line is not known.
**Cause:** the Python error is turned into a string on its way through the Rust error type.
**Fix:** keep the `PyErr` and return it as it is.
**Size:** S
**Severity:** 4/10
**Notes:** found by reading the code, not run.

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

### B-131: Listeners are shared between a mobject and its copy
**File(s):** `phanimlib/mobject/mobject.py` (`copy`, `event_listners`)
**Problem:** adding a listener to a copy adds it to the list of the original too, and the listeners in a copy still call back with the original.
**Cause:** `copy()` copies the reference to the list, and an `EventListener` holds its mobject.
**Fix:** give the copy a list of its own with listeners for itself, or an empty one (recommended, since a copy is often short-lived).
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-132: The slide is not updated by scrubbing
**File(s):** `phanimlib/scene/timeline.py` (`_show_state`)
**Problem:** in slides mode, next and previous go from the last slide shown, not from the moment on screen after a scrub.
**Cause:** `current_slide` changes only in `show_slide`.
**Fix:** set it from `_slide_index_for_time` on a jump. Check it against `show_slide`, which seeks as well, and a slide's own start time.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-133: Moving a zone leaves its subzones behind
**File(s):** `phanimlib/scene/zone.py` (`Subzone`)
**Problem:** after `zone.shift(...)` the camera of a subzone goes to the old place. `Subzone.scale` is also a number, so `subzone.scale(2)` raises.
**Cause:** a subzone stores its offset once, and its attribute hides `Mobject.scale`.
**Fix:** work the offset out from the zone when it is needed, and rename the attribute to `view_scale`.
**Size:** M
**Severity:** 3/10
**Notes:** the hidden method was reproduced, the rest was found by reading the code, not run.

### B-134: Resizing a selection needs shift and always goes about a corner
**File(s):** `phanimlib/scene/interactive_scene.py` (`on_key_press`)
**Problem:** the resize key alone does nothing.
**Cause:** the condition asks for shift, so the test for `about_corner` inside it is always true.
**Fix:** drop shift from the condition.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-135: A drag which ends over the overlay is never released
**File(s):** `crates/phanim-window/src/host.rs`, `overlay/`
**Problem:** a drag begun in the scene and released over the controls stays active.
**Cause:** the overlay consumes the release, so the scene gets no `PointerUp`.
**Fix:** always pass on a release whose press went to the scene.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-136: Shift with a digit leaves a key pressed
**File(s):** `phanimlib/window.py` (`Window`)
**Problem:** after shift+1 with shift released first, "!" stays in `pressed_keys`.
**Cause:** keys are named by what they type, and the release types another character than the press.
**Fix:** track pressed keys by their physical code.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-137: `set_shader_code` of an effect changes earlier frames
**File(s):** `phanimlib/renderer/` (`ShaderPostProcessingEffect._timeline_state`)
**Problem:** scrubbing back shows old frames with the new code.
**Cause:** only `params` is recorded.
**Fix:** record the code as well.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-138: `ThreeDAxes.get_parametric_surface` ignores rotated axes
**File(s):** `phanimlib/mobject/coordinate_systems.py` (`ThreeDAxes.get_parametric_surface`)
**Problem:** a surface does not follow rotated axes, while `get_graph` does.
**Cause:** it scales by unit sizes instead of using the matrix of the axes.
**Fix:** share the matrix with `get_graph`.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-139: The configured font size of number line labels is ignored
**File(s):** `phanimlib/mobject/number_line.py` (`add_numbers`)
**Problem:** `decimal_number_config=dict(font_size=60)` still gives labels of size 24. `tick_offset` is not used at all.
**Cause:** `add_numbers` always passes its own default of 24.
**Fix:** use the configured size when none is passed. The default of the class is 36, so it has to become 24 to keep the look.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced.

### B-140: OBJ textures are matched by position
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__init__`)
**Problem:** a model can get the texture of another part. `material_override` does nothing, and other keyword arguments raise a `TypeError`.
**Cause:** `zip` pairs the meshes of trimesh with the materials of pywavefront, which need not be in the same order.
**Fix:** look the material up by the name which trimesh gives each mesh, and pass the arguments on.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-141: Output names with a dot are cut
**File(s):** `phanimlib/scene/scene_file_writer.py`, `phanimlib/config.py` (`get_output_directory`)
**Problem:** `--file_name take1.5` writes `take1.mp4`.
**Cause:** `with_suffix` replaces everything after the last dot.
**Fix:** append the extension to the name.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### B-142: `CameraFrame.rotate` ignores `about_point`
**File(s):** `phanimlib/camera/camera_frame.py` (`CameraFrame.rotate`)
**Problem:** `frame.rotate(angle, about_point=p)` turns the camera on the spot, without a warning.
**Cause:** all keyword arguments other than the axis are dropped.
**Fix:** move the center around the point as well, or raise a `TypeError` for what is not supported.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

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

### B-143: `make_smooth(approx=False)` is not exact for paths outside a plane
**File(s):** `phanimlib/utils/bezier.py` (`smooth_quadratic_path`)
**Problem:** `make_smooth(approx=False)` on a path which does not lie in a plane is only approximately smooth.
**Cause:** the cubic to quadratic conversion is in 2D. It used to flatten such paths; they now use the approximate handles.
**Fix:** split each cubic in 3D.
**Size:** M
**Severity:** 2/10
**Notes:** the flattening was reproduced (a helix was off by 3.2 units) and is fixed.

### B-144: `DecimalNumber` without decimals fails for complex numbers
**File(s):** `phanimlib/mobject/numbers.py` (`get_num_string`)
**Problem:** `DecimalNumber(1+2j, num_decimal_places=0)` raises `Unknown format code 'd'`.
**Cause:** the parts are floats, and `d` takes only integers.
**Fix:** format with `.0f` for all types.
**Size:** S
**Severity:** 2/10
**Notes:** reproduced.

### B-145: `TracedPath` spreads a tapered width over eight anchors
**File(s):** `phanimlib/mobject/changing.py` (`_append_smooth_tail`)
**Problem:** with an unlimited trace and several stroke widths, the taper stops following the path.
**Cause:** the style is applied only while the path is shorter than the smoothing window.
**Fix:** apply an iterable width again after each anchor.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### B-146: `VideoMobject` ignores `start_time` when seeking
**File(s):** `phanimlib/mobject/types/video_mobject.py` (`VideoSource.index_of`, `seek`)
**Problem:** a file whose stream does not start at 0 shows frames from another time. `clear()` also closes sources which live mobjects may still use.
**Cause:** the start time of the stream is not subtracted.
**Fix:** subtract it, and count the users of a source before closing it.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### B-147: The LaTeX cache key contains the progress message
**File(s):** `phanimlib/utils/tex_file_writing.py` (`full_tex_to_svg`)
**Problem:** the same formula is compiled again when only the message differs.
**Cause:** `message` is an argument of the function cached on disk.
**Fix:** log it outside of the cached function.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### B-148: A shader with a missing `#INSERT` file gives an unclear error
**File(s):** `phanimlib/renderer/shader_source.py` (`read_shader_file`)
**Problem:** a typo in the name raises `TypeError: replace() argument 2 must be str, not None`.
**Cause:** a missing file is `None`, which is inserted unchecked.
**Fix:** raise an error which names both files.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### B-149: `-e` fails for a scene class without parentheses
**File(s):** `phanimlib/extract_scene.py` (`insert_embed_line_to_module`)
**Problem:** `AttributeError: 'NoneType' object has no attribute 'group'`.
**Cause:** the class name is searched up to an opening parenthesis.
**Fix:** search for `class\s+(\w+)`.
**Size:** S
**Severity:** 1/10
**Notes:** found by reading the code, not run. Such a class is no scene, so it only matters when one is the last class above the line.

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

### P-37: The soundtrack is copied for each sound
**File(s):** `phanimlib/scene/scene_file_writer.py` (`add_audio_segment`), `phanimlib/scene/timeline.py` (`audio_changed`)
**Problem:** the cost of `add_sound` grows with the length of the scene, so many short sounds in a long one get slow.
**Cause:** `append` and `overlay` build the whole track again, which is then handed to the preview once more.
**Fix:** collect the sounds with their times, and mix them once when the preview or the writer needs the track.
**Size:** M
**Severity:** 4/10
**Notes:** found by reading the code, not run. Not measured.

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

### P-38: `TransformMatchingShapes` compares every pair
**File(s):** `phanimlib/animation/transform_matching_parts.py`
**Problem:** building it takes 31 ms for 50 by 50 shapes and 442 ms for 200 by 200.
**Cause:** every shape is compared with every other one.
**Fix:** group them by a hash of the normalized points.
**Size:** S
**Severity:** 3/10
**Notes:** measured.

### P-39: Adding corners to a path costs as much as the path is long
**File(s):** `phanimlib/mobject/types/vectorized_mobject.py` (`add_points_as_corners`, `change_anchor_mode`)
**Problem:** 800 corners take 57 ms, and twice as many take more than twice as long. `ImplicitFunction` and smoothing are affected.
**Cause:** each segment resizes all data.
**Fix:** build all points first and append them once.
**Size:** S
**Severity:** 3/10
**Notes:** measured. The refreshes are now deferred, which took it from 137 to 57 ms.

### P-40: All triangles of a transparent surface are sorted at every camera move
**File(s):** `crates/phanim-render/` (`order_surface`)
**Problem:** orbiting around a large transparent mesh costs a full sort in each frame.
**Cause:** the order is kept only while the camera stands still.
**Fix:** skip the sort until the view direction has turned by some angle.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run. Not measured.

### P-41: A playing video builds its bind group and render bundle in each frame
**File(s):** `crates/phanim-render/src/renderer.rs` (`texture_signature`)
**Problem:** every frame of a video costs more than the upload of its pixels.
**Cause:** the version of the texture is part of the signature, although the texture stays the same object.
**Fix:** leave the version out while the size does not change.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run. Not measured.

### P-42: Texture files are checked in each frame, and never released
**File(s):** `phanimlib/renderer/rust_backend.py` (`_describe_texture`, `_image_cache`)
**Problem:** one `os.stat` per file texture and frame, which is slow on network drives. Textures of earlier scenes stay in memory and on the GPU.
**Cause:** the check for changed files is part of drawing, and neither cache has a limit.
**Fix:** check about once per second, and drop textures no recorded frame uses.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run. Not measured.

### P-43: Every mobject a scene ever held stays in memory
**File(s):** `phanimlib/scene/scene.py` (`id_to_mobject_map`)
**Problem:** mobjects removed from a long scene are never freed.
**Cause:** the map used for copy and paste holds strong references.
**Fix:** use a `weakref.WeakValueDictionary`. Cut and paste relies on the reference, so the clipboard has to keep its mobjects alive.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### P-44: All scenes are built before the first one runs
**File(s):** `phanimlib/extract_scene.py` (`get_scenes_to_render`)
**Problem:** with `-a`, every scene has its camera and writer in memory from the start, and the first frame waits for all of them.
**Cause:** the scenes are built in a list.
**Fix:** return a generator, or classes with their settings.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run. With `prerun`, each scene also runs once in full before.

### P-45: Closed smooth paths are solved three times
**File(s):** `phanimlib/utils/bezier.py` (`get_smooth_cubic_bezier_handle_points`)
**Problem:** smoothing a closed path costs three times as much as an open one.
**Cause:** the same banded matrix is factorized for each of three right-hand sides.
**Fix:** solve for all of them in one call.
**Size:** S
**Severity:** 2/10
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

### S-35: Importing `phanimlib` reads the command line
**File(s):** `phanimlib/config.py` (`initialize_manim_config`)
**Problem:** a script or notebook with flags of its own fails or changes the settings when it imports the library.
**Cause:** `manim_config` is built at import with `parse_args()`.
**Fix:** parse only in `__main__.py`, and build the defaults at import.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced.

### S-30: Full-screen vertex stage is duplicated across post-processing shaders
**File(s):** `phanimlib/shaders/postprocess/*.wgsl`
**Problem:** eleven post-processing shaders repeat the full-screen vertex stage.
**Cause:** there is no shared insert for it.
**Fix:** an `#INSERT` file for the vertex stage.
**Size:** S
**Severity:** 3/10
**Notes:** the shader count is from the time of the audit.

### S-33: Python fallbacks of the Rust math are kept beside it
**File(s):** `phanimlib/utils/space_ops.py`, `phanimlib/utils/bezier.py`, `phanimlib/utils/color.py`, `phanimlib/utils/iterables.py`, `phanimlib/_engine/geometry.py`, `phanimlib/_engine/layout.py`
**Problem:** most functions hold two implementations, and no test compares them any more.
**Cause:** left from the port to Rust. The extension is required, so the Python code only runs for inputs which the Rust branch turns down.
**Fix:** let Rust take or refuse those inputs (such as `out` arrays and other dtypes) and delete the Python branches (recommended: one behaviour, much less code). Else keep only the branches which real inputs reach, and test those.
**Size:** M
**Severity:** 3/10
**Notes:** found in the test review; deleting them was left out of the test cleanup plan.

### S-36: `StreamLines` has parameters which do nothing
**File(s):** `phanimlib/mobject/vector_field.py` (`StreamLines`)
**Problem:** `arc_len`, `max_time_steps`, `n_samples_per_line` and `cutoff_norm` have no effect. A block marked `Delete these two` is still there.
**Cause:** left over from the move to the Rust tracer.
**Fix:** pass them on or remove them.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### S-37: The expression functions are listed twice
**File(s):** `crates/phanim-expr/src/lib.rs`
**Problem:** a new function or operator has to be added to both evaluators, and one can be forgotten.
**Cause:** the fast program and the tree evaluator each parse the names.
**Fix:** parse into one enum which both use.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### S-38: Joining traced field lines is written out four times
**File(s):** `crates/phanim-core/src/field_lines.rs`, `crates/phanim-python/src/field_lines.rs`
**Problem:** the four `refresh_*` methods take more than 25 positional arguments each, so a swapped pair goes unnoticed.
**Cause:** each kind of source got a copy.
**Fix:** one join function, and a settings struct as in the renderer (see S-28).
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### S-39: `+` changes the left group
**File(s):** `phanimlib/mobject/mobject.py` (`Group.__add__`), `phanimlib/mobject/types/vectorized_mobject.py` (`VGroup.__add__`)
**Problem:** `c = a + b` also adds `b` to `a`.
**Cause:** it calls `self.add`.
**Fix:** return a new group, and keep the old behaviour in `__iadd__`.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.

### S-32: Leftovers of the Python renderer in the frame path
**File(s):** `phanimlib/camera/camera.py` (`_FrameState` no-op methods, always-`None` texture attributes), `crates/phanim-render/src/targets.rs` (`_formats_are_plain`), `crates/phanim-render/src/pipeline.rs` (`_assert_size`)
**Problem:** they look live and make the real path harder to follow.
**Cause:** not removed after the Rust rewrite.
**Fix:** delete the private ones; deprecate the public attributes first.
**Size:** S
**Severity:** 2/10
**Notes:** found during the whole-codebase audit.

### S-40: The SVG importer keeps two path caches and a second way in
**File(s):** `phanimlib/mobject/svg/svg_mobject.py`
**Problem:** `PATH_TO_POINTS`, `RAW_PATH_TO_POINTS`, `VMobjectFromSVGPath` from a string and `cache_raw_svg_paths` serve only tests, while files go through `parse_svg_records`.
**Cause:** left over from the Python parser.
**Fix:** remove them together with the tests which hold them.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### S-41: Unused window bindings
**File(s):** `crates/phanim-python/src/window.rs` (`RustWindowModel`, `window_logical_area`, `window_translate_key`, `window_select_surface_format`, `window_clamp_monitor_index`)
**Problem:** they have no caller in `phanimlib` or the tests.
**Cause:** the Rust host took over their work.
**Fix:** remove them.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### S-42: Procedural sky and planet shaders copy their noise
**File(s):** `phanimlib/shaders/planet.wgsl`, `star.wgsl`, `inserts/space_skybox.wgsl`
**Problem:** a fix to the noise has to be made in three places.
**Cause:** no shared insert.
**Fix:** move it to `inserts/noise.wgsl`. Goldens hold the look.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### S-43: Leftovers in the animation classes
**File(s):** `phanimlib/animation/transform.py` (`update_config`), `creation.py` (`should_match_start`)
**Problem:** `Transform.update_config` calls a method which does not exist, and `should_match_start` is stored but not read.
**Cause:** left over from ManimGL.
**Fix:** remove both.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

### S-44: Renderer and engine comments name what is gone
**File(s):** `phanimlib/_engine/__init__.py`, `phanimlib/_engine/import_engine.py`, `crates/phanim-render/src/acceleration.rs`, `crates/phanim-render/src/renderer.rs`
**Problem:** they describe `PHANIM_ENGINE=python`, removed classes and an older design. `_instance` and `_adapter` are always `None`, and `inserts/pbr_rt.wgsl` has unused `seed` parameters.
**Cause:** not updated with the rewrite.
**Fix:** correct or remove them.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.

