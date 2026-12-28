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

None at the moment.

---

## 1. Correctness bugs

Sorted by severity, then by ID.

### B-90: An integrated AMD GPU loses its device with ray tracing
**File(s):** unknown; seen through ray-traced scenes
**Problem:** Vulkan reports the device as lost, and every later call fails with "buffer map failed".
**Cause:** unknown. Neither Windows nor wgpu gives a reason.
**Fix:** try a newer driver and the DX12 backend first.
**Size:** ?
**Severity:** 5/10
**Notes:** on "AMD Radeon(TM) Graphics" (driver 24.10.38), `PHANIM_GPU_ADAPTER=amd`: `bench_raster_pbr.py` failed in most runs with the removed SSGI and SSAO, and the ray tracing tests fail after a while. Frames without either were never affected, also not with voxel GI on every quality level. Not seen on the RTX 4060.

### B-119: Closure numbers of a lowered field are frozen
**File(s):** `phanimlib/_engine/expr.py` (`_Lowerer`)
**Problem:** a field reads `a` from outside; after `a = 5` the drawn field still uses the first value, without a warning.
**Cause:** a plain number found in a closure or in the globals is written into the program as a constant. Only trackers, dicts and such become bindings. The module docstring states it, `USAGE/` does not.
**Fix:** make names from outside bindings too (recommended, a binding costs one read per evaluation), or document that a `ValueTracker` is needed.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced.

### B-124: A shared submobject leaves a stale bounding box
**File(s):** `phanimlib/mobject/mobject.py`, `phanimlib/_engine/storage.py`
**Problem:** when a mobject is in two groups and is moved through one, the other still gives its old center.
**Cause:** moving a family refreshes the boxes of its own members and ancestors, not the other parents of the members.
**Fix:** walk the parents of every changed member, and measure the cost for large groups first.
**Size:** M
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

### B-82: Storage buffer sizes are not checked against device limits
**File(s):** `crates/phanim-render/src/shared_buffer.rs`, `crates/phanim-render/src/acceleration.rs`, `crates/phanim-render/src/frame/upload.rs`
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
**Notes:** found by reading the code, not run. Phase III of `PLANS/RASTER_UPGRADE.md` settled the raster shadow half; what is left concerns the ray-traced offsets. The paths through glass follow the scale since B-88.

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
**Notes:** was part of the pre-Phase 8 rendering limitations.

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

### B-133: Moving a zone leaves its subzones behind
**File(s):** `phanimlib/scene/zone.py` (`Subzone`)
**Problem:** after `zone.shift(...)` the camera of a subzone goes to the old place. `Subzone.scale` is also a number, so `subzone.scale(2)` raises.
**Cause:** a subzone stores its offset once, and its attribute hides `Mobject.scale`.
**Fix:** work the offset out from the zone when it is needed, and rename the attribute to `view_scale`.
**Size:** M
**Severity:** 3/10
**Notes:** the hidden method was reproduced, the rest was found by reading the code, not run.

### B-140: OBJ textures are matched by position
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__init__`)
**Problem:** a model can get the texture of another part. `material_override` does nothing, and other keyword arguments raise a `TypeError`.
**Cause:** `zip` pairs the meshes of trimesh with the materials of pywavefront, which need not be in the same order.
**Fix:** look the material up by the name which trimesh gives each mesh, and pass the arguments on.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run.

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

### B-152: `TimelineFrameTests` can fail on a busy machine
**File(s):** `tests/test_timeline_frames.py` (`check`), `phanimlib/scene/timeline.py` (`keep_memory_budget`)
**Problem:** `test_depth_test` failed once in a run of the whole suite, with 0 packed frames instead of at least 3. It passed in the next run and in 9 runs by itself.
**Cause:** most likely that `keep_memory_budget` puts off the next check by 20 times what the last one took. If that one was slow, the call of `check` returns at once, and nothing is packed. `packed_frames` turns off `_BUDGET_CHECK_SECONDS`, but not this.
**Fix:** let `packed_frames` turn that pause off too, by making the 20 a constant it can patch.
**Size:** S
**Severity:** 1/10
**Notes:** found while improving the voxel light of `PLANS/RASTER_UPGRADE.md`. The cause comes from reading the code. Users are not affected.

### B-153: The public API fixture lacks three example scenes
**File(s):** `tests/fixtures/public_api.json`, `example_scenes/`
**Problem:** `test_fixture_file_is_current` fails: `Boxes`, `CyberpunkStreet` and `RT_CyberpunkStreet` are not in the fixture.
**Cause:** the scenes were added without recording the fixture again.
**Fix:** run `uv run python tests/tools/record_public_api.py`, if all three are meant to be public example scenes.
**Size:** S
**Severity:** 1/10
**Notes:** found during phase II of `PLANS/FAST_GI.md`. Users are not affected.

### B-154: Bumps catch light on the side that faces away from it
**File(s):** `phanimlib/shaders/inserts/raster_shadows.wgsl` (`pbr_shadows`)
**Problem:** where a normal map tilts a surface towards a light behind it, a part of that light shows, although the surface is in its own shadow.
**Cause:** the shadow is looked up a little above the surface, which here is nearer to the light. Only the mapped normal decides whether a light reaches this side.
**Fix:** also return 0 where `pbr_surface_normal` faces away from the light. `screen_shadows.wgsl` does that already.
**Size:** S
**Severity:** 2/10
**Notes:** found during phase V of `PLANS/FAST_GI.md`. It mostly shows with `ao=False` and `gi=False` or without a `pbr_quality`, as other frames take most shadows from the screen (all of them on `low` and `medium`).

---

## 2. Performance bottlenecks

Sorted by severity, then by ID. Timings marked "measured" were run headless on the development GPU; they are medians at 640x360 and show relative cost, not a target.

### P-47: Each new `Text` string takes about 20 seconds
**File(s):** `phanimlib/mobject/svg/text_mobject.py` (`markup_to_svg`)
**Problem:** a scene with a few uncached `Text` objects seems to hang before it starts. Cached strings are instant.
**Cause:** the time is spent inside `manimpango.MarkupUtils.text2svg`, also for the second and third string of one process. Probably Pango scans all installed fonts again on each call; that is not confirmed.
**Fix:** confirm the font scan first. If it is that, keep one font map for the process, or lay out `Text` with the built-in Typst engine, which draws a new string in about 0.5 s including its start.
**Size:** M
**Severity:** 6/10
**Notes:** measured on the development machine: 15 to 26 s for each of seven strings of one or two letters. Single CJK letters in Microsoft YaHei and MS Gothic did not finish in 25 s. Other machines were not tried. Found while writing `CyberpunkStreet`, which uses `Typst` for this reason.

### P-27: Every mobject is inspected in Python on every frame, even a static one
**File(s):** `phanimlib/renderer/rust_backend.py` (`_live_item`, `_submit`)
**Problem:** frame time grows with the number of mobjects, even when nothing changes.
**Cause:** the draw list is cached, but each frame still reads the settings and versions of every mobject into a `DrawItem`, checks its material, and builds a 15-element tuple.
**Fix:** send only changed draws and let Rust keep the rest.
**Size:** M
**Severity:** 5/10
**Notes:** measured: 1,000 static squares take 4.3 ms, 1.8 ms of it to describe them. The first step is done: the PBR group and PBR state of a surface are remembered, which took 1,000 spheres in nested groups from 9.6 to 4.9 ms. What is left needs S-28.

### P-48: The shadow cones of moving scenes are fitted in Python on every frame
**File(s):** `phanimlib/renderer/lighting.py` (`_narrowest_cone`, `_light_axes`), `phanimlib/renderer/rust_backend.py` (`_caster_corners`)
**Problem:** with shadows, `CyberpunkStreet` needs 15.5 ms on the CPU for each frame of the preview, and 7.4 without a `pbr_quality`. So it only just reaches 60 fps, whatever the GPU does.
**Cause:** whenever anything moves, the box of each caster that changed is worked out from its points, and each of the three lights tries up to 16 cones around the corners of all boxes. Both are Python loops over small NumPy calls.
**Fix:** move the fit to `phanim-core`, with the boxes of the casters as its input (recommended, it is pure math without other dependencies). Or find the box of a moved caster from its box in the mesh's own coordinates, which only saves the first half.
**Size:** M
**Severity:** 5/10
**Notes:** profiled in the preview at 1080p during phase VI of `PLANS/FAST_GI.md`.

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
**File(s):** `crates/phanim-python/src/renderer.rs`, `crates/phanim-render/src/frame/sync.rs`, `crates/phanim-render/src/frame/upload.rs`, `crates/phanim-render/src/shared_buffer.rs`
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

### P-40: All triangles of a transparent surface are sorted at every camera move
**File(s):** `crates/phanim-render/` (`order_surface`)
**Problem:** orbiting around a large transparent mesh costs a full sort in each frame.
**Cause:** the order is kept only while the camera stands still.
**Fix:** skip the sort until the view direction has turned by some angle.
**Size:** M
**Severity:** 3/10
**Notes:** found by reading the code, not run. Not measured.

### P-41: A playing video builds its bind group and render bundle in each frame
**File(s):** `crates/phanim-render/src/frame/textures.rs` (`texture_signature`)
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

### P-49: The preview shows 57 pictures in a second instead of 60
**File(s):** `phanimlib/scene/timeline.py` (`_pace_frame`)
**Problem:** playback leaves out about 3 of 60 frames in each second, also for scenes that need only half of the time.
**Cause:** each frame sleeps for what is left of its own 1/60 s. The sleep always ends a little late, and the next frame starts to count only then, so the delays add up.
**Fix:** count from a deadline that moves on by 1/60 s with each frame, and start again when it is missed by more than one.
**Size:** S
**Severity:** 3/10
**Notes:** measured in the preview at 1080p during phase VI of `PLANS/FAST_GI.md`: 57.3 fps while 9 of 17 ms were spent waiting.

---

## 3. Structure and design debt

Sorted by severity, then by ID.

### S-28: Draws and effects cross the FFI as long positional tuples
**File(s):** `phanimlib/renderer/rust_backend.py`, `crates/phanim-python/src/renderer.rs`
**Problem:** a draw has 15 positions, effects depend on position, and `_material_by_uid` holds seven values while its annotation lists six. Its validity check is written twice (`draw` and `_material_for`).
**Cause:** plain tuples are used as records.
**Fix:** a small `#[pyclass]` draw record and named effect structs, and one validity check.
**Size:** M
**Severity:** 4/10
**Notes:** also enables the rest of P-27.

### S-29: The frame uniform layout is kept by hand in four places
**File(s):** `phanimlib/camera/camera.py` (`FRAME_DTYPE`), `phanimlib/shaders/inserts/frame_uniforms.wgsl`, the `FramePrefix` copies in the GI and denoise shaders, `crates/phanim-render/src/frame/sync.rs` (`camera_position`), `crates/phanim-render/src/pipeline.rs` (`FRAME_UNIFORM_SIZE`)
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

### S-45: `NumberLine` has a parameter which does nothing
**File(s):** `phanimlib/mobject/number_line.py` (`NumberLine.__init__`)
**Problem:** `tick_offset` is stored and never read.
**Cause:** left over from ManimGL.
**Fix:** remove it (recommended, `big_tick_numbers` and `x_range` place ticks already), or shift the ticks by it.
**Size:** S
**Severity:** 2/10
**Notes:** was part of B-139, whose other half is fixed.
