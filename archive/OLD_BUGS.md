# Old bugs
Bugs that have been resolved, same structure as BUGS.md but with an added **Status**
The status should say whether the bug was explicitly fixed or instead went stale, and if more than one fixed was proposed, which one was chosen. 

---

### B-32: Back-face normal flip on `TexturedSurface` changes the legacy path
**File(s):** `phanimlib/shaders/textured_surface.wgsl` (`fs_main`)
**Problem:** every `TexturedSurface` seen from behind changed appearance, which conflicted with the rule that only opt-in changes may alter the default look.
**Cause:** the normal is flipped with `@builtin(front_facing)` for the legacy (non-PBR) path too. This was added on purpose to stop shadows showing through walls.
**Fix:** decide whether the flip stays for all surfaces; if not, apply it only in the PBR branch.
**Size:** S
**Severity:** 4/10
**Status:** closed during the Phase 8 pre-revision. The flip is kept for legacy and PBR surfaces alike, in `surface.wgsl` and `textured_surface.wgsl`, because an opaque face seen from behind must not be lit or shadowed from the far side.

### B-73: A cached LDR bundle was reused for HDR frames
**Status:** fixed; HDR frames drop a cached LDR bundle. Tested in `tests/test_renderer_rust.py`. No full entry was recorded.

### B-74: Changed draw settings did not regroup merged draws
**Status:** fixed; a changed depth-test, stroke-order, fill-group or material setting regroups merged draws. Tested in `tests/test_renderer_rust.py`. No full entry was recorded.

### B-75: File images had the wrong texture version
**Status:** fixed; file images take their texture version from the file. Tested in `tests/test_renderer_rust.py`. No full entry was recorded.

### B-76: Seeking does not restore lights, ambient or HDR
**File(s):** `phanimlib/camera/camera.py` (`_timeline_shadow_state`), `phanimlib/scene/scene.py` (`SceneState.restore_scene`)
**Problem:** a scene that changes lighting part way through showed the end lighting when seeking back.
**Cause:** snapshots kept the shadow settings and light radii only.
**Fix:** replace the shadow tuple with one named camera render state that covers lights, ambient, HDR and shadows (see S-27).
**Size:** M
**Severity:** 6/10
**Status:** fixed; seeking restores every setting in `RenderState`. Tested in `tests/test_shadows.py`.

### B-79: Bloom changes size with output resolution
**File(s):** `phanimlib/shaders/postprocess/blur.wgsl`, `crates/phanim-render/src/postprocess.rs`
**Problem:** the glow covered less of the picture as the resolution grew.
**Cause:** the radius was in texels.
**Fix:** define the radius against a reference frame height and reach large radii with a downsample chain.
**Size:** M
**Severity:** 5/10
**Status:** fixed; bloom is as wide at every resolution. Tested in `tests/test_renderer_rust.py`.

### B-80: Ray-traced AO darkens traced reflections
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_lighting_ex`)
**Problem:** mirrors darkened near other objects.
**Cause:** `ambient_visibility` multiplied the traced reflection too, which already accounts for occlusion.
**Fix:** apply AO to the diffuse term, and to the reflection only when it is the untraced environment fallback.
**Size:** S
**Severity:** 4/10
**Status:** fixed as proposed, in `PLANS/PLAN.md` (`RTAtrousGolden` was recorded again).

### B-81: Raster shadows ignore glTF alpha cutouts
**File(s):** `phanimlib/shaders/shadow_surface.wgsl`
**Problem:** leaves, fences and other MASK materials cast solid shadows.
**Cause:** the shadow shader discarded on clip planes only.
**Fix:** a second shadow pipeline for MASK materials with base-color texture, UVs and cutoff.
**Size:** M
**Severity:** 4/10
**Status:** fixed as proposed. Tested in `tests/test_shadows.py`.

### P-14: Preview presentation performs a full GPU to CPU to GPU roundtrip
**File(s):** `crates/phanim-render/src/readback.rs`, `crates/phanim-window/src/presenter.rs`, `phanimlib/camera/camera.py` (`_present_rust_frame`)
**Problem:** every preview frame was read back, copied to the window thread and uploaded again.
**Cause:** `phanim-render` and `phanim-window` each created their own wgpu instance and device.
**Fix:** cache the staging buffer and bind group (S); longer term, share one device (L).
**Size:** L
**Severity:** 6/10
**Status:** fixed with both: the caching first, then the renderer using the window's device and presenting its output texture directly. The RGBA path is only a fallback for renderers without a shared window.

### S-27: Camera render settings have no single owner
**File(s):** `phanimlib/camera/camera.py`, `phanimlib/renderer/lighting.py`, `phanimlib/scene/scene.py`
**Problem:** lights, ambient, HDR, shadows and the legacy light source were loose attributes, so new settings were easily missed by snapshots (B-76).
**Cause:** snapshots used a positional tuple.
**Fix:** one dataclass which produces the frame uniforms, the snapshot and the restore.
**Size:** M
**Severity:** 5/10
**Status:** fixed by `phanimlib/camera/render_state.py`.

### B-103: Clippy fails on the Python bindings with `extension-module`
**File(s):** `crates/phanim-python/src/field_lines.rs`
**Problem:** `cargo clippy -p phanim-python --features extension-module --all-targets -- -D warnings`, a step of `.github/workflows/build.yml`, fails with ten errors. The local gate in `AGENTS.md` does not run it, so it goes unnoticed.
**Cause:** nine very complex return types and one loop which indexes by a counter.
**Fix:** name the tuples with `type` aliases and iterate over `fills`. Also add the command to the gate in `AGENTS.md` (recommended, or it breaks again).
**Size:** S
**Severity:** 5/10
**Notes:** found while running the gate of the test cleanup plan.
**Status:** fixed as proposed: the return tuples have `type` aliases, the loop iterates over `fills`, and the command is in the gate of `AGENTS.md`.

### B-104: Lighting of a glTF model does not follow its rotation
**File(s):** `phanimlib/mobject/types/three_d_model.py` (`TriangleMeshSurface`), `phanimlib/mobject/mobject.py` (`_apply_affine_points`, `apply_points_function`)
**Problem:** a rotated model is shaded as if it still faced the way it was loaded, both in raster and ray-traced scenes. Stretching it is wrong too.
**Cause:** the stored `normal` field is not in `pointlike_data_keys`, so transforms move the points and leave the normals. The key cannot simply be added, since normals must not be shifted or scaled.
**Fix:** transform normals by the inverse transpose of the matrix, and let `Rotating` restore them from its start as it does the points. A stored transform (P-26) would solve this in the shader (recommended if that is done).
**Size:** S to M
**Severity:** 5/10
**Notes:** measured in `PBRGallery`: the median dot product of stored and face normals of the helmet goes from 0.998 to 0.209 over its 90 degree turn.
**Status:** fixed by phase II of `PLANS/THE_GREAT_OPTIMIZATION.md`: surfaces keep a matrix, and stored normals take its inverse transpose.

### P-34: A recorded timeline takes too much memory
**File(s):** `phanimlib/_engine/frames.py`, `crates/phanim-core/` (`timeline`)
**Problem:** a long scene with moving surfaces does not fit in memory, and a reload holds two timelines at once.
**Cause:** moving surfaces give new points for every frame.
**Fix:** compress blobs past a budget, then spill to disk.
**Size:** L
**Severity:** 5/10
**Notes:** planned as phase VIII of `PLANS/TIMELINE_RASTER_UPGRADE.md`. Animations are recorded as recipes since phase I of `PLANS/THE_GREAT_OPTIMIZATION.md`, which takes `PBRGallery` from 882 to 8 MB. Since phase II, surfaces which only move record a matrix. Meshes which change their shape without a blend are still stored in full.
**Status:** fixed by phase IV of `PLANS/THE_GREAT_OPTIMIZATION.md`: frames are packed into chunks, bookkeeping included, and a reload shares them between both timelines. Meshes which change their shape without a blend still take their full size on disk, compressed.

### P-35: A recorded frame of a moving mesh repeats what did not change
**File(s):** `crates/phanim-core/src/timeline.rs`, `phanimlib/mobject/types/three_d_model.py`
**Problem:** the timeline of a moving model is many times larger than its motion calls for, on disk past the memory budget.
**Cause:** a buffer is recorded whole when anything in it changes, and meshes are not indexed (46356 vertices, 14356 distinct).
**Fix:** record rigid motion as a transform (see P-26), which removes nearly all of it for rigid models. Either in the mobjects (XL), or only in the timeline by fitting a transform when a buffer is packed (M, rebuilt points differ by about 1e-7); the second is recommended for the memory problem alone. A smaller step: compress with zstd instead of LZ4.
**Size:** M for zstd, L to XL for transforms
**Severity:** 4/10
**Notes:** measured in `PBRGallery` (helmet, 870 of 882 MB): compression 7.3 with LZ4, 11.9 with zstd level 3 at about 0.5 GB/s. One matrix fits the helmet's points to 1.6e-7. Only motion without a blend is left, since blends are recorded as recipes.
**Status:** fixed for rigid motion by phase II of `PLANS/THE_GREAT_OPTIMIZATION.md`, which records only the matrix. zstd and indexed meshes are listed there.

### P-26: Moving a rigid object rebuilds its mesh and BLAS
**File(s):** `crates/phanim-render/src/acceleration.rs` (`placed_records`)
**Problem:** a pure shift or rotation expands the mesh again, recomputes normals, tangents and the closed test, and rebuilds the BLAS. Moving a TLAS instance would be nearly free.
**Cause:** TLAS instances always use an identity transform, and the mesh is placed on the CPU before its BLAS is built.
**Fix:** pass the `model` matrix as the instance transform, phase III of `PLANS/THE_GREAT_OPTIMIZATION.md`.
**Size:** L
**Severity:** 6/10
**Notes:** measured, per frame, with 40 ray-traced 101x51 spheres: 0.8-1.0 ms static, 1.6 ms with one moving and 17-24 ms with all moving.
**Status:** fixed as proposed by phase III of `PLANS/THE_GREAT_OPTIMIZATION.md`: 40 moving spheres take 1.5 ms. Only a surface pressed flat by its matrix is still placed on the CPU.

### B-107: OBJ models cannot be drawn
**File(s):** `phanimlib/mobject/types/surface.py` (`TexturedGeometry`), `phanimlib/shaders/textured_surface.wgsl`
**Problem:** drawing any OBJ `ThreeDModel` raises ``WGSL parse error: no definition in scope for identifier: `DarkTexture` ``. `-s` with animations skipped does not show it for a model which is removed before a frame is drawn.
**Cause:** `TexturedGeometry` gives only `LightTexture`, while the shader always reads `DarkTexture` behind a runtime `num_textures` test, so the binding is never declared.
**Fix:** pass the light image as `DarkTexture` too, as `TexturedSurface` does with one image.
**Size:** S
**Severity:** 7/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed.

### B-108: OBJ models cannot be copied
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__new__`)
**Problem:** `copy()` raises `TypeError: ThreeDModel.__new__() missing 1 required positional argument`, so `FadeIn`, `Transform`, `.animate` and others fail on an OBJ model.
**Cause:** `Mobject.__copy__` calls `cls.__new__(cls)`, but `__new__` requires `obj_file`.
**Fix:** give `obj_file` a default of `None` and skip the glTF dispatch for it.
**Size:** S
**Severity:** 7/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed.

### B-110: An OBJ model without UVs crashes
**File(s):** `phanimlib/mobject/types/surface.py` (`TexturedGeometry.init_points`)
**Problem:** `AttributeError: 'ColorVisuals' object has no attribute 'uv'` for a mesh with no `vt` lines.
**Cause:** trimesh gives `ColorVisuals` for such a mesh, and `visual.uv` is read unchecked.
**Fix:** use zeros when there are no UVs.
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed.

### B-86: `ImageMobject` keeps its image file open
**File(s):** `phanimlib/mobject/types/image_mobject.py` (`init_texture`)
**Problem:** on Windows the file cannot be deleted or replaced while the mobject lives, which blocks programs that save by replacing the file.
**Cause:** `Image.open` is lazy and the handle is kept on `self.image` until something reads a pixel.
**Fix:** call `self.image.load()` (recommended, the smaller change), or keep only the size and open the file in `point_to_rgb`.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced: deleting the file raises `PermissionError` (WinError 32).
**Status:** fixed in another way than proposed: Pillow reads the file from memory, so nothing is decoded early.

### B-115: `FunctionGraph` and `ParametricCurve` need a step in their range
**File(s):** `phanimlib/mobject/functions.py` (`ParametricCurve.init_points`)
**Problem:** `x_range=(-4, 4)` raises `ValueError: not enough values to unpack`, while `Axes` takes two values.
**Cause:** the range is unpacked into three values.
**Fix:** use a default step when two are given.
**Size:** S
**Severity:** 2/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed, with a step of 0.1.

### B-85: Growing a shared buffer can lose data past the bytes in use
**File(s):** `crates/phanim-render/src/shared_buffer.rs` (`grow_to`)
**Problem:** an unchanged later draw at an unchanged offset could read zeros after the buffer grows.
**Cause:** the new GPU buffer is empty, but only `[0, used)` is marked dirty, where `used` covers the claims made so far in this frame.
**Fix:** mark the whole copied length dirty.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code; no scene was found that triggers it. It needs growth with later offsets unmoved, so it should be very rare.
**Status:** fixed as proposed: everything copied is marked dirty.

### S-34: `go_to_zone` does not take `camera_direction`
**File(s):** `phanimlib/scene/scene.py` (`Scene.go_to_zone`)
**Problem:** `go_to_zone(name, camera_direction=...)` raises `TypeError`, while `add_slide` and `go_to_subzone` take both `camera_direction` and `direction`.
**Cause:** the alias was not added to this method.
**Fix:** accept `camera_direction` as the others do.
**Size:** S
**Severity:** 2/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed.
