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

### B-109: An OBJ model without `texture.png` needs a file which is not shipped
**File(s):** `phanimlib/mobject/types/surface.py` (`ThreeDModel.__init__`)
**Problem:** loading an OBJ with no `texture.png` beside it raises `OSError: White.png not Found`.
**Cause:** the fallback texture `White.png` is looked up in the user's `raster_images` folder and the package holds no copy.
**Fix:** ship a white pixel with the package, or build it in memory (recommended, no asset to keep).
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed, with the neutral texture glTF models use, a pixel written to the cache folder. Tested in `tests/test_mobject.py`.

### B-111: `AnimatedStreamLines` cannot be used
**File(s):** `phanimlib/mobject/vector_field.py` (`AnimatedStreamLines.update`)
**Problem:** the first `play` or `wait` with one raises `TypeError: update() got an unexpected keyword argument 'frame_rate'`.
**Cause:** its `update` overrides `Mobject.update` with an old signature, and `Scene.update_mobjects` passes `frame_rate`.
**Fix:** move the body to an updater added with `add_updater` (recommended), or accept the arguments of `Mobject.update`.
**Size:** S
**Severity:** 6/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed (an updater). Tested in `tests/test_coordinate_systems.py`.

### B-112: `StreamLines` does not take an array field
**File(s):** `phanimlib/mobject/vector_field.py` (`StreamLines.draw_lines`, `init_style`)
**Problem:** a function written for arrays of points, as the type hint says and `VectorField` takes, raises `IndexError`.
**Cause:** `solve_ivp` passes one point as a 1D array, and `init_style` passes the tuple from `p2c`.
**Fix:** call the function with a `(1, dim)` array and take the first row, or solve all lines at once.
**Size:** S
**Severity:** 5/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed as proposed, one line at a time. Tested in `tests/test_coordinate_systems.py`.

### B-78: `camera.key_light.set_position(...)` is ignored by default
**File(s):** `phanimlib/camera/camera.py` (`refresh_uniforms`)
**Problem:** moving the key light changes nothing. Its color and intensity do apply, so only the position is dropped, silently.
**Cause:** while `_use_legacy_key_position` is true (the default until `set_lighting(key=...)`), the position comes from `light_source`.
**Fix:** make `light_source` and `key_light` share one position
**Size:** S
**Severity:** 5/10
**Notes:** reproduced: moving the key light changes no pixel.
**Status:** fixed as proposed: whichever of the two was moved last takes the other along, also after `set_lighting(key=...)`. Tested in `tests/test_shadows.py`.

### B-105: An arc does not reach a target which lies along its axis
**File(s):** `crates/phanim-core/src/geometry.rs` (`ArcPath::point`)
**Problem:** an animation with `path_arc` whose points also move along the axis of the arc ends before its target, and stays there.
**Cause:** the part of the way along the axis is treated like the part across it, and is multiplied by `1 - cos(angle)` instead of the progress.
**Fix:** blend the part along the axis in a straight line, which makes the path a helix.
**Size:** S
**Severity:** 5/10
**Notes:** found in phase I of `PLANS/THE_GREAT_OPTIMIZATION.md`; the Python version it replaced did the same. `mob.animate(path_arc=1.0).shift(OUT)` moves by 0.23 instead of 1.
**Status:** fixed as proposed. The old end position was also slightly off for a surface which is scaled and rotated at once, so the textured body of `MovingSurfacesGolden` was recorded again. Tested in `geometry.rs`.

### B-116: SVG paint which is not a hex or a common name is dropped
**File(s):** `crates/phanim-import/src/svg.rs` (`parse_color`, `named_color`)
**Problem:** `fill="tomato"`, `fill="rgb(255 0 0)"` and `fill="url(#gradient)"` give a shape without a fill, so it is invisible.
**Cause:** only some color names and forms are known, and an unknown one is taken for `none`.
**Fix:** know all CSS names and both `rgb()` forms, draw a gradient with its first stop, and log a warning for anything else instead of hiding the shape.
**Size:** S
**Severity:** 5/10
**Notes:** reproduced.
**Status:** fixed as proposed. A paint which is not known keeps the inherited one. Tested in `svg.rs`.

### B-118: `set_color_by_rgb_func` and `set_color_by_rgba_func` fail on vectorized mobjects
**File(s):** `phanimlib/mobject/mobject.py` (`set_color_by_rgb_func`, `set_color_by_rgba_func`)
**Problem:** `ValueError: no field of name rgba` for any `VMobject` or `VGroup`.
**Cause:** both write a field `rgba`, while a `VMobject` keeps `stroke_rgba` and a fill in its uniforms.
**Fix:** override them in `VMobject` for the stroke, and give the fill the color at the center.
**Size:** S
**Severity:** 5/10
**Notes:** reproduced.
**Status:** fixed as proposed. A path without a fill does not get one. Tested in `tests/test_mobject.py`.

### B-113: `Checkmark` and `Exmark` fail to compile
**File(s):** `phanimlib/mobject/svg/drawings.py`, `phanimlib/tex_templates.yml`
**Problem:** both raise `LatexError: Undefined control sequence` at `\ding`.
**Cause:** `\ding` comes from the `pifont` package, which the configured `neon` template does not load.
**Fix:** give the two classes `additional_preamble` with `\usepackage{pifont}`, or draw them as paths.
**Size:** S
**Severity:** 4/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed with `additional_preamble`. Tested in `tests/test_import_rust.py`.

### B-114: `Lightbulb`, `VideoIcon` and `VectorizedEarth` have no SVG file
**File(s):** `phanimlib/mobject/svg/drawings.py`
**Problem:** constructing one raises `OSError: ... not Found`.
**Cause:** they name SVG files which the package does not hold.
**Fix:** ship the three drawings, or remove the classes (recommended unless they are wanted).
**Size:** S
**Severity:** 4/10
**Notes:** found with `MegaStressTest` in `test.py`; reproduced.
**Status:** fixed by removing the classes, and `VideoSeries` with them, which was made of `VideoIcon`.

### B-121: `play(..., lag_ratio=...)` and a group's own `rate_func` do nothing
**File(s):** `phanimlib/animation/composition.py` (`AnimationGroup`)
**Problem:** `AnimationGroup(..., rate_func=there_and_back)` plays as if linear, and `play(group, lag_ratio=0.5)` does not spread the animations.
**Cause:** `interpolate` never applies the group's rate function, and the timings are built once in `__init__`.
**Fix:** apply `rate_func` to alpha in `interpolate`, and build the timings again in `update_rate_info`. The default must stay linear, to keep existing scenes as they are.
**Size:** S
**Severity:** 4/10
**Notes:** the rate function was reproduced, the lag ratio was found by reading the code, not run.
**Status:** fixed as proposed. Tested in `tests/test_animation.py`.

### B-122: `Succession` gives every animation the same time
**File(s):** `phanimlib/animation/composition.py` (`Succession.interpolate`)
**Problem:** an animation of 3 s and one of 1 s get 2 s each.
**Cause:** the active one is chosen by `integer_interpolate` over their count, not by `anims_with_timings`.
**Fix:** find it by the timings which `build_animations_with_timings` has already worked out.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. Tested in `tests/test_animation.py`.

### B-123: `FadeTransform` overwrites the saved state of its mobject
**File(s):** `phanimlib/animation/fading.py` (`FadeTransform`)
**Problem:** `Restore` after a `FadeTransform` goes to the wrong state.
**Cause:** it calls `save_state()` on the user's mobject for its own use.
**Fix:** keep its copy in an attribute of the animation.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. Tested in `tests/test_animation.py`.

### B-125: Copies of a `TimeVaryingVectorField` follow the original
**File(s):** `phanimlib/mobject/vector_field.py` (`TimeVaryingVectorField.__init__`)
**Problem:** a copy has its own clock, but draws the field at the time of the original.
**Cause:** `func` is a closure over the `self` of the original.
**Fix:** pass the time in when the field is evaluated, e.g. by overriding the one method which calls `func`.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. Tested in `tests/test_coordinate_systems.py`.

### B-126: `BackgroundRectangle` ignores its color
**File(s):** `phanimlib/mobject/shape_matchers.py` (`BackgroundRectangle.set_style`)
**Problem:** `BackgroundRectangle(mob, color=RED)` is not red.
**Cause:** `set_style` always writes black, also for the style given to `__init__`.
**Fix:** write `self.fill_color` instead of black. Later calls would still leave the color alone, as intended.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. `get_fill_color` gave a wrong color as well. Tested in `tests/test_mobject.py`.

### B-127: `Typst` and `Tex` do not keep a requested width or height
**File(s):** `phanimlib/mobject/svg/typst_mobject.py`, `phanimlib/mobject/svg/tex_mobject.py` (`__init__`)
**Problem:** `Typst("x", height=2)` has a height of 0.25 and `width=2` gives 0.0067. `Tex` does the same.
**Cause:** the size is set by `SVGMobject.__init__`, after which the font-size factor is applied.
**Fix:** skip the font scaling when a height or width is given, as `MarkupText` does, and work `font_size` out from the result.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced for `Typst`, read for `Tex`. `Text` is fixed.
**Status:** fixed in another way than proposed: the size is set after the font scaling, which works `font_size` out by itself. Tested in `tests/test_typst.py` and `tests/test_import_rust.py`.

### B-128: Compact SVG arc flags are not read
**File(s):** `crates/phanim-import/src/svg.rs` (path parsing)
**Problem:** a path with `a10 10 0 0110 10` disappears. SVGO writes arcs that way.
**Cause:** the flags are read as ordinary numbers, so `0110` is one number.
**Fix:** read a single `0` or `1` for the two flags of an arc.
**Size:** S
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. Tested in `svg.rs`.

### B-130: An exception in a field callback loses its traceback
**File(s):** `crates/phanim-python/src/field_lines.rs`, `implicit.rs`
**Problem:** an error in the user's function comes back as a `ValueError` with only its text, so the line is not known.
**Cause:** the Python error is turned into a string on its way through the Rust error type.
**Fix:** keep the `PyErr` and return it as it is.
**Size:** S
**Severity:** 4/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed for field lines. `implicit.rs` calls no Python function, so it was never affected. Tested in `tests/test_field_lines.py`.

### B-84: Edited post-processing shaders are not hot reloaded
**File(s):** `crates/phanim-render/src/renderer.rs` (`new_generation`), `crates/phanim-render/src/postprocess.rs`
**Problem:** edits to `postprocess/*.wgsl` need a restart while material shaders reload. `custom_pipelines` also keeps every variant of a custom effect edited during a session.
**Cause:** `PostProcessCache` reads its WGSL once, in `with_device`. The window keeps one renderer across reloads and `new_generation` does not touch this cache.
**Fix:** rebuild built-in passes when their source changed, and evict unused custom ones.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Custom effects are kept for one reload after their last use. Tested in `tests/test_renderer_rust.py`.

### B-87: SVG `opacity` is ignored
**File(s):** `crates/phanim-import/src/svg.rs` (style parsing)
**Problem:** faded parts of an SVG import fully opaque.
**Cause:** only `fill-opacity` and `stroke-opacity` are read. A plain `opacity` attribute, on a shape or a group, has no effect.
**Fix:** multiply `opacity` into both values, and through nested groups.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced: shapes in `<g opacity="0.5">` import with fill opacity 1.
**Status:** fixed as proposed. Tested in `svg.rs`.

### B-96: Changes to a glTF model's external files are not picked up
**File(s):** `crates/phanim-import/src/gltf.rs`
**Problem:** a change to only an external `.bin` file keeps showing the old geometry until the main file is saved again or phanim restarts.
**Cause:** the parsed-file cache is keyed by the `.gltf`/`.glb` file's path, size and modification time, and nothing clears it on hot reload.
**Fix:** include the external files in the key (recommended, as unchanged models stay cached), or call `clear_gltf_cache()` on reload.
**Size:** S
**Severity:** 3/10
**Notes:** was a bullet under the phase 4 glTF limitations.
**Status:** fixed by including the external files in the key. Tested in `gltf.rs`.

### B-131: Listeners are shared between a mobject and its copy
**File(s):** `phanimlib/mobject/mobject.py` (`copy`, `event_listners`)
**Problem:** adding a listener to a copy adds it to the list of the original too, and the listeners in a copy still call back with the original.
**Cause:** `copy()` copies the reference to the list, and an `EventListener` holds its mobject.
**Fix:** give the copy a list of its own with listeners for itself, or an empty one (recommended, since a copy is often short-lived).
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed: a copy has no listeners. Tested in `tests/test_mobject.py`.

### B-132: The slide is not updated by scrubbing
**File(s):** `phanimlib/scene/timeline.py` (`_show_state`)
**Problem:** in slides mode, next and previous go from the last slide shown, not from the moment on screen after a scrub.
**Cause:** `current_slide` changes only in `show_slide`.
**Fix:** set it from `_slide_index_for_time` on a jump. Check it against `show_slide`, which seeks as well, and a slide's own start time.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Where one slide ends and the next starts, the first one counts. Tested in `tests/test_timeline.py`.

### B-134: Resizing a selection needs shift and always goes about a corner
**File(s):** `phanimlib/scene/interactive_scene.py` (`on_key_press`)
**Problem:** the resize key alone does nothing.
**Cause:** the condition asks for shift, so the test for `about_corner` inside it is always true.
**Fix:** drop shift from the condition.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Tested in `tests/test_window_rust.py`.

### B-135: A drag which ends over the overlay is never released
**File(s):** `crates/phanim-window/src/host.rs`, `overlay/`
**Problem:** a drag begun in the scene and released over the controls stays active.
**Cause:** the overlay consumes the release, so the scene gets no `PointerUp`.
**Fix:** always pass on a release whose press went to the scene.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. The rule is tested in `input.rs`, not in a real window.

### B-136: Shift with a digit leaves a key pressed
**File(s):** `phanimlib/window.py` (`Window`)
**Problem:** after shift+1 with shift released first, "!" stays in `pressed_keys`.
**Cause:** keys are named by what they type, and the release types another character than the press.
**Fix:** track pressed keys by their physical code.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed in the Rust host, which releases a key by the name it was pressed as. The rule is tested in `input.rs`, not in a real window.

### B-137: `set_shader_code` of an effect changes earlier frames
**File(s):** `phanimlib/renderer/` (`ShaderPostProcessingEffect._timeline_state`)
**Problem:** scrubbing back shows old frames with the new code.
**Cause:** only `params` is recorded.
**Fix:** record the code as well.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Tested in `tests/test_style_postprocess_animation.py`.

### B-138: `ThreeDAxes.get_parametric_surface` ignores rotated axes
**File(s):** `phanimlib/mobject/coordinate_systems.py` (`ThreeDAxes.get_parametric_surface`)
**Problem:** a surface does not follow rotated axes, while `get_graph` does.
**Cause:** it scales by unit sizes instead of using the matrix of the axes.
**Fix:** share the matrix with `get_graph`.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Tested in `tests/test_coordinate_systems.py`.

### B-139: The configured font size of number line labels is ignored
**File(s):** `phanimlib/mobject/number_line.py` (`add_numbers`)
**Problem:** `decimal_number_config=dict(font_size=60)` still gives labels of size 24. `tick_offset` is not used at all.
**Cause:** `add_numbers` always passes its own default of 24.
**Fix:** use the configured size when none is passed. The default of the class is 36, so it has to become 24 to keep the look.
**Size:** S
**Severity:** 3/10
**Notes:** reproduced.
**Status:** fixed as proposed. The unused `tick_offset` is S-45 now. Tested in `tests/test_coordinate_systems.py`.

### B-141: Output names with a dot are cut
**File(s):** `phanimlib/scene/scene_file_writer.py`, `phanimlib/config.py` (`get_output_directory`)
**Problem:** `--file_name take1.5` writes `take1.mp4`.
**Cause:** `with_suffix` replaces everything after the last dot.
**Fix:** append the extension to the name.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. A name which ends in a media extension still has it replaced. Tested in `tests/test_output_files.py`.

### B-142: `CameraFrame.rotate` ignores `about_point`
**File(s):** `phanimlib/camera/camera_frame.py` (`CameraFrame.rotate`)
**Problem:** `frame.rotate(angle, about_point=p)` turns the camera on the spot, without a warning.
**Cause:** all keyword arguments other than the axis are dropped.
**Fix:** move the center around the point as well, or raise a `TypeError` for what is not supported.
**Size:** S
**Severity:** 3/10
**Notes:** found by reading the code, not run.
**Status:** fixed by moving the center, for `about_edge` too. Other arguments raise a `TypeError`. Tested in `tests/test_camera_frame.py`.

### B-91: A glTF cargo test fails now and then
**File(s):** `crates/phanim-import/src/gltf.rs` (`loads_a_glb_with_hierarchy_material_and_image`)
**Problem:** the test fails intermittently.
**Cause:** it compares the size of the parsed-file cache, which other tests fill at the same time.
**Fix:** check only the entry of the test's own file (recommended, keeps the tests parallel), or run the cache tests one after another.
**Size:** S
**Severity:** 2/10
**Notes:** seen in 2 of about 9 runs of `cargo test --workspace`.
**Status:** fixed by checking only the entry of the test's own file, and never clearing the cache in a test.

### B-144: `DecimalNumber` without decimals fails for complex numbers
**File(s):** `phanimlib/mobject/numbers.py` (`get_num_string`)
**Problem:** `DecimalNumber(1+2j, num_decimal_places=0)` raises `Unknown format code 'd'`.
**Cause:** the parts are floats, and `d` takes only integers.
**Fix:** format with `.0f` for all types.
**Size:** S
**Severity:** 2/10
**Notes:** reproduced.
**Status:** fixed for complex numbers only, since `.0f` would round large integers. Tested in `tests/test_coordinate_systems.py`.

### B-145: `TracedPath` spreads a tapered width over eight anchors
**File(s):** `phanimlib/mobject/changing.py` (`_append_smooth_tail`)
**Problem:** with an unlimited trace and several stroke widths, the taper stops following the path.
**Cause:** the style is applied only while the path is shorter than the smoothing window.
**Fix:** apply an iterable width again after each anchor.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed, for an iterable opacity too. Tested in `tests/test_changing.py`.

### B-146: `VideoMobject` ignores `start_time` when seeking
**File(s):** `phanimlib/mobject/types/video_mobject.py` (`VideoSource.index_of`, `seek`)
**Problem:** a file whose stream does not start at 0 shows frames from another time. `clear()` also closes sources which live mobjects may still use.
**Cause:** the start time of the stream is not subtracted.
**Fix:** subtract it, and count the users of a source before closing it.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.
**Status:** fixed. `clear` only forgets the sources, and each closes with its last user. Tested in `tests/test_renderer_rust.py`.

### B-147: The LaTeX cache key contains the progress message
**File(s):** `phanimlib/utils/tex_file_writing.py` (`full_tex_to_svg`)
**Problem:** the same formula is compiled again when only the message differs.
**Cause:** `message` is an argument of the function cached on disk.
**Fix:** log it outside of the cached function.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Every formula is compiled once more, as the key is another one. Tested in `tests/test_import_rust.py`.

### B-148: A shader with a missing `#INSERT` file gives an unclear error
**File(s):** `phanimlib/renderer/shader_source.py` (`read_shader_file`)
**Problem:** a typo in the name raises `TypeError: replace() argument 2 must be str, not None`.
**Cause:** a missing file is `None`, which is inserted unchecked.
**Fix:** raise an error which names both files.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed. Tested in `tests/test_renderer_rust.py`.

### B-149: `-e` fails for a scene class without parentheses
**File(s):** `phanimlib/extract_scene.py` (`insert_embed_line_to_module`)
**Problem:** `AttributeError: 'NoneType' object has no attribute 'group'`.
**Cause:** the class name is searched up to an opening parenthesis.
**Fix:** search for `class\s+(\w+)`.
**Size:** S
**Severity:** 1/10
**Notes:** found by reading the code, not run. Such a class is no scene, so it only matters when one is the last class above the line.
**Status:** fixed as proposed. Tested in `tests/test_output_files.py`.

### P-30: Two small changes upload everything between them
**File(s):** `crates/phanim-render/src/shared_buffer.rs`
**Problem:** unchanged data lying between two small changes is uploaded again.
**Cause:** a buffer has a single min/max dirty range.
**Fix:** keep a short sorted list of ranges and merge only nearby ones.
**Size:** S
**Severity:** 4/10
**Notes:** measured: two small moving spheres cost 0.3 ms per frame when adjacent, and 1.6 ms with a static 700x700 surface between them.
**Status:** fixed as proposed. Changes less than 64 KiB apart are still uploaded as one, since each write has its own cost. With a static 700x700 sphere between two small changing ones, a frame now takes as long as with the two side by side (0.7 and 0.8 ms). Tested in `shared_buffer.rs`.

### P-36: The cones of raster shadows are fitted again on every frame
**File(s):** `phanimlib/renderer/lighting.py` (`_fitted_shadow_cone`, `_light_axes`)
**Problem:** raster shadows cost several ms of CPU time per frame, even when nothing moves.
**Cause:** up to 16 cones are tried for each of the three lights, with `np.cross` on single vectors, which is slow. The result is not kept, although it only depends on the light and the corners of the casters.
**Fix:** keep the last result per light, by its position, target, angle and the corners (S, recommended). Writing the cross products out would also help scenes that do move.
**Size:** S
**Severity:** 4/10
**Notes:** found in phase 0 of `PLANS/THE_GREAT_OPTIMIZATION.md`. `capture()` of a still helmet at 1080p takes 6 to 10 ms with shadows and 1.4 to 2 ms without. In a profile this function was 3/4 of the frame (profiling inflates small calls).
**Status:** fixed as proposed. The last cones are kept by the values they depend on (`_narrowest_cone`), so a light changed in place is noticed. The cross products go through Rust. A known cone takes 0.002 ms instead of 0.5 ms. Tested in `tests/test_shadows.py`.

### P-39: Adding corners to a path costs as much as the path is long
**File(s):** `phanimlib/mobject/types/vectorized_mobject.py` (`add_points_as_corners`, `change_anchor_mode`)
**Problem:** 800 corners take 57 ms, and twice as many take more than twice as long. `ImplicitFunction` and smoothing are affected.
**Cause:** each segment resizes all data.
**Fix:** build all points first and append them once.
**Size:** S
**Severity:** 3/10
**Notes:** measured. The refreshes are now deferred, which took it from 137 to 57 ms.
**Status:** fixed as proposed, with the same points as before. 800 corners take 0.8 ms instead of 74 ms, 1600 take 1.2 ms instead of 181 ms, and `change_anchor_mode` of 200 subpaths 6 ms instead of 154 ms. `ImplicitFunction` also defers its refreshes now. Tested in `tests/test_mobject.py`.

### P-45: Closed smooth paths are solved three times
**File(s):** `phanimlib/utils/bezier.py` (`get_smooth_cubic_bezier_handle_points`)
**Problem:** smoothing a closed path costs three times as much as an open one.
**Cause:** the same banded matrix is factorized for each of three right-hand sides.
**Fix:** solve for all of them in one call.
**Size:** S
**Severity:** 2/10
**Notes:** found by reading the code, not run.
**Status:** fixed as proposed, for open paths too, which were also solved once per dimension. A closed path of 1000 points takes 112 ms instead of about 300 ms. The matrix of a closed path is not banded but dense, see P-46. Tested in `tests/test_core_math.py`.

### P-46: Smoothing a closed path solves a dense system
**File(s):** `phanimlib/utils/bezier.py` (`get_smooth_cubic_bezier_handle_points`)
**Problem:** `make_smooth(approx=False)` gets slow for long closed paths: 112 ms for 1000 points, while open ones take under 1 ms.
**Cause:** the first and last rows tie both ends of the path together, so the banded matrix is written out in full, and the cost grows with the cube of the length.
**Fix:** solve the banded part and correct it for the two other rows (Woodbury formula), or solve it as a sparse system.
**Size:** S
**Severity:** 2/10
**Notes:** measured while fixing P-45.
**Status:** fixed without a new factorization: the open system is solved with two more right-hand sides, which are then mixed so that the two equations of a closed path hold. 1000 points take 0.8 ms instead of 112 ms, and agree with the dense solution to 1e-15. Tested in `tests/test_core_math.py`.

### B-117: SVG style sheets and `display="none"` are ignored
**File(s):** `crates/phanim-import/src/svg.rs` (`apply_local_style`)
**Problem:** shapes styled by a `<style>` block come out black, and hidden shapes are drawn. Illustrator exports use classes by default.
**Cause:** only attributes and the inline `style` are read.
**Fix:** read simple class, id and tag selectors from `<style>`, and skip nodes with `display: none`.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced.
**Status:** fixed. Selectors of tags, classes and ids are read, also combined, in lists, and with descendants (`g .a`) or children (`g > .a`), with specificity and `!important`. Others (`:hover`, `[fill]`, `+`) are ignored with a warning, and `@media` blocks are left out. The importer no longer wraps the drawing in groups of its own, which a rule for `g` would have selected. Tested in `svg.rs` and `tests/test_import_rust.py`.

### B-77: An open glass pane is rendered as an endless block of glass
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_lighting_ex`, `pbr_rt_trace_transmitted`)
**Problem:** behind a single open pane, what is seen is displaced, and absorption runs to the next hit, or over the full 1000 units on a miss.
**Cause:** a secondary hit on an open surface is a thin interface, but the primary surface always refracts and pushes its IOR and absorption as a medium. An open pane has no back face, so the ray never leaves.
**Fix:** give the primary draw the `closed` flag already computed for `RtInstanceMaterial.flags.y`, and use the thin-interface branch when it is open.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced. A stripe behind a tilted pane moved from x=313-326 to 342-352. With nothing behind it, `absorption=0.05` takes a pane from 62 to 17 (black), while a sphere goes from 67 to 64. `USAGE/ray-tracing.md` cites this ID. Contradicts B-98, which describes a single `Square3D` pane as one thin interface.
**Status:** fixed as proposed. The engine writes whether a surface is open into `pbr_light_options.w`, after the acceleration structures are updated. A surface left out of them by the budget still counts as solid. An open pane is thin for dispersion and gratings as well. A `Cube` is made of six open faces and so became a box of panes, see B-150. Tested in `tests/test_renderer_rust.py`, and `GlassPathGolden` was recorded again.

### B-150: A glass `Cube` or `Prism` does not bend light
**File(s):** `phanimlib/mobject/three_dimensions.py` (`Cube`), `crates/phanim-render/src/acceleration.rs` (`mesh_is_closed`)
**Problem:** with ray tracing, a `Cube` or `Prism` with `transmission` looks like a box of thin panes. `ior` and `absorption` do not act on its inside.
**Cause:** both are a group of six `Square3D` faces. Whether a mesh is closed is decided for each surface alone, so every face is an open pane.
**Fix:** make `Cube` one closed triangle list like `TriangularPrism` (recommended, and cheaper to draw), which breaks code that reads its faces as submobjects. Or let a group mark its members as one closed mesh.
**Size:** M
**Severity:** 4/10
**Notes:** found while fixing B-77. Before that, such a cube bent light at its first face, but the light never left the glass again.
**Status:** fixed as recommended. `Cube` is one closed triangle list, and so is `Prism`. Surfaces of which one is a grid and one a list of triangles are now aligned triangle by triangle (`Surface.align_points`), as a morph between a cube and a sphere fell apart otherwise. Tested in `tests/test_mobject.py`, `tests/test_renderer_rust.py` and `tests/test_golden_renders.py`.

### B-88: Flat glass faces show their triangle edges
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_trace_path`)
**Problem:** a thin dark or colored dotted line crosses the glass, where a refracted path lands on the shared diagonal of two coplanar triangles.
**Cause:** not traced. A ray that hits the second triangle of the same face just after the first is the likely one.
**Fix:** find the cause first. If it is the double hit, step past the face or ignore a second crossing at the same distance.
**Size:** S to M
**Severity:** 4/10
**Notes:** reproduced in the last frame of `RayTracingShowcase` at 1080p, on the `TriangularPrism`; `OpticsShowcase` shows none. Also seen on a glass `Cube`.
**Status:** fixed. The cause was another one: after each hit, a path stepped 0.004 along its new direction. Near an edge that passed the next face without meeting it, so the light left the glass while its path still counted as inside. The number of dots followed the length of the step. Paths in glass now step off along the normal, by a length relative to the coordinates, which also corrects small glass objects. An antialiased pixel can be shaded for a point beside the mesh, so a path which has just entered may meet the outside of the same solid once more, and passes it. A 1080p frame of four dispersive spheres takes 47.5 ms instead of 43.6 ms. Tested in `tests/test_renderer_rust.py`.

### B-120: Triangle-list surfaces do not support the grid methods
**File(s):** `phanimlib/mobject/types/surface.py` (`SurfaceMesh`, `uv_to_point`, `get_unit_normals`)
**Problem:** `SurfaceMesh`, `uv_to_point` and `get_unit_normals` raise `cannot reshape array ... into shape (0,0,3)` for an `ImplicitSurface`, a `Cube`, a `TriangularPrism`, or an imported model.
**Cause:** they reshape the points to the resolution, which is `(0, 0)` for these.
**Fix:** draw the triangle edges in `SurfaceMesh`, take normals from the triangles, and raise a clear error in `uv_to_point`.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced. `ShowCreation` had the same problem and now reveals triangles in their order.
**Status:** fixed as proposed. `SurfaceMesh` leaves out the edges inside flat faces, so a `Cube` shows its 12 edges, and draws all of them as one path. Tested in `tests/test_mobject.py`.

### S-26: `render_frame` is one very long function
**File(s):** `crates/phanim-render/src/renderer.rs` (`render_frame`)
**Problem:** it handles targets, effects, draw state, grouping, uploads, bind groups, acceleration structures, bundling and every pass. Correctness depends on the order in which `stale`, `regroup`, `invalidated` and `any_invalidated` are set and read. The `is_fixed_in_frame` read appears three times, and in a multi-member run `moved = offset != leader.data_offset` is always false, because the member loop has already written the leader's offset.
**Cause:** every stage of a frame was added to the same function.
**Fix:** split it into stages (sync draws, group, upload, bind, select bundle, record) which return explicit change flags.
**Size:** L
**Severity:** 6/10
**Notes:** it was 924 lines at the time of the audit. The fixed B-73 and B-74 both came from the flag ordering.
**Status:** fixed as proposed, see `PLANS/RENDER_FRAME_STAGES.md`. The stages are in `crates/phanim-render/src/frame/`, and each returns what it changed (`Changes`). An error in the middle of a frame makes the bundle stale. Tested in `tests/test_renderer_rust.py`, and in `crates/phanim-render/src/frame/upload.rs` for a merged run that moves, which cannot be reached from Python.

### B-151: Fixing a filled shape in frame kept its old render bundle
**File(s):** `crates/phanim-render/src/renderer.rs` (`render_frame`)
**Problem:** a 2D shape that was fixed in frame after its bundle had been recorded still wrote depth, and hid depth-tested objects drawn after it.
**Cause:** whether a draw writes depth depends on `is_fixed_in_frame`, but a changed uniform only regrouped the draws.
**Fix:** record the commands again when it changes.
**Size:** S
**Severity:** 3/10
**Notes:** found while fixing S-26.
**Status:** fixed as proposed, in `crates/phanim-render/src/frame/sync.rs`. Tested in `tests/test_renderer_rust.py`.

### D-04: SSGI v1 uses lit color as its albedo proxy and only sees the frame
**File(s):** `crates/phanim-render/src/postprocess.rs`, `phanimlib/shaders/postprocess/ssgi_*.wgsl`
**Problem:** very bright or dark materials can be over- or under-lit, and there are no off-screen light sources or reflections.
**Cause:** the screen-space GI tier has no G-buffer, so indirect light is multiplied by normalized lit color rather than true albedo, and rays only hit visible on-screen surfaces.
**Fix:** replace SSGI as planned in `PLANS/RASTER_UPGRADE.md` (recommended): shaders multiply indirect light by their true albedo, without a G-buffer. The alternative is a G-buffer across every pipeline, which custom shader styles would have to support.
**Size:** L
**Severity:** 4/10
**Notes:** the documented approximation for the non-RT tier, not a regression: GI is off by default.
**Status:** fixed as proposed: SSGI is replaced by voxel GI (`Camera.set_pbr_quality`), which uses the true albedo and sees what is outside the frame. Reflections follow in phase V of the plan. Tested in `tests/test_voxel_gi.py`.

### P-48: The shadow cones of moving scenes are fitted in Python on every frame
**File(s):** `phanimlib/renderer/lighting.py` (`_narrowest_cone`, `_light_axes`), `phanimlib/renderer/rust_backend.py` (`_caster_corners`)
**Problem:** with shadows, `CyberpunkStreet` needs 15.5 ms on the CPU for each frame of the preview, and 7.4 without a `pbr_quality`. So it only just reaches 60 fps, whatever the GPU does.
**Cause:** whenever anything moves, the box of each caster that changed is worked out from its points, and each of the three lights tries up to 16 cones around the corners of all boxes. Both are Python loops over small NumPy calls.
**Fix:** move the fit to `phanim-core`, with the boxes of the casters as its input (recommended, it is pure math without other dependencies). Or find the box of a moved caster from its box in the mesh's own coordinates, which only saves the first half.
**Size:** M
**Severity:** 5/10
**Notes:** profiled in the preview at 1080p during phase VI of `PLANS/FAST_GI.md`.
**Status:** fixed as recommended: `crates/phanim-core/src/shadow.rs` fits the cones, and reads the boxes of casters straight from what is recorded. A recorded frame of the street takes 9.7 ms on the CPU instead of 14.9. The cones are the same ones, compared for 5,000 random sets of casters. Tested in `tests/test_shadows.py`.

### P-49: The preview shows 57 pictures in a second instead of 60
**File(s):** `phanimlib/scene/timeline.py` (`_pace_frame`)
**Problem:** playback leaves out about 3 of 60 frames in each second, also for scenes that need only half of the time.
**Cause:** each frame sleeps for what is left of its own 1/60 s. The sleep always ends a little late, and the next frame starts to count only then, so the delays add up.
**Fix:** count from a deadline that moves on by 1/60 s with each frame, and start again when it is missed by more than one.
**Size:** S
**Severity:** 3/10
**Notes:** measured in the preview at 1080p during phase VI of `PLANS/FAST_GI.md`: 57.3 fps while 9 of 17 ms were spent waiting.
**Status:** fixed as proposed, except that missed pictures are left out instead of starting again, so that pictures stay in step with the frames of the video. Playback also reads a finer clock, as `time.time()` moves in steps of 1 to 16 ms on Windows. The loop now runs at 60.0 fps with 4 to 15.5 ms of work, instead of 57.5. Measured without a window. Tested in `tests/test_timeline.py`.

### P-50: Every image texture asks for its file's date on every frame
**File(s):** `phanimlib/renderer/rust_backend.py` (`_describe_texture`, `_file_signature`)
**Problem:** the five textures of the helmet in `CyberpunkStreet` cost 0.8 ms on the CPU in each frame, of 9.7 in all.
**Cause:** `os.stat` runs for each `ImageFile` whenever it is drawn, so that an edited image shows at once. It takes 0.17 ms on Windows.
**Fix:** ask for each file at most a few times in a second.
**Size:** S
**Severity:** 3/10
**Notes:** profiled while fixing P-48.
**Status:** fixed as proposed, four times in a second and only in the preview. A render still asks on every frame, since its frames must not depend on how fast it is. Tested in `tests/test_renderer_rust.py`.

### B-153: The public API fixture lacks three example scenes
**File(s):** `tests/fixtures/public_api.json`, `example_scenes/`
**Problem:** `test_fixture_file_is_current` fails: `Boxes`, `CyberpunkStreet` and `RT_CyberpunkStreet` are not in the fixture.
**Cause:** the scenes were added without recording the fixture again.
**Fix:** run `uv run python tests/tools/record_public_api.py`, if all three are meant to be public example scenes.
**Size:** S
**Severity:** 1/10
**Notes:** found during phase II of `PLANS/FAST_GI.md`. Users are not affected.
**Status:** fixed as proposed. The two streets are listed in `example_scenes/README.md`, and `Boxes` is a public helper like `FireShader`. Everything else that changed in the fixture is what the example scenes use, not the API of `phanimlib`.

### B-155: Closing the preview in the middle of a frame can print an error
**File(s):** `phanimlib/scene/scene.py` (`draw_frame`), `crates/phanim-window/src/host.rs` (`present_texture`, `present_rgba`)
**Problem:** closing the window during playback sometimes ends with "window host stopped while presenting" and a traceback, instead of a normal exit.
**Cause:** `draw_frame` checks whether the window is closing before it draws. If it closes after that, the window thread is gone when the frame is presented, which counts as an error.
**Fix:** let both present calls succeed without doing anything once the window is closed. The next `draw_frame` then ends the scene as usual.
**Size:** S
**Severity:** 2/10
**Notes:** found during phase I of `PLANS/DEBUG_WINDOW.md`. It came up once in about 30 closes. The cause comes from reading the code.
**Status:** fixed as proposed, during phase IV of `PLANS/DEBUG_WINDOW.md`, and for every other command to the window too. With the debug window open it came up in 7 of 10 closes during playback of `CyberpunkStreet`, and in none of 15 since. A window thread that fails still raises. There is no test, as it takes a real window.

### B-93: glTF `alphaMode: BLEND` is drawn opaque
**File(s):** `phanimlib/mobject/types/three_d_model.py`, `crates/phanim-render/src/renderer.rs`
**Problem:** BLEND materials are drawn opaque, with a warning, and BLEND draw-order sorting is not applied to glTF surfaces.
**Cause:** sorted transparency for glTF surfaces is deferred.
**Fix:** route BLEND materials through the sorted transparent path once it exists.
**Size:** M
**Severity:** 3/10
**Notes:** phase VI of `PLANS/RASTER_UPGRADE.md` settles this.
**Status:** fixed as proposed, during that phase. `test_surfaces_that_blend_are_drawn_from_far_to_near` in `tests/test_glass.py` holds it.

### B-157: Ray-traced panes behind other glass bent light
**File(s):** `phanimlib/shaders/inserts/pbr_rt.wgsl` (`pbr_rt_trace_path`)
**Problem:** what was seen through two `Square3D` panes, one behind the other, was moved to the side. `USAGE/ray-tracing.md` says that a pane does not bend light.
**Cause:** the first pane was right, but a pane that a ray met later refracted it like the surface of a solid.
**Fix:** only change the direction at closed surfaces.
**Size:** S
**Severity:** 3/10
**Notes:** found and fixed during phase VI of `PLANS/RASTER_UPGRADE.md`, since the reference picture for glass had it.
**Status:** fixed as proposed.

### B-158: A wall on the side of `gi_bounds` lets light through in patches
**File(s):** `phanimlib/renderer/pbr_quality.py` (`place_voxels`), `phanimlib/camera/camera.py` (`set_pbr_quality`)
**Problem:** with bounds that fit a room exactly, a wall that lies on a side of the cube gets pale bands with hard edges. In `PBRGallery` with `gi_bounds=([-5, 0, 4], 20)` they cross the back wall at y = 10. A size of 22 is clean, and so are automatic bounds.
**Cause:** cones only use a cube for points within it, and a point on its side can be outside by a rounding error. It then found no cube at all and saw the whole sky. Walls on a side were also partly missing in the voxels. A closed room with exact bounds got 57 to 96% of the ambient light outside.
**Fix:** let `place_voxels` make the cube larger than the given bounds by a voxel or two on each side. It moves the voxels of every scene with bounds, so goldens and the errors of `bench_raster_pbr.py` have to be recorded again.
**Size:** S
**Severity:** 4/10
**Notes:** found during phase VII of `PLANS/RASTER_UPGRADE.md`.
**Status:** fixed as proposed, with two voxels (`BOUNDS_MARGIN`). More made no steady difference. `test_walls_on_the_sides_of_the_bounds_block_light` in `tests/test_voxel_gi.py` holds it. No golden uses bounds, so none changed.

### P-47: Each new `Text` string takes about 20 seconds
**File(s):** `phanimlib/mobject/svg/text_mobject.py` (`markup_to_svg`)
**Problem:** a scene with a few uncached `Text` objects seems to hang before it starts. Cached strings are instant.
**Cause:** the time is spent inside `manimpango.MarkupUtils.text2svg`, also for the second and third string of one process. Probably Pango scans all installed fonts again on each call; that is not confirmed.
**Fix:** confirm the font scan first. If it is that, keep one font map for the process, or lay out `Text` with the built-in Typst engine, which draws a new string in about 0.5 s including its start.
**Size:** M
**Severity:** 6/10
**Notes:** measured on the development machine: 15 to 26 s for each of seven strings of one or two letters. Single CJK letters in Microsoft YaHei and MS Gothic did not finish in 25 s. Other machines were not tried. Found while writing `CyberpunkStreet`, which uses `Typst` for this reason.
**Status:** fixed. Pango did not scan again by itself: `manimpango` added the six bundled fonts to the font map on each call, and each one made it read all installed fonts (2 s with 1,200 of them). Each is now added once, only when a string names its family and it is not installed. The first new string of a process takes 2 s, or 10 s where Fira Sans has to be added next to that many fonts, and later ones about 0.01 s. `test_a_bundled_font_is_added_to_the_font_map_once` in `tests/test_import_rust.py` holds it.

### B-119: Closure numbers of a lowered field are frozen
**File(s):** `phanimlib/_engine/expr.py` (`_Lowerer`)
**Problem:** a field reads `a` from outside; after `a = 5` the drawn field still uses the first value, without a warning.
**Cause:** a plain number found in a closure or in the globals is written into the program as a constant. Only trackers, dicts and such become bindings. The module docstring states it, `USAGE/` does not.
**Fix:** make names from outside bindings too (recommended, a binding costs one read per evaluation), or document that a `ValueTracker` is needed.
**Size:** M
**Severity:** 5/10
**Notes:** reproduced.
**Status:** fixed; numbers from closures and globals are bindings too. Reassigned names of objects and subscript keys, which were also kept from the first call, are now looked up each time. `test_outside_names_are_read_at_every_call` in `tests/test_engine_expr.py` holds it.

### B-90: An integrated AMD GPU loses its device with ray tracing
**File(s):** unknown; seen through ray-traced scenes
**Problem:** Vulkan reports the device as lost, and every later call fails with "buffer map failed".
**Cause:** unknown. Neither Windows nor wgpu gives a reason.
**Fix:** try a newer driver and the DX12 backend first.
**Size:** ?
**Severity:** 5/10
**Notes:** on "AMD Radeon(TM) Graphics" (driver 24.10.38), `PHANIM_GPU_ADAPTER=amd`: `bench_raster_pbr.py` failed in most runs with the removed SSGI and SSAO, and the ray tracing tests fail after a while. Frames without either were never affected, also not with voxel GI on every quality level. Not seen on the RTX 4060.
**Status:** fixed. There were two causes. Shadow and AO rays used a test for occluders and then a second query that walks through see-through surfaces; compiled together, this made the GPU hang for 5 seconds until Windows reset it, in any scene with such rays. `pbr_rt_shadow_transmittance` now does both with one query, which also made shadows through glass 21 to 27% faster on the RTX 4060. The losses that were left, in the denoiser of antialiased frames, were B-156. The ray tracing tests now pass on that GPU, all in one process. A lost device is also reported as such.

### B-156: The AMD GPU can be lost after a frame with reflections and antialiasing
**File(s):** `crates/phanim-render/src/reflections.rs` (`encode`), `phanimlib/shaders/reflection_data.wgsl`, `tests/test_reflections.py`
**Problem:** on the integrated AMD GPU (driver 24.10.38), `test_reflections.py` often fails with "buffer map failed" when the whole file runs, since the device is lost. Each test passes by itself, and so do animations of 90 frames on `medium` and `high`. It does not happen on the RTX 4060.
**Cause:** not known. It takes about 12 frames without antialiasing on `low` and `medium`, then one with 4 samples and reflections. The next frame with 4 samples is lost, with or without reflections. It goes away if `reflection_data.wgsl` reads neither of its multisampled textures, and is the same with Vulkan and DirectX 12, so it may be the driver.
**Fix:** try a newer driver first. If that does not help, read the samples in a compute shader, or let the scene pass resolve what the shader needs. Also handle a lost device with a clear message.
**Size:** M
**Severity:** 4/10
**Notes:** found during phase V of `PLANS/RASTER_UPGRADE.md`. To reproduce: `PHANIM_GPU_ADAPTER=amd`, then run `test_a_closed_room_reflects_no_ambient_light` and `test_a_mirror_shows_what_stands_on_it` together. `reflections=False` avoids it.
**Status:** fixed in another way than proposed, still with driver 24.10.38. AMD's driver finds the samples of a multisampled texture with a second descriptor, in a copy of the descriptors 4 GiB above them. Closing any device of the process takes that copy away from the others, and the next shader that reads a multisampled texture causes a page fault (seen with the DRED data of DirectX 12). The tests opened and closed a device to look for a GPU, and closing the debug window would do the same in a preview (not tried). Devices of AMD's GPUs are now never closed, and renderers without a window share one (`crates/phanim-render/src/device.rs`). All tests ran on that GPU in one process without a loss; those that fail there compare with goldens or sizes of the RTX 4060. The fix was tried with Vulkan only.

### S-28: Draws and effects cross the FFI as long positional tuples
**File(s):** `phanimlib/renderer/rust_backend.py`, `crates/phanim-python/src/renderer.rs`
**Problem:** a draw has 15 positions, effects depend on position, and `_material_by_uid` holds seven values while its annotation lists six. Its validity check is written twice (`draw` and `_material_for`).
**Cause:** plain tuples are used as records.
**Fix:** a small `#[pyclass]` draw record and named effect structs, and one validity check.
**Size:** M
**Severity:** 4/10
**Notes:** also enables the rest of P-27.
**Status:** fixed as proposed. Draws, their textures and effects are named records with keyword arguments (`Draw`, `DrawLook`, `DrawTexture` and `PostEffect` in `crates/phanim-python/src/draw.rs`), and the sky is a `Draw` too. `_KnownMaterial.fits` is the one validity check. The renderer itself now says which bytes it already has (`Renderer::held_versions`), so Python no longer keeps a second list of what was sent.

### P-27: Every mobject is inspected in Python on every frame, even a static one
**File(s):** `phanimlib/renderer/rust_backend.py` (`_live_item`, `_submit`)
**Problem:** frame time grows with the number of mobjects, even when nothing changes.
**Cause:** the draw list is cached, but each frame still reads the settings and versions of every mobject into a `DrawItem`, checks its material, and builds a 15-element tuple.
**Fix:** send only changed draws and let Rust keep the rest.
**Size:** M
**Severity:** 5/10
**Notes:** measured: 1,000 static squares take 4.3 ms, 1.8 ms of it to describe them. The first step is done: the PBR group and PBR state of a surface are remembered, which took 1,000 spheres in nested groups from 9.6 to 4.9 ms. What is left needs S-28.
**Status:** fixed in a similar way to what was proposed. Python keeps the `Draw` of every mobject between frames. `_collect` only describes those again which had an attribute assigned, and Rust compares the versions of all others in one call (`refresh_draws`). The list is still passed whole, but is the same object while nothing changes. Per frame, 1,000 still squares went from 4.4 to 1.3 ms (describing them from 1.9 to 0.1 ms), and 1,000 still spheres in nested groups from 6.1 to 1.4 ms (3.0 to 0.05 ms). `test_a_change_reaches_a_recorded_bundle` and `test_pbr.py` hold that changes still arrive.

### B-129: Typst packages cannot be imported
**File(s):** `crates/phanim-import/` (Typst world)
**Problem:** `#import "@preview/..."` fails with `file not found (searched at /typst.toml)`.
**Cause:** the world resolves only local files.
**Fix:** read packages from the Typst cache folder and download missing ones, or say in the error and in `USAGE/` that packages are not supported.
**Size:** M
**Severity:** 4/10
**Notes:** reproduced.
**Status:** fixed as proposed. Packages come from the folders of the Typst command line, and missing ones of `@preview` are downloaded into its cache. The downloader is our own (`PackageDownloader` in `crates/phanim-import/src/typst.rs`), since that of `typst-kit` needs OpenSSL on Linux. Other local files still cannot be imported.

### B-155: Metals next to each other reflect each other too dark
**File(s):** `phanimlib/shaders/inserts/voxel_store.wgsl` (`pbr_voxel_lighting`), `phanimlib/shaders/voxel_light.wgsl` (`store_light`)
**Problem:** on `medium` and `high`, polished balls that nearly touch show dark patches where they reflect each other. In `metals` of `bench_raster_pbr.py` the error is 14.5 with these reflections, and 9.2 with only the sky.
**Cause:** voxels store a metal as a matte surface of its color, which does not reflect the sky like a mirror does. In narrow gaps, most of what it gets has bounced more often than the voxels follow: a white ball in a gap of 0.1 has 0.04 of the light on `medium`, and 0.15 with the third bounce of `high`.
**Fix:** store how metallic a voxel is, and add the sky that its normal reflects towards the cone. A guess at the missing bounces alone lowers it by only 0.2.
**Size:** M
**Severity:** 4/10
**Notes:** found during phase V of `PLANS/RASTER_UPGRADE.md`. What the screen shows of a ball is right, but its own reflections come from the voxels. `reflections=False` avoids it.
**Status:** fixed in a similar way to what was proposed. Voxels keep how metallic they are, and the coarser levels have the color and the normal of metals. A cone of a reflection that meets a metal is turned by it and traced again, up to twice, so it finds the sky or whatever else is there. On the RTX 4060, the error of `metals` went from 14.1 to 11.2 on `medium` and from 12.7 to 10.5 on `high`, for 0.2 to 0.4 ms more at 1080p and about 35 MiB on `medium`. A first try had stored what a metal mirrors along six directions, which only gave 13.3. Diffuse light and glass still see metals as matte. What is left is B-160.
