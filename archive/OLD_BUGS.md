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
**Status:** fixed as proposed, in `PLAN.md` (`RTAtrousGolden` was recorded again).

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
