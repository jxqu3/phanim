# Plan: PBR materials, optional ray tracing, glTF import and spectral optics

Status: **approved. Phases 0-7 complete; 8A-8C complete (2026-12-22); 8C.1-8C.4 complete (2026-12-23).**
The previous contents of `PLAN.md` were removed on request; this document
replaces them.

This plan builds on what the Rust engine already does: one forward render pass,
procedural geometry generated in shaders from mobject records, a generic
material system, and a per-frame uniform block. It is written so each phase is
independently shippable and the default look of existing scenes never changes.

---

## 1. Summary and priority

| Priority | Phase | Result |
| --- | --- | --- |
| P0 | 0 | A PBR showcase scene that defines the target look |
| P0 | 1 | A real PBR shading path for 3D surfaces, opt-in per mobject |
| P1 | 2 | `PBRGroup` shading scope plus per-object `PBRMaterial` |
| P1 | 3 | Raster shadow maps: game-engine-style shadows without RT |
| P1 | 4 | glTF/GLB import mapped onto the PBR material model |
| P2 | 5 | Screen-space global illumination (and SSAO) as the non-RT GI tier |
| P2 | 6 | Optional hardware ray-query shadows and AO (better than the raster tier) |
| P3 | 7 | Optional ray-query reflections and refraction |
| P4 | 8 | HDR target and approximate spectral optics (dispersion, gratings) |
| P4 | 9 | Documentation, benchmarks, cleanup |

The intended user model is the EEVEE one: **PBR is the base material model;
ray tracing is an optional quality tier that only turns on when the user asks
and the GPU supports it.** A machine without RT hardware still gets PBR, plus
the cheaper lighting tiers: raster shadow maps (phase 3) and screen-space
global illumination (phase 5). RT then improves on those rather than being the
only way to get shadows or indirect light.

---

## 2. Constraints and non-goals

### 2.1 Non-negotiable constraints

1. **3D only.** PBR and RT affect `Surface`-family drawings (and explicit
   opt-ins). 2D mobjects, vector fills/strokes, text, images, videos, skyboxes
   and fixed-in-frame objects keep the legacy lighting path unchanged.
2. **Depth is independent of shading.** Everything that is depth tested still
   writes depth and occludes, whether or not it is PBR or RT eligible. A vector
   square in front of a sphere still hides it.
3. **Opt-in.** A scene that does not ask for PBR renders exactly as it does
   today; existing golden renders must not change.
4. **Graceful fallback.** No RT hardware means PBR still works, with the RT
   settings ignored (a warning is logged, nothing fails).
5. **No commits, tags, pushes or publishes.** Implementation happens on the
   user's request, in the repo, with docs updated as AGENTS.md requires.

### 2.2 Non-goals

- Ray-traced primary visibility (replacing rasterization). The vector/stencil
  drawing system makes this a rewrite, not a feature.
- Wave-optics diffraction (double-slit fringes, Airy patterns, speckle) as a
  ray-tracing result. A separate illustrative layer may come later.
- Full path tracing, participating media, real-time global illumination.
- glTF animation, skinning, morph targets, Draco compression, KTX2 textures.
- Changing the default color pipeline for non-PBR scenes.

---

## 3. Current state the plan builds on

Facts verified in this checkout:

- Lighting is centralized in `phanimlib/shaders/inserts/finalize_color.wgsl`:
  `finalize_color()` calls `add_light()`, which applies key/fill/rim point
  lights plus ambient using `mob.shading = (reflectiveness, gloss, shadow)`.
- `surface.wgsl`, `fill.wgsl` and `stroke.wgsl` call `finalize_color()` in the
  **vertex** shader. `textured_surface.wgsl` and `true_dot.wgsl` already call it
  in the fragment shader. `planet.wgsl` and `star.wgsl` do their own lighting
  and never call it.
- Light positions and colors are frame-wide uniforms
  (`phanimlib/camera/camera.py` `FRAME_UNIFORMS`, mirrored by
  `inserts/frame_uniforms.wgsl`).
- The color target is `Rgba8Unorm` with straight alpha blending; there is no
  HDR target, no tone mapping and no sRGB conversion (`crates/phanim-render/src/pipeline.rs`).
- Mobject kinds select drawing classes: `Surface` uses `SurfaceDrawing`,
  `VMobject` uses `VDrawing`, everything else (images, videos, dots, fractals,
  skyboxes) uses the generic `Drawing` (`phanimlib/renderer/drawing.py`).
  `Cube` faces are `Square3D`, which is a `Surface`, so a room of walls can be
  PBR; `VCube` is a `VGroup` and cannot.
- `ImageMobject` and `VideoMobject` are unlit textured quads (`image.wgsl`,
  `video.wgsl` never call `finalize_color`). `TexturedSurface` is the 3D surface
  with an image texture.
- Materials are compiled per (drawing class, shader file, data dtype, uniform
  dtype, texture kinds, shader code replacements, vertex counts)
  (`phanimlib/renderer/rust_backend.py` `_material_for`).
- The Rust renderer has a single color target, a depth/stencil attachment and
  no compute passes (`crates/phanim-render/src/renderer.rs`).
- Geometry is generated in shaders from records: `surface_mesh.wgsl` expands
  a grid, `stroke.wgsl` expands beziers, `fill.wgsl` relies on stencil winding.
  Pipelines declare no vertex buffers (`crates/phanim-render/src/pipeline.rs`).
- `wgpu 31.0.1` is the GPU layer. `EXPERIMENTAL_RAY_QUERY` is exposed on
  Vulkan, DX12 (DXR 1.1 + SM 6.5) and Metal; `EXPERIMENTAL_RAY_TRACING_PIPELINES`
  is only wired for Vulkan in `wgpu-hal`. `Renderer::new` currently requests
  default device features.
- `ThreeDModel` already imports OBJ through `trimesh` + `pywavefront`
  (`phanimlib/mobject/types/surface.py`), with `TexturedGeometry` as the
  triangle-list surface. There is no glTF path and no Rust mesh importer.

---

## 4. Architecture

### 4.1 Material model selection

`finalize_color.wgsl` stays the single lighting choke point. Add a per-mobject
selector:

```
pbr_params   = (metallic, roughness, specular, model)
pbr_emission = (r, g, b, strength)
pbr_options  = (rt_shadows, rt_ao, rt_reflections, sample_seed)
```

- `model == 0`: the existing `add_light()` path, byte-for-byte unchanged.
- `model == 1`: the PBR path.
- The fields live in `COMMON_UNIFORMS` so every shader that includes
  `finalize_color.wgsl` compiles. The cost is 48 bytes per mobject uniform
  block. A narrower layout (options only on surface dtypes) was considered and
  rejected for the first implementation because `Planet`, `Star` and
  `TexturedSurface` override `uniform_dtype` and would each have to remember it;
  correctness and simplicity win over 16 bytes.

`PBRGroup` sets these only on eligible members, so vectors and images keep
`model == 0`.

### 4.2 PBR shading path

New `phanimlib/shaders/inserts/pbr.wgsl` holds a small, physically motivated
library:

- `pbr_distribution_ggx`
- `pbr_geometry_smith`
- `pbr_fresnel_schlick`
- `pbr_point_light`
- `pbr_ambient` (hemisphere ambient; IBL comes later)
- `aces_tonemap` (ACES fitted; AgX can be evaluated later)
- `pbr_shade(albedo, metallic, roughness, specular, emission, point, normal)`

No new bindings in phase 1: the three existing point lights and ambient are
reused from `FrameUniforms`. Lights stay distance-independent first, matching
the existing `Light` contract; a falloff option can come later without
changing the legacy path.

`finalize_color()` is split into:

1. `apply_color_function(color, point, normal)` containing the existing
   `///// INSERT COLOR FUNCTION HERE /////` marker, so `set_color_by_code` keeps
   working;
2. `finalize_color()` calling that then either `add_light()` or `pbr_shade()`.

For PBR surfaces the lighting moves to the fragment shader:

- `surface.wgsl`: in the vertex shader, output the base color (after the color
  function) instead of the lit color when `model == 1`; in the fragment shader,
  run `pbr_shade()` with the interpolated point/normal before the existing
  fragment style placeholder. Non-PBR surfaces keep the exact current path.
- `textured_surface.wgsl`: already fragment-shaded; branch in place.
- `planet.wgsl` / `star.wgsl`: call the shared PBR functions directly (see 4.4).
- `fill.wgsl` / `stroke.wgsl`: untouched. Their `model` stays 0.

Order inside the fragment shader for PBR: base color function (vertex) →
PBR shading → style snippet → output. Legacy keeps: color function → legacy
lighting (vertex) → style snippet → output. Styles stay the last color writer
in both cases.

Double-sided surfaces need `@builtin(front_facing)` in the fragment input and a
normal flip for back faces; glTF `doubleSided` will use it.

### 4.3 `PBRGroup` as a shading scope

`PBRGroup(Group)` is a scope, not a single material:

```python
gallery = PBRGroup(ray_tracing="auto")     # enables PBR for eligible members
sphere.set_pbr_material(PBRMaterial(metallic=1.0, roughness=0.15))
gallery.add(sphere, wall)
```

- `PBRMaterial` is a value object: `metallic`, `roughness`, `specular`,
  `emission`, `emission_strength`, optional `base_color`, `name`.
- A member with its own material wins over the group default. A nested group
  inherits the parent's material unless it sets its own.
- The group mutates member uniforms on add and restores them on remove. Each
  member keeps a LIFO stack of bindings in a private attribute so nested and
  overlapping groups can be undone correctly. The stack must be rebuilt from
  the restored tree after a timeline seek; it is never the only copy of the
  state (uniforms are snapshotted by `SceneState`).
- Eligibility: `issubclass(mob.drawing_class, SurfaceDrawing)`, not
  `is_fixed_in_frame()`, and `mob.pbr_eligible` is not False. `TexturedSurface`
  defaults to ineligible (it is image-like); `Surface`, `Sphere`, `Cube`
  faces, `ImplicitSurface`, `Planet` and `Star` default eligible.
- `copy`, `_snapshot_finish_shell`, `_snapshot_extra_equal` and `become` follow
  the `Zone` pattern (`phanimlib/scene/zone.py`), because the group's material
  and membership are state outside `submobjects`.
- PBR owns `pbr_params`/`pbr_emission`, not the `style_params` slots, so it
  coexists with `ShaderStyle`; the plan explicitly does not consume a style
  slot.

`ray_tracing` is `"auto" | "on" | "off"`. `"auto"` uses RT when the renderer
reports support. The setting is per group, so a scene can have one RT gallery
and one plain PBR gallery.

### 4.4 Planet and Star as procedural PBR materials

`pbr.wgsl` exposes a material hook:

```wgsl
///// INSERT PBR MATERIAL HERE /////
// may set albedo, metallic, roughness, emission
let color = pbr_shade(albedo, metallic, roughness, specular, emission, point, normal);
```

`planet.wgsl` keeps its procedural ocean/land/ice/cloud generation, then
outputs albedo, low water roughness, high land/ice roughness, and city-light +
atmosphere emission. `star.wgsl` outputs an emission-dominated material:
blackbody color and granulation modulate emission, limb darkening stays.

`Planet.sun_direction` stays as an extra directional light passed to
`pbr_shade` (so existing Planet scenes stay continuous); scene key/fill/rim add
on top. This is a deliberate choice to revisit if it looks wrong.

### 4.5 Raster shadows and screen-space GI

These are the non-RT lighting tiers, so they work on every GPU:

- **Shadow maps** (phase 3): one depth-only pass for the key light, rendered
  with a `shadow_surface.wgsl` variant of the surface vertex logic, sampled with
  PCF in `pbr.wgsl`. The shadow matrix, enable flag and bias join the frame
  uniforms; the depth texture joins group 0. RT shadows replace this visibility
  term when a group enables them, while the raster map stays the fallback.
- **SSGI** (phase 5): a half-resolution postprocess pass reading scene color and
  depth, reconstructing normals, marching screen-space rays, then denoising and
  compositing before bloom. It has no G-buffer in v1 and uses lit color as the
  albedo proxy. PBR surfaces write a stencil bit so vectors and images are not
  tinted; they still contribute depth and block GI rays. SSAO shares the same
  inputs.
- Both are scene/camera-level effects. The only per-group lighting switch is
  `ray_tracing` on `PBRGroup`.

### 4.6 Ray tracing as an optional layer

RT is a **separate material variant**, not a runtime branch inside one shader.
WGSL containing ray-query instructions cannot be compiled on a device without
the feature, so:

- `pbr.wgsl` contains a marker `///// INSERT PBR RAY TRACING /////` which is a
  comment when RT is off.
- When a group enables RT, its members get a shader code replacement that
  inserts `pbr_rt.wgsl` (ray-query functions), and the material key changes, so
  the RT and non-RT variants are cached separately.
- `Renderer::new` requests `EXPERIMENTAL_RAY_QUERY` only when the adapter
  reports it; the capability is exposed to Python and reported by
  `engine_info()`. A request for RT on unsupported hardware logs and falls back
  to the non-RT variant.

Acceleration structures are built for eligible opaque 3D surfaces only. Vector
and image mobjects stay in the raster depth buffer but not the AS, exactly as
the "ignore them for RT, keep their depth" rule asks. The trade-off is that
they cast no ray-traced shadows or reflections.

With RT enabled, shadow rays replace the shadow-map lookup for that group
(non-RT groups keep the raster shadow map), and AO rays add a contact term that
can be blended with SSGI. SSGI itself stays useful either way: it is the only
GI on non-RT hardware and it fills in what one-bounce RT misses.

---

## 5. Phases

### Phase 0 — PBR showcase scene (the target)

**Goal:** a scene that defines what "good PBR" means before the shading code is
written, and doubles as the manual acceptance gate.

**Work:**

1. Add `PBRGallery(ThreeDScene)` to `example_scenes.py` (name can be revised).
2. Room made of `Square3D`/`Surface` walls, floor and ceiling, all matte
   (metallic 0, roughness ~0.85), so they are PBR-eligible 3D objects.
3. Three colored `Light`s through `camera.set_lighting`: warm key, cool fill,
   white rim, plus small emissive spheres as visible light markers.
4. A row of `Sphere`s with distinct materials:
   - rough white dielectric;
   - polished white dielectric;
   - brushed metal;
   - mirror metal;
   - gold metal;
   - emissive;
   - glass (kept for phase 7, shown as a placeholder until then);
   - textured glTF model (kept for phase 4).
5. A slow camera orbit and one animated light so timeline seeking and
   snapshots are exercised.
6. Write the scene against the proposed API (`PBRGroup`, `PBRMaterial`,
   `set_pbr_material`) even though it cannot run until phase 1 lands. It is the
   specification.

**Files:** `example_scenes.py`, later `USAGE.md`.

**Acceptance checklist:**

- Renders on non-RT hardware with PBR.
- Metallic spheres tint reflections; rough spheres have broad highlights;
  smooth ones have tight ones; Fresnel rim is visible at grazing angles.
- With `ray_tracing="on"` on supported hardware the same scene gains shadows.
- No vector/2D element changes appearance.

**Status (2026-12-20):** done. `PBRGallery` is in `example_scenes.py` and
renders; it applies the phase 1 PBR path directly until phase 2 adds
`PBRGroup`.

---

### Phase 1 — PBR material core

**Goal:** a per-mobject PBR shading path for 3D surfaces, opt-in and per
fragment, with the legacy path untouched.

**Work:**

1. **Uniforms.** Add `pbr_params`, `pbr_emission`, `pbr_options` to
   `COMMON_UNIFORMS`; defaults `(0, 0.5, 0.5, 0)`, `(0, 0, 0, 0)`, `(0, 0, 0, 0)`.
   Add `Mobject.set_pbr(...)`, `get_pbr()`, `set_pbr_emission(...)`. Copy/become
   and snapshots already handle uniforms generically; add tests to prove it.
2. **Shading library.** Write `inserts/pbr.wgsl` as described in 4.2. Include
   a `PBR_MATERIAL` hook. Tone map only inside the PBR path for now.
3. **Branching.** Split `finalize_color` into the color-function wrapper plus
   legacy/PBR selection. Keep the legacy code order identical.
4. **Fragment shading.** Move PBR lighting to the fragment stage in
   `surface.wgsl`; branch in `textured_surface.wgsl`. Add `front_facing`
   handling. Leave fill/stroke alone.
5. **Planet/Star.** Refactor their material tails onto the shared hook (4.4).
6. **Tests.**
   - naga validation of every generated shader (both model branches).
   - Python: uniform defaults, set/get, copy, become, snapshot seek.
   - Golden renders: existing goldens must be identical; add one new PBR
     sphere golden recorded with `tests/tools/make_goldens.py`.
   - Manual: `PBRGallery` without RT.

**Gate:** full Python suite, `cargo test --workspace`, clippy and fmt pass;
existing goldens unchanged; the PBR gallery renders and the legacy branch is
visually identical on the existing scenes.

**Risks:** fragment cost on surface-heavy scenes (only PBR surfaces pay it);
uniform block growth touching every material (mitigated by identical-output
goldens and the public API fixture).

**Status (2026-12-20):** complete. `pbr.wgsl`, the `set_pbr` mobject API, the
per-fragment surface path, the Planet/Star branches, `tests/test_pbr.py` and
`PBRMaterialGolden` are in. Rust checks pass. The Python suite has only the
seven pre-existing golden mismatches in vector/text scenes, whose goldens
predate the stroke-depth change; the new PBR golden passes.

---

### Phase 2 — `PBRGroup` scope and per-object materials

**Goal:** the container API, with correct membership, copy and timeline
semantics.

**Work:**

1. `PBRMaterial` value object (copy, interpolate, equality, repr).
2. `PBRGroup(Group)` with `default_material=None`, `ray_tracing="auto"`; `add`,
   `remove`, `insert_submobject`, `replace_submobject`, `clear`,
   `set_submobjects` maintain the member binding stack.
3. `Mobject.set_pbr_material(material)`, `get_pbr_material()`, and a group
   default; nested/overlapping groups resolve LIFO.
4. Eligibility checks and an explicit `pbr_eligible` class attribute;
   `TexturedSurface` false by default, `Surface` true.
5. `copy`, `_snapshot_finish_shell`, `_snapshot_extra_equal`, `become` hooks
   following `Zone`.
6. Documentation in `USAGE.md`; public API fixture regeneration only if the
   public surface changes.
7. Tests: add/remove/nested/multiple parents; copy/deepcopy/become; seek to
   three timeline times and compare uniform bytes; non-eligible mobjects are
   byte-identical before and after.

**Gate:** `PBRGallery` uses `PBRGroup` with at least six materials; a timeline
seek restores the exact material state; no vector mobject's uniforms changed.

**Status (2026-12-20):** complete. `PBRMaterial`, `PBRGroup`,
`Mobject.set_pbr_material` and `clear_pbr_material` are in `mobject.py`, the
gallery uses `PBRGroup`, and `tests/test_pbr.py` covers group scoping,
overrides, nesting/unwinding, copy and deep copy, fixed-in-frame exclusion and
ray-tracing mode validation. Timeline seeks restore the PBR uniform values
exactly (they are ordinary uniforms); the binding bookkeeping is refreshed on
the next group mutation rather than during the seek.

---

### Phase 3 — Raster shadow maps (the non-RT shadow tier)

**Goal:** game-engine-style shadows on every GPU. This is the baseline that
the RT phase improves on: RT shadows become an optional quality upgrade, not
the only way to get a shadow.

**Light model:**

1. Extend `Light` (`phanimlib/renderer/lighting.py`) with `shadow: bool`,
   `shadow_angle`, `shadow_distance` and `shadow_bias`. The light stays a point
   light for shading; the shadow projection is a wide spot cone aimed from the
   light toward the scene center (origin by default), which preserves the
   existing `set_lighting` API.
2. Only the key light casts shadows in v1. Point-light cube shadows (six faces
   per light) are a follow-up: three point lights would mean eighteen extra
   passes, which is not a good first trade.
3. Camera-level settings: `camera.enable_shadows(...)`, shadow resolution
   (default 2048), softness, bias. All optional; off by default so existing
   scenes are unchanged.

**Shadow pass:**

1. Add a `"shadow"` module to `SurfaceDrawing.module_specs` (`drawing.py`)
   and a depth-only pipeline builder in `crates/phanim-render/src/pipeline.rs`
   (no color target, depth attachment only).
2. `shadow_surface.wgsl` includes `mobject_uniforms.wgsl`, `read_data.wgsl`
   and `surface_mesh.wgsl`, reuses `read_surface_vertex` so grid and
   triangle-list surfaces both work, and projects with the light matrix.
3. Render all eligible opaque `SurfaceDrawing` draws into a depth texture
   before the main pass. Vectors, images and videos are excluded per the
   3D-only rule; they still write main-pass depth.
4. Shadow map: `Depth32Float` (or `Depth24Plus`), default 2048 squared,
   `RENDER_ATTACHMENT | TEXTURE_BINDING`, one map in v1, recreated on resize or
   setting changes.

**Frame state and binding:**

1. Add `shadow_view_proj` (mat4), `shadow_enabled` and `shadow_bias` to
   `FRAME_UNIFORMS` in `phanimlib/camera/camera.py` and mirror them in
   `inserts/frame_uniforms.wgsl`.
2. `FRAME_UNIFORM_SIZE` in `crates/phanim-render/src/pipeline.rs` is a
   hand-kept mirror of that dtype; update both together and add a test that
   compares the Python dtype size with the Rust constant.
3. Bind the shadow depth texture and a comparison sampler in group 0. Every
   PBR pipeline can sample it; legacy shaders simply do not declare it. Keep a
   1x1 dummy depth texture when shadows are disabled so the bind group layout
   stays stable.

**PBR shader:**

1. `pbr_shadow(point, normal, NdotL)` returns visibility in [0, 1] using
   `textureSampleCompare` with 3x3 (default) or 5x5 PCF.
2. Normal-offset bias plus slope-scaled depth bias; document the bias units.
3. Only the key light's radiance is multiplied by visibility. Fill and rim stay
   unshadowed, matching their role as artistic lights.
4. Optional `shadow_softness` widens the PCF kernel.

**Tests and gate:**

- Unit test for the light view-projection matrix and the depth range.
- Rust/Python test that a sphere writes a non-empty shadow map.
- New golden: sphere over a plane with a visible soft shadow.
- Existing scenes without shadows must be bit-identical.
- Manual: `PBRGallery` without RT has shadows.

**Gate:** the gallery shows plausible soft shadows on non-RT hardware, with no
visible acne or peter-panning in the golden scene.

**Risks:** depth bias tuning, shadow volume bounds, an extra full surface pass,
and the hand-kept `FRAME_UNIFORM_SIZE` pair.

**Status (2026-12-20):** complete. `Light` has the shadow fields and
`Camera.enable_shadows(resolution, softness)`; `shadow_surface.wgsl`,
`shadow_pipeline` and the `Renderer` depth map run before the main pass;
`pbr_shadow` does 3x3 PCF on the key light only. `ShadowGolden` is recorded
and shows a soft shadow without acne. `PBRGallery` enables shadows.
`tests/test_shadows.py` covers the matrix, uniforms, off-by-default behaviour
and GPU shadow rendering. Rust checks pass; the Python suite passes except the
same seven pre-existing vector/text golden mismatches. `PBRMaterialGolden`
was re-recorded to match the earlier PBR normal-normalization fix.

---

### Phase 4 — glTF/GLB import

**Why here:** glTF's material model is metallic-roughness PBR, so it maps onto
phase 1/2 instead of being translated twice. It comes after the raster shadow
tier so imported meshes are immediately usable in a shadowed scene, and before
RT so the AS builder has real triangle meshes to work with. It comes before RT because RT
needs real triangle meshes and the AS builder benefits from imported geometry.

**Why glTF:** it is the Khronos open standard, has a well-defined PBR material
model, supports `.glb` single-file assets, and is exported by Blender and most
tools. OBJ is already supported as a legacy path; FBX is proprietary, USD is
heavy, STL has no materials or hierarchy.

#### 4A — Rust parser and geometry

1. Add the `gltf` crate to `phanim-import` (features `import`, `names`), plus
   `serde`/`serde_json` only if the crate's types need converting. Do not add a
   Rust image decoder: return encoded image bytes and let Python's PIL decode.
2. New `crates/phanim-import/src/gltf.rs` with plain Rust structs:
   - `GltfScene { nodes, meshes, materials, textures, images }`
   - `GltfNode { name, parent, children, transform, mesh }`
   - `GltfPrimitive { positions, normals, uvs, indices, material, mode }`
   - `GltfMaterial { name, base_color_factor, metallic, roughness, emissive,
     alpha_mode, alpha_cutoff, double_sided, texture indices }`
   - `GltfImage { name, mime_type, bytes }`
3. Triangles only (`mode == 4`); skip lines/points with a clear log. Handle
   accessor component types (u8/u16/u32 indices, normalized inputs), byte
   strides and sparse accessors through the crate.
4. Keep glTF's Y-up, right-handed coordinates in Rust (spec-faithful); the
   Python wrapper converts to Phanim's Z-up frame.
5. Cache parsed scenes by canonical path + modification time, cleared on hot
   reload, following the Typst cache pattern.

#### 4B — PyO3 bridge

1. Add `import_gltf(path)` to `crates/phanim-python/src/import.rs`.
2. Return vertex data as NumPy arrays through the existing bridge helpers;
   materials and node records as small tuples/dicts; images as
   `(mime_type, bytes)`.
3. Map errors through the existing error helpers and guard panics.

#### 4C — Python model wrapper

1. Extend `get_full_three_d_model_path` to `[".gltf", ".glb", ""]`.
2. Add `GLTFModel(Group)` in a new
   `phanimlib/mobject/types/three_d_model.py`, and make `ThreeDModel` dispatch
   by suffix so the public entry stays one class.
3. One `Surface` child per primitive:
   - a `TriangleMeshSurface` using `resolution=(0, 0)`,
     `verts_per_record=1`, `SurfaceDrawing`, with data fields `point`,
     `normal`, `im_coords`, `opacity`, `rgba`;
   - the shader variant reads the stored normal through a marker replacement
     in `surface_mesh.wgsl` (`///// INSERT TRIANGLE NORMAL OVERRIDE /////`), so
     shaders without a normal field never reference `DATA_OFFSET_normal` and
     `ImplicitSurface`/`TexturedGeometry` keep working unchanged;
   - if the primitive has no normals, fall back to the existing triangle
     cross-product path.
4. Apply the node hierarchy's accumulated transforms to the primitive points
   (Mobject transforms bake into points anyway); keep node names on the
   resulting children for later manipulation.
5. Convert glTF's Y-up convention to Phanim's scene frame (one fixed
   rotation, verified with an asymmetric fixture so the sign cannot be
   guessed), then apply `set_height(height)` and `center()` like
   `ThreeDModel`.
6. Material mapping: glTF factors -> `pbr_params`/`pbr_emission` and point
   `rgba`; `base_color_factor` multiplies the texture in the shader;
   `double_sided` -> the front-facing flag; `alpha_mode` OPAQUE and MASK first
   (MASK discards), BLEND later because it needs the sorted transparent path.
7. Embedded images: write decoded bytes to a content-addressed cache file under
   the existing media/cache directory and reference them with `ImageFile`
   (PIL validates them). External URIs resolve relative to the model file.
8. `material_override` argument so a user can force one `PBRMaterial` over the
   whole model.

#### 4D — Textures and smooth materials

1. Base color and emissive textures.
2. Metallic-roughness texture (G = roughness, B = metallic, multiplied by the
   factors).
3. Normal mapping: use glTF tangents when present, otherwise derive the
   tangent frame in the fragment shader from screen-space derivatives. This
   needs the normal-map sampler and a documented tangent convention.
4. Occlusion texture multiplies ambient only.
5. Note the current sampler is one shared ClampToEdge filter per material
   (`crates/phanim-render/src/resources.rs`); glTF repeat/wrap modes are a
   follow-up, not silently ignored. Document the limitation.

#### 4E — Tests

- Rust: tiny `.gltf` and `.glb` fixtures (a cube and a triangle with material
  factors), index types, image extraction, invalid input, cache hit.
- Python: child count, bounding box/height, Y-up conversion, material mapping,
  texture cache files, copy/become/snapshot, public API.
- GPU/golden: a simple `.glb` sphere or cube with two materials; recorded only
  when an adapter exists.

**Gate:** a real exported `.glb` loads in `PBRGallery`, renders with correct
orientation and scale, and shows distinct metallic/rough textures on non-RT
hardware.

**Status (2026-12-21):** complete. `phanim-import/src/gltf.rs` (the `gltf`
crate, cache by canonical path + length + mtime, clear on hot reload) and
`_phanim.import_gltf` parse `.gltf`/`.glb` geometry, node hierarchy, materials,
textures and encoded images. `phanimlib/mobject/types/three_d_model.py` adds
`TriangleMeshSurface` and `GLTFModel`; `ThreeDModel` dispatches by suffix.
`gltf_surface.wgsl` maps glTF metallic-roughness to the PBR path with base
color, metallic-roughness, normal, emissive and occlusion textures (five fixed
slots, neutral one-pixel defaults), derivative-based tangent frame, single-sided
discard and MASK alpha cutoff. `tests/test_gltf.py` covers parser, geometry,
Y-up conversion, materials, texture cache, copy/become/snapshot and GPU render.
Known follow-ups are recorded in `BUGS.md` (wrap modes, BLEND alpha, stored
tangents, skinning/animation).

---

### Phase 5 — Screen-space global illumination (SSGI)

**Goal:** approximate indirect light and ambient occlusion from the visible
frame on any GPU. This is the non-RT GI tier; RT later improves on it instead
of being the only way to get bounce light.

**Why here:** raster shadows come first so there is direct light to bounce,
glTF gives it something interesting to bounce off, and RT comes after as the
higher-quality path. SSGI also runs on every machine and doubles as the RT
fallback.

**Inputs:**

1. Scene color before GI (the main pass output).
2. Depth. The depth texture currently has only `RENDER_ATTACHMENT` usage; add
   `TEXTURE_BINDING` so a postprocess pass can read it.
3. Reconstructed view-space normals from depth (no G-buffer in v1), plus the
   inverse view-projection derived from the existing frame `view` matrix.

**Work:**

1. Extend the postprocess bindings (`crates/phanim-render/src/postprocess.rs`)
   so an effect can read the depth texture in addition to color. Keep existing
   effects on their current layout.
2. Add a built-in `SSGI` effect in `phanimlib/renderer/postprocess.py` with
   radius, intensity, sample count, half-resolution toggle and denoise steps.
3. Algorithm v1, at half resolution:
   - reconstruct position/normal per pixel;
   - sample 4-8 cosine-weighted directions with a hash of pixel coordinates
     and a frame seed;
   - march fixed steps in screen space, comparing depth;
   - on a hit, fetch scene color and accumulate indirect radiance;
   - multiply by an albedo proxy (the normalized lit color) and intensity;
   - bilateral blur (depth-aware) and upsample;
   - composite before bloom so indirect light can bloom.
4. Albedo is the known approximation: without a G-buffer the pass only has lit
   color. v1 uses it as a proxy and documents the error. A G-buffer with
   albedo/normal/roughness is a follow-up if the look is not good enough; it
   would require a second color attachment across every pipeline and is
   deliberately out of v1.
5. Masking: PBR surfaces write a stencil bit; SSGI adds light only where the
   bit is set, so vectors and images are not tinted. They still write depth and
   can block GI rays, which is the "ignored by the system but respected for
   depth" rule. If that proves visually wrong, the stencil test can skip them
   in the depth compare as a documented option.
6. SSAO shares the same depth/normal reconstruction and is included here as a
   cheap optional effect.
7. Determinism: no temporal accumulation in v1; a fixed hash per pixel and
   frame seed makes tests reproducible.

**Tests:**

- SSGI off: bit-identical to before.
- SSGI on: golden with a generous metric tolerance; assert no NaN/Inf.
- Performance benchmark at half resolution.
- Manual: a colored wall next to a white sphere shows color bleeding and
  contact darkening.

**Gate:** visible color bleeding and AO on non-RT hardware, off by default,
and no change to existing golden renders when disabled.

**Status (2026-12-21):** complete. `SSGI` and `SSAO` live in
`phanimlib/renderer/postprocess.py`; the trace, depth-aware denoise,
stencil-masked composite and MSAA depth resolve are in
`crates/phanim-render/src/postprocess.rs` with shaders under
`phanimlib/shaders/postprocess/`. `tests/test_ssgi.py` covers the effect API,
the off path, color bleed, contact darkening, overlay masking, a hidden-fill
masking regression, MSAA/denoise modes, timeline restore and the optional
`SSGIGolden`. Rust checks pass; the Python suite has the same seven pre-existing
vector/text golden mismatches.

**Risks:** albedo-proxy over-brightening and halos, noise, normal reconstruction
at silhouettes, no off-screen light, and the extra depth binding work.

---

### Phase 6 — RT capability, shadows and AO

**Goal:** optional hardware ray-query shadows (and AO) on top of PBR, with a
clean fallback. RT shadows supersede the raster shadow map when enabled: soft
area-light shadows, no shadow-map acne or peter-panning, shadows from all
lights, and correct contact.

#### 6A — Capability and device

1. In `Renderer::new`, query `adapter.features()` and request
   `EXPERIMENTAL_RAY_QUERY` when present. Store `ray_tracing_supported`.
2. Expose it through `phanim-python` and `phanimlib`; report it from
   `engine_info()` as `ray_tracing=available|unavailable`.
3. `PBRGroup(ray_tracing="on")` without support logs and uses the non-RT
   variant.

#### 6B — Acceleration structures

New `crates/phanim-render/src/acceleration.rs`:

1. For each eligible opaque `SurfaceDrawing` draw, read its records from the
   `MobjectStore` and expand triangles on the CPU: triangle-list records are
   copied, grid surfaces use the same `SQUARE_CORNERS` table as
   `surface_mesh.wgsl` with `mob.resolution`.
2. Upload vertex (and index) buffers; build one BLAS per mobject.
3. Cache `BlasEntry { handle, data_version, triangle_count, buffers, blas }`.
   Rebuild when the data version changes; use `BuildMode::Update`/refit only
   when topology is unchanged and wgpu supports it.
4. TLAS: one instance per BLAS with identity transform (points are world-space)
   and a custom instance index identifying the mobject/material.
5. Budget: cap triangles/AS memory (proposal: 2M triangles, 128 MB) and
   disable excess instances with a single log line. Reuse buffers between
   frames.
6. No compute pass in this phase. CPU expansion is simple and testable; a
   compute expansion is a later optimization if profiling demands it.

#### 6C — Bindings and pipeline

1. Add `ray_tracing: bool` to `MaterialDesc`; `make_layouts` adds bind group 3
   with one `BindingType::AccelerationStructure` entry.
2. The renderer creates the TLAS bind group each frame after building; the
   `Recorder` sets group 3 only for RT materials (`set_bind_group(3, ...)`).
3. `phanim-python` `register_material` gains the flag; `drawing.py`'s key
   includes it so RT and non-RT materials cache separately.
4. WGSL: `enable wgpu_ray_query;` in the RT insert; `var tlas:
   acceleration_structure;` at group 3 binding 0. Validate with naga before
   writing the full shader.

#### 6D — Rays

1. `pbr_rt.wgsl`: `trace_occlusion(origin, direction, t_max) -> bool` with
   `rayQuery` (`ACCEPT_FIRST_HIT_AND_END_SEARCH`, cull mask, epsilon).
2. Shadow rays: one per point light, origin offset along the normal, `t_max`
   the distance to the light. These replace the shadow-map lookup for RT
   groups. One ray per light gives hard shadows; jittered samples over a light
   radius give the soft, realistic shadows this phase is for. Add the radius
   uniform and 4-8 samples with a fixed sequence, or start hard and add
   softness in the same phase if the budget allows.
3. AO: cosine-weighted hemisphere, fixed hash from fragment coordinates and
   `pbr_options.w`, 4-8 rays, applied to ambient only. Noise is acceptable for
   the first version; a denoise pass is a follow-up.
4. Seed the hash deterministically so tests are reproducible.

#### 6E — Tests and gate

- Rust: grid expansion counts/positions for a known 3x3 surface; triangle-list
  passthrough; AS cache invalidation; budget clamp.
- Naga: PBR and PBR+RT variants both validate.
- Python: fallback on a device without the feature; RT setting on a group does
  not touch non-eligible mobjects.
- GPU: shadowed sphere scene, skipped without an adapter; image metrics with
  generous tolerance because ray directions are deterministic but geometry is
  float.
- Manual: `PBRGallery(ray_tracing="on")` on RT hardware.

**Gate:** on RT-capable hardware the gallery gains soft, accurate shadows and
AO; on non-RT hardware the output is identical to the phase 5 result (raster
shadows and SSGI still apply) and no error is raised.

**Status (2026-12-22): 6A-6E complete.** The renderer and
the window presenter request `EXPERIMENTAL_RAY_QUERY` only when the adapter
reports it (with the adapter's limits, since the defaults leave the
acceleration-structure counts at zero), the capability reaches Python as
`ray_tracing_supported` and `engine_info()["ray_tracing"]`, and
`PBRGroup(ray_tracing="on")` logs and falls back on unsupported hardware.
`crates/phanim-render/src/acceleration.rs` expands grid and triangle-list
surfaces on the CPU, caches one BLAS per drawing by data version, rebuilds the
TLAS when a BLAS changes, and enforces the 2M-triangle / 128 MB budget. wgpu
31 has no BLAS refit, so changed geometry is fully rebuilt. Rust unit tests
cover expansion and the budget; `RayTracingAccelerationTests` covers the GPU
cache and eligibility paths; the extension reports
`acceleration_info`. Rust checks and the new tests pass, and the Python suite
keeps the same pre-existing golden and API-fixture mismatches.

**6C (2026-12-22):** `MaterialDesc.ray_tracing` selects the RT shader variant
and a pipeline layout with bind group 3 (one acceleration-structure entry);
RT materials insert `inserts/pbr_rt.wgsl` (`enable wgpu_ray_query;` hoisted to
the module top, and `var tlas: acceleration_structure;` at group 3 binding 0)
into the `///// INSERT PBR RAY TRACING /////` marker in `pbr.wgsl`. The renderer
creates a fresh TLAS bind group after building each frame and `record_batches`
sets group 3 only for RT materials; render bundles are disabled while an RT
material is active because the group 3 bind group changes with the TLAS.
`phanim-python` `register_material` and `Drawing.key` include the flag so the
RT and non-RT variants cache separately; `PBRGroup(ray_tracing=...)` only sets
it for eligible PBR surfaces. Naga validation covers both variants.

**6D (2026-12-22):** `inserts/pbr_rt.wgsl` implements `trace_occlusion`
(rayQuery with `RAY_FLAG_TERMINATE_ON_FIRST_HIT`, the naga name for DXR's
ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF cull mask and an epsilon), ray-traced
soft shadows for all three scene lights and cosine-weighted hemisphere AO.
Each light traces `pbr_rt_samples.x` fixed disk samples over
`frame.light_radii` with a deterministic per-fragment rotation, normal-offset
origins and a `t_max` at the sample distance; AO traces `pbr_rt_samples.y`
rays, scales ambient only, is opt-in via `pbr_options.y`, and hashes the
fragment position with `pbr_options.w`. `Light.radius` feeds the new
second marker in `pbr_lighting_ex` replaces the raster lighting sum with
`pbr_rt_lighting_ex` in the RT variant; `pbr_options.x` selects RT shadows
(0 falls back to the raster key-light shadow). `Light.radius` feeds the new
(existing `light_radii` frame uniform), `pbr_options` defaults to
`(1, 0, 0, 0)` so RT groups shadow by default, and `set_pbr` accepts
`rt_shadows`, `rt_ao`, `rt_reflections`, `sample_seed` and the sample counts.
The counts live in the `pbr_rt_samples` common uniform `(shadow, AO, 0, 0)`
with defaults `(8, 8, 0, 0)`; adding it after `pbr_transmission` shifts every
shader-specific uniform field by 16 bytes. Naga validates the RT lighting
variant.

**6E (2026-12-22):** Rust tests pin all nine vertex positions and all 24 indices
of a 3x3 grid expansion, the triangle-list passthrough, the budget clamp, and
naga validation of the plain and PBR+RT variants. Python tests cover RT scope on
a group (vectors and fixed mobjects keep their own PBR state and never enter
the RT path) and the unsupported-device fallback (`"on"` warns and falls back,
`"auto"` is silent); `RayTracingFallbackTests` runs on any GPU, does not require
native ray queries, and checks zero acceleration instances and
`ray_tracing_active == False` after a simulated unsupported device.
`RayTracingAccelerationTests` covers BLAS/TLAS cache invalidation and
`RayTracingShadingTests` covers RT shadows without a shadow map and
deterministic AO. `RayTracingGolden` renders a shadowed sphere on a plane with
RT shadows and AO; it requires `ray_tracing` and compares with generous
per-scene tolerances (mean 8/255, max 48/255, bad fraction 4%). The golden
harness checks `Camera.renderer.ray_tracing_supported` for the
`"ray_tracing"` requirement. The raster goldens (`PBRMaterialGolden`,
`ShadowGolden`, `SSGIGolden`) still match, and `PBRGallery` enables RT AO while
non-RT groups and the fallback render path are unchanged. The interactive
`PBRGallery` window check is manual.

---

### Phase 7 — RT reflections and refraction

**Goal:** the rest of the secondary-ray features, in increasing cost.

**Work:**

1. `RtScene` buffers: vertices, indices, per-instance material records and
   per-mobject offsets, so a hit can be shaded. Populate alongside the BLAS
   build.
2. Hit shading: interpolate normal (and UV later), fetch the instance's base
   color/roughness/metallic, evaluate a simplified PBR without further rays.
3. Reflection rays for metallic or low-roughness surfaces; jitter by roughness
   (one ray, no temporal accumulation) and blend with the ambient fallback.
4. Refraction: `transmission`, `ior`, Fresnel; trace one refracted ray through a
   single interface, with a documented approximation for nested media. This is
   the prerequisite for spectral dispersion.
5. Optional denoise: a postprocess pass (the effect system already runs
   multiple full-screen passes) or a spatial blur weighted by depth/normal.
6. Tests: hit data mapping, instance lookup, fallback for transparent
   non-RT mobjects; manual showcase with a mirror and a glass sphere.

**Gate:** mirror sphere reflects the room and neighbouring spheres; glass
sphere shows a plausible refraction; RT off is unchanged.

**Status (2026-12-22): complete.** The acceleration structures now also keep a
shader-readable hit scene: `RtScene` holds position+normal vertices, global
triangle indices, per-instance material records (`base_color`, metallic,
roughness, specular, transmission, IOR) and per-instance index/vertex ranges in
TLAS custom-index order. Normals come from the grid finite-difference rule for
surfaces, stored triangle normals for glTF meshes, or the geometric face normal
when a stored normal is missing or degenerate. Unit tests cover normal
sampling, material extraction and the instance/primitive/barycentric lookup.
Bind group 3 adds four read-only storage bindings after the TLAS. The RT shader
traces closest hits with a candidate/confirm ray-query loop, interpolates the
hit normal, and shades with simplified direct light plus ambient (no secondary
shadow rays). `pbr_options.z` enables deterministic reflection rays for
metallic or low-roughness surfaces: smooth surfaces use one ray, and rough
surfaces average a configurable number of disk samples over a roughness-sized
cone (`set_pbr(rt_reflection_samples=...)`, clamped to 1..32, default 16) with
the studio environment on a miss. `set_pbr(rt_shadow_samples=...)` and
`set_pbr(rt_ao_samples=...)` (also 1..32) select the shadow and AO counts in
`pbr_rt_samples`. `pbr_transmission` (new common uniform, set
by `set_pbr(transmission=..., ior=...)` and `PBRMaterial`, with the sample
count in its third component) traces one refracted ray
through a single interface with Fresnel blending and skips up to two
transmissive hits, a documented approximation for nested media. Raster shaders
ignore the transmission uniform, so RT-off renders stay identical. GPU tests
cover mirror reflections, hit-instance color, rough-reflection sample
blurring, glass refraction, determinism and the non-RT transparent fallback. `example_scenes.py RayTracingShowcase` is the
manual mirror/glass showcase; a headless snapshot was checked and shows the
mirror reflecting the room and neighbouring spheres and the glass sphere
refracting the wall and floor. The interactive window check is manual.

RT frames also run an automatic deterministic edge-preserving spatial denoise
before user post-processing: `postprocess/rt_denoise.wgsl` runs one edge-aware
bilateral iteration guided by depth (tangent-plane and relative depth,
tolerances scaled by pixel footprint), reconstructed normal and color range,
masked to PBR pixels with the existing stencil bit. `Renderer::render_frame`
inserts an internal `EffectDesc::RtDenoise` at the front of the effect chain
while ray tracing is active; an explicit Python `RTDenoise` settings effect
configures it (and a disabled one removes it for raw RT output), and non-RT
frames ignore it. Defaults are two passes, radius 2, color sigma 0.15,
spatial sigma 1.3, color floor 0 and strength 1. `PostProcessCache` chains the
passes through two single-sample ping-pong textures; each pass copies its input
so non-PBR pixels stay unchanged, and the final pass writes the effect output.
MSAA frames resolve depth into the GI depth target and use the MSAA color
attachment with the single-sample ping-pong/output view as the resolve target;
single-sample frames copy depth with `depth_copy.wgsl`, because the filter pass
attaches the scene depth-stencil for the stencil test. The pass is deterministic
(no temporal history) and keeps RT-off frames unchanged. Python exposes
`RTDenoise(passes, radius, color_sigma, spatial_sigma, color_floor, strength,
enabled)` with setters, `get_params`, timeline state and `phanimlib` export;
ray sample counts are adjustable through `set_pbr(rt_shadow_samples=...,
rt_ao_samples=..., rt_reflection_samples=...)` (defaults 8/8/16).
`RayTracingShadingTests` checks rough-mirror smoothing, explicit tuning and
disable, non-RT ignore, and determinism with MSAA, multi-pass passes and SSGI;
`RayTracingGolden` is recorded with the new defaults.

---

### Phase 8 — HDR and spectral optics (optional, later)

**Goal:** approximate spectral dispersion for optics demos, not wave optics.

#### 8A — HDR color pipeline

1. Render target `Rgba16Float` for the main pass (or an optional HDR mode).
2. Tone map in `composite.wgsl`/`present.wgsl`; convert to RGBA8 for readback,
   video encoding and golden tests.
3. Update `readback.rs`, the frame writer, and all golden tooling; keep an
   LDR compatibility mode so existing goldens still pass.

#### 8B — Spectral sampling

1. N wavelength bands per ray (proposal: 8, configurable), stratified.
2. CIE 1931 color-matching LUT as a small 2D texture (the existing texture
   binding system carries it), converting spectral radiance to linear RGB.
3. Wavelength-dependent IOR via Cauchy (`n(λ) = A + B/λ²`) or an Abbe number;
   wavelength-dependent absorption for colored glass.
4. Accumulate to linear RGB and tone map once at the end.

#### 8C — Optical materials

1. `DispersionMaterial(ior, abbe, absorption)` for prisms and rainbows.
2. `GratingMaterial(spacing, orders, efficiency)` that spawns rays into orders
   from the grating equation `mλ = d(sin θ_i − sin θ_m)`; physically motivated
   angular spread, explicitly not a wave simulation.
3. `ThinFilmMaterial(thickness, ior)` with analytic per-wavelength
   reflectance.

#### 8D — Wave-optics visualization (separate, not RT)

Interference fringes, Airy patterns and double-slit results are analytic or
solved in a small 2D field simulation and composited as a clearly labeled
illustrative layer. They are not presented as ray-tracing output.

**Gate:** a prism rainbow and a grating demo look right and are documented as
approximations; no claim of true diffraction.

#### Detailed implementation plan (proposed 2026-12-22)

**Readiness.** Phases 0-7 are complete, so nothing blocks phase 8. Phase 8 is
opt-in; the LDR path must stay bit-identical. The seven pre-existing golden
mismatches are unrelated and remain the baseline.

**Current state (verified).** `COLOR_FORMAT` is `Rgba8Unorm`
(`crates/phanim-render/src/pipeline.rs`). `RenderTargets` creates every scene
and post-processing texture from it (`targets.rs`). PBR tone maps and gamma
encodes in `pbr_finish` (`phanimlib/shaders/inserts/pbr.wgsl`). `readback.rs`
and `ReadbackRing` assume 4 bytes per pixel, and the window presenter's frame
texture is `Rgba8Unorm` (`presenter.rs`). There is no HDR/exposure setting.

**8A steps (first gate, do only this until it passes):**

1. Add an opt-in camera API: `Camera.enable_hdr(exposure=1.0)` /
   `disable_hdr()`, stored on `Camera` and passed with each draw call to
   `RustEngineRenderer` (a new `hdr`/`exposure` argument through
   `phanim-python`). Default off.
2. Add `HDR_COLOR_FORMAT = Rgba16Float`; `RenderTargets::new` takes the scene
   format. In HDR mode the scene, MSAA and post textures are `Rgba16Float`;
   the final output texture stays `Rgba8Unorm` so readback, video, present and
   goldens keep their 4-byte contract. Depth/stencil is unchanged.
3. PBR: add an HDR shader variant selected by a code replacement (the material
   key includes it). `pbr_finish` adds emission and returns linear radiance
   with no ACES/gamma in HDR; the LDR variant stays byte-identical.
4. Add a final display pass (`EffectDesc::Display` or a dedicated pass after
   user effects) from the HDR scene/post output into the RGBA8 output. It
   applies exposure, ACES and gamma. Recommended: use the PBR stencil bit so
   PBR pixels are tone mapped from linear while legacy 2D/text pixels pass
   through unchanged; decide this before coding.
5. Bloom and GI run before the display pass on HDR values. Bloom's threshold
   then means linear radiance; document the change and keep LDR thresholds
   identical. All effect intermediate textures use the HDR format in HDR mode.
6. Tests: LDR goldens byte-identical; a new HDR golden with an emissive/mirror
   scene; Rust unit tests for format selection and the display-pass math;
   Python tests for the camera toggle, material-variant cache key and timeline
   snapshot of the setting. Run the full suite, `cargo test`, clippy and fmt.

**Status (2026-12-22): 8A complete.** `Camera.enable_hdr(exposure=...)`,
`disable_hdr()` and `set_hdr_exposure(...)` are in. Scene/post targets use
`Rgba16Float` in HDR (`RenderTargets.format`); output, readback, video and
present stay `Rgba8Unorm`. HDR PBR materials return linear radiance through the
`pbr_finish` marker, and the internal `EffectDesc::Display` pass tone maps only
PBR pixels (stencil mask) with exposure, ACES and gamma while copying legacy
pixels through. Fixed-in-frame vector overlays (text, HUD shapes) are split out
of the HDR scene pass and drawn in the display pass after tone mapping, so they
keep their exact display colors instead of blending against linear radiance.
MSAA HDR frames resolve through an RGBA8 display target. LDR goldens are
unchanged; `HDRGolden` is recorded, and `HDRRenderTests` covers the toggle,
exposure, legacy passthrough, fixed overlays, MSAA and HDR+RT.

**8B steps (after 8A):**

1. Add a spectral RT material variant with N bands (default 8, uniform), a
   CIE 1931 LUT (small 1D/2D texture or storage buffer in group 3), and a
   per-band accumulation to linear RGB.
2. Refraction traces one refracted ray per band with Cauchy IOR
   (`A + B/λ²`) or an Abbe number; add wavelength absorption. Reuse the
   existing two-transmissive-hit approximation and document it.
3. Reflection/refraction weights use per-band Fresnel; the primary surface
   still shades once. Keep the deterministic sample sequence.
4. Python API: `set_pbr(dispersion=..., abbe=..., absorption=...)` plus a
   `DispersionMaterial`. Tests: band count, IOR curve, determinism, HDR
   accumulation, non-spectral path unchanged.

**Status (2026-12-22): 8B complete.** Spectral refraction is driven by
`set_pbr(abbe=..., absorption=..., spectral_samples=...)`: `pbr_transmission.w`
holds the Abbe number, `pbr_rt_samples.z` the band count and `.w` the
absorption. `pbr_rt.wgsl` samples 380-780 nm, derives a Cauchy IOR per band
from the d-line index and Abbe number, weights each band by the CIE 1931
photopic response (Wyman multilobe fit) and averages the band radiances in RGB,
then multiplies a gamut-mapped spectral tint built from the band luminances
(spectral rays use at least four bands). The tint is white for a constant hit
color, so dispersion appears as color at edges without amplifying flat
surfaces; an XYZ integration of the raw RGB bands normalized by the
equal-energy white point amplified saturated colors and clipped them into neon
primaries.
Only the transmitted ray is spectral; one band or Abbe 0 takes the unchanged
achromatic branch. Tests cover the uniform validation/clamping, dispersion
changing the glass image deterministically, and the one-band equivalence. The
CIE fit replaces the planned LUT texture to avoid a new binding; it is an
analytic approximation.

**8C steps:**

1. `DispersionMaterial(ior, abbe, absorption)` and
   `ThinFilmMaterial(thickness, ior)` as PBR material value objects.
2. `GratingMaterial(spacing, orders, efficiency)` spawning RT rays into
   grating orders (`mλ = d(sin θi − sin θm)`).
3. Shader hooks, USAGE examples, showcase scene, GPU tests with generous
   tolerances.

**Detailed 8C plan (proposed 2026-12-22, waiting for confirmation):**

**Goal.** Three optical material value objects on top of the 8B spectral path,
all documented as approximations: `DispersionMaterial` (a named glass preset),
`ThinFilmMaterial` (Airy interference on the surface reflection) and
`GratingMaterial` (diffraction orders as spawned RT rays). No wave optics.

**Material model.**
1. Extend `PBRMaterial` with the optical fields and neutral defaults:
   `abbe=0`, `absorption=0`, `spectral_samples=None`,
   `grating_spacing=0`, `grating_orders=0`, `grating_efficiency=1`,
   `thin_film_thickness=0`, `thin_film_ior=1.5`. `apply()` writes them through
   `set_pbr(...)` after the existing fields, so one path writes every uniform;
   `copy`, `interpolate` and `__eq__` include them.
2. `DispersionMaterial(ior=1.5, abbe=30, absorption=0.0, spectral_samples=8)`
   sets `transmission=1.0` plus the spectral fields;
   `ThinFilmMaterial(thickness, ior=1.4)` and
   `GratingMaterial(spacing, orders=1, efficiency=0.5)` set their own fields.
   Each validates/clamps in its constructor (abbe >= 0, orders 0..3,
   efficiency 0..1, spacing > 0, thickness >= 0, ior >= 1).
3. Export all three from `phanimlib/__init__.py` and regenerate
   `tests/fixtures/public_api.json`.

**Uniforms.**
4. Two new `COMMON_UNIFORMS` entries (16 bytes each) after `pbr_rt_samples`:
   `pbr_optics = (grating_spacing, grating_orders, grating_efficiency, thin_film_thickness)`
   and `pbr_optics_extra = (thin_film_ior, 0, 0, 0)`. Update the hardcoded
   offsets in `crates/phanim-render/src/shader.rs` and its layout test, and
   `_pbr_capture_state` / the override restore so clearing a material restores
   them too.

**Shader.**
5. Thin film: add the Airy reflectance
   `pbr_rt_thin_film_reflectance(lambda, thickness, film_ior, cos_theta)` with
   s and p amplitude coefficients averaged into an intensity. In
   `pbr_rt_spectral_transmitted`, when a film is set, compute the per-band
   reflectance and return the already mixed
   `Σ w[(1-R)T + R·reflected] / Σ w` with alpha 0; without a film the current
   average path is unchanged.
6. Grating: when `grating_spacing > 0`, replace the transmitted ray with
   `(2*orders+1) * bands` rays. Per band and order m the tangential component
   follows `d(sinθm − sinθi) = mλ`; evanescent orders (`|sinθm| > 1`) are
   skipped. Order 0 keeps the ordinary refracted direction; nonzero orders are
   weighted by `efficiency` (order 0 by `1-efficiency`). Colors use the same
   photopic weights as 8B, so the result stays bounded. Rays are capped:
   orders 0..3, bands 4..16, at most 112 rays per pixel.
7. Both effects are primary-surface only: a grating seen in a mirror, or a
   thin film on a hit, still shades as an ordinary surface. Document that.

**Tests.**
8. `tests/test_pbr.py`: constructors validate/clamp; copy/interpolate/eq keep
   the optical fields; apply writes the uniforms; clearing restores them.
9. `tests/test_renderer_rust.py` GPU tests with generous tolerances: a
   `DispersionMaterial` prism differs from plain glass; a thin film changes the
   reflection tint deterministically; a grating produces separated order images
   and skips evanescent orders.
10. Rust shader validation covers the assembled variants; the layout test pins
    the new offsets.

**Docs and showcase.**
11. `USAGE.md` examples; `AGENTS.md` behavioural bullets (uniform packing, ray
    budget, primary-surface limitation, approximations); `PLAN.md` status when
    the gate is reached.
12. A compact `OpticsShowcase` scene in `example_scenes.py`: a prism rainbow,
    a grating splitting a colored target, and a thin-film iridescent sphere.

**Open decisions to confirm:**
1. Uniform packing: two new vec4s as in step 4 (recommended) vs one vec4 with
   a fixed grating order count.
2. Thin-film scope: the full per-band mix of step 5 (recommended) vs tinting
   only the reflected term (cheaper, less physical).
3. Grating ray budget: orders 0..3 and bands 4..16 (recommended) vs a hard cap
   on total rays.
4. Showcase: a new `OpticsShowcase` scene (recommended) vs extending
   `PBRGallery`.

**Status (2026-12-22): 8C complete.** `DispersionMaterial`,
`ThinFilmMaterial` and `GratingMaterial` are `PBRMaterial` subclasses, and
`PBRMaterial` itself carries the optical fields and writes them through
`set_pbr`. Two common uniforms hold them: `pbr_optics` (grating spacing in nm,
order cap, efficiency, thin-film thickness in nm) and `pbr_optics_extra`
(thin-film IOR); every shader-specific uniform offset after them moved by 32
bytes and the Rust layout test pins the new values. `pbr_rt.wgsl` adds the Airy
thin-film reflectance and a grating transmission path: order 0 keeps the plain
refracted direction weighted by `1 - efficiency`, the other orders share
`efficiency` along `m * lambda = d * (sin(theta_i) - sin(theta_m))`, and
evanescent orders are dropped. The grating takes priority over Abbe
dispersion, the film tints reflections and replaces the Fresnel weight of
transmissive surfaces, and both are primary-surface approximations, not wave
optics. Grating spacing is in nanometres like film thickness, so the grating
equation stays unit-free. `OpticsShowcase` in `example_scenes.py` is the
manual check. Tests cover construction/clamping, uniform capture and restore,
and GPU determinism of the film tint and the grating split.

**Phases 8C.1-8C.4 — Full RT hit shading (proposed 2026-12-23, waiting for confirmation):**

**Goal.** Remove the remaining RT hit-shading limitations listed in `BUGS.md`
section 7.5: secondary hits read only the first record and a small material
subset, textures and normal maps are ignored, transmissive surfaces cast opaque
shadows and AO, and refraction handles at most two interfaces with a single
inside/outside flag. Each phase is a gate and leaves the raster path unchanged.

**8C.1 — Per-vertex hit data and full material records (M)**

1. Keep the BLAS input buffer position-only (stride 12). Add a separate hit
   vertex storage buffer with a fixed 16-byte-aligned layout: position (vec4),
   normal (vec4), color (vec4, alpha is opacity), UV (vec4, two floats used).
   Fill it from the surface records in `expand_mesh_with_normals` using the
   material's data offsets; grid and triangle-list surfaces both keep one
   entry per record. `RtMesh` carries the extra fields, and
   `RtScene::sample_hit` returns them for CPU tests.
2. Extend `PbrRtHit` with barycentrics and the three vertex indices (primitive
   and instance are already available). Interpolate color, opacity and UV in
   `pbr_rt_shade_hit`. For generic surfaces the record `rgba` is the per-vertex
   albedo; for glTF it is the base-color factor and `COLOR_0` is the vertex
   tint, so the CPU writes the correct split into the vertex color and the
   instance base color.
3. Extend `RtInstanceMaterial` (or add a fixed `RtHitMaterial` record) with
   every common material field the shaders need: base color, metallic,
   roughness, specular, transmission, IOR, emission (rgb + strength), Abbe
   number, absorption, `pbr_optics`, `pbr_optics_extra`, thin-film fields and
   the PBR model flag. Copy them in `Material::rt_material` from the uniform
   bytes using the material's uniform layout. Keep the existing
   `entry.rt_material != source.material` check so uniform edits refresh the
   instance buffer.
4. `pbr_rt_shade_hit` uses the full material: emission added, per-vertex color
   and opacity, film tint and optics fields where they apply to a hit. Direct
   lighting still uses the shared `pbr_brdf_terms` and `pbr_light_sum` helpers.
   Secondary hit emission and per-vertex gradients now match the raster path
   except for textures, which come in 8C.2.
5. Update the memory budget estimate for the added hit buffer, the Rust storage
   layout tests in `shader.rs`, and `acceleration.rs` unit tests.
6. Gate: `tests/test_renderer_rust.py` RT tests and existing RT goldens (no
   unintended change), Rust shader validation and layout tests, full CPU suite.

**Status (2026-12-23): 8C.1 complete.** `RtVertex` now carries position,
normal, RGBA color and UV; `TriangleMesh` fills `colors`/`uvs` from record
layouts (`rgba`, optional `opacity`, `im_coords`), and `SurfaceRecordLayout`
is part of `MeshKey` and `SurfaceSource`. `RtInstanceMaterial` is a fixed
nine-vector record (base-color factor, params, optics with IOR/Abbe/absorption,
emission, `pbr_rt_samples`, `pbr_optics`, `pbr_optics_extra`, `options`, model
flag) filled in `Material::rt_material` through `SurfaceRtOffsets`. The shader
interpolates color and UV in the trace and shades hits with per-vertex color,
film-coated direct terms, film-tinted ambient environment and emission.
Rust unit tests cover the new mesh attributes, offsets and CPU `sample_hit`;
shader validation and the full CPU suite pass.

**8C.2 — Textures and normal maps on RT hits (L)**

1. Renderer-side RT texture store: collect the textures of RT-eligible surface
   draws from the resource store and copy them into one shared RT texture
   (`RGBA8Unorm`, linear values with sRGB decoded in the shader like
   `gltf_surface.wgsl`). Use a single atlas or one texture array; the atlas is
   the portable default. Rebuild it when the set of texture identities changes,
   on unique-texture eviction, and on hot reload. Cap the atlas size or layer
   count at the device limit and log one warning when a texture does not fit.
2. Add the RT texture binding to `make_ray_tracing_layout` and the RT bind
   group in `renderer.rs`: a filtering sampler and the atlas/array texture.
   Bind a 1x1 dummy when no RT texture exists so every RT shader keeps one
   layout.
3. Per-instance texture slots: store slot indices or atlas rectangles and the
   wrap mode (u, v: clamp/repeat/mirror), alpha mode (MASK cutoff, OPAQUE),
   normal scale, occlusion strength and double-sided flag in the instance
   record or a parallel storage buffer. A texture content change increments a
   generation id in the material so the instance buffer is refreshed.
4. Shader: wrap UVs in the shader before the atlas lookup (with a half-texel
   inset to avoid bleeding); sample with `textureSampleLevel` and an explicit
   LOD because implicit derivatives are undefined inside a ray-query branch.
   Decode base color and emissive from sRGB, multiply vertex color, use the
   metallic-roughness G/B channels, scale ambient by occlusion, and apply
   MASK alpha (in 8C.2 a clipped hit is treated as opaque unless 8C.3 has
   already added hit skipping).
5. Tangents for normal maps: add a per-vertex tangent (vec4 with bitangent sign)
   to the hit vertex buffer. Grid surfaces derive it from the UV/position grid
   finite differences; triangle lists compute per-triangle tangents from
   positions and UVs. A degenerate tangent falls back to an orthonormal frame
   built from the hit normal. Decode the normal map, build the TBN matrix,
   normalize and respect the back-face flip.
6. Tests: a textured mirror shows the texture on the hit, a normal map changes
   hit shading, both wrap modes are exercised, eviction    and reload keep working,
   and shader validation covers the new bindings. Gate with the full suite.

**Status (2026-12-23): 8C.2 complete.** `RtAtlas` in `resources.rs` packs the
five glTF texture slots used by RT-eligible draws into a linear `Rgba8Unorm`
texture array: 2048 minimum layer side, 2-pixel gaps inside a layer, half-texel
inset in the shader, extra layers as needed, and a larger layer side for source
textures above 2048 up to the device limit; overflow past the device dimension
or layer limit is skipped with one warning. A slot supplied by a draw but not
packed carries `present = 0, layer = -1`, and hit shading treats its emissive
texture as black instead of raw white emission. The atlas is rebuilt when keys,
versions or sizes change and copied into target layers on the rebuild frame;
`ResourceStore` textures now have `COPY_SRC`. Bind group 3 adds the atlas
sampler (binding 5) and layered atlas texture (binding 6, `D2Array`).
`RtInstanceMaterial`
adds `gltf_options` and five texture slots with rect and wrap flags; tangents
are computed from triangle positions and UVs and stored in `RtVertex`. Hit
shading samples base color, metallic-roughness, normal, emissive and occlusion
with explicit LOD 0 and shader-side wrapping, decodes sRGB base/emissive, uses
the tangent frame for normal maps and scales ambient by occlusion; alpha cutout
hits are still treated as opaque until 8C.3. GPU tests cover textured hits,
normal maps and wrap modes; Rust tests cover slot records, tangents and atlas
rectangles.

**8C.3 — Transparent shadows and ambient occlusion (M)**

1. Replace `trace_occlusion` with an attenuation loop: trace the closest hit,
   read that instance's material, multiply a running transmittance by the
   surface's opacity and transmission (sampling the base-color alpha with an
   explicit LOD when 8C.2 is present), then continue the ray from just past
   the hit. Stop at an opaque hit, at `t_max`, or after a fixed hit limit
   (8 recorded, 4 in preview). A `MASK` clipped hit is skipped.
2. Define the shadow model in one helper and document it: a surface with alpha
   `a` and transmission `t` passes `a * t` and blocks `a * (1 - t)`; passing
   glass tints by the base color or absorption approximation. Thickness-based
   Beer-Lambert absorption needs the exit distance and is deferred to 8C.4.
3. `pbr_rt_shadow_visibility` returns a transmittance color (vec3) instead of
   a scalar so colored glass can tint shadows; `pbr_rt_ambient_visibility`
   uses the same traversal. Update the RT lighting sum to multiply each light
   by its transmittance color; the raster path is unchanged.
4. Include alpha-transparent surfaces in the TLAS where needed for shadow
   attenuation, while reflections still pass through them by transmittance;
   document BLEND draw-order limits that remain.
5. Tests: glass casts a faint tinted shadow, opaque surfaces still block fully,
   AO sees through glass, and preview frame caps lower the hit limit. Gate with
   the full suite and goldens.

**Status (2026-12-23): 8C.3 complete.** `trace_occlusion` is replaced by
`pbr_rt_shadow_transmittance`, an attenuation loop that multiplies
transmittance by `pbr_rt_surface_transmittance` (opacity `a` and transmission
`t` pass `(1 - a) + a * t * tint`, block `a * (1 - t)`, and tint passing glass
by its base color), skips MASK-clipped hits and stops at opaque hits, `t_max`
or the 8-hit / 4-hit preview limit. `pbr_rt_shadow_visibility` and
`pbr_rt_ambient_visibility` return transmittance colors and the shared
`pbr_light_sum` multiplies each light by its visibility color (the raster path
passes scalar visibilities as `vec3f`). Alpha-transparent surfaces stay in the
TLAS; reflection and refraction rays pass through them by transmittance in
`pbr_rt_trace_alpha`. GPU tests cover tinted glass shadows, opaque blocking,
AO through glass and the preview hit cap; Rust shader validation and the CPU
suite pass.

**8C.4 — Multi-interface refraction, Fresnel and bounce depth (L)**

1. Replace the two-pass `pbr_rt_trace_scene` loop with a bounded traversal that
   keeps a medium stack (IOR and absorption per entered medium). Push on entry
   and pop on exit; compute `eta` from the current medium and the hit surface
   IOR; handle total internal reflection; apply absorption per distance inside
   each medium. Cap at 8 interfaces (4 in preview).
2. Handle Fresnel at every interface: reflect vs refract with the dielectric
   Fresnel term, and with the thin-film reflectance when the hit material has a
   film. Because WGSL has no recursion, turn `pbr_rt_shade_hit` into an
   iterative path loop carrying throughput, depth, medium stack and remaining
   t range: on an opaque hit add direct lighting multiplied by throughput; on a
   transmissive interface choose the next direction and update throughput; on
   a miss add the environment. Choose the branch stochastically per sample with
   the existing hash rotation, or split deterministically for the primary ray.
3. Bounce depth: secondary reflection/refraction rays recurse up to 3 bounces
   in recorded frames and 1 in preview, using the `frame.light_radii.w` flag.
   Shadow and AO rays use the 8C.3 transmittance helper. Cap the total path
   segments so a pixel has a fixed worst-case cost.
4. Decide and document whether spectral dispersion, gratings and thin films on
   secondary hits stay primary-surface approximations. The default is to keep
   them primary-only so the path cost stays bounded.
5. Tests and goldens: stacked glass panes show the scene behind both, total
   internal reflection inside a prism, nested glass, a mirror reflecting glass,
   and a shadow through the same stack. Record a benchmark before and after; the
   preview caps must keep interactive frame cost bounded. Gate with the full
   suite, golden renders, clippy and fmt.

**Status (2026-12-23): 8C.4 complete.** `pbr_rt_trace_path` replaces the
two-pass `pbr_rt_trace_scene`: an iterative path with throughput, remaining
`t`, a medium stack (IOR and absorption), an interface count and a reflection
bounce count. Paths cross at most 8 interfaces (4 in preview), take at most 3
reflection bounces (1 in preview) and stop after 10 segments (6 in preview).
Closed meshes enter on front faces and leave on back faces (`TriangleMesh.closed`
in Rust reaches the shader as `RtInstanceMaterial.flags.y`; `PbrRtHit.front_face`
keeps the winding side); open surfaces are thin interfaces. Each interface uses
dielectric Fresnel to weight the transmitted branch and adds the reflected term
from the studio environment; total internal reflection still reflects under
the bounce budget. The primary interface keeps its deterministic split.
Absorption is per segment in the current medium. Spectral dispersion, gratings
and thin films remain primary-surface terms, and shadow/AO rays keep the 8C.3
transmittance helper. Live preview also caps shadow/AO/reflection sample counts
at 4/8/8, which is the largest interactive win. GPU tests cover stacked panes,
nested glass, a mirror reflecting glass, the prism path and the preview caps;
`GlassPathGolden` records the new path. The RT benchmark went from 1.115 ms
recorded / 1.310 ms preview to about 1.40 ms / 1.30 ms (median of several
isolated runs) on the development machine, so interactive cost stays bounded
while the glass speckle is gone.

**Docs for the 8C.1-8C.4 gate:** update `USAGE.md` for RT hit behaviour and any
new limits, `AGENTS.md` for the new buffers, bindings and path caps,
`STRUCTURE.md` for new files or modules, remove the fixed items from `BUGS.md`
section 7.5, and update the status line at the top of this file after each
phase gate.

**Open decisions to confirm:**
1. RT textures: one linear RGBA8 atlas (recommended) vs a texture array or
   bindless binding arrays.
2. Texture sampling: single mip level with explicit LOD 0 first (recommended)
   vs generating a mip chain for roughness-based LOD.
3. Shadow transmittance in 8C.3: opacity/transmission tint only (recommended)
   vs full Beer-Lambert thickness tracking in the same phase.
4. Secondary Fresnel in 8C.4: stochastic single branch per sample
   (recommended, cheaper) vs deterministic reflection+refraction split.
5. Secondary optical effects: keep spectral/grating/thin-film primary-only
   (recommended) vs extend them to secondary hits.
6. Path limits: 8 interfaces, 3 recorded bounces, 1 preview bounce
   (recommended) vs other caps.

**8D steps (separate layer, not RT):**

1. A small 2D analytic/interference layer (double slit, Airy) composited and
   clearly labeled as illustrative.
2. No claims of wave-optics simulation from the RT path.

**Decisions (confirmed 2026-12-22):**

1. HDR is camera-level opt-in, matching `enable_shadows`.
2. The display pass tone maps PBR pixels only, using the stencil mask; 2D and
   text pass through.
3. Work stops at the 8A gate before 8B.

---

### Phase 9 — Documentation, benchmarks, cleanup

1. `USAGE.md`: PBR materials, `PBRGroup`, glTF loading, RT settings and
   fallback, spectral materials.
2. `STRUCTURE.md`: new files and where common changes go.
3. `AGENTS.md`: behavioral notes (RT variant selection, AS caching, glTF
   coordinate conversion, PBR-only-3D rule).
4. `BUGS.md`: any deferred limitations (e.g., glTF sampler wrap modes,
   transparent glTF, soft shadows).
5. Benchmarks: PBR off/on, AS build ms, ray count, glTF load ms; record in
   `benchmarks/`.
6. Re-run the whole suite and the manual gallery.

---

## 6. Testing strategy

- **Rust unit tests**: AS expansion, glTF parsing, material layouts, cache
  keys.
- **naga validation**: every shader variant (legacy, PBR, PBR+RT) at the
  source-string level, so ray-query syntax errors surface without a GPU.
- **Python tests**: uniforms, group membership, copy/become/snapshot, glTF
  wrapper, public API fixture.
- **GPU/golden tests**: skipped without an adapter; new PBR and glTF goldens;
  existing goldens must be bit-identical for non-PBR scenes.
- **Manual checks**: `PBRGallery` with and without RT; a real `.glb`; a prism
  after phase 8. Window scripts are not run in automated chat tests.

Required commands per gate:

```sh
uv run python -m unittest discover -s tests
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --check
```

---

## 7. Performance budgets and measurement

- Non-PBR scenes: no measurable regression; record frame time before/after.
- PBR surface shading: record fragment cost; the RT variant is opt-in.
- Raster shadow map: one 2048x2048 depth pass over eligible surfaces; record
  the frame cost and keep it under the preview budget in the gallery.
- SSGI: half-resolution pass plus denoise; record at 1080p and keep it opt-in
  until measured.
- AS build: benchmark `Sphere(resolution=(101, 101))`; target under a few ms per
  changed surface on the dev machine, with cache reuse for static ones.
- RT rays: one shadow ray per light per PBR pixel first; AO is opt-in because
  it multiplies ray count.
- glTF load: cache parsed scenes; benchmark a multi-mesh model.
- Spectral: 8 bands is 8x the ray work for reflected/refracted paths; keep it
  offline-render friendly and clearly mark preview costs.

Budgets are recorded rather than promised until measured.

---

## 8. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Uniform block growth breaks layouts/snapshots | Layout is generated from dtype; full suite plus public API fixture; existing goldens unchanged |
| PBR changes default appearance | `model == 0` legacy path preserved; opt-in groups only |
| Per-fragment cost too high | Only PBR surfaces pay; profile and offer a lower-quality toggle |
| RT feature unavailable or driver bugs | Adapter query, fallback, RT variant separate from base material; report in `engine_info()` |
| wgpu ray-query API is experimental and may change | Pin wgpu 31.0.1, isolate ray-query WGSL and AS code, naga validation tests |
| AS rebuild cost for animated scenes | Cache by data version, budget cap, refit when possible, later compute expansion |
| glTF edge cases (draco, skinning, sparse, samplers) | Restrict v1, document, fail with clear errors |
| Textures/samplers differ from glTF | One shared sampler first; list wrap modes as a known limitation |
| Shadow acne / peter-panning | Normal-offset plus slope-scaled bias, PCF, a golden scene, tunable uniforms |
| Shadow pass cost or volume bounds | One key-light map first, only surfaces, configurable resolution, profile |
| SSGI albedo-proxy halos and noise | Half-res pass, bilateral depth-aware denoise, clamped intensity; G-buffer is a follow-up if needed |
| Depth texture usage change breaks a path | Add `TEXTURE_BINDING` explicitly and run the readback/postprocess tests |
| Spectral noise | Multiple bands, denoise, offline-friendly defaults |
| Scope creep | Phases are gates; no phase starts until the previous gate passes unless the user asks |

---

## 9. Decisions to confirm with the user

1. **Naming**: `PBRGroup` + `PBRMaterial` (recommended) vs `PBRCollection`.
2. **Material scope**: group default plus per-object override (recommended) vs
   one material forced on the whole group.
3. **glTF parser**: Rust `gltf` crate in `phanim-import` (recommended) vs
   extending the Python `trimesh` path.
4. **glTF entry point**: make `ThreeDModel` dispatch by suffix (recommended) vs
   a separate public `GLTFModel`.
5. **RT default**: `"auto"` in preview and final renders (recommended), or off
   unless explicitly enabled.
6. **Planet lights**: keep `sun_direction` as an extra light (recommended) or
   make planets use the scene key light only.
7. **Spectral bands**: 8 (recommended) vs 3 for speed.
8. **Phase order**: glTF before RT (recommended) or RT before glTF.
9. **Raster shadow light**: one spot-style key shadow map (recommended) vs
   cube-map shadows for point lights from the start.
10. **SSGI v1 inputs**: depth + lit-color albedo proxy (recommended, no
    G-buffer) vs building a G-buffer first for better quality.
11. **SSGI default**: off until profiled (recommended) or on by default in the
    gallery.

---

## 10. Execution rules

- Start only after the user approves this plan; implement one phase at a time
  and do not start the next until its gate passes.
- Update the status line at the top of this file after every phase gate.
- Keep every change opt-in until its golden tests prove no default change.
- Do not commit, tag, push or publish unless the user asks.
- When a phase reveals a needed breaking change, stop and ask, with a migration
  note.
