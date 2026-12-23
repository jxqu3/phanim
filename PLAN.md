# Plan: PBR materials, optional ray tracing, glTF import and spectral optics

Status: **approved. Phases 0-7 complete; 8A-8C complete (2026-12-22); 8C.1-8C.4 complete (2026-12-23). Remaining: 8D and phase 9.**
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

Phases 0-7 and 8A-8C.4 are complete. The completed work is summarized below;
8D and phase 9 remain and are kept in full detail. `AGENTS.md`, `STRUCTURE.md`
and `USAGE/` carry the living details of the finished features.

### Completed work (summary)

- **Phase 0 — PBR showcase (2026-12-20).** `PBRGallery` in
  `example_scenes/pbr.py` (room, three lights, a row of material spheres,
  camera orbit, animated light) defines the target look and is the manual
  acceptance scene.
- **Phase 1 — PBR material core (2026-12-20).** `inserts/pbr.wgsl` (GGX,
  Smith, Schlick, hemisphere ambient, ACES), `pbr_params`/`pbr_emission`/
  `pbr_options` in `COMMON_UNIFORMS`, `Mobject.set_pbr`/`get_pbr`/
  `set_pbr_emission`, and a per-fragment surface path with the front-facing
  normal flip; Planet/Star use the shared hook. `tests/test_pbr.py` and
  `PBRMaterialGolden` cover it.
- **Phase 2 — `PBRGroup` scope (2026-12-20).** `PBRMaterial`, `PBRGroup` with
  LIFO member binding stacks, nested and overlapping groups,
  `set_pbr_material`/`clear_pbr_material`, `pbr_eligible` (`TexturedSurface`
  ineligible by default) and Zone-style copy/snapshot/become hooks. Timeline
  seeks restore the uniforms; binding bookkeeping refreshes on the next group
  mutation.
- **Phase 3 — raster shadows (2026-12-20).** `Light` shadow fields,
  `Camera.enable_shadows(resolution, softness)`, `shadow_surface.wgsl` with a
  depth-only pipeline and shadow map rendered before the main pass, and 3x3
  PCF in `pbr_shadow` for the key light only. `ShadowGolden`,
  `tests/test_shadows.py`.
- **Phase 4 — glTF/GLB import (2026-12-21).** `phanim-import/src/gltf.rs`
  (cached by canonical path, length and mtime) plus `_phanim.import_gltf`;
  `TriangleMeshSurface` and `GLTFModel` in
  `phanimlib/mobject/types/three_d_model.py`, with `ThreeDModel` dispatching
  by suffix; `gltf_surface.wgsl` maps metallic-roughness with base color,
  metallic-roughness, normal, emissive and occlusion textures (five fixed
  slots), derived tangents, single-sided discard and MASK alpha.
  `tests/test_gltf.py`; remaining limits are in `BUGS.md`.
- **Phase 5 — SSGI and SSAO (2026-12-21).** `SSGI`/`SSAO` effects with
  half-resolution screen-space tracing, depth-aware denoise, stencil-masked
  composite before bloom and MSAA depth resolve in
  `crates/phanim-render/src/postprocess.rs`. `tests/test_ssgi.py`, optional
  `SSGIGolden`.
- **Phase 6 — RT shadows and AO (2026-12-22).** Adapter-gated
  `EXPERIMENTAL_RAY_QUERY`, exposed as `ray_tracing_supported` and
  `engine_info()["ray_tracing"]`; `crates/phanim-render/src/acceleration.rs`
  expands triangles on the CPU, caches one BLAS per drawing by data version,
  rebuilds the TLAS and enforces the 2M-triangle / 128 MB budget;
  `MaterialDesc.ray_tracing` adds bind group 3; `inserts/pbr_rt.wgsl` does
  soft shadows for all three lights and hemisphere AO.
  `PBRGroup(ray_tracing="on")` logs and falls back without support.
  `RayTracing*Tests`, `RayTracingGolden`.
- **Phase 7 — RT reflections and refraction (2026-12-22).** `RtScene` keeps
  hit data (vertices, indices, instance materials, ranges), the RT shader
  traces closest hits and shades them, metallic or low-roughness surfaces get
  deterministic reflection rays (`rt_reflection_samples`, 1..32, default 16)
  and `pbr_transmission` adds one-interface Fresnel refraction (at most two
  transmissive hits). RT frames run an automatic `RtDenoise` effect.
  `RayTracingShowcase`; GPU tests cover mirror, glass, determinism and the
  non-RT transparent fallback.
- **8A — HDR pipeline (2026-12-22).** `Camera.enable_hdr(exposure)`,
  `disable_hdr()` and `set_hdr_exposure()`; scene and post targets use
  `Rgba16Float` in HDR while output, readback, video and present stay
  `Rgba8Unorm`; HDR PBR materials return linear radiance and the internal
  `Display` pass tone maps only stencil-marked PBR pixels, with fixed-in-frame
  overlays drawn afterwards. `HDRGolden`, `HDRRenderTests`.
- **8B — spectral sampling (2026-12-22).** `set_pbr(abbe=..., absorption=...,
  spectral_samples=...)`; transmitted rays sample 380-780 nm with a per-band
  Cauchy IOR, CIE 1931 photopic weights (analytic Wyman fit, no LUT binding)
  and a gamut-mapped tint. One band or Abbe 0 keeps the achromatic path.
- **8C — optical materials (2026-12-22).** `DispersionMaterial`,
  `ThinFilmMaterial` and `GratingMaterial` are `PBRMaterial` subclasses backed
  by the `pbr_optics`/`pbr_optics_extra` uniforms; `pbr_rt.wgsl` gains Airy
  thin-film reflectance and grating order transmission. `OpticsShowcase` is
  the manual check; all are documented primary-surface approximations, not
  wave optics.
- **8C.1 — full RT hit data (2026-12-23).** `RtVertex` carries position,
  normal, color and UV; `SurfaceRecordLayout` joins `MeshKey`; a fixed
  nine-vector `RtInstanceMaterial` is filled through `SurfaceRtOffsets`, and
  hit shading interpolates color/UV, adds emission and applies film terms.
- **8C.2 — textures and normal maps on hits (2026-12-23).** `RtAtlas` packs RT
  texture slots into a layered `Rgba8Unorm` array (bindings 5 and 6); instance
  records gain texture slots, wrap/alpha options and tangents; hit shading
  samples base color, metallic-roughness, normal, emissive and occlusion with
  explicit LOD 0. MASK-clipped hits stay opaque until 8C.3.
- **8C.3 — transparent shadows and AO (2026-12-23).**
  `pbr_rt_shadow_transmittance` replaces `trace_occlusion`: a transmittance
  color loop over alpha and transmission with MASK skip, an opaque stop,
  `t_max` and an 8-hit (4 in preview) limit; visibility colors now tint
  shadowed light and AO.
- **8C.4 — multi-interface refraction (2026-12-23).** `pbr_rt_trace_path`
  replaces the two-pass trace with an iterative path: medium stack (IOR,
  absorption), per-interface Fresnel, total internal reflection, 8 interfaces
  (4 in preview), 3 reflection bounces (1 in preview) and 10 segments (6 in
  preview). `GlassPathGolden`; the RT benchmark stayed near 1.4 ms recorded /
  1.3 ms preview.

The seven pre-existing vector/text golden mismatches predate this work and
remain the local baseline.

---

### Phase 8 — HDR and spectral optics (optional, later)

8A-8C.4 are complete and summarized above; 8D remains.

#### 8D — Wave-optics visualization (separate, not RT)

Interference fringes, Airy patterns and double-slit results are analytic or
solved in a small 2D field simulation and composited as a clearly labeled
illustrative layer. They are not presented as ray-tracing output.

**8D steps (separate layer, not RT):**

1. A small 2D analytic/interference layer (double slit, Airy) composited and
   clearly labeled as illustrative.
2. No claims of wave-optics simulation from the RT path.

**Gate:** a prism rainbow and a grating demo look right and are documented as
approximations; no claim of true diffraction.

---

### Phase 9 — Documentation, benchmarks, cleanup

1. `USAGE/`: PBR materials, `PBRGroup`, glTF loading, RT settings and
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
