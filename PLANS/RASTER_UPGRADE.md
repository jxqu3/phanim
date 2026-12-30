# Plan: EEVEE-like features for the non-RT PBR renderer

Primarily adding reflections, improved GI, adding transmissive materials and refraction.
Also fixing some of the bugs in BUGS.md

A second, separate plan is at the end of this file: test suite cleanup (done).

**Status:** Phases 0 to IV-C are done. The open points of gate IV-C (budget, lamps, ambient light) were settled by `FAST_GI.md`, which is finished. Phase V is done. Phase VI is done. Phase VII is done, and with it the whole plan: the user passed the last gate on 2026-12-30.

| Phase                                                 | Size | Status            |
| ----------------------------------------------------- | ---- | ----------------- |
| 0. Baseline, references, shared device setup          | M    | done              |
| I. Better BRDF and specular antialiasing              | M    | done              |
| II. Environment lighting from the skybox              | L    | done              |
| III. Shadows for all three lights                     | M    | done              |
| IV-A. Quality presets, prepass and GTAO               | M    | done              |
| IV-B. Voxel prototype: go or no-go on leaks and speed | M    | done              |
| IV-C. Full voxel GI; SSGI and SSAO removed            | L    | done              |
| V. Reflections (screen, voxels, sky)                  | L    | done              |
| VI. Glass with refraction                             | L    | done              |
| VII. Showcase, documentation and final checks         | S    | done              |

Phases land one at a time, and each is an improvement by itself. After II the largest visual gap is closed; IV-A to IV-C are the largest piece of work. Work stops at every gate for the user to look at the pictures.

This replaces the plan for the expanded preview view, which is in git history (`b1abb925`). Its checks in a real window are still open, see the end of this file.

## Problem

`PBRGallery`, rendered on 2026-12-25, shows what is missing:

| What it looks like                                              | Cause                                                                                                                                          |
| --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| The mirror sphere is flat gray                                  | Nothing is reflected but a fixed gray gradient, `pbr_environment` in `pbr.wgsl`. The scene's skybox is never used, in ray-traced scenes either |
| The glass prism is an opaque block                              | `transmission` and `ior` are only read by `pbr_rt.wgsl`                                                                                        |
| Indirect light is weak and dirty near edges                     | SSGI has no albedo, uses the lit color instead (D-04 in `BUGS.md`), and sees only what is on screen                                            |
| Glowing objects light nothing nearby, or leave specks           | SSGI finds small lamps by chance                                                                                                               |
| Shadows have the same blur everywhere, and two lights cast none | One shadow map, with a fixed blur in texels                                                                                                    |
| Rough metals are too dark                                       | The BRDF loses the light that bounces more than once between microfacets                                                                       |

SSGI and SSAO at the gallery's settings (16 samples, full resolution) cost 10 to 23 ms of GPU time together, about half each, where drawing the scene costs 0.2 to 0.5 ms. Measured in phase 0 at 1080p with 4x MSAA on the development GPU (RTX 4060 Laptop). An earlier figure of 1.8 ms for SSGI came from a scene which fills little of the picture.

## Goal

- A raster PBR scene looks close to the same scene in EEVEE: it reflects its surroundings, light bounces, shadows soften with distance, and glass bends what is behind it.
- No noise, and no dependence on earlier frames. A frame rendered alone equals the same frame of a full render.
- Good results without tuning. One call turns on the expensive parts.
- Medium quality runs at 60 fps in 1080p on a GTX 1060 / RX 580 class GPU. Integrated GPUs use low.

## Decisions

Chosen by the user:

| Topic                             | Decision                                                                                                                    |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| GI method                         | Voxel cone tracing, with GTAO for fine contact shadows                                                                      |
| Defaults                          | Sky reflections and see-through glass are automatic. GI, screen-space reflections and AO need one call or a class attribute |
| Reflections                       | Screen space first, then voxels, then the sky                                                                               |
| Glass                             | Screen-space refraction with the real thickness, roughness, absorption, and glass behind glass up to a limit                |
| `SSGI` and `SSAO`                 | Removed. Using them raises an error which names the replacement                                                             |
| Extras                            | Better shadows, better BRDF, specular antialiasing. No fog                                                                  |
| Ray-traced scenes                 | Use the same sky for reflections and ambient light                                                                          |
| Target                            | Older discrete GPU at 60 fps on medium                                                                                      |
| Soft shadows without a set radius | `Light.radius` defaults to automatic: soft when quality is on, as today otherwise. A set radius, also 0, always wins        |
| Sky and ambient light             | The sky replaces the built-in ambient of 0.12 on PBR surfaces. An ambient light the scene sets is added to the sky's        |
| Order of phase IV                 | Split in three, with an early test of light leaks                                                                           |
| Texture limit                     | Ask the GPU for more than the default 16, and keep 16 working                                                               |
| Colors in GI                      | Voxels run each material's own shader, so textures and styles count                                                         |
| Displaced surfaces                | Cast displaced shadows                                                                                                      |

Defaults proposed here, to be confirmed with the plan:

| Topic                              | Proposal                                                                                                        | Reason                                                                              |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| The one call                       | `self.camera.set_pbr_quality("medium")`, or `pbr_quality = "medium"` on the scene class. `"off"` is the default | Works like `set_tone_mapping` and `tone_mapping`                                    |
| Shadows and that call              | Any quality but `"off"` turns shadows on, unless `enable_shadows(...)` was called                               | Voxel light without shadows is wrong, and it would be a second call everybody needs |
| Strength of the sky's light        | `Skybox(light_strength=1.0)` scales its diffuse light and its reflections                                       | One control for how much a sky lights                                               |
| Light from a sky that is not shown | `camera.set_environment(skybox)`, and a ready-made `StudioSkybox`                                               | Many scenes have a plain background, and metals need something to reflect           |
| Scene without any sky              | Keeps today's gray gradient                                                                                     | Existing scenes do not change more than needed                                      |
| Fill and rim shadows               | Follow `Light.shadow`, whose default is `True`                                                                  | Ray-traced shadows do this already                                                  |
| Ambient light under GI             | Darkened by GTAO only. Light from the sky is blocked by walls                                                   | `ambient_intensity` stays a dependable control in closed rooms                      |

## Why voxel cones, and not something else

| Method                           | Verdict                                                                                                                                                                                                                                                 |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Voxel cone tracing**           | **Chosen.** Wide cones read prefiltered light, so one frame is free of noise. Sees off-screen light, handles deforming meshes by voxelizing again, and also serves rough reflections and glowing objects. Leaks some light through thin walls, see 4B.3 |
| Horizon-based SSGI               | Clean and cheap, but light vanishes with its source at the screen's edge. Its AO half is used here as GTAO                                                                                                                                              |
| Probes with traced rays (DDGI)   | Needs ray tracing, and many frames to settle                                                                                                                                                                                                            |
| Lumen-style surface cache        | Needs many frames and a very large amount of code                                                                                                                                                                                                       |
| Distance fields                  | Has to be rebuilt for every deforming mesh. Phanim surfaces deform all the time                                                                                                                                                                         |
| Radiance cascades                | Mature only in 2D or screen space                                                                                                                                                                                                                       |
| Baked probe volumes, as in EEVEE | A bake step conflicts with hot reload and moving scenes                                                                                                                                                                                                 |

## How a frame is drawn

Frames with quality off and no glass keep today's single scene pass.

1. Shadow maps, when their signature changed.
2. Environment map, when the sky changed.
3. Voxels: draw, light, filter; when their signature changed.
4. Prepass: depth and normals, at half resolution on low and medium. From it, GTAO and the diffuse cones.
5. Opaque scene pass with MSAA, as today. PBR shaders read the results of 4 and also write what reflections need.
6. Reflections, added to the scene color.
7. Glass, from far to near.
8. What is fixed in frame or not depth tested.
9. Post-processing, as today.

**Why stay with forward shading instead of a G-buffer:** materials are open. `Planet`, `Star`, glTF and every user `ShaderStyle` compute their own color, and MSAA is on by default. When indirect light is ready _before_ the scene pass, each shader multiplies it by its true albedo. That fixes D-04 without a G-buffer, and custom styles need no change.

### Rules for all phases

- **Limits.** Devices without ray tracing get `wgpu::Limits::default()` today, with 16 sampled textures per stage. That is our request, not what the hardware can do. 0.A asks for up to 48, as far as the adapter has them. Everything else stays within the defaults: 8 storage buffers and 4 storage textures per stage, 4 bind groups, 32 color bytes per sample.

    The built-in materials must still fit into 16. The opaque and the glass pass therefore have a frame layout each:

    | Textures                                                                | Opaque | Glass                            |
    | ----------------------------------------------------------------------- | ------ | -------------------------------- |
    | glTF material                                                           | 5      | 5                                |
    | Shadow maps, their nearest depths, tinted glass shadows                 | 3      | 3                                |
    | Environment cube, DFG table                                             | 2      | 2                                |
    | Voxels: base and directional atlas                                      | 2      | 2                                |
    | Screen GI: light, visibility, and the depth and normals to compare with | 3      | none, glass traces its own cones |
    | Scene color, scene depth, far side                                      | none   | 3                                |
    | Total                                                                   | 15     | 15                               |

    A cargo test counts them. User shaders keep at least 6 textures on a 16-texture device, against 15 today, and 38 on others. A material which does not fit is refused with an error that names it and the limit, not with a wgpu panic.

- **Bindings.** Group 3 belongs to ray tracing, so everything new goes into group 0. Unused slots hold 1x1 textures. A pass which writes a texture uses a layout without it, as the shadow pass does today.
- **New uniforms** go into a block of their own, `LightingUniforms`, whose WGSL is generated from a Python dtype as mobject uniforms are. `FrameUniforms` is kept by hand in four places (S-29) and does not change. Its shadow fields keep describing the key light.
- **New code goes into new modules** (`environment.rs`, `voxels.rs`, `screen_gi.rs`, `reflections.rs`, `glass.rs`). `render_frame` only calls them. It is a list of stages in `crates/phanim-render/src/frame/` (S-26, see `PLANS/RENDER_FRAME_STAGES.md`), so a new pass goes into the stage that owns it.
- **Bundles:** the scene pass may be split, so there is one bundle per part. Replacing a texture in group 0 marks them stale.
- **Hot reload:** the new passes are rebuilt when their WGSL changes, which the built-in post passes do not do today (B-84).
- **RT surfaces** keep their own shadows, reflections and glass. They share only the BRDF and the sky.
- **Missing GPU support:** the renderer warns once, and that feature falls back to the next cheaper one.

### Budget

Targets on the development GPU at 1080p, medium. They are guesses to be replaced by measurements at each gate. A GTX 1060 is assumed to be 2 to 2.5 times slower, so 5.5 ms here is 11 to 14 ms there.

| Part                         | Target, ms | When nothing changed |
| ---------------------------- | ---------- | -------------------- |
| Shadow maps                  | 0.5        | 0                    |
| Environment, animated sky    | 0.4        | 0                    |
| Voxels                       | 1.0        | 0                    |
| Prepass, GTAO, diffuse cones | 1.1        | 1.1                  |
| Scene pass                   | 1.0        | 1.0                  |
| Reflections                  | 0.7        | 0.7                  |
| Glass, two layers            | 0.8        | 0.8                  |
| Total                        | 5.5        | 3.6                  |

## Phase 0. Baseline, references, shared device setup

**What:** a baseline, reference pictures and a device setup like the users'.

**Why:** "looks better" has to be checked against something, and the development GPU hides mistakes, because it supports ray tracing and therefore gets higher limits.

**How:** a shared device setup (A), then test scenes and references (B).

**Why this way:** the baseline has to exist before anything changes, and on the same device limits that users have.

### A. A device like the users have

**What:** a renderer device with the features and limits of the users' hardware, chosen in one place.

**How**

1. Move the choice of features and limits into one function in `phanim-render`, for the renderer and the window's presenter, which hold a copy each (first half of S-30). `phanim-window` does not depend on `phanim-render`, so `phanim-python`, which knows both, hands it the function.
2. Devices without ray tracing ask for `min(adapter, 48)` sampled textures. See "Limits" above.
3. Add the environment variable `PHANIM_GPU_TIER`. `raster` leaves out ray queries. `minimum` also asks for the default limits only.
4. Add `PHANIM_GPU_ADAPTER=<part of a name>`, to choose the integrated GPU.
5. Run the renderer tests once with each.

**Why:** the people this plan is for have such devices.

**Why this way:** environment variables need no public API, and reach the tests, benchmarks and the preview alike. With one shared function, preview and written frames cannot end up with different limits.

### B. Test scenes and references

**What:** benchmark scenes, reference pictures and recorded baseline numbers.

**Why:** "looks better" has to be checked against something.

**How**

1. Add `benchmarks/bench_raster_pbr.py` with GPU time per section and an image error against references. Scenes: a Cornell box with colored walls, a room lit only by lamps, metals over a detailed sky, glass objects over a pattern, `DamagedHelmet`, and one moving object in each kind.
2. References for shadows, mirrors, glass and the helmet: the existing ray tracer, averaged over many seeds.
3. Raise `MAX_MARKS` in `timing.rs` from 8 to 24. A frame uses 6 marks today and would need about 12. Marks beyond the limit are dropped without a word, which must become an error in debug builds.
4. Reference for bounced light, and for metals under a sky, which the ray tracer does not reflect: a small path tracer in NumPy, for quads and spheres only, kept in `benchmarks/`. Its pictures are stored, not rendered in tests.

**Why this way:** the ray tracer has no diffuse bounce, so it cannot judge GI. Rendering the scenes in Blender would add a dependency and differences in materials and lights.

**Gate 0:** baseline numbers and pictures are recorded here, for all device tiers and the integrated GPU. No golden changes.

### Results of phase 0

Recorded on 2026-12-25 with `benchmarks/bench_raster_pbr.py`. All numbers are in `benchmarks/raster_pbr_baseline.json`, the pictures in `benchmarks/reference/raster/`. The error is the RMS difference to the reference out of 255, and the times are GPU milliseconds of a still 1080p frame.

| Scene     | Judges                     | Error, plain | Error, SSGI + SSAO | RTX 4060, plain | RTX 4060, SSGI + SSAO | Integrated, plain |
| --------- | -------------------------- | ------------ | ------------------ | --------------- | --------------------- | ----------------- |
| `cornell` | bounced light              | 30.8         | 32.4               | 0.39            | 16.5                  | 1.4               |
| `lamps`   | glowing objects            | 112.4        | 112.4              | 0.26            | 23.1                  | 0.7               |
| `metals`  | sky, rough metals          | 22.9         | 23.0               | 0.32            | 10.4                  | 2.1               |
| `shadows` | soft shadows, three lights | 4.3          | 3.9                | 0.41            | 17.6                  | 1.6               |
| `mirrors` | reflections                | 23.2         | 23.7               | 0.45            | 20.7                  | 1.7               |
| `glass`   | refraction                 | 21.1         | 21.6               | 0.43            | 21.4                  | 1.9               |
| `helmet`  | AO, a detailed model       | 13.8         | 11.5               | 0.51            | 16.7                  | 3.3               |

- SSGI adds almost no bounced light. Together with SSAO it is slightly worse than nothing in the Cornell box, and leaves the room with lamps black.
- The tiers `full`, `raster` and `minimum` give the same errors, and the same times without effects.
- The integrated GPU (AMD Radeon, Ryzen 6000 class) is 3 to 7 times slower. With SSGI and SSAO it takes 25 to 58 ms, measured once by hand, since it often loses its device then (B-90). The budget of low has to be set with this in mind.
- `metals` differs from the others in that the sky covers most of the picture, so its error counts only the spheres' share. Compare a scene with itself, not with others.
- The table holds the results of phase 0. The ray-traced references were rendered again after phase I, which changed their BRDF too. `cornell`, `lamps` and `metals` do not depend on the engine.
- Tests: the whole suite passes on the development GPU, and the renderer tests on the tiers without ray tracing. On the integrated GPU without ray tracing three tests fail: `PlanetStarGolden` and `SkyboxGolden` in less than 0.1% of the pixels, and `test_bundled_gi_frames_match_direct_recording`, which goes away with SSGI.
- Not checked: a visible preview window. A hidden one gets the right device on each tier.

## Phase I. Better BRDF and specular antialiasing

**What:** a better BRDF and specular antialiasing.

**Why first:** environment, GI and reflections all multiply by the BRDF. Changing it later would mean re-recording and judging everything twice.

**How:** an energy-conserving BRDF (A), then widened roughness in highlights (B).

**Why this way:** the BRDF comes before everything that multiplies by it.

### A. Energy-conserving BRDF

**What:** a BRDF which conserves energy.

**How**

1. In `pbr_brdf_terms`, replace the Schlick geometry term by the height-correlated Smith visibility term.
2. Render a 64x64 `Rg16Float` table of the split-sum terms (DFG) once per device.
3. Scale the specular terms by the multiple-scattering compensation read from the table, and reduce the diffuse part by what the specular part reflects.
4. Use the table for ambient specular too, instead of `fresnel * environment`.
5. Do the same in the ray-traced path, which shares `pbr_brdf_terms`. Keep the noise estimate in step.

**Why:** rough metals lose much of their light today, and ambient reflections at grazing angles are too strong.

**Why this way:** the table costs one texture read and is exact for this BRDF. Fitted formulas save the slot but are off at low roughness, where the compensation has to be right. It is drawn, not computed, as `Rg16Float` is not a storage format under default limits.

**Watch for:** `pbr_rt.wgsl` weighs its reflection samples by the old geometry term. Both change together.

### B. Specular antialiasing

**What:** antialiasing of highlights on fine normals.

**How**

1. In `pbr_lighting_ex`, widen the roughness by how much the normal varies within the pixel, from its screen derivatives, with an upper limit.
2. For glTF, take the derivatives after normal mapping, so detail in the texture counts.

**Why:** MSAA smooths edges, not shading. Highlights on fine normals sparkle while they move.

**Why this way:** it needs nothing from other frames. TAA, the usual answer, would break the rule that frames are independent.

**Watch for:** derivatives must be taken in uniform control flow. Compute them at the start of the fragment shader.

**Gate I**

- White furnace test: a white metal in uniform white light stays within 2% of white at every roughness.
- Flat, smooth surfaces are not blurred by I.B.
- PBR and RT goldens are looked at and re-recorded; the others do not change.

### Results of phase I

- **Furnace test:** a white metal and a white dielectric reflect all light within 0.6%, the rounding of the picture, at every roughness and for `n_dot_v` from 0.1 to 1. Flat surfaces keep their roughness.
- **Highlights were cut off below a roughness of about 0.15** by a limit in the old distribution. They are now as bright as they should be, which is the most visible change.
- **Errors, plain:** `helmet` 13.8 to 11.4. The others moved by 1 or less, some of them up (`metals` 22.9 to 23.9), since what they miss is the sky, reflections and bounced light. The false light at grazing angles used to hide a little of that.
- **Cost:** 0.02 to 0.07 ms per still 1080p frame on the RTX 4060, up to 0.4 ms on the integrated GPU, where the helmet scene varied too much to tell. A ray-traced scene costs the same as before.
- **Changed from the plan:** only the highlights of lights are widened, not reflections, which would blur every curved mirror and make ray-traced ones noisy. Phase II has to choose the mip level of the sky from the reflection's own derivatives.
- **Added:** highlights that rays find on other surfaces have a least roughness and widen with that of the reflecting surface, or rough reflections show specks.
- **Fixed on the way:** a bright highlight on the far side of an opaque ball showed through, since an interpolated opacity ended just below 1.
- **Goldens:** the six with PBR that changed were recorded again, `EmissiveLightGolden` and `RayTracingGolden` stayed within their tolerance, and no others changed.

## Phase II. Environment lighting from the skybox

**What:** reflections and ambient light from the scene's skybox.

**Why:** this is the largest gap. Metals and glass are made of what they reflect.

**How:** capture the sky in a cube map (A), filter it (B), use it while shading (C) and add better skies (D).

**Why this way:** a sky rendered and filtered once is cheap to read while shading.

### A. Capture the sky in a cube map

**What:** the sky, rendered into a cube map.

**How**

1. Give `skybox.wgsl` and `procedural_skybox.wgsl` a second fragment entry which takes its direction from a cube face instead of the camera. User code in `procedural_skybox_color` stays as it is.
2. `environment.rs` renders the six faces of a 256 pixel `Rgba16Float` cube with mips; 128 pixels while the sky is animated.
3. Render again only if the sky's texture, uniforms or shader changed, or if its code reads `time` and time moved. `temporal_surface.wgsl` detects styles which read time in the same way.
4. The first visible sky in drawing order is used. `Camera.set_environment(skybox)` overrides it.
5. Include `light_strength` and the sky's opacity, so fading a sky in also fades its light in.

**Why:** a shader cannot read the sky at an arbitrary roughness from an equirectangular picture or from code.

**Why this way:** rendering through the sky's own shader supports every present and future sky, including those written by users.

### B. Filter it for roughness and diffuse light

**What:** a mip per roughness, and nine spherical harmonics for diffuse light.

**Why:** shading needs light from the sky at any roughness, and diffuse light.

**How**

1. A compute pass filters each mip for one roughness by importance sampling the GGX lobe, reading blurrier source mips for wider samples. 32 samples while animated, 128 when still.
2. Another pass projects the cube onto nine spherical harmonics, for diffuse light.
3. Limit very bright, tiny sources in proportion to the size of the lobe, so the stars of `SpaceSkybox` do not become specks.

**Why this way:** both results are smooth and cost one read each while shading. Nine numbers are enough for diffuse light, and take no texture slot.

### C. Use it while shading

**What:** PBR surfaces lit and reflected by the sky.

**Why:** a captured sky changes nothing until shading reads it.

**How**

1. Replace the body of `pbr_environment(direction, roughness)` with a read of the cube, and keep the gray gradient when there is no sky.
2. Add the sky's diffuse light in `pbr_ambient`. It takes the place of the built-in ambient light: that one is scaled by `1 - min(1, opacity * light_strength)`, so fading a sky in goes smoothly from one to the other.
3. Remember in `RenderState` whether `ambient_intensity` or `ambient_color` was set, as `use_legacy_key_position` does for the key light. If one was, the ambient light is added in full. Surfaces with legacy lighting keep the ambient light as it is.
4. Fade reflections which point below the surface when a normal map tilts the normal.
5. Ray tracing gets it through the same function, for rays that miss and for ambient light.
6. Fix B-80 in the same change: AO scales the diffuse part, and the reflection only where it is the untraced fallback. A bright sky would make that error much easier to see.

**Why this way:** every raster and RT path calls these functions already, so both tiers match without further work.

### D. Better skies

**What:** `.hdr` panoramas and a `StudioSkybox`.

**How**

1. Load `.hdr` panoramas in `Skybox("studio.hdr")`: decode in Rust and upload as `Rgba16Float`.
2. Add `StudioSkybox`, a procedural sky with a few soft light panels, for `set_environment`.

**Why:** an 8-bit picture cannot hold the sun or a lamp, so its reflections look dull. A studio gives metal its shape in scenes with a plain background.

**Why this way:** `.hdr` is what free sky libraries offer and is simple to decode. `.exr` needs a large dependency and can come later.

**Gate II**

- A mirror sphere shows the sky within a small error of the ray-traced one.
- Fading a sky in and out has no jump in brightness. A scene which sets its ambient light keeps it.
- The mirror of B-80 does not darken beside another object. B-80 is removed from `BUGS.md`.
- An animated `SpaceSkybox` is within budget, and its reflections do not flicker.
- Pictures without PBR surfaces do not change. RT and PBR goldens with a sky are re-recorded.
- `USAGE/skyboxes.md` and `USAGE/pbr-materials.md` are updated.

### Results of phase II

- **Errors, plain:** `metals` 23.9 to 8.9. What is left is mostly the balls reflecting each other, which is phase V. The other scenes have no sky and moved by 0.3 or less.
- **White surfaces** under an even sky are as bright as it within 0.01, at every roughness.
- **Bright suns:** a sun of two pixels and a brightness of 60000 gives smooth highlights without specks. The limit on tiny sources only acts on such a sun.
- **Fading** a sky is linear in its opacity, and at 0 gives exactly the picture without one. Ambient light that the scene set is kept.
- **B-80:** AO no longer changes traced reflections. `RTAtrousGolden` changed for that reason and was recorded again.
- **Cost on the RTX 4060:** 0.25 ms per frame for a moving `SpaceSkybox`, 0.33 ms once for a still sky, and nothing when the sky did not change.
- **Flicker:** rough reflections of a twinkling `SpaceSkybox` change by at most 1 of 255 per frame, mirrors by 2 while nothing moves.
- **Changed from the plan:** opacity and strength are applied while shading, so a fade costs nothing. A sky that reads any frame uniform, such as a light's position, is drawn again as one that reads the time.
- **Added:** `ProceduralSkybox` ignored its opacity, which it needs for fading.
- **New golden:** `SkyLightGolden`, lit by a `StudioSkybox`. Pictures without PBR did not change.

## Phase III. Shadows for all three lights

**What:** shadows from all three lights, soft, with cut-outs and displaced surfaces.

**Why now:** the voxels of phase IV-B are lit through these maps, and light that ignores walls would make GI leak badly.

**How:** three maps (A), soft shadows (B), cut-outs (C) and displaced surfaces (D).

**Why this way:** all four build on one shadow pass, which the voxels later read.

### A. Three shadow maps

**What:** one shadow map for each light.

**How**

1. Turn the shadow map into an array with one layer per light, and put a matrix, bias and radius per light into `LightingUniforms`.
2. Draw a layer only if its light is on and casts, each with its own signature.
3. Keep the meaning of `shadow_angle`, `shadow_distance`, `shadow_bias` and `shadow_target` for each light.
4. When a light's cone was left at its defaults, narrow it to the bounds of the casters, in coarse steps computed from the present frame only.

**Why:** the default cone of 120 degrees wastes most of the map. Fitting it gives sharper shadows for nothing.

**Why this way:** an array uses one texture slot however many lights cast. Coarse steps keep edges from crawling when a caster moves.

### B. Soft shadows that widen

**What:** shadows whose penumbra widens with distance from the blocker.

**Why:** shadows have the same blur everywhere today.

**How**

1. Search the map for blockers, estimate the penumbra from their distance and `Light.radius`, and filter with that width (PCSS), up to 16 + 32 taps on medium.
2. A light with radius 0 keeps the present filter, and `softness` keeps its meaning there.
3. `Light.radius` becomes `None` by default, for automatic. With quality off, and for ray-traced surfaces, it means 0 as today. With quality on, it is a fixed share of the light's distance to its shadow target, 2% to begin with. The switch comes with the presets in IV-A; until then only a set radius is soft.
4. Stop early when the search finds no blocker, or nothing but blockers.
5. Make the normal offset follow the size of a shadow texel at that distance instead of the fixed 0.02. This settles the raster half of B-83.

**Why this way:** it uses the radius ray-traced shadows use, so both tiers look alike when it is set. A share of the distance gives the same softness in an atom and in a solar system. Resolving `None` in one place keeps the shaders and the RT path unaware of it. Variance shadow maps blur more cheaply but leak light, which shows on simple scenes.

**Watch for:** rotating the taps per pixel leaves grain, and there is no history to hide it. Use a fixed pattern with enough taps, and judge it on a plain white floor.

### C. Cut-out shadows

**What:** shadows with holes for glTF MASK materials.

**Why:** cut-out materials should cast the shadow of what is left after the cutoff (B-81).

**How:** a second shadow pipeline for glTF MASK materials which reads the texture and the cutoff, as proposed for B-81. All others keep the present one.

**Why this way:** only the materials which need the texture pay for reading it.

### D. Shadows of displaced surfaces

**What:** shadows which follow the vertex part of a `ShaderStyle`.

**How**

1. Give the shadow module the vertex part of a `ShaderStyle`, as the `temporal` module gets it.
2. If that code reads `frame.time`, the time joins the shadow signature, so the map is drawn again while time runs. Move the check from `ensure_temporal_pipeline` to one place that the shadow, sky and voxel passes share.

**Why:** a displaced surface casts the shadow of its undisplaced shape (listed in `BUGS.md`). The voxels will hold the displaced one, and GI and shadows would then disagree.

**Why this way:** the vertex code is the same text in both modules, so they cannot drift apart. Ray tracing keeps the undisplaced shape, since its geometry is built on the CPU.

**Watch for:** style vertex code is slow to compile. Measure cold start and reload with a styled surface, and build this module only when shadows are on.

**Gate III**

- A surface moved by a style, also one which reads time, casts the shadow of what is seen.
- Error against ray-traced soft shadows is lower than today for all three lights.
- `ShadowGolden` is re-recorded; its key shadow stays in place.
- B-81 and the raster shadow limitation are removed from `BUGS.md`, and the entry on displaced surfaces (B-99) is reduced to ray tracing and sorting.

### Results of phase III

- **Errors against ray-traced shadows, plain:** `shadows`, with three soft lights, 4.3 to 0.9. `helmet` went from 11.1 to 11.4, for a reason that was not found; its picture looks right. The others moved by less than 0.1.
- **No light leaks and no self-shadowing** on a flat white floor at scales of 0.001, 1 and 1000, also where the light grazes it.
- **Cost on the RTX 4060:** drawing the maps with something moving takes 0.32 ms for three soft lights, within the target of 0.5, and nothing when nothing changed. Reading them takes about 0.4 ms per soft light. The scene pass of `shadows` takes 1.6 ms with three of them, **over the target of 1.0**. `helmet` takes 1.1 ms, as before.
- **Cost on the integrated GPU:** 8 ms for the scene pass of `shadows`, and 5 ms to draw its maps. Low needs fewer taps and a smaller map, which belongs to the presets in IV-A.
- **Compile time:** the first frame of a surface with a new vertex style, and each edit of it, takes 1.0 s with shadows instead of 0.75 s without. It was 1.4 s before the shadow shader left out the styled normal.
- **Changed from the plan, soft shadows:** a search with 16 taps missed thin objects. It now reads the nearest depths of whole areas, a second texture made with each map. The filter takes 8 to 128 taps depending on its width instead of 32, which showed bands.
- **Changed from the plan, cones:** a light counts as left at its defaults if its angle and target have the default values. Its cone is not fitted while a vertex style moves a caster, whose place is not known on the CPU.
- **Added:** ray-traced surfaces with `rt_shadows=False` show the raster shadows of all three lights too.
- **Fixed on the way:** with the nearest depths as levels of the shadow map itself, soft shadows were missing on the integrated AMD GPU, whose driver gives wrong values there.
- **Tests:** the renderer tests pass on the development GPU and on both lesser tiers. On the integrated GPU without ray tracing, `PlanetStarGolden` and `SkyboxGolden` still differ, as in phase 0.
- **Goldens:** only `ShadowGolden` changed. The key shadow stayed in place, with a sharper edge, and the fill and rim light now cast faint ones.

## Phase IV-A. Quality presets, prepass and GTAO

**What:** quality presets, a depth and normal prepass, and GTAO.

**Why first:** the presets, the prepass and the upscale are needed by GI in any case, and GTAO is an improvement without it. None of this depends on whether voxels work out.

**How:** the presets (A), then the prepass (B) and GTAO (C).

**Why this way:** this part stands on its own, whether or not voxels work out.

### A. Quality presets

**What:** one call which sets a quality level, with overrides.

**Why:** good results have to come without tuning.

**How**

1. Add `Camera.set_pbr_quality(level, **overrides)` and `Scene.pbr_quality`, stored in `RenderState`, so seeking restores them.

    |                           | low            | medium          | high            | From |
    | ------------------------- | -------------- | --------------- | --------------- | ---- |
    | Shadows, automatic radius | on             | on              | on              | IV-A |
    | Screen pass               | half           | half            | full            | IV-A |
    | Voxels per side, cubes    | 64, 2          | 128, 2          | 128, 3          | IV-C |
    | Voxel memory, measured    | 24 MiB         | 196 MiB         | 291 MiB         | IV-C |
    | Bounces                   | 1              | 1               | 2               | IV-C |
    | Reflections               | voxels and sky | half resolution | full resolution | 5    |
    | Glass layers              | 1              | 2               | 4               | 6    |

2. Overrides: `gi`, `gi_intensity`, `gi_bounds`, `ao`, `ao_radius`, `reflections`, `glass_layers`. Each is added in the phase that makes it work.
3. The effects toggle in the preview's HUD turns the quality features off too.

**Why this way:** three words cover most scenes, and every part can be changed. It belongs to the camera, not the effect list, because it has to run before the scene is drawn.

### B. Prepass

**What:** depth and normals of opaque surfaces, drawn before the scene pass.

**Why:** effects need to know the surface before the scene pass colors it.

**How:** draw depth and normals of opaque 3D surfaces at half resolution (full on high), with a `temporal`-like module without velocities. glTF MASK materials read their texture and cutoff, as in III.C.

**Why this way:** both GTAO and the cones need to know the surface before the scene pass colors it.

**Watch for:** the prepass uses the geometric normal, not the normal map.

### C. GTAO

**What:** short-range ambient occlusion from the prepass.

**Why:** indirect light has to be darkened where things touch.

**How**

1. Compute short-range visibility from the prepass, with a fixed 4x4 pattern and one depth-aware 4x4 blur.
2. In `pbr_lighting_ex`, read the four nearest texels, weighed by depth and normal.
3. Multiply ambient and sky light by it. Direct light is left alone.

**Why this way:** direct light has real shadows. The upscale compares with the pixel's own depth and normal, which avoids today's halos at edges.

**Gate IV-A**

- GTAO has a lower error than SSAO against ray-traced AO, and no halos at the edges of objects.
- One call gives soft shadows and AO. A radius of 0 stays hard, and scenes with quality off do not change.
- Settings survive seeking. Within budget on the integrated GPU.

### Results of phase IV-A

- **Error against ray-traced AO,** under ambient light alone (RMS of 255, against 32 rays times 12 seeds with a reach of 1.5):

    | Scene     | No AO | SSAO, radius 0.8 | Low  | Medium | High | Medium, radius 1.5 |
    | --------- | ----- | ---------------- | ---- | ------ | ---- | ------------------ |
    | `shadows` | 11.4  | 9.3              | 8.6  | 8.4    | 8.4  | 6.2                |
    | `cornell` | 41.2  | 33.9             | 32.5 | 31.2   | 31.3 | 21.9               |
    | `helmet`  | 11.0  | 8.9              | 7.4  | 7.2    | 7.2  | 6.3                |

    SSAO at a radius of 1.5 has 7.0, 27.5 and 7.7. All of them are too light, since the screen does not show everything that is in the way.

- **No halos** in enlarged pictures with more contrast, on any level, and an open floor stays at 1 within 0.001. Low shows slight blotches where things touch.
- **Error of whole pictures, medium against plain:** `helmet` 11.4 to 7.6. `shadows` 0.9 to 1.35, since its reference has no AO. The others move by less than 0.6: they wait for GI and reflections.
- **Cost on the RTX 4060, 1080p:** prepass and GTAO take 0.2 to 0.5 ms on medium and 1.8 to 2.8 ms on high in most scenes, of the 1.1 ms that medium has together with the cones. Reading the result and the shadows adds about 0.35 ms to the scene pass where it was cheap. The GPU changed its clock during some runs, which then show up to three times as much.
- **Cost on the integrated GPU, low:** whole frames take 2.4 to 13 ms, so all scenes stay under 16.7 ms. GTAO takes 0.5 to 2.2 ms. The scene pass of `shadows` went from 8 to 5.5 ms, still far over its target. Its maps still take 4.4 ms with something moving, so the smaller map did not help.
- **Compile time:** an edit of a vertex style takes 0.9 s without shadows, 1.1 to 1.3 s with them, and 1.1 to 1.45 s on medium.
- **Levels:** low has shadow maps of 1024 pixels, 32 taps, and one slice with 4 steps to each side; medium 2048, 64, and two with 6; high 2048, 128, and three with 6. The default AO radius is 15% of the frame's height. IV-C will shorten it.
- **Changed from the plan, prepass:** it writes the depth a second time in 32 bits, since 16 are too coarse for GTAO. Surfaces with a vertex style get the flat normal of their triangles, since the styled one is slow to compile.
- **Changed from the plan, GTAO:** the blur covers 5x5 texels with half the weight at the ends, which is one period of the pattern, centered. A slice only takes off what is hidden, instead of adding up what is open, or edges get dark specks. Where none of the four nearest texels fits, the ring around them is read.
- **Precedence:** once `enable_shadows` was called, it decides about shadows and the size of their maps, not the level.
- **Tests:** `tests/test_pbr_quality.py`, `PBRQualityGolden`, seeking in `tests/test_shadows.py`, and a cargo test which counts textures. No other golden changed. A frame binds two more textures, so a material has 10 of its own left on the smallest devices, instead of 12. On the integrated GPU `PlanetStarGolden` and `SkyboxGolden` still differ, as before.

## Phase IV-B. Voxel prototype

**What:** a voxel prototype, just enough to judge it.

**Why:** light leaking through walls without thickness is the largest risk of the plan. `Square3D` walls are such walls, and most rooms are made of them. This phase builds just enough to judge it, and all of it is kept if it passes.

**Left out on purpose:** nested cubes, moving volumes, see-through surfaces, second bounce, public API. One fixed cube around the test room, switched on by an internal flag.

**How:** a voxel shader per material (A), voxelization (B), then filtering and tracing (C).

**Why this way:** one fixed cube around one test room answers the question with the least code, and all of it is kept if it passes.

### A. The voxel shader of a material

**What:** a variant of each material's shader which writes its color into the volume.

**How**

1. Derive it from the material's main module, as `noise_variant` in `shader.rs` does: `fs_main` becomes a plain function, called by a new entry point which stores the color instead of returning it.
2. `vs_main` is wrapped likewise. Its position is replaced by one along the voxel axis, from the `point` that every surface shader hands on. This includes vertex styles.
3. In this variant `pbr_lighting_ex` returns only diffuse light from the three lights with shadows. Emission and custom fragment code are added by the shader as always.
4. A shader without a single returned color or without `point` falls back to its vertex colors, with one warning.

**Why:** a module like `temporal` reads neither textures nor custom fragment code. A textured helmet, a planet and a styled surface would all bounce the wrong color.

**Why this way:** the material's own code decides its color, so present and future styles take part without extra work.

**Watch for**

- `front_facing` means nothing when seen along a voxel axis, and single-sided glTF would vanish. The entry point passes the side itself, and shades both sides of double-sided surfaces.
- The legacy lighting, planets and stars read `frame.camera_position`. This pass gets a frame block of its own, whose camera is placed relative to the volume. Otherwise stored light would depend on earlier frames.
- It is one more large module per material. Build it only when GI is on, and measure cold start and reload.

### B. Voxelize the scene

**What:** the scene's surfaces, turned into a volume of color and coverage.

**How**

1. Draw every opaque, depth-tested, world-space 3D surface three times, once along each axis. The fragment shader keeps a triangle only in the view it faces most.
2. Draw into a small multisampled dummy target of twice the volume's resolution, so thin and small triangles are not missed.
3. Add color and count up with integer `atomicAdd` in a storage buffer. The colors are fixed-point numbers: choose the step and the largest value so that the most fragments a voxel can get do not overflow 32 bits, and limit brighter light by scaling all channels alike.
4. A compute pass averages the sums into a `Rgba16Float` 3D texture, with coverage as alpha.
5. Skip everything while the signature (surfaces, textures, lights, shadows, volume, and time if a style reads it) is unchanged, as the shadow pass does.

**Why:** cones need the scene's light in a form that can be blurred in advance.

**Why this way**

- Drawing three times replaces the geometry shader which WebGPU does not have. Working out the axis in the vertex shader would paste the vertex code three times, and that code is slow to compile already, see `surface_mesh.wgsl`.
- Integer sums do not depend on the order in which the GPU draws. Storing the last color would flicker and differ between renders.
- Legacy-lit surfaces take part with their written color: they block and reflect light, but receive none.

**Watch for:** writing storage from fragment shaders needs the `FRAGMENT_WRITABLE_STORAGE` downlevel flag. Without it GI stays off with a warning.

### C. Filter by direction, and trace

**What:** filtered voxels and cones which read them.

**How**

1. Build the blurred levels six times, once per axis direction, in one atlas texture.
2. Trace six cones over the hemisphere of each prepass pixel. They read the three directions they face, and start off the surface by one voxel along the normal.
3. Use the result in place of the ambient and sky light, through the upscale of IV-A.C.

**Why:** a wall lit on one side must not glow on the other. Averaging both sides is the main cause of leaks.

**Why this way:** six directions cost less memory than one finer level, and help more with thin walls.

**Watch for:** the finest level holds one color per voxel, so both sides of a thin wall still meet there. Compare it with storing two opposite sides, and record what each costs in memory and saves in leaks.

**Gate IV-B: go or no-go.** Decided by the user, with pictures and numbers.

- A black room behind a lit `Square3D` wall stays dark, within a limit set from the path-traced reference. Tested with walls along the axes and turned by 30 degrees.
- Cornell box: lower error than SSGI.
- The voxel passes with everything moving are within twice their budget, on medium on the development GPU and on low on the integrated one.
- **If it fails:** stop, and choose between two-sided voxels, a finer volume, GI only inside a given `gi_bounds`, and doing without voxels. Without them, IV-C shrinks to replacing SSAO, SSGI stays, and V.C falls back to the sky.

### Results of phase IV-B

Pictures: `phase4b.png`, `phase4b_leaks.png` (8 times brighter) and `phase4b_tradeoff.png` in `benchmarks/reference/raster/`. Errors are RMS of 255. "Leak" is the light that bounces into the dark room as a share of what bounces into the lit one; the path-traced reference has exactly 0.

| Gate                                                | Medium        | Low           | One color per voxel (medium) |
| --------------------------------------------------- | ------------- | ------------- | ---------------------------- |
| Leak, wall along an axis                            | 2.4%          | 2.0%          | 28%                          |
| Leak, wall turned by 30 degrees                     | 5.1%          | 4.7%          | 25%                          |
| `cornell`, SSGI has 32.5                            | 12.4          | 12.3          | 19.0                         |
| `lamps`, SSGI has 112.4                             | 36.0          | 42.0          | 36.0                         |
| Voxels, RTX 4060, 1080p, twice the budget is 2.0 ms | 0.7 to 1.0 ms | 0.2 ms        | the same                     |
| Prepass, GTAO and cones, twice the budget is 2.2 ms | 0.8 to 1.9 ms | 0.7 to 1.5 ms | the same                     |
| Memory of the volume                                | 142 MiB       | 18 MiB        | about 94 MiB, computed       |

- **Leaks:** the dark room is shown at 4 of 255 on average, and at 8 behind the turned wall, but at up to 44 in the 1% closest to the dividing wall. The limits in `tests/test_voxel_gi.py`, 3% and 5%, come from these measurements in a similar room.
- **Integrated GPU, low, misses the budget:** voxels take 0.7 to 3.6 ms, and prepass, GTAO and cones 2.1 to 5.0 ms. Whole frames take 10 to 13 ms, but `helmet` takes 20.5 ms, of which 14.4 ms are there without voxels. The cones cost most, and are paid even when nothing moves.
- **Small bright lamps look bad:** `lamps` has blotches, a fine grid and dark patches on the sphere, at 1080p too. Twice as many cones do not help. Wider samples (`FOOTPRINT` 0.5, `WIDEST` 0.25) remove most of it, but leak 5.6% and 10.1%, with errors of 38.4 in `lamps` and 13.0 in `cornell`. Lighting directly from emissive surfaces in IV-C would avoid the choice.
- **Brightness:** against a path-traced single bounce, `cornell` has 92% of the bounced light and an error of 4.3. Most of the 12.4 is therefore light that bounces more than once, which IV-C adds on high only.
- **Other scenes:** the references of `shadows`, `mirrors`, `glass` and `helmet` are ray traced without a diffuse bounce, so they cannot judge GI. `shadows` goes from 1.35 to 4.9 for that reason. `metals` goes from 8.7 to 9.6; its reference has all bounces, and the cause was not looked into.
- **Compile time** (`helmet`, medium, with a warm driver cache): the first frame takes 370 ms instead of 325, and the first after a reload of all shaders 67 ms instead of 39.
- **One odd measurement:** `wall` once showed 2.7 ms for its voxels in a whole benchmark run. A second run and seven runs in other orders gave 0.75, which is what the baseline has. The reason is not known.
- **Changed from the plan:** voxels have two sides from the start, since one color leaks ten times as much. There are 6 narrow cones for each texel, in different directions over a 4x4 pattern, with a blur over one period, instead of six wide ones: those let walls through and showed lamps as blobs. What blocks along a cone adds up instead of being multiplied, and the surface that a cone starts from is taken out.
- **Changed from the plan, memory:** one cube takes 142 MiB on medium, of which 88 are the sums. The table in IV-A.A has 96 MB for two cubes. Cubes that are filled one after the other could share the sums.
- **Limits:** a frame binds one more texture, so a material has 9 of its own left on the smallest devices, instead of 10.
- **Tests:** `tests/test_voxel_gi.py`, also run on the integrated GPU, and cargo tests for the voxel variants and the range of the sums. All goldens are unchanged. The volume is only reachable through the private `Camera._voxel_volume`.

#### Smoother light (2026-12-28)

The user found the light of the gate's pictures blotchy, striped and banded. Pictures: `phase4b_smooth.png`. The table above has the numbers from before. All of these are at 1080p with one object moving.

| Gate                                                       | Medium, before | Medium, now    | Low, before    | Low, now       |
| ---------------------------------------------------------- | -------------- | -------------- | -------------- | -------------- |
| Leak, wall along an axis                                   | 2.4%           | 2.0%           | 2.0%           | 2.1%           |
| Leak, wall turned by 30 degrees                            | 5.1%           | 4.8%           | 4.7%           | 4.4%           |
| `cornell`                                                  | 12.4           | 11.7           | 12.3           | 11.7           |
| `lamps`                                                    | 36.0           | 30.0           | 42.0           | 37.6           |
| Prepass, GTAO and cones, RTX 4060, limit 2.2 ms            | 0.8 to 1.9 ms  | 1.2 to 1.8 ms  | 0.7 to 1.5 ms  | 0.5 to 1.1 ms  |
| Prepass, GTAO and cones, integrated GPU                    |                |                | 2.1 to 5.0 ms  | 1.8 to 4.4 ms  |

- **Stripes and bands:** samples were 1.5 texels apart, so they skipped parts of what they passed, in step with the voxels. They are one texel apart now, and start and change their level at different places in each cone.
- **Blotches:** the 96 directions of a pattern were too few for small lamps. There are 192 over 8x8 texels, from 3 cones for each, and 128 on low, from 2 (`PBRQuality.cones`).
- **Blur:** three passes of 3x3 texels, 1, 2 and 4 apart. They remove the pattern with 27 texels. The first version of this read 75, which is a little smoother close up, but costs 0.3 ms more, and 0.85 on the integrated GPU.
- **Seam on spheres:** cones were placed around the normal with one of two axes, and the change from one to the other showed at a normal with z = 0.7. They are now turned there from one fixed direction.
- **Speckled spheres, jagged corners:** the blurs also compare normals, and allow for surfaces which curve.
- **What did not help:** ending cones earlier, or leaving out axes that a direction hardly has, saves nothing. Samples 1.25 texels apart save 15%, but bring some of the pattern back. Taking more of a cone's own surface away, or counting voxels by how much of them is covered, helps lamps but leaks 5.6 to 6.1%. Finer samples near the own surface cost 0.4 ms and leave speckles.
- **What is left:** blotches and dark patches from small lamps, best seen on the sphere of `lamps`. Against a path-traced single bounce, that light is also about 2.8 times too bright: voxels make lamps larger, and both their near and far side count.
- **Lighting directly from lamps removes all of that** (`phase4b_direct_lamps.png`). A prototype worked out the light of the three spheres exactly, and traced one narrow cone to each for its shadow. It cost 1 to 1.7 ms more on medium for three lamps, without any tuning. With it, the other cones no longer have to find small lamps, so they could be fewer. Not kept, since it needs a list of lamps from Python to the shader. To be decided for IV-C.
- **Timeline and reload:** the volume was an attribute of the camera, so recorded frames did not have it, and seeking did not restore it. It is part of `RenderState` now. Surfaces placed by their matrix, also mirrored and stretched ones, give the same light as ones with moved points. Recorded frames look like restored ones, and a reload takes frames over only if the volume is the same.
- **References of `helmet` and `glass`** were drawn again. They were from before B-104 was fixed and before prisms changed, so even frames without GI had drifted from them.
- **Tests:** `test_a_small_lamp_lights_a_floor_without_a_pattern` gives 0.11 for the old shader, with a limit of 0.06.

## Phase IV-C. Full voxel GI

**What:** the full voxel GI, which replaces SSGI and SSAO.

**Why:** the prototype covers one fixed cube and one bounce, without a public API.

**How:** place the volume (A), complete the screen pass (B), add a second bounce (C) and remove the old effects (D).

**Why this way:** the old effects are only removed once their replacement is complete.

### A. Place the volume

**What:** nested cubes around what the camera looks at.

**How**

1. Use nested cubes, each twice as wide as the one before, around the camera frame's center. The finest is a power of two wide, chosen from the frame's height.
2. Move them in whole steps of coarse voxels.
3. While zooming across a power of two, blend the finest and coarsest cubes in and out.
4. `set_pbr_quality(gi_bounds=(center, size))` fixes the volume instead.

**Why:** scenes range from atoms to planets, and detail matters where the camera looks.

**Why this way:** the frame's center and height say where the subject is. Everything is computed from the present frame, so no frame depends on another, and whole steps keep the light from swimming.

### B. Complete the screen pass

**What:** sky light, short-range darkening and cones for see-through surfaces.

**Why:** cones alone miss the sky, fine detail and surfaces which are not in the prepass.

**How**

1. Where a cone leaves the volume, add the sky from phase II, scaled by what the cone has not hit yet.
2. GTAO now darkens what the voxels are too coarse to see. Shorten its radius to about a voxel, so nothing is darkened twice.
3. Glass and other see-through surfaces trace their own few cones in the fragment shader, since they are not in the prepass.

**Why this way:** bounced light is smooth, so half resolution is enough, and each material still applies its own albedo at full resolution.

**Watch for:** if `DamagedHelmet` looks flat in indirect light, since the cones ignore its normal map, store the light as first-order harmonics; decide with pictures. That takes more textures, so check the table under "Limits".

### C. Second bounce

**What:** light which bounces twice, on high.

**How:** on high, a compute pass traces from each filled voxel through the lit volume, multiplies by the voxel's stored albedo, and filters again.

**Why:** closed rooms are too dark after a single bounce.

**Why this way:** both bounces happen within one frame. The usual trick, reading the last frame's result, is not allowed here.

### D. Remove SSGI and SSAO

**What:** SSGI and SSAO removed, with errors which name the replacement.

**Why:** voxel GI and GTAO replace both.

**How**

1. Delete both effects, their shaders, their code in `postprocess.rs`, `bench_ssgi.py`, `test_ssgi.py` and `SSGIGolden`.
2. Leave two names which raise an error: use `self.camera.set_pbr_quality("medium")`.
3. Keep the depth resolve and the PBR stencil bit, which `RtAtrous` and phase V use.
4. Update `PBRGallery`, the usage pages, `STRUCTURE.md`, the public API fixture and D-04.

**Why this way:** without the two names, old scenes would fail with a bare `NameError`.

**Gate IV-C**

- Colored light arrives from walls outside the picture.
- A lamp lights the room without specks.
- The leak test of gate IV-B still passes with nested cubes.
- Moving and zooming scenes do not flicker or pop.
- A frame rendered alone equals the same frame in a full render, byte for byte.
- Within budget on all tiers; low is measured on the integrated GPU.

### Results of phase IV-C

Pictures: `phase4c.png` and `phase4c_ambient.png` in `benchmarks/reference/raster/`. Errors are RMS of 255. The times are at 1080p with one object moving, over the nine scenes of `bench_raster_pbr.py`. "Bounded" has `gi_bounds` around the scene.

| Gate                                       | Low            | Medium         | High           | Medium, bounded |
| ------------------------------------------ | -------------- | -------------- | -------------- | --------------- |
| Leak, wall along an axis                   | 2.4%           | 2.3%           | 2.8%           | 2.0%            |
| Leak, wall turned by 30 degrees            | 5.1%           | 5.3%           | 6.2%           | 4.8%            |
| `cornell`, 30.8 without GI                 | 12.4           | 12.1           | 8.4            | 11.7            |
| `lamps`, 112.4 without GI                  | 53.7           | 41.3           | 59.9           | 29.9            |
| Voxels, RTX 4060, target 1.0 on medium     | 0.3 to 0.7 ms  | 1.3 to 2.5 ms  | 5.4 to 15.8 ms | 0.6 to 3.0 ms   |
| Prepass, GTAO and cones, target 1.1        | 0.9 to 2.0 ms  | 1.5 to 2.9 ms  | 3.5 to 9.8 ms  | 1.1 to 2.3 ms   |
| Whole frame, RTX 4060                      | 2.1 to 4.5 ms  | 4.0 to 6.1 ms  | 13 to 24 ms    | 3.4 to 8.8 ms   |
| Whole frame, integrated GPU                | 7.7 to 15.0 ms | 16 to 24 ms    | 63 to 88 ms    |                 |
| First frame of `helmet`, 330 ms without GI |                | 385 ms         | 400 ms         |                 |

- **Light from outside the picture, one frame alone, moving and zooming:** held by `tests/test_voxel_gi.py`. A frame alone is the same byte for byte. Zooming by 1.4% changes the light by at most 1.4%, also where the cubes change their size.
- **Leaks with nested cubes** pass on low and medium, but only since the limit for the turned wall is 6% there. It stays 5% for a fixed cube. High is not tested and leaks up to 6.2%, since light that has leaked bounces again.
- **Budget: missed on medium,** by up to 2.5 times for the voxels and 2.6 times for the screen pass. A second cube doubles the work of the first. Medium has 5.5 ms for a whole frame, of which reflections and glass are to take 1.5 later. High has no target of its own. **Low holds** 60 fps on the integrated GPU in every scene.
- **Lamps are the weak point.** There are no specks, but the light is far too bright, with blotches, and dark lines along the edges of the room. High is worse than medium, since it bounces light that is already too bright. `gi_bounds` helps, and lighting directly from lamps would solve it. The user chose to decide on that at this gate.
- **Ambient light loses its contact shadows.** By the decisions above only GTAO darkens `ambient_intensity`, and it now reaches about a voxel, so a ball on a floor in ambient light seems to float (`phase4c_ambient.png`, left). In a trial, the cones blocked ambient light as they block the sky's (right). That needs no more time, since they already find it, and brings `helmet` from 10.0 to 8.0. Closed rooms would then get no ambient light from outside. Not kept, since it changes a decision. To be decided at this gate.
- **`helmet`** is worse with GI (10.0) than without (7.0). That is mostly the ambient light, and partly that its reference has no bounced light. It does not look flat, so the light is not stored as harmonics.
- **`metals`** goes from 8.7 to 9.6: metals block the sky from the ball next to them, but reflect none of it until phase V.
- **Changed from the plan:**
    - Cubes move in eighths of their size, not in whole coarse voxels, because the widest samples have that size.
    - The second bounce draws the surfaces again and lets them trace 4 cones each, instead of storing the albedo in the voxels. That saves two textures, but is why high costs so much. With it, all cubes are filled again when one changes.
    - See-through surfaces trace 6 wide cones, in a pipeline of their own. With that code in every surface shader, the scene pass took 1.5 ms instead of 0.86.
    - Memory is about twice the estimate, though the cubes share their sums.
- **Limits:** three more bindings for each frame, one of them a texture, so a material has 8 textures of its own left on the smallest devices, instead of 9.
- **Goldens:** `BouncedLightGolden` is new and `SSGIGolden` gone. `PBRQualityGolden` was recorded again, and shows the lost contact shadow.
- **Tests:** the whole suite passes on the RTX 4060 with nothing skipped, and `test_voxel_gi.py` also on the integrated GPU.

## Phase V. Reflections

**What:** reflections from the screen, then the voxels, then the sky.

**Why:** the sky alone cannot show what stands nearby.

**How:** extra scene-pass targets (A), one pass for what voxels and the sky reflect (B), and screen-space reflections (C).

**Why this way:** each source covers what the one before it misses.

### What changed since it was planned

| Planned                                                       | Now                                                                      | Reason                                                                                                                                              |
| ------------------------------------------------------------- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| The voxel cone is traced in `pbr_ambient`                     | In a pass after the scene, at half size                                  | `FAST_GI.md` found that cone code slows down every surface shader that has it                                                                        |
| The scene color contains the fallback, and hits replace it    | The scene leaves reflections out, and passes after it add them           | The fallback is then known exactly where a hit replaces it, and reflected metals show their own reflections                                          |
| Reflections are drawn into the multisampled color             | Into the resolved one                                                    | Adding light to all samples or to their average is the same. Phase VI, which draws glass after this, has to keep the samples and add it to them      |
| Only the stencil keeps reflections off text                   | Text also covers the weight, by its alpha                                | The soft edge of a letter lets a part of the reflection through                                                                                      |
| Lamps shine on surfaces in the scene pass                     | In the pass of B, while reflections are on                               | A hit that shows the lamp has to replace its highlight, or it counts twice                                                                           |
| Frames with ray-traced surfaces have the targets too          | They have no reflections of this kind                                    | Ray-traced surfaces have their own. Together with the noise targets it would be 5 targets, and a third variant of every shader                       |
| `low` is not mentioned                                        | Its sky reflection fades to the bounced light where the sky is blocked   | It has no time for more targets, but closed rooms must not reflect the sky                                                                           |

### A. What the scene pass writes

**What:** the data about each pixel that reflections need.

**Why:** the passes after it have to know the weight, normal and roughness of what they reflect on.

**How**

1. On frames with reflections, all pipelines write the weight of the reflection (`Rgb10a2Unorm`), blended by their alpha: opaque PBR surfaces their own, all others 0.
2. Opaque PBR surfaces also write their normal, roughness and depth (`Rgba16Float`), without blending. All others leave them.
3. A full-screen pass picks the nearest sample that has such data. The weight is averaged with the color.

**Why this way:** the color counts 8 bytes and each of the others too, so 24 of the 32 allowed per sample are used. 8 bits would show steps, since most surfaces reflect only 4%.

### B. Reflections of voxels, lamps and the sky

**What:** what a surface reflects where the screen does not show it.

**How:** trace one cone with the lobe's width for each texel of the prepass. In a second pass at full size, blend it with the sky by how open it is, add the highlights of the lamps, and draw it times the weight onto the scene. Below roughness 0.2 a voxel would show as a block, so cones are never narrower than that.

**Why:** in a closed room a missed ray must not show the sky.

**Why this way:** the volume is there already, and rough surfaces, where screen rays are weakest, are where cones are best. The sky is read at full size, so mirrors stay sharp.

### C. Screen-space reflections

**What:** reflections of what is on screen.

**How**

1. Build a pyramid of the nearest depths and march the mirror direction through it, with a thickness that grows with distance.
2. Build a blurred pyramid of the scene color, which has the reflections of B by then, and read it at the level given by roughness and hit distance.
3. Fade out at the screen's edge, for rays towards the camera, and between roughness 0.5 and 0.7.
4. Add `weight * confidence * (hit - what B found)` to the color.

**Why:** the sky alone cannot show a sphere standing on a polished floor.

**Why this way**

- One ray and a blurred read give glossy reflections without noise. Random rays per pixel would need the history that is not allowed.
- Adding only the difference keeps the picture right wherever a ray misses.

**Gate V**

- Lower error than phase II against ray-traced mirrors, on a polished floor and on spheres.
- No sky visible in reflections inside a closed room.
- No flicker with a slowly turning camera. Text and strokes in front of a mirror stay clean.

### Results of phase V

Picture: `phase5.png` in `benchmarks/reference/raster/`: the reference, before and after, for `mirrors`, `helmet` and `metals` on medium. Errors are RMS of 255, before and after this phase. Times are at 1080p on the RTX 4060 with one object moving.

| Scene     | Low          | Medium       | High         | Reflections, medium | Whole frame, medium |
| --------- | ------------ | ------------ | ------------ | ------------------- | ------------------- |
| `mirrors` | 27.7 to 30.1 | 26.3 to 17.7 | 26.3 to 17.3 | 1.4 ms              | 3.2 to 4.4 ms       |
| `helmet`  | 16.4 to 10.3 | 15.8 to 9.3  | 15.9 to 9.0  | 1.3 ms              | 3.5 to 4.6 ms       |
| `metals`  | 9.5 to 11.0  | 9.3 to 14.5  | 9.2 to 13.2  | 0.8 to 1.5 ms       | varied              |
| `cornell` | 12.4 to 12.3 | 7.9 to 7.7   | 6.4 to 6.2   | 0.6 ms              | 2.4 to 3.0 ms       |
| `lamps`   | 52.5 to 52.1 | 25.9 to 25.4 | 20.7 to 20.1 | 0.8 ms              | 3.5 to 4.2 ms       |
| `shadows` | 3.8 to 3.8   | 4.3 to 4.4   | 4.5 to 4.5   | 0.6 ms              | 2.9 to 3.6 ms       |

- **Mirrors: passed** for `mirrors`, the polished floor and spheres of this gate. The times of `metals` varied between runs (2.6 to 4.7 ms after, 3.4 before), so only its errors compare.
- **`metals` got worse.** Balls next to each other now show each other, but too dark. In the voxels a metal is a matte surface, and between two of them little light arrives in two bounces. See B-155 in `BUGS.md`.
- **Low got worse for metals too** (`mirrors`, `metals`). It no longer reflects a sky that something hides, but has nothing to show in its place but the bounced light.
- **Closed rooms, flicker, text, one frame alone:** held by `tests/test_reflections.py`, with 1 and 4 samples. The flicker test turns the camera by an eighth of a degree per frame. A preview was not watched.
- **Budget: missed,** 0.6 to 1.5 ms where 0.7 was the target. The most is a picture full of mirrors. About half of it is the march across the screen. 40 steps instead of 80 save about 0.15 ms, but raise the error of `mirrors` to 19.3. `CyberpunkStreet` takes 2.4 to 3.4 ms for it, but its scene pass got 1.3 to 1.8 ms faster on medium, probably since lamps shine on each pixel only once. As a whole it went from 11.4 and 9.7 to 13.2 and 9.8 ms on medium, and from 14.9 and 15.6 to 16.1 and 16.6 on high.
- **Memory:** 186 MiB more at 1080p with 4 samples, 104 of it for the two targets of the scene pass.
- **Changed from the plan:**
    - Surfaces rougher than about 0.6 reflect the light of the diffuse cones. Their lobe is as wide as the hemisphere, where one cone found too little.
    - On surfaces rougher than 0.1 to 0.25, the highlight of a listed lamp stays, and its picture on the screen does not replace it. That picture had hard edges.
    - A normal which points away from the camera is turned to it. Balls had a dotted outline without that.
    - `set_pbr_quality(reflections=False)` is new.
- **The reference of `helmet`** had no reflections, so a right one counted as an error. It was made again with them, and the errors above are against that one.
- **Tried, not kept:** surfaces add an estimate of the light that bounces more often than the voxels follow it. One line in `bounced_light` brings `cornell` on medium from 7.7 to 5.2, `lamps` from 25.4 to 14.2 and `mirrors` from 17.8 to 14.8. It changes bounced light in all scenes and guesses how much surfaces reflect, so it needs a decision and its own checks for leaks.
- **Fixed after the user saw streaks in `CyberpunkStreet`:** rays ended at the depths of everything drawn, so each drop of see-through rain hid what was behind it. Now all opaque surfaces write their depth to the target of the reflecting surfaces, and rays read only that. Where nothing opaque is, the depth buffer still counts, so text in front of the sky shows in mirrors.
- **Dark holes next to things in front:** a ray that passes behind something now takes the surface beside it, which it was in front of before, as going on there. If it comes out behind a deeper surface, that one counts, the less the farther behind it is. Showing more of the thing in front was tried, and left drips below small lamps. Some dark patches are left where neither applies. The table has the errors after this; the street takes up to 0.6 ms more for reflections than the times above on medium, and about the same on high.
- **Rays of the whole lobe, after the user saw blocks and blur in `CyberpunkStreet`:** one mirror ray per pixel left hard outlines on rough surfaces, and its blur was round where a lobe seen at a low angle is long. Now each pixel follows another ray of the lobe, in a pattern of 8 by 8 pixels, and two passes blend them. No history or noise is needed. It takes 0.4 to 0.5 ms and 63 MiB more at 1080p. The errors on medium hardly show it (`metals` 14.5 to 14.1, `helmet` 9.3 to 9.1, `mirrors` the same), but on the road of the street 4% of the pixels jump between frames, where 10% did.
- **Integrated GPU:** frames without antialiasing and animations of 90 frames with it run. A process that first draws with many settings can lose the device, see B-156 in `archive/OLD_BUGS.md` (fixed since).
- **Goldens:** `ReflectionGolden` is new. `ManyLampsGolden` was recorded again: its floor now also shows the two lamps that do not fit in the list.

## Phase VI. Glass with refraction

**What:** see-through glass which bends what is behind it.

**Why:** the glass prism is an opaque block without ray tracing.

**How:** draw glass after the rest (A), bend the view ray (B), then surface, color and shadow (C).

**Why this way:** glass reads what is behind it, so it comes after everything opaque.

### A. Draw glass after the rest

**What:** a sorted glass pass, far to near.

**How**

1. Surfaces with `transmission` above 0 leave the scene pass. They are drawn from far to near, after all other depth-tested draws of the scene and before what is fixed in frame.
2. The multisampled color is resolved and copied, with a blurred pyramid, before each layer. Objects beyond the limit of layers share the first copy.
3. 2D mobjects whose center is nearer than the glass are drawn after it, as strokes write no depth.
4. Send glTF BLEND surfaces through the same sorted path, without refraction. This settles B-93 in `BUGS.md`.
5. With quality off there is one layer.

**Why:** glass has to read what is behind it, and a pass cannot read its own target.

**Why this way:** sorting whole objects is enough for lenses, prisms and vessels. Per-pixel lists would cost memory and a second path through every material.

### B. Thickness and refraction

**What:** refraction with the real thickness of the object.

**How**

1. For each layer, draw the glass once more, keeping the farthest depth and its normal.
2. Bend the view ray at the front by `ior`. Find where it leaves with two steps through the far-side picture, limited by opaque objects inside the glass.
3. Bend it again at the exit. Total reflection takes the reflected direction.
4. March the exit ray against the scene depth, as in V.B, and read the copied color there. Off screen, use a voxel cone or the sky.
5. If the near and far side coincide, treat the surface as a thin pane which does not bend light.
6. Read a blurrier level for rough glass.

**Why:** a solid sphere of glass shows the scene upside down. A shift by the normal alone cannot do that.

**Why this way:** near and far are found by depth, not by which way a triangle faces, as the winding of a `Surface` depends on its formula. Two bends cover convex shapes, which are most of what physics scenes need.

### C. Surface, color and shadow

**What:** reflection, tint and tinted shadows of glass.

**How**

1. Mix reflection (sky, voxels) and refraction with the dielectric Fresnel term, which `pbr_rt.wgsl` has. Move it to `pbr.wgsl` and share it.
2. Tint by the base color, and by `absorption` over the real thickness.
3. `transmission` between 0 and 1 mixes with the opaque material. Opacity still fades the whole object.
4. Take glass out of the opaque shadow maps. Draw it into a color map per light, which multiplies by its tint.

**Why:** a black shadow under clear glass gives the trick away.

**Why this way:** multiplying needs no sorting. Material settings mean the same in both tiers, so a scene looks similar with ray tracing on and off.

**Gate VI**

- A sphere, a prism and a pane match the ray-traced shape of the background closely enough in a side-by-side picture, and the error is recorded.
- Glass behind glass is visible on medium.
- Labels in front of and behind glass are both right.
- Scenes with opaque PBR only are byte for byte the same as before this phase.

### Results of phase VI

Picture: `phase6.png` in `benchmarks/reference/raster/`: the ray-traced reference, before and after, for `glass` on medium. Errors are RMS of 255 for that scene, before and after this phase. Times are at 1080p with 4 samples on the RTX 4060. "Two panes" are two layers which each cover about a quarter of the picture.

| Quality | Error        | Glass, `glass` scene | Glass, two panes |
| ------- | ------------ | -------------------- | ---------------- |
| Off     | 42.8 to 7.2  | 0.8 ms               | not measured     |
| Low     | 40.7 to 9.5  | 1.2 ms               | 0.7 ms           |
| Medium  | 40.6 to 8.7  | 1.4 to 1.6 ms        | 1.0 ms           |
| High    | 40.6 to 8.8  | 1.5 ms               | 0.9 ms           |

- **Shape of the background: passed.** The sphere shows the scene upside down, the front of the prism and the panes match. What differs: the lower corners and the left side of the prism, where light turns more than once within it, and the highlights of lights, which the ray tracer does not show. Off has the least error since most of what is left comes from the light on the walls, not from the glass.
- **Glass behind glass, labels, tinted shadows, sorting, one frame alone:** held by `tests/test_glass.py`, with 1 and 4 samples.
- **Opaque scenes:** byte for byte the same in all 9 other benchmark scenes, each with all four qualities, and in all 28 older goldens but `GlassPathGolden`, which shows the bug below and was recorded again.
- **Budget: missed by a little,** 1.0 ms for two layers where 0.8 was the target. The pictures and depths take about 0.4 ms of it, however small the glass is. The rest is shading, mostly the cones for what glass reflects and for what the picture does not have.
- **Integrated GPU:** two panes take 3.7 ms on low. On that GPU each glass test passes by itself, but together they can lose the device, see B-156 in `archive/OLD_BUGS.md` (fixed since).
- **Textures:** 15 for glTF, solid or glass, as planned. A cargo test holds it.
- **Changed from the plan:**
    - Flat shapes and text are only sorted against glass while they are depth tested, as they are in a `ThreeDScene`. Others keep their place in the order of the scene, as they do towards everything else.
    - Low has one layer and medium two, high has four. Glass next to each other shares a layer, so only overlapping glass needs more.
    - Three steps find the far side, not two.
    - Rough glass blurs less than reflections of the same roughness, as rays that pass through turn less. `ior` counts for it.
    - Glass reflects the voxels, not only the sky and lamps.
    - glTF BLEND surfaces also cast colored shadows, in their opacity only.
- **A bug in the reference:** ray-traced panes bent light if another pane was in front of them. This is fixed, see B-157 in `archive/OLD_BUGS.md`, and the reference was made again. Its floor is made of tiles now, since rays do not see the style that drew the pattern before.
- **Found in `PBRGallery`:** the prism had dots where it stands on the floor, which was closer to its lower side than depths can tell apart. A test holds the fix.
- **Not good yet:** where a thin floor touches glass, the faint reflection of the voxels can have soft blotches. Its cones start past the floor there.
- **Goldens:** `GlassGolden` is new.

## Phase VII. Showcase, documentation and final checks

**What:** showcase, documentation and final checks.

**How**

1. Update `PBRGallery` to the new features. Further showcases only if asked for.
2. Usage pages: add `USAGE/realistic-rendering.md` for quality, GI and reflections, and link it from the index. Correct the statements that glass needs ray tracing.
3. Update `STRUCTURE.md`, and tick the item in `ROADMAP.md`.
4. Notes in `crates/phanim-render/AGENTS.md`, only for what tests cannot hold: the order of a frame, the rule against history, leaks as the thing to check in voxel changes.
5. Record the final timings here for all three presets.

**Why:** the automatic parts need no reading, but the one call has to be easy to find.

**Why this way:** documentation and timings describe the finished features, so they come last.

**Gate VII:** all checks in `AGENTS.md` pass, on all device tiers.

### Results of phase VII

GPU milliseconds at 1080p on the RTX 4060: the median of five rounds, each still and with one object moving. Errors are RMS of 255 on medium.

| Scene     | Low, still / moving | Medium, still / moving | High, still / moving | Error, medium |
| --------- | ------------------- | ---------------------- | -------------------- | ------------- |
| `cornell` | 0.8 / 1.2           | 2.2 / 3.0              | 2.5 / 4.1            | 7.7           |
| `lamps`   | 1.0 / 1.2           | 3.5 / 4.2              | 3.8 / 5.3            | 25.4          |
| `metals`  | 0.7 / 1.0           | 2.1 / 2.6              | 2.6 / 3.9            | 14.5          |
| `shadows` | 1.0 / 1.6           | 2.5 / 3.4              | 3.2 / 5.0            | 4.4           |
| `mirrors` | 1.0 / 1.4           | 3.5 / 4.5              | 4.1 / 5.8            | 17.7          |
| `glass`   | 2.2 / 2.5           | 4.0 / 4.8              | 4.5 / 5.8            | 8.7           |
| `helmet`  | 1.1 / 1.5           | 3.3 / 4.3              | 4.3 / 6.0            | 9.3           |

`CyberpunkStreet` takes 3.3 and 6.9 ms on low at its two moments, 13.5 and 10.0 on medium, 16.3 and 16.8 on high. Its first moment on medium varied from 10.7 to 16.0 between rounds. On the integrated GPU, low takes 5.4 to 8.5 ms with something moving, 12.9 for `glass` and 22 for the street.

- **Budget of 5.5 ms on medium: met by the small scenes,** with 2.6 to 4.8 ms. By part, voxels and the scene pass stay below their targets. Over them are reflections (up to 1.5 ms of 0.7), glass (1.4 of 0.8 in `glass`) and what is found from the prepass (0.6 to 2.2 of 1.1).
- **60 fps on a GTX 1060: likely for scenes like these, not for the street.** With the factor of 2 to 2.5 assumed above, they would take 5 to 12 ms and the street 20 to 34. Nobody has measured it on such a GPU.
- **Checks:** formatting, both clippy runs, all cargo tests, and all 584 Python tests pass on the tiers `full`, `raster` and `minimum`. The last two skip 77 tests, all of which need ray tracing.
- **Integrated GPU, without ray tracing:** `test_renderer_rust`, `test_shadows`, `test_pbr_quality` and `test_voxel_gi` pass, and each test for glass and reflections by itself. `test_golden_renders` does not: five goldens differ in less than 0.08% of the pixels, as they are recorded on the RTX 4060, and the device was lost once, which is B-156.
- **`PBRGallery`** has a polished floor, balls of clear and tinted glass and a frosted pane, a stronger lamp, and bounds for the bounced light.
- **Found while doing that:** a wall right on the side of `gi_bounds` lets light through in patches. It was B-158, and is fixed since the gate: the cube now goes on two voxels past the bounds. With bounds, the errors of the benchmark scenes changed by -1.6 to +0.5, and the leaks of `wall` and `turned_wall` by at most 0.4 points.
- **Documentation:** `USAGE/realistic-rendering.md` is new. It took over the section on quality from `shadows-and-hdr.md`.
- **Timing by `bench_raster_pbr.py --write`:** the saved time of `metals` on medium is too high while still (10.9 ms). All sections are slower by the same factor there, so the GPU had clocked down after a pause. The table above comes from rounds without such pauses.
- **Not checked:** a preview in a real window, see the end of this file.

## Tests

- **cargo:** WGSL validation of every new module, the voxel variant of every surface shader, texture count of the largest material in both layouts, range of the voxel sums, volume placement, layout of the new uniform block.
- **Python:** settings survive seeking (also an automatic radius and an untouched ambient light), removed names raise a helpful error, validation of arguments, a frame alone equals the frame in sequence.
- **Goldens:** one each for sky reflections, soft shadows, GI, screen reflections and glass. `SSGIGolden` goes away. Each one is looked at before it is recorded, and no tolerance is loosened.

## Risks

| Risk                                                  | Handling                                                                                                                                                       |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Light leaks through walls without thickness           | Directional voxels, offset cones, GTAO, `gi_bounds`. Judged at gate IV-B, before most of the work is done                                                      |
| Voxels are too slow for scenes where everything moves | Signature per scene part first. If that is not enough, voxelize the coarser cubes at lower resolution. Never spread the work over frames                       |
| Light pops when the volume moves or changes size      | Whole steps and blending between cubes, tested with a zoom                                                                                                     |
| Too few texture slots                                 | More are requested from the GPU, separate layouts for opaque and glass, the cargo test. If more are needed, pack roughness and occlusion on import             |
| Shader compile time grows, and hot reload with it     | New modules are built only when their feature is on. The voxel variant and styled shadows are the largest. Cold start and reload are measured at each gate     |
| Existing PBR scenes change look                       | Intended for phases I, II, III and VI. Scenes under a dark sky get darker shadows, as the sky replaces the ambient light. Listed in `USAGE/migration-notes.md` |
| Integrated GPUs miss the target                       | Low has no screen-space reflections and 64 voxels per side. Measured from phase 0 on                                                                           |

## Known limits

EEVEE shares the first three.

- Screen reflections and refraction only show what is on screen, apart from the blurry voxel and sky fallback.
- Reflections do not show glass, and glass reflects only the voxels, the sky and lamps.
- Whole objects are sorted, so glass that crosses other glass or holds some may show in the wrong order.
- Glass without ray tracing next to ray-traced surfaces is drawn, but rays and the denoiser do not know it.
- Metals next to each other reflect each other too dark, see B-155 in `BUGS.md`.
- Frames with ray-traced surfaces have no screen or voxel reflections.
- Light passes through glass in straight lines, so there are no caustics.
- Concave glass is treated as one solid from its nearest to its farthest point.
- Details smaller than a voxel do not bounce light.
- 2D mobjects do not take part in GI, as today.

## Out of scope

- Fog and light shafts, dispersion without ray tracing, subsurface scattering, depth of field and motion blur.
- Reflection probes placed by hand. They can become another fallback in V.C later.
- Voxel GI for ray-traced surfaces. It would fit well, since that tier has no diffuse bounce.
- Distance falloff for lights.

## Carried over from the previous plan

The expanded preview view still needs these checks in a real window:

- wide, tall, maximized and full screen; minimizing and restoring
- seeking, stepping and playing after a resize; resizing while playing and while paused
- a skybox scene and a ray-traced scene in a tall window
- clicking and dragging near the window's edges
- the video outline with `tab`, on dark and light backgrounds, compared with a written frame

---
