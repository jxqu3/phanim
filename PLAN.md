# Plan: EEVEE-level look for the non-RT PBR renderer

**Status:** Waiting for confirmation. Nothing is implemented.

| Phase | Size | Status |
| --- | --- | --- |
| 0. Baseline, references and a non-RT test device | S | not started |
| 1. Better BRDF and specular antialiasing | M | not started |
| 2. Environment lighting from the skybox | L | not started |
| 3. Shadows for all three lights | M | not started |
| 4. Voxel GI, GTAO and quality presets; SSGI and SSAO removed | XL | not started |
| 5. Reflections (screen, voxels, sky) | L | not started |
| 6. Glass with refraction | L | not started |
| 7. Showcase, documentation and final checks | S | not started |

Phases land one at a time, and each is an improvement by itself. After 2 the largest visual gap is closed; 4 is the largest piece of work. Work stops at every gate for the user to look at the pictures.

This replaces the plan for the expanded preview view, which is in git history (`b1abb925`). Its checks in a real window are still open, see the end of this file.

## Problem

`PBRGallery`, rendered on 2026-12-25, shows what is missing:

| What it looks like | Cause |
| --- | --- |
| The mirror sphere is flat gray | Nothing is reflected but a fixed gray gradient, `pbr_environment` in `pbr.wgsl`. The scene's skybox is never used, in ray-traced scenes either |
| The glass prism is an opaque block | `transmission` and `ior` are only read by `pbr_rt.wgsl` |
| Indirect light is weak and dirty near edges | SSGI has no albedo, uses the lit color instead (D-04 in `BUGS.md`), and sees only what is on screen |
| Glowing objects light nothing nearby, or leave specks | SSGI finds small lamps by chance |
| Shadows have the same blur everywhere, and two lights cast none | One shadow map, with a fixed blur in texels |
| Rough metals are too dark | The BRDF loses the light that bounces more than once between microfacets |

SSGI costs 0.5 ms of GPU time at its defaults and 1.8 ms at the gallery's settings (16 samples, full resolution). Measured at 1080p with 4x MSAA on the development GPU (RTX 4060 Laptop), in the small scene of `bench_ssgi.py`, whose scene pass takes 0.13 ms. It can therefore cost far more than drawing the scene.

## Goal

- A raster PBR scene looks close to the same scene in EEVEE: it reflects its surroundings, light bounces, shadows soften with distance, and glass bends what is behind it.
- No noise, and no dependence on earlier frames. A frame rendered alone equals the same frame of a full render.
- Good results without tuning. One call turns on the expensive parts.
- Medium quality runs at 60 fps in 1080p on a GTX 1060 / RX 580 class GPU. Integrated GPUs use low.

## Decisions

Chosen by the user:

| Topic | Decision |
| --- | --- |
| GI method | Voxel cone tracing, with GTAO for fine contact shadows |
| Defaults | Sky reflections and see-through glass are automatic. GI, screen-space reflections and AO need one call or a class attribute |
| Reflections | Screen space first, then voxels, then the sky |
| Glass | Screen-space refraction with the real thickness, roughness, absorption, and glass behind glass up to a limit |
| `SSGI` and `SSAO` | Removed. Using them raises an error which names the replacement |
| Extras | Better shadows, better BRDF, specular antialiasing. No fog |
| Ray-traced scenes | Use the same sky for reflections and ambient light |
| Target | Older discrete GPU at 60 fps on medium |

Defaults proposed here, to be confirmed with the plan:

| Topic | Proposal | Reason |
| --- | --- | --- |
| The one call | `self.camera.set_pbr_quality("medium")`, or `pbr_quality = "medium"` on the scene class. `"off"` is the default | Works like `set_tone_mapping` and `tone_mapping` |
| Shadows and that call | Any quality but `"off"` turns shadows on, unless `enable_shadows(...)` was called | Voxel light without shadows is wrong, and it would be a second call everybody needs |
| Sky as diffuse light | Added to the ambient light, scaled by `Skybox(light_strength=1.0)`, which also scales its reflections | A sky that is only reflected, but lights nothing, looks wrong |
| Light from a sky that is not shown | `camera.set_environment(skybox)`, and a ready-made `StudioSkybox` | Many scenes have a plain background, and metals need something to reflect |
| Scene without any sky | Keeps today's gray gradient | Existing scenes do not change more than needed |
| Fill and rim shadows | Follow `Light.shadow`, whose default is `True` | Ray-traced shadows do this already |
| Ambient light under GI | Darkened by GTAO only. Light from the sky is blocked by walls | `ambient_intensity` stays a dependable control in closed rooms |

## Why voxel cones, and not something else

| Method | Verdict |
| --- | --- |
| **Voxel cone tracing** | **Chosen.** Wide cones read prefiltered light, so one frame is free of noise. Sees off-screen light, handles deforming meshes by voxelizing again, and also serves rough reflections and glowing objects. Leaks some light through thin walls, see 4.3 |
| Horizon-based SSGI | Clean and cheap, but light vanishes with its source at the screen's edge. Its AO half is used here as GTAO |
| Probes with traced rays (DDGI) | Needs ray tracing, and many frames to settle |
| Lumen-style surface cache | Needs many frames and a very large amount of code |
| Distance fields | Has to be rebuilt for every deforming mesh. Phanim surfaces deform all the time |
| Radiance cascades | Mature only in 2D or screen space |
| Baked probe volumes, as in EEVEE | A bake step conflicts with hot reload and moving scenes |

## How a frame is drawn

Frames with quality off and no glass keep today's single scene pass.

1. Shadow maps, when their signature changed.
2. Environment map, when the sky changed.
3. Voxels: draw, light, filter; when their signature changed.
4. Prepass: depth and normals at half resolution. From it, GTAO and the diffuse cones.
5. Opaque scene pass with MSAA, as today. PBR shaders read the results of 4 and also write what reflections need.
6. Reflections, added to the scene color.
7. Glass, from far to near.
8. What is fixed in frame or not depth tested.
9. Post-processing, as today.

**Why stay with forward shading instead of a G-buffer:** materials are open. `Planet`, `Star`, glTF and every user `ShaderStyle` compute their own color, and MSAA is on by default. When indirect light is ready *before* the scene pass, each shader multiplies it by its true albedo. That fixes D-04 without a G-buffer, and custom styles need no change.

### Rules for all phases

- **Default limits.** Devices without ray tracing get `wgpu::Limits::default()`: 16 sampled textures, 8 storage buffers and 4 storage textures per stage, 4 bind groups, 32 color bytes per sample. A glTF glass fragment is the worst case:

  | Textures | Count |
  | --- | --- |
  | glTF material | 5 |
  | Shadow maps, tinted glass shadows | 2 |
  | Environment cube, DFG table | 2 |
  | Voxels: base and directional atlas | 2 |
  | Screen GI: light, visibility | 2 |
  | Glass: scene color, scene depth, far side | 3 |
  | Total | 16 of 16 |

  Nothing is left over, so a cargo test counts them.
- **Bindings.** Group 3 belongs to ray tracing, so everything new goes into group 0. Unused slots hold 1x1 textures.
- **New uniforms** go into a block of their own, `LightingUniforms`, whose WGSL is generated from a Python dtype as mobject uniforms are. `FrameUniforms` is kept by hand in four places (S-29) and does not grow.
- **New code goes into new modules** (`environment.rs`, `voxels.rs`, `screen_gi.rs`, `reflections.rs`, `glass.rs`). `render_frame` only calls them. It is not refactored here (S-26).
- **Bundles:** the scene pass may be split, so there is one bundle per part. Replacing a texture in group 0 marks them stale.
- **RT surfaces** keep their own shadows, reflections and glass. They share only the BRDF and the sky.
- **Missing GPU support:** the renderer warns once, and that feature falls back to the next cheaper one.

### Budget

Targets on the development GPU at 1080p, medium. They are guesses to be replaced by measurements at each gate. A GTX 1060 is assumed to be 2 to 2.5 times slower, so 5.5 ms here is 11 to 14 ms there.

| Part | Target, ms | When nothing changed |
| --- | --- | --- |
| Shadow maps | 0.5 | 0 |
| Environment, animated sky | 0.4 | 0 |
| Voxels | 1.0 | 0 |
| Prepass, GTAO, diffuse cones | 1.1 | 1.1 |
| Scene pass | 1.0 | 1.0 |
| Reflections | 0.7 | 0.7 |
| Glass, two layers | 0.8 | 0.8 |
| Total | 5.5 | 3.6 |

## Phase 0: Baseline, references and a non-RT test device

**Why:** "looks better" has to be checked against something, and the development GPU hides mistakes, because it supports ray tracing and therefore gets higher limits.

### 0.1 A device like the users have

**How**
1. Add the environment variable `PHANIM_GPU_TIER=raster`, read where the device is made, in the renderer and in the window's presenter. It leaves out ray queries and asks for default limits only.
2. Add `PHANIM_GPU_ADAPTER=<part of a name>`, to choose the integrated GPU.
3. Run the renderer tests once with each.

**Why:** the people this plan is for have such devices.

**Why this way:** environment variables need no public API, and reach the tests, benchmarks and the preview alike.

### 0.2 Test scenes and references

**How**
1. Add `benchmarks/bench_raster_pbr.py` with GPU time per section and an image error against references. Scenes: a Cornell box with colored walls, a room lit only by lamps, metals over a detailed sky, glass objects over a pattern, `DamagedHelmet`, and one moving object in each kind.
2. References for shadows, mirrors and glass: the existing ray tracer, averaged over many seeds.
3. Reference for bounced light: a small path tracer in NumPy, for boxes and spheres only, kept in `benchmarks/`. Its pictures are stored, not rendered in tests.

**Why this way:** the ray tracer has no diffuse bounce, so it cannot judge GI. Rendering the scenes in Blender would add a dependency and differences in materials and lights.

**Gate 0:** baseline numbers and pictures are recorded here, for both device tiers and the integrated GPU.

## Phase 1: Better BRDF and specular antialiasing

**Why first:** environment, GI and reflections all multiply by the BRDF. Changing it later would mean re-recording and judging everything twice.

### 1.1 Energy-conserving BRDF

**How**
1. In `pbr_brdf_terms`, replace the Schlick geometry term by the height-correlated Smith visibility term.
2. Render a 64x64 `Rg16Float` table of the split-sum terms (DFG) once per device.
3. Scale the specular terms by the multiple-scattering compensation read from the table, and reduce the diffuse part by what the specular part reflects.
4. Use the table for ambient specular too, instead of `fresnel * environment`.
5. Do the same in the ray-traced path, which shares `pbr_brdf_terms`. Keep the noise estimate in step.

**Why:** rough metals lose much of their light today, and ambient reflections at grazing angles are too strong.

**Why this way:** the table costs one texture read and is exact for this BRDF. Fitted formulas save the slot but are off at low roughness, where the compensation has to be right. It is drawn, not computed, as `Rg16Float` is not a storage format under default limits.

**Watch for:** `pbr_rt.wgsl` weighs its reflection samples by the old geometry term. Both change together.

### 1.2 Specular antialiasing

**How**
1. In `pbr_lighting_ex`, widen the roughness by how much the normal varies within the pixel, from its screen derivatives, with an upper limit.
2. For glTF, take the derivatives after normal mapping, so detail in the texture counts.

**Why:** MSAA smooths edges, not shading. Highlights on fine normals sparkle while they move.

**Why this way:** it needs nothing from other frames. TAA, the usual answer, would break the rule that frames are independent.

**Watch for:** derivatives must be taken in uniform control flow. Compute them at the start of the fragment shader.

**Gate 1**
- White furnace test: a white metal in uniform white light stays within 2% of white at every roughness.
- Flat, smooth surfaces are not blurred by 1.2.
- PBR and RT goldens are looked at and re-recorded; the others do not change.

## Phase 2: Environment lighting from the skybox

**Why:** this is the largest gap. Metals and glass are made of what they reflect.

### 2.1 Capture the sky in a cube map

**How**
1. Give `skybox.wgsl` and `procedural_skybox.wgsl` a second fragment entry which takes its direction from a cube face instead of the camera. User code in `procedural_skybox_color` stays as it is.
2. `environment.rs` renders the six faces of a 256 pixel `Rgba16Float` cube with mips; 128 pixels while the sky is animated.
3. Render again only if the sky's texture, uniforms or shader changed, or if its code reads `time` and time moved. `temporal_surface.wgsl` detects styles which read time in the same way.
4. The first visible sky in drawing order is used. `Camera.set_environment(skybox)` overrides it.
5. Include `light_strength` and the sky's opacity, so fading a sky in also fades its light in.

**Why:** a shader cannot read the sky at an arbitrary roughness from an equirectangular picture or from code.

**Why this way:** rendering through the sky's own shader supports every present and future sky, including those written by users.

### 2.2 Filter it for roughness and diffuse light

**How**
1. A compute pass filters each mip for one roughness by importance sampling the GGX lobe, reading blurrier source mips for wider samples. 32 samples while animated, 128 when still.
2. Another pass projects the cube onto nine spherical harmonics, for diffuse light.
3. Limit very bright, tiny sources in proportion to the size of the lobe, so the stars of `SpaceSkybox` do not become specks.

**Why this way:** both results are smooth and cost one read each while shading. Nine numbers are enough for diffuse light, and take no texture slot.

### 2.3 Use it while shading

**How**
1. Replace the body of `pbr_environment(direction, roughness)` with a read of the cube, and keep the gray gradient when there is no sky.
2. Add the sky's diffuse light in `pbr_ambient`.
3. Fade reflections which point below the surface when a normal map tilts the normal.
4. Ray tracing gets it through the same function, for rays that miss and for ambient light. Check the interplay with B-80: AO must not darken a traced reflection twice.

**Why this way:** every raster and RT path calls these functions already, so both tiers match without further work.

### 2.4 Better skies

**How**
1. Load `.hdr` panoramas in `Skybox("studio.hdr")`: decode in Rust and upload as `Rgba16Float`.
2. Add `StudioSkybox`, a procedural sky with a few soft light panels, for `set_environment`.

**Why:** an 8-bit picture cannot hold the sun or a lamp, so its reflections look dull. A studio gives metal its shape in scenes with a plain background.

**Why this way:** `.hdr` is what free sky libraries offer and is simple to decode. `.exr` needs a large dependency and can come later.

**Gate 2**
- A mirror sphere shows the sky within a small error of the ray-traced one.
- An animated `SpaceSkybox` is within budget, and its reflections do not flicker.
- Pictures without PBR surfaces do not change. RT and PBR goldens with a sky are re-recorded.
- `USAGE/skyboxes.md` and `USAGE/pbr-materials.md` are updated.

## Phase 3: Shadows for all three lights

**Why now:** the voxels of phase 4 are lit through these maps, and light that ignores walls would make GI leak badly.

### 3.1 Three shadow maps

**How**
1. Turn the shadow map into an array with one layer per light, and move the matrices into `LightingUniforms`.
2. Draw a layer only if its light is on and casts, each with its own signature.
3. Keep the meaning of `shadow_angle`, `shadow_distance`, `shadow_bias` and `shadow_target` for each light.
4. When a light's cone was left at its defaults, narrow it to the bounds of the casters, in coarse steps computed from the present frame only.

**Why:** the default cone of 120 degrees wastes most of the map. Fitting it gives sharper shadows for nothing.

**Why this way:** an array uses one texture slot however many lights cast. Coarse steps keep edges from crawling when a caster moves.

### 3.2 Soft shadows that widen

**How**
1. Search the map for blockers, estimate the penumbra from their distance and `Light.radius`, and filter with that width (PCSS), up to 16 + 32 taps on medium.
2. A light with radius 0 keeps the present filter, and `softness` keeps its meaning there.
3. Stop early when the search finds no blocker, or nothing but blockers.
4. Make the normal offset follow the size of a shadow texel at that distance instead of the fixed 0.02. This settles the raster half of B-83.

**Why this way:** it uses the radius ray-traced shadows use, so both tiers look alike. Variance shadow maps blur more cheaply but leak light, which shows on simple scenes.

**Watch for:** rotating the taps per pixel leaves grain, and there is no history to hide it. Use a fixed pattern with enough taps, and judge it on a plain white floor.

### 3.3 Cut-out shadows

**How:** a second shadow pipeline for glTF MASK materials which reads the texture and the cutoff, as proposed for B-81. All others keep the present one.

**Gate 3**
- Error against ray-traced soft shadows is lower than today for all three lights.
- `ShadowGolden` is re-recorded; its key shadow stays in place.
- B-81 and the shadow entry in 7.5 of `BUGS.md` are removed.

## Phase 4: Voxel GI, GTAO and quality presets

### 4.1 Voxelize the scene

**How**
1. Each eligible surface material gets a `voxel` module, made like the `temporal` one, so vertex styles are included.
2. Draw every opaque, depth-tested, world-space 3D surface three times, once along each axis. The fragment shader keeps a triangle only in the view it faces most.
3. Draw into a small multisampled dummy target of twice the volume's resolution, so thin and small triangles are not missed.
4. In the fragment shader, compute diffuse light from the three lights with shadows, add emission, and add it all up with integer `atomicAdd` in a storage buffer.
5. A compute pass averages the sums into a `Rgba16Float` 3D texture, with coverage as alpha.
6. Skip everything while the signature (surfaces, lights, shadows, volume) is unchanged, as the shadow pass does.

**Why:** cones need the scene's light in a form that can be blurred in advance.

**Why this way**
- Drawing three times replaces the geometry shader which WebGPU does not have. Working out the axis in the vertex shader would paste the vertex code three times, and that code is slow to compile already, see `surface_mesh.wgsl`.
- Integer sums do not depend on the order in which the GPU draws. Storing the last color would flicker and differ between renders.
- Legacy-lit surfaces take part with their written color: they block and reflect light, but receive none.

**Watch for:** writing storage from fragment shaders needs the `FRAGMENT_WRITABLE_STORAGE` downlevel flag. Without it GI stays off with a warning.

### 4.2 Place the volume

**How**
1. Use nested cubes, each twice as wide as the one before, around the camera frame's center. The finest is a power of two wide, chosen from the frame's height.
2. Move them in whole steps of coarse voxels.
3. While zooming across a power of two, blend the finest and coarsest cubes in and out.
4. `set_pbr_quality(gi_bounds=(center, size))` fixes the volume instead.

**Why:** scenes range from atoms to planets, and detail matters where the camera looks.

**Why this way:** the frame's center and height say where the subject is. Everything is computed from the present frame, so no frame depends on another, and whole steps keep the light from swimming.

### 4.3 Filter by direction

**How**
1. Build the blurred levels six times, once per axis direction, in one atlas texture.
2. Cones read the three directions they face.
3. Start cones off the surface by one voxel along the normal.

**Why:** a wall lit on one side must not glow on the other. Averaging both sides is the main cause of leaks.

**Why this way:** six directions cost less memory than one finer level, and help more with thin walls. `Square3D` walls have no thickness at all, so this is the most important check of the phase.

### 4.4 Screen pass: diffuse light and GTAO

**How**
1. Prepass: depth and normals of opaque 3D surfaces at half resolution (full on high), with a `temporal`-like module without velocities.
2. Trace six cones over the hemisphere of each pixel. Where a cone leaves the volume, add the sky from phase 2, scaled by what the cone has not hit yet.
3. GTAO in the same pass. Its short-range visibility darkens what the voxels are too coarse to see.
4. Smooth GTAO's fixed 4x4 pattern with one depth-aware 4x4 blur. The cones need none.
5. In `pbr_lighting_ex`, read the four nearest texels, weighed by depth and normal, and use the result in place of the sky's unblocked diffuse light.
6. Glass and other see-through surfaces trace their own few cones in the fragment shader, since they are not in the prepass.

**Why this way**
- Bounced light is smooth, so half resolution is enough, and each material still applies its own albedo at full resolution.
- GTAO multiplies indirect light only. Direct light has real shadows.
- The upscale compares with the pixel's own depth and normal, which avoids today's halos at edges.

**Watch for:** the prepass uses the geometric normal, not the normal map. If `DamagedHelmet` looks flat in indirect light, store the light as first-order harmonics; decide with pictures.

### 4.5 Second bounce

**How:** on high, a compute pass traces from each filled voxel through the lit volume, multiplies by the voxel's stored albedo, and filters again.

**Why:** closed rooms are too dark after a single bounce.

**Why this way:** both bounces happen within one frame. The usual trick, reading the last frame's result, is not allowed here.

### 4.6 Quality presets

**How**
1. Add `Camera.set_pbr_quality(level, **overrides)` and `Scene.pbr_quality`, stored in `RenderState`, so seeking restores them.

   | | low | medium | high |
   | --- | --- | --- | --- |
   | Voxels per side, cubes | 64, 2 | 128, 2 | 128, 3 |
   | Voxel memory, about | 12 MB | 96 MB | 160 MB |
   | Bounces | 1 | 1 | 2 |
   | Screen pass | half | half | full |
   | Reflections (phase 5) | voxels and sky | half resolution | full resolution |
   | Glass layers (phase 6) | 1 | 2 | 4 |

2. Overrides: `gi`, `gi_intensity`, `gi_bounds`, `ao`, `ao_radius`, `reflections`, `glass_layers`.
3. The effects toggle in the preview's HUD turns the quality features off too.

**Why this way:** three words cover most scenes, and every part can be changed. It belongs to the camera, not the effect list, because it has to run before the scene is drawn.

### 4.7 Remove SSGI and SSAO

**How**
1. Delete both effects, their shaders, their code in `postprocess.rs`, `bench_ssgi.py`, `test_ssgi.py` and `SSGIGolden`.
2. Leave two names which raise an error: use `self.camera.set_pbr_quality("medium")`.
3. Keep the depth resolve and the PBR stencil bit, which `RtAtrous` and phase 5 use.
4. Update `PBRGallery`, the usage pages, `STRUCTURE.md`, the public API fixture and D-04.

**Why this way:** without the two names, old scenes would fail with a bare `NameError`.

**Gate 4**
- Cornell box: lower error than SSGI against the path-traced reference, and colored light from walls outside the picture.
- A lamp lights the room without specks.
- A black room behind a lit `Square3D` wall stays dark, within a limit set from the reference.
- Moving and zooming scenes do not flicker or pop.
- A frame rendered alone equals the same frame in a full render, byte for byte.
- Within budget on both tiers; low is measured on the integrated GPU.

## Phase 5: Reflections

### 5.1 What the scene pass writes

**How**
1. PBR pipelines write two more targets: the reflection's color weight with coverage in alpha (`Rgba8Unorm`), and normal with roughness (`Rgba16Float`). Other pipelines leave them alone, like `NoiseTarget::Kept`.
2. The scene color still contains the fallback reflection, from voxels or sky.
3. Resolve normals and depth by taking the nearest sample, not the average.

**Why this way:** together with the color this is 24 of the 32 bytes allowed per sample. In frames which also hold ray-traced surfaces the noise targets come on top and exceed 32, but those devices have higher limits. If the adapter's limit is still too low, such mixed frames skip 5.2.

### 5.2 Screen-space reflections

**How**
1. Build a depth pyramid and march the mirror direction through it, with a thickness that grows with distance.
2. Build a blurred pyramid of the scene color, and read it at the level given by roughness and hit distance.
3. Fade out at the screen's edge, for rays towards the camera, and between roughness 0.5 and 0.7.
4. Draw `weight * confidence * (hit - fallback)` onto the multisampled color with additive blending, where the PBR stencil bit is set. Divide the weight by its coverage first.

**Why:** the sky alone cannot show a sphere standing on a polished floor.

**Why this way**
- One ray and a blurred read give glossy reflections without noise. Random rays per pixel would need the history that is not allowed.
- Adding only the difference keeps the picture right wherever a ray misses, and custom styles keep working.
- Drawing into the multisampled target lets glass and text come after it with correct edges.

### 5.3 Voxel reflections

**How:** trace one cone with the lobe's width in `pbr_ambient`, ending in the sky, and use it as the fallback. Below roughness 0.2 a voxel would show as a block, so widen the cone to that and blend with the sky by how open it is.

**Why:** in a closed room a missed ray must not show the sky.

**Why this way:** the volume is there already, and rough surfaces, where screen rays are weakest, are where cones are best.

**Gate 5**
- Lower error than phase 2 against ray-traced mirrors, on a polished floor and on spheres.
- No sky visible in reflections inside a closed room.
- No flicker with a slowly turning camera. Text and strokes in front of a mirror stay clean.

## Phase 6: Glass with refraction

### 6.1 Draw glass after the rest

**How**
1. Surfaces with `transmission` above 0 leave the scene pass. They are drawn from far to near, after all other depth-tested draws of the scene and before what is fixed in frame.
2. The multisampled color is resolved and copied, with a blurred pyramid, before each layer. Objects beyond the limit of layers share the first copy.
3. 2D mobjects whose center is nearer than the glass are drawn after it, as strokes write no depth.
4. Send glTF BLEND surfaces through the same sorted path, without refraction. This settles the BLEND entry in 7.4 of `BUGS.md`.
5. With quality off there is one layer.

**Why:** glass has to read what is behind it, and a pass cannot read its own target.

**Why this way:** sorting whole objects is enough for lenses, prisms and vessels. Per-pixel lists would cost memory and a second path through every material.

### 6.2 Thickness and refraction

**How**
1. For each layer, draw the glass once more, keeping the farthest depth and its normal.
2. Bend the view ray at the front by `ior`. Find where it leaves with two steps through the far-side picture, limited by opaque objects inside the glass.
3. Bend it again at the exit. Total reflection takes the reflected direction.
4. March the exit ray against the scene depth, as in 5.2, and read the copied color there. Off screen, use a voxel cone or the sky.
5. If the near and far side coincide, treat the surface as a thin pane which does not bend light.
6. Read a blurrier level for rough glass.

**Why:** a solid sphere of glass shows the scene upside down. A shift by the normal alone cannot do that.

**Why this way:** near and far are found by depth, not by which way a triangle faces, as the winding of a `Surface` depends on its formula. Two bends cover convex shapes, which are most of what physics scenes need.

### 6.3 Surface, color and shadow

**How**
1. Mix reflection (sky, voxels) and refraction with the dielectric Fresnel term, which `pbr_rt.wgsl` has. Move it to `pbr.wgsl` and share it.
2. Tint by the base color, and by `absorption` over the real thickness.
3. `transmission` between 0 and 1 mixes with the opaque material. Opacity still fades the whole object.
4. Take glass out of the opaque shadow maps. Draw it into a color map per light, which multiplies by its tint.

**Why:** a black shadow under clear glass gives the trick away.

**Why this way:** multiplying needs no sorting. Material settings mean the same in both tiers, so a scene looks similar with ray tracing on and off.

**Gate 6**
- A sphere, a prism and a pane match the ray-traced shape of the background closely enough in a side-by-side picture, and the error is recorded.
- Glass behind glass is visible on medium.
- Labels in front of and behind glass are both right.
- Scenes with opaque PBR only are byte for byte the same as before this phase.

## Phase 7: Showcase, documentation and final checks

**How**
1. Update `PBRGallery` to the new features. Further showcases only if asked for.
2. Usage pages: add `USAGE/realistic-rendering.md` for quality, GI and reflections, and link it from the index. Correct the statements that glass needs ray tracing.
3. Update `STRUCTURE.md`, and tick the item in `ROADMAP.md`.
4. Notes in `crates/phanim-render/AGENTS.md`, only for what tests cannot hold: the order of a frame, the rule against history, leaks as the thing to check in voxel changes.
5. Record the final timings here for all three presets.

**Why:** the automatic parts need no reading, but the one call has to be easy to find.

**Gate 7:** all checks in `AGENTS.md` pass, on both device tiers.

## Tests

- **cargo:** WGSL validation of every new module, texture count of the largest material, volume placement, layout of the new uniform block.
- **Python:** settings survive seeking, removed names raise a helpful error, validation of arguments, a frame alone equals the frame in sequence.
- **Goldens:** one each for sky reflections, soft shadows, GI, screen reflections and glass. `SSGIGolden` goes away. Each one is looked at before it is recorded, and no tolerance is loosened.

## Risks

| Risk | Handling |
| --- | --- |
| Light leaks through walls without thickness | Directional voxels, offset cones, GTAO, `gi_bounds`. Checked at gate 4 with a scene made for it |
| Voxels are too slow for scenes where everything moves | Signature per scene part first. If that is not enough, voxelize the coarser cubes at lower resolution. Never spread the work over frames |
| Light pops when the volume moves or changes size | Whole steps and blending between cubes, tested with a zoom |
| No texture slots are left for glTF glass | The cargo test. If more are needed, pack roughness and occlusion on import |
| Shader compile time grows, and hot reload with it | New modules are built only when their feature is on. Cold start and reload are measured at each gate |
| Existing PBR scenes change look | Intended for phases 1, 2, 3 and 6. Listed in `USAGE/migration-notes.md` |
| Integrated GPUs miss the target | Low has no screen-space reflections and 64 voxels per side. Measured from phase 0 on |

## Known limits

EEVEE shares the first three.

- Screen reflections and refraction only show what is on screen, apart from the blurry voxel and sky fallback.
- Reflections do not show glass.
- Light passes through glass in straight lines, so there are no caustics.
- Concave glass is treated as one solid from its nearest to its farthest point.
- Details smaller than a voxel do not bounce light.
- 2D mobjects do not take part in GI, as today.

## Out of scope

- Fog and light shafts, dispersion without ray tracing, subsurface scattering, depth of field and motion blur.
- Reflection probes placed by hand. They can become another fallback in 5.3 later.
- Voxel GI for ray-traced surfaces. It would fit well, since that tier has no diffuse bounce.
- Distance falloff for lights.
- Rebuilding `render_frame` (S-26).

## Carried over from the previous plan

The expanded preview view still needs these checks in a real window:

- wide, tall, maximized and full screen; minimizing and restoring
- seeking, stepping and playing after a resize; resizing while playing and while paused
- a skybox scene and a ray-traced scene in a tall window
- clicking and dragging near the window's edges
- the video outline with `tab`, on dark and light backgrounds, compared with a written frame
