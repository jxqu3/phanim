# AGENTS.md

Rendering, shader, PBR and ray-tracing invariants. These span
`phanimlib/shaders/`, `phanimlib/renderer/` and `crates/phanim-render/`: read
this before changing either side. The "shaders and the renderer change
together" tripwire is in the repository root `AGENTS.md`.

## Rendering

- Shaders own shared constants: `MAX_STEPS` (`stroke.wgsl`), `COLORMAP_STOPS`
  (`finalize_color.wgsl`). Texture kinds are defined only in `resources.rs`
  `TEXTURE_KINDS`. Python and Rust read these from the source
  (`_shader_int_constant`, `int_constant`); never copy the value. A cargo test
  checks that the declarations other code reads still exist.
- Live mobjects and recorded states both reach the engine as `DrawItem`s
  (`renderer/display_list.py`). What drawing newly reads of a mobject goes into the item in
  both `_describe` and `_recorded_item`; if it goes to Rust, into `_draw_look`. What the preview can switch off is decided in
  `RustEngineRenderer._submit`, never when recording. A buffer's version must never return
  with other content: recorded ones count from `RECORDED_VERSIONS` (`draw.rs`), live ones by writes.
- A live item is only described again after an assignment to its mobject (`attribute_watchers`). If it is to depend on
  anything else, `_collect` has to notice that itself, as it does for uniforms, the tree and PBR groups. It must then return
  a new list, since `_submit` keeps what it prepared for as long as the list is the same.
- What `can_follow` or `build_draw_batches` reads of a draw must be compared in
  `frame/sync.rs`, or a recorded bundle keeps the old picture. Add a row to
  `test_a_change_reaches_a_recorded_bundle` for it.
- Strokes test depth (`LessEqual`) but write none, so they do not occlude later
  draws; `stroke.wgsl` moves non-flat corners onto the fill's plane.
- Do not widen bloom by spacing taps apart (banding): `bloom_level_weights` picks smaller levels.
  It relies on the variance of the filters in `bloom.wgsl`; change both together. The
  bright pass uses the brightest channel, not luminance.
- The RT denoiser uses stencil bit `GI_MASK_BIT` as every stencil reference:
  PBR surfaces set it, other draws zero it, winding uses the low 7 bits, and
  `GI_MASK_CLEAR` stops hidden fills erasing it. Fixed-in-frame 2D overlays
  write no depth. It runs before `Bloom`. Keep `gi_common.wgsl` in step with
  `project_point.wgsl`.
- Materials output linear light (`written_to_light`, or `bounded_light` if already linear) into
  the half-float scene target, and only `display.wgsl` applies exposure and the curve. Never tone
  map or encode in a material, and clamp wherever code assumes values <= 1.
- Mobject colors stay as written in data, uniforms and vertex shaders; they are converted once,
  per fragment. PBR takes linear colors, and glTF colors are linear already.
- The order of a frame is that of the `encode_*` calls in `record_frame`, and a pass may only read what an earlier
  one wrote: shadow maps, sky, voxels, prepass with everything found from it, solid surfaces, reflections, glass
  from far to near, post-processing. Light is ready before the scene pass on purpose: each material multiplies it
  by its own color, so styles of users need no G-buffer.
- Raster shadows (`Camera.enable_shadows`) have one layer of the map per light. A layer
  is skipped while its signature (casters, resolution, the light's key) is
  unchanged, but must still be cleared when casters disappear. The depth
  pipelines bind only group 0 binding 0.
- Do not draw the small levels of a depth texture from each other: the integrated AMD GPU then
  reads wrong depths. `shadow_nearest` is a color texture for that reason. Run
  `tests.test_shadows` with `PHANIM_GPU_ADAPTER=amd` after changing it.
- `screen_shadows.wgsl` has half the size, and a pixel only uses it where all four texels around it fit and
  agree. Judge changes on `CyberpunkStreet` against `PBR_SHADOW_STEP = -1`, which turns it off: errors hide
  sparkles on thin edges. Few pixels need their own shadow, but they lie along lines, and each slows down
  all that the GPU shades with it.
- `PBR_ONLY_SCREEN` (`low` and `medium`, with soft lights only) has no other way to a shadow than the screen. Keep loops
  and fallbacks out of `pbr_read_blended` and `screen_blend`: code that hardly ever runs still made the whole
  scene pass up to twice as slow, on both GPUs. So time changes to `pbr.wgsl` there, not only on `high`.
- A constant vector or array that only WGSL `let`s use can make a module with overrides invalid, but only once a
  pipeline is built from it. The cargo tests do not see that, `test_pbr_quality.py` does.
- Frames with a prepass draw the depths of plain surfaces first (`prepare_depths`). Whatever may cut a part of a
  surface away has to stay out of that (`Material::is_plain`), or it hides what is behind the part.
- `ambient_occlusion.wgsl` must leave an open surface at exactly 1, or whole floors change their
  color with the quality. Compare changes with ray-traced AO (`rt_ao`) at the same radius, as the
  bias alone can look like an improvement.
- Voxels: check leaks and lamps together after any change to `voxel_trace.wgsl`, `voxel_cones.wgsl` or `voxels.wgsl`
  (`wall`, `turned_wall`, `lamps` and `cornell` of `benchmarks/bench_raster_pbr.py`). Wider samples
  smooth small lamps but reach through walls. Samples more than a texel apart leave stripes, and
  `PATTERN` belongs to the steps of the three blurs. Judge small lamps against `World.bounces = 1`,
  since the path tracer lights matte surfaces from them directly. Blocking adds up along a cone (`voxel_add`); when
  multiplied, thin walls let half of the light through. Judge brightness against a path-traced
  single bounce (`World.bounces = 2`), since the references have all of them.
- What glows is kept apart from what is reflected (`voxel_sample_glow`): it adds up area, and must never go
  through `voxel_add`, which counts lamps more than once. Judge its brightness with `lamp` and `lamps_once` of
  `bench_raster_pbr.py`, not with `lamps` on levels with one bounce: too much light looks better there.
- A listed lamp (`lamps.rs`) gives its `share` by formula, and the voxels must give exactly the rest to the
  screen's cones, but all of it to `first_levels`, or its light does not bounce. Whatever shows a lamp
  twice, such as reflections, has to leave out `pbr_lamp_highlights`.
- Measure lamp shapes from the mesh and the present matrix alone. Placing the shapes of an earlier frame
  again rounds differently, and then a frame is not the same alone.
- Shadow cones of lamps are picked by a repeating pattern. Only add how the blocked light differs from the
  unblocked one, which is exact, or the pattern shows on open floors. Reading voxels along one axis or
  in wider steps is cheaper, but leaks 26 to 70% through walls.
- Surfaces are drawn into voxels as materials, without light. What they leave must not depend on the
  order the GPU draws in or on which draws were kept (`voxel_keep.rs`), so only add whole numbers.
  Kept voxels only get their fragments back, which `average_sums` takes as a mark: whatever draws into one
  has to add to them.
  A material shader that reads textures or uniforms of the frame, other than the frame uniforms, is
  drawn again in every frame (`FrameReads`).
- Voxel passes work on lists of what is filled, about 5% of a cube. Give a pass its own list rather
  than leaving most threads idle: one that worked on every fourth voxel took three times as long.
- Cones of further bounces repeat in a pattern over 4x4x4 blocks. Each flat layer of it has to look
  in all directions (`cell_number`), or walls get light from only some.
- Voxel cubes only move in steps of the widest sample (`CUBE_STEPS` and `VOXEL_WIDEST_PARTS`), and
  their sizes are powers of two, or light swims while the camera moves. With more than one bounce, every cube
  is filled again when one changes, since the second reads the first from all of them.
- Cone code in a surface shader slows down every surface that has it, even if it is not run. It is
  only compiled for draws outside the prepass (`PBR_TRACES_VOXELS`, `PipelineState::traces_voxels`).
- A style's vertex code is slow to compile, and each pass that uses it adds to every hot reload.
  Leave out the styled normal where it is not needed (`NEEDS_STYLED_NORMAL`).
- The sky's opacity and `light_strength` are applied while shading, never drawn into its cube map,
  or a fade would draw and filter it in every frame. `environment.rs` decides from the shader text
  whether a sky changes with the frame (`reads_frame`). Keep `fs_environment` free of frame uniforms.

- A surface's records hold its mesh, and the `model` uniform places it (`phanim_core::transform`).
  Whatever reads points applies it: `surface_mesh.wgsl` (the only shader to read them), the
  triangle order (`surface.rs`), ray tracing (below), the history of `temporal_surface.wgsl`, and the boxes of shadow casters (`phanim-core/src/shadow.rs`).
- A matrix which mirrors keeps the front of each triangle the front. Rays judge it in the
  coordinates of the mesh. `read_surface_vertex` swaps two corners of a listed triangle, so read
  `vertex.index` and never the index the vertex shader got. Grids need neither: their normals
  are worked out from placed points.

- Never close a device of an AMD GPU (`KEPT_DEVICES` in `device.rs`), and open devices only with `open_device`:
  closing one breaks multisampled textures for all others of the process. After a change to ray queries, to
  shaders that read multisampled textures or to `device.rs`, run `tests.test_renderer_rust` and
  `tests.test_reflections` with `PHANIM_GPU_ADAPTER=amd`. Save your work first, as a hang freezes the screen.
- A new GPU pass ends with a `mark`, and a new stage on the CPU with a `lap` (`timing.rs`), or its time counts
  for the next one. Benchmarks read whole sections, so split one with `section/part`. Compare GPU times only
  under the same load: a GPU with pauses clocks down, and the same frame then took twice as long.

## PBR, glTF, ray tracing

- PBR is opt-in via `pbr_params.w`. A shader with its own `uniform_dtype` must
  build on `COMMON_UNIFORMS`; adding a common field shifts later offsets, so
  update `shader.rs`'s layout test. Shaders including `finalize_color.wgsl`
  must not also include `pbr.wgsl`. PBR, RT and the GI mask are for 3D surfaces
  only, decided by `pbr_eligible` (on for `Surface`, off for `TexturedSurface`);
  vector fill/stroke stay legacy-lit.
- Change the BRDF only in `pbr_brdf_terms` / `pbr_light_sum` and `ggx.wgsl`, which the BRDF table
  shares. Weigh indirect specular with `pbr_reflectance`, not with a Fresnel term.
- Highlights of smooth surfaces are thousands of times brighter than white. Pixels widen them
  (`pbr_highlight_roughness`) and ray hits use `PBR_RT_HIT_ROUGHNESS`; without that they sparkle.
- `PBRGroup` keeps per-member binding stacks (not snapshotted; uniforms are),
  follows inner tree changes, and yields to `set_pbr_material` overrides. RT
  settings bind separately (`_rt_stack`), and a member's explicit RT fields win
  field by field. Never share stacks between mobjects.
- `set_pbr` RT, optics and sample arguments do not enable PBR on their own.
- glTF: Rust stays Y-up, the Python wrapper rotates to Z-up. Only base color
  and emissive are sRGB. BLEND is an alpha cutoff of -1. One UV set and
  one wrap mode per material; glTF filters and tangents are ignored.
  `_keeps_pbr_material` makes `PBRGroup` keep the model's materials.
- Ray query is enabled only if the adapter reports it (the one `unsafe` call);
  `ray_tracing_supported` reflects the device, which may be the window's.
- RT covers depth-tested, non-fixed PBR surfaces (transparent included) under
  the nearest RT-enabled `PBRGroup`. BLASes are cached per drawing by data version
  and mesh shape: a uniform change (roughness, IOR) keeps them, and so does a move,
  which rebuilds only the TLAS. Recoloring rewrites the records and rebuilds. wgpu 31
  cannot refit a BLAS, and a changed BLAS forces a TLAS rebuild. Budget: 2M triangles / 128 MB.
- The BLAS and `rt_vertices` are in the mesh's own coordinates, which may be of any size: no
  absolute lengths there. The matrix goes to the TLAS instance and to
  `RtInstanceMaterial.model`; whatever reads `rt_vertices` without a ray hit applies the latter.
  A matrix which cannot be inverted places the records on the CPU instead (`split_model`).
- `pbr_rt.wgsl` is a material variant with bind group 3, spliced into
  `pbr.wgsl` at marker comments; keep its declarations out of the shadow modules.
  No render bundles while RT is active. Guard storage lookups with
  `arrayLength`; sample the hit atlas with explicit level 0.
- Judge steps off a surface (`PBR_RT_GLASS_STEP`, `PBR_RT_ENTRY_STEP`) with and without
  antialiasing, and on small objects: `Camera()` has none by default, scenes have 4 samples.
- Shadow/AO/alpha rays attenuate by transmittance. `pbr_rt_trace_path` handles
  nested media with interface and bounce caps. Dispersion, gratings and thin
  films apply to the primary hit only; hits see ordinary materials. Live
  preview (`frame.light_radii.w`) lowers sample, band, order and bounce caps.
- Shadow/AO rays use one query in one loop, for opaque and see-through instances alike: see-through ones carry
  `FORCE_NO_OPAQUE` (`blocks_light` in `acceleration.rs`) and come up as candidates, in any order. Other rays
  pass `RAY_FLAG_FORCE_OPAQUE`. Do not split it into a test for occluders and a second query: the integrated
  AMD GPU then hangs until its device is lost. Two masked queries were also slower, since most rays hit nothing.
- Emitters (`emitters.rs`) are lit by `pbr_rt_emissive_light`. Their triangles are weighed
  again only when the mesh changes or is stretched unevenly. A pixel that traces
  reflection rays gets only its diffuse part, since those rays meet the emitter;
  adding specular there counts the lamp twice. On hits, `pbr_rt_emissive_estimate`
  must stay free of noise.
- Judge the noise of lamps on `EmissiveLightsShowcase` in an averaged preview too: few samples of
  many colors make `rt_accumulate.wgsl` restart its average and leave ripples that the
  benchmark rooms hardly show. A converged reference must average linear light, not
  tone-mapped pixels.
- RT samples are a lattice shifted by a per-pixel screen-space pattern
  (`pbr_rt_jitter`). Neighbors are spread on purpose so the denoiser cancels
  their error: judge a sampling change on denoised frames, not raw ones.
- Shadow rays stop after `PBR_RT_PROBE_SAMPLES` agree, tracing the light's rim
  first. Fewer probes, or probes spread over the disk, lose thin occluders. AO
  has no early stop: it saved 7% there and missed nearby occluders.
- Spectral refraction weights bands photopically times a white-balanced tint.
  Do not integrate RGB bands through XYZ (neon, pink results).
- `RtAtrous` (Python `RTDenoise`) is inserted automatically first in the effect
  list on RT frames and stripped otherwise; an explicit one only configures or
  disables it.
- Judge an `rt_atrous.wgsl` change by its error against a many-seed reference,
  on a textured floor too: more smoothing looks cleaner but scores worse
  (`benchmarks/bench_rt_heavy.py --quality`).
- The denoiser filters linear light, but tells noise from detail on `compared_light` of the
  exposed light. The noise that `pbr_rt.wgsl` measures uses the same function; change both
  together. It is only for comparing: never turn a compared value back into light.
- A sampled effect added to `pbr_rt.wgsl` must add its variance to
  `pbr_rt_variance`, or the à-trous filter treats its noise as texture. Its light
  without that noise goes into `pbr_rt_unshadowed`, which must have none.
- Look at outlines over dark shadows after a change to `rt_atrous.wgsl`: errors there
  are easy to see but hardly count in the score.
- Frame history (`temporal.rs`) is for live previews only: a recorded frame must
  never depend on the one before it, or rendering a sub-range changes it. Any new
  jump in time or view calls `Camera.reset_history()`; playback must not.
- Judge an `rt_accumulate.wgsl` change on moving scenes too, against a converged
  frame of the same moment: a longer average looks better only while still. Keep
  the average 32-bit and in linear light; both biases look like noise. Its margins are
  shares of the light, since a fixed amount leaves trails in dark scenes.
- `pbr_can_average_frames` picks both the samples a pixel traces and whether it is
  averaged. If the two ever disagree, pixels flicker or stay noisy.
- `temporal_surface.wgsl` must place vertices as the main pass does. A shader
  that moves them outside `read_surface_vertex` gets a wrong velocity.
- `make_goldens` hides its argv while importing `phanimlib`, which parses
  `sys.argv`. `RayTracingGolden` needs ray-query hardware.
- Reflections (`reflections.wgsl`) are added after the scene pass, onto its resolved picture. In frames
  that have them, an opaque PBR surface leaves out what it reflects of the sky and lamps
  (`PBR_REFLECTS_LATER`), and everything else covers its share by its own alpha. So a term added to
  `pbr_ambient` or the lamp highlights has to go into `fs_surroundings` too, or it is missing there.
- Reflected rays end only at opaque surfaces (`blocks_reflections`), whose depth is in the target of the
  reflecting surfaces, negated if they reflect nothing. Judge a change to `trace_screen` on
  `CyberpunkStreet` and `ManyLampsGolden` too: the scores hardly show streaks, holes and drips.
- `fs_screen` follows one ray of the lobe per pixel, and each block of 8 by 8 pixels has all of them. So whatever
  makes a ray count less must vary smoothly between pixels: taken from the ray itself, it shows as a weave. Look at
  the road of `CyberpunkStreet` (wide lobes) and at the highlights in `ReflectionGolden` (narrow ones) enlarged, as
  each change to `fs_resolve` or `fs_smooth` tends to help one and spoil the other.
- Judge reflections on `mirrors`, `metals` and `helmet` of `bench_raster_pbr.py`, and look at outlines of
  smooth balls: cones that hardly leave a surface meet its own voxels, which leaves dark dots there.
- Metals are lit as matte in the voxels, and only the cones of `reflections.wgsl` follow what they mirror
  (`mirrored_light`), as a second trace for all others costs too much. What such a cone sees of the sky must come
  from `pbr_environment` and not from `voxel_sky`, whose ambient light is that of matte surfaces.
- Everything see-through by material (`SeeThrough`) is drawn after the scene pass, in the stages that
  `frame/see_through.rs` gives every draw. A stage above 0 has only the color target, and its pipelines
  must be made for that. Ray-traced materials always stay in stage 0, or the denoiser misses their noise.
- A pass ahead of the scene must skip what is not `is_solid()`, unless it means to have glass.
- `inserts/glass.wgsl` reads three bindings of the frame as something else than their name says (see its
  top), to stay within 16 textures. Code shared with solid surfaces must not read those in glass.
- Reflections are added to the resolved picture, but glass is drawn on the samples. So in frames with both,
  the difference that reflections made is added to the samples first (`encode_reflections` in `glass.rs`).
- Judge glass on `glass` of `bench_raster_pbr.py` and on `GlassGolden`.
- The memory tab of the debug window sorts GPU memory by label. Give each new buffer and texture a
  label, and its prefix a group in `LABELS` (`memory.rs`), or it counts as "other". A new pass that
  draws mobjects adds its draws to `DrawStats` (`frame/counts.rs`).
