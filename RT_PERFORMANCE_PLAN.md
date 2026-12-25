# Plan: RT performance — upscaling and denoising

Status: **P0 to P6 done (2026-12-24); P6b (texture loss in the
denoiser) done, but its default filter is not decided; P7 to P9 not started.** This
document expands the analysis of the RT upscaling/denoising question into a
working plan.
Per `AGENTS.md`, each further phase waits for the user's confirmation. The P0
baseline is in section 7.

---

## 1. Summary

The cheapest speed is in the frames themselves: several open `BUGS.md` items make
RT frames expensive for reasons no upscaler or denoiser touches (section 2.5).
Beyond that there are two quality-per-cost tracks after the RT scene pass:

| Track | Goal | Best cheap step | Best ambitious step |
| --- | --- | --- | --- |
| **U** — upscaling | Recover output resolution when rendering below it (`render_scale` < 1) | FSR 1-style spatial upscale (EASU + RCAS) in the preview present path | FSR 2-style temporal upscale, preview only |
| **D** — denoising | Remove RT noise without blurring detail | Variance-guided à-trous filter + albedo demodulation + firefly clamp | SVGF-style temporal denoise (preview), OIDN (offline) |

The shared prerequisite for both ambitious steps is the same: **per-pixel
auxiliary data** (velocity, normal, albedo, roughness, variance) and **frame
history**. That is the architectural decision worth making deliberately; doing
it once unlocks the temporal upscaler *and* the temporal denoiser.

Temporal methods have a third prerequisite that is easy to miss: today the RT
noise is **identical every frame** (section 2.2), so averaging frames of a still
shot gains nothing until preview sampling varies over time.

Recommended order: measure, make frames cheaper, then the deterministic wins
(upscaler, sampling, spatial denoise), then auxiliary buffers and temporal
preview techniques, then the offline ML denoiser. Details in section 7.

---

## 2. Current state (verified in this checkout)

### 2.1 Resolution and presentation

- `Camera.render_scale` (`phanimlib/camera/camera.py`) is validated to
  `0 < scale <= 1`; `--render_scale` and `camera.render_scale` in the config
  file set it. Frames are drawn at `scale * output` and scaled back up.
- In a window, frames are drawn at window size × `render_scale`
  (`draw_at_window_size`); headless/video frames at output resolution ×
  `render_scale` (`get_render_pixel_shape`).
- The preview presents through `phanimlib/shaders/present.wgsl`: **one
  bilinear `textureSample`** onto the surface, whose size follows the window.
- Frames written to disk are resized to the output resolution with PIL
  **Lanczos** in `phanimlib/scene/scene_file_writer.py`.
- `present.wgsl` lives in `phanimlib/shaders/` but is compiled and run by the
  `phanim-window` presenter, which owns the surface and the swapchain.

So an upscaler already exists in the cheapest form, and the `render_scale` hook
is where better ones plug in.

### 2.2 Ray tracing

- RT is opt-in per `PBRGroup` (`ray_tracing="auto" | "on" | "off"`), needs
  `EXPERIMENTAL_RAY_QUERY`, and is a separate material variant (`pbr_rt.wgsl`
  inserted at a marker in `pbr.wgsl`; bind group 3 holds the TLAS and the hit
  scene buffers).
- Features: RT shadows, AO, reflections, refraction with a bounded path
  (8 interfaces / 3 reflection bounces / 10 segments recorded; 4 / 1 / 6 in
  preview), spectral refraction, gratings and thin films.
- Sample counts: defaults 16 shadow / 16 AO / 16 reflection
  (`RayTracingSettings`), clamped 1..32; preview caps them at 4 / 8 / 8 in
  `pbr_rt.wgsl`.
- `frame.light_radii.w` marks a live preview frame (`1`) vs a recorded frame
  (`0`); it already gates the preview path caps.
- (Before P3) Sampling is a golden-angle spiral rotated by a hash of the **world position**
  and `sample_seed`. Nothing depends on the frame, so renders are reproducible,
  a still shot repeats the same noise pattern, and noise on a moving surface
  changes as it moves.
- (Before P3) Every requested sample is always traced; there is no early out for fully lit
  or fully shadowed pixels.
- GPU ray cost scales with pixels × samples × path length. The RT benchmark
  (`benchmarks/bench_ray_tracing.py`, 640×360) measured about **1.40 ms recorded
  / 1.30 ms preview** per frame after 8C.4 on the development machine. It does
  **not** represent a heavy RT frame: RT shadows and AO are off, reflections use
  1 sample (so the preview sample caps never apply), nothing moves, and the time
  includes readback, which the live preview does not do. Do not size any phase
  from it.

### 2.3 Denoiser

- `phanimlib/shaders/postprocess/rt_denoise.wgsl`: a deterministic edge-aware
  bilateral filter.
  - `params.a = (strength, color_sigma, spatial_sigma, color_floor)`,
    `params.b.x = radius`.
  - Weights: spatial Gaussian, tangent-plane distance to the center, relative
    depth, reconstructed normal from depth, and a color-range term with a
    configurable floor.
  - Tolerances scale with the pixel footprint (`frame.pixel_size`, depth), so
    it behaves the same at any resolution.
- `Renderer::render_frame` inserts an internal `EffectDesc::RtDenoise` at the
  front of the effect list whenever an active material uses RT. `PostProcessCache`
  chains 1..4 passes through two ping-pong single-sample textures; each pass
  first copies its input so non-PBR pixels are preserved, then runs a
  stencil-masked `GI_COMPOSITE` pipeline so only PBR pixels change.
- MSAA frames resolve depth into the GI depth target; single-sample frames copy
  depth (`depth_copy.wgsl`). The filter runs in LDR or HDR (it clamps to 60000
  rather than 1 in HDR).
- Python: `RTDenoise` in `phanimlib/renderer/postprocess.py` with `set_*`
  methods, `get_params`, timeline state and a `phanimlib` export. An explicit
  disabled effect removes the automatic denoise, showing raw RT output.
- The pass has **no temporal history, no variance estimate, no albedo, no
  material/roughness guide and no hit-distance guide**. It filters final lit
  color, not irradiance.

### 2.4 Things that do not exist yet

- (Before P5) No velocity/motion-vector buffer, no previous-frame transforms or
  history textures.
- No G-buffer: the renderer has color + depth/stencil only (a PBR stencil bit,
  no normal/albedo/roughness targets).
- No per-frame variance output from the RT shader.
- (Before P5) No image history: the renderer caches buffers, acceleration structures and the
  shadow map, but no frame's pixels depend on an earlier frame, and the timeline
  can seek to any frame.
- No GPU timing: there are no timestamp queries, so per-pass costs cannot be
  measured yet.

### 2.5 Frame costs that are not noise or resolution

Recorded in `BUGS.md` (P1 has since fixed all but P-26); listed here because they bound what Tracks U and D
can gain:

| Item | Cost | Why it matters here |
| --- | --- | --- |
| P-25 | One changed object re-uploads the whole RT hit scene: 40 spheres cost 2.3 ms static, 14 ms with one moving | CPU/upload cost; `render_scale` does not reduce it |
| P-26 | A rigid move rebuilds the mesh and BLAS | Same; recorded rigid transforms also serve motion vectors (6.3) |
| P-28 | Opaque shadow and AO rays fetch full closest-hit data | Makes the most common ray cheaper, with no image change |
| P-29 | Pipeline lookup hashes the full shader source per draw | RT frames never bundle, so they always pay |

(`P-25` etc. are bug IDs; `P0`–`P9` in section 7 are phases.)

---

## 3. Constraints and non-goals

### 3.1 Constraints

1. **Cross-platform**: Windows, macOS, Linux through wgpu 31. No CUDA, no
   OptiX, no NGX, no vendor SDK in the core render path.
2. **Deterministic output**: golden renders and timeline seeks assume a frame
   is a pure function of the scene state at that time. Anything with history
   breaks this unless it is preview-only or explicitly given a reset/warm-up
   policy.
3. **Opt-in and no default change**: existing scenes and goldens must render
   byte-identically when the new features are off.
4. **Preview vs final render are different products**: preview tolerates
   artifacts and needs latency; final video is baked forever and can afford
   time.
5. **No G-buffer today**: adding one touches every pipeline and is the largest
   single cost in this plan.
6. **MSAA and HDR paths must keep working**: the denoiser already runs in both;
   any new pass has to as well.
7. **Lean dependencies**: the project removed `wgpu`, `rendercanvas`,
   `svgelements` and the Python `typst` package; a new heavyweight dependency
   needs a strong reason.

### 3.2 Non-goals

- DLSS, MetalFX or any vendor-locked upscaler in the main pipeline.
- OptiX as the denoiser of the cross-platform path.
- Unreal's TSR as a library (there is no standalone TSR).
- Frame generation (useless offline, adds latency in preview).
- Path tracing or a full path-tracing denoiser redesign.
- Changing the default look of any existing scene.

---

## 4. Track U: upscaling

### 4.1 Terminology

- **DLSS** (NVIDIA): temporal, ML-based, RTX Tensor cores, proprietary NGX SDK.
- **TSR**: Unreal Engine 5's temporal upscaler, part of UE. There is no "AMD
  TSR"; AMD's is FSR.
- **FSR 1**: spatial, EASU (edge-adaptive interpolation) + RCAS
  (contrast-adaptive sharpening), MIT.
- **FSR 2/3**: temporal, MIT, needs motion vectors, jitter, depth, exposure,
  history.
- **FSR 4**: ML-based, hardware-gated, proprietary.
- **XeSS** (Intel): SDK-based temporal upscaler with a DP4a path for non-Intel
  GPUs.
- **NIS** (NVIDIA): spatial upscale + sharpening, open source.

### 4.2 What each family needs from the renderer

| Need | Spatial (FSR1/NIS/CAS) | Temporal (FSR2/TSR/DLSS/XeSS) |
| --- | --- | --- |
| Color | yes | yes |
| Depth | optional | yes |
| Motion vectors | no | yes |
| Per-frame jitter | no | yes |
| History buffer | no | yes |
| Exposure | no | yes |
| Disocclusion/reactive mask | no | yes (depth/normal test or mask) |
| Determinism impact | none | stateful, needs resets |

### 4.3 Options

#### U0 — Keep bilinear (status quo)

- **What**: `present.wgsl` samples the frame texture once.
- **Complexity**: zero.
- **Quality**: soft; preserves aliasing; thin strokes and text lose coherence
  at 0.5x.
- **Performance**: free.
- **Verdict**: keep as the default and fallback.

#### U1 — High-quality spatial resampling (bicubic/Lanczos/Catmull-Rom) + CAS

- **What**: replace the bilinear tap with a 4x4 bicubic/Lanczos kernel in
  `present.wgsl`, optionally followed by contrast-adaptive sharpening.
- **Complexity**: low (one shader, 16 taps; CAS is a few lines more).
- **Quality**: visibly sharper than bilinear. Lanczos rings on hard text
  edges; CAS amplifies whatever noise the denoiser leaves (it runs in the
  presenter, after denoising), so it needs a strength setting.
- **Performance**: <0.1 ms at 1080p output.
- **Verdict**: cheap improvement, but EASU dominates it at similar cost.

#### U2 — FSR 1 (EASU + RCAS) or NIS

- **What**: EASU's 12-tap edge-adaptive directional interpolation, then RCAS
  sharpening. MIT-licensed algorithm; ports exist in HLSL/WGSL (verify license
  and wgpu compatibility before depending on one; a self-contained port is
  ~200–400 lines).
- **Where in this codebase**: the preview present path. `present.wgsl` is
  compiled by `phanim-window`; EASU needs the source resolution and a
  neighborhood of texel fetches, so pass the frame size as a uniform and use
  `textureLoad`. Two passes (EASU then RCAS) or one combined pass with a 3x3
  RCAS neighborhood.
- **Complexity**: low-medium (shader + uniform + a setting to choose the
  filter; no renderer changes, no history).
- **Quality**: clearly better than bilinear at 0.5–0.75x; keeps stroke edges
  coherent. No sub-pixel detail recovery, text still soft.
- **Performance**: roughly 0.1–0.3 ms at 1080p output; essentially all of the
  `render_scale` savings are kept.
- **Risks**: matching the exact FSR1 edge-detection conventions; RCAS
  interacts with noise; must not affect written frames (they stay Lanczos).
- **Verdict**: **recommended first upscaler**. Deterministic, no history,
  preview-only, fits `render_scale`.

#### U3 — ML spatial upscaler (Anime4K-style CNN / ESPCN)

- **What**: a small convolutional network in WGSL, weights shipped as data.
- **Complexity**: medium-high (weights, inference cost, model maintenance).
- **Quality**: good on line art, potentially the best spatial result; training
  or sourcing weights is the hard part.
- **Performance**: several conv passes at output resolution, likely 1–5 ms at
  1080p.
- **Verdict**: not worth it before U2; a later experiment at most.

#### U4 — TAA (temporal AA at native resolution)

- **What**: jitter the projection each frame, reproject history, clamp to the
  neighborhood.
- **Complexity**: medium (needs velocity, history, jitter plumbing).
- **Quality**: better edge AA and RT noise stability; can ghost.
- **Performance**: +0.3–1 ms; no resolution savings on its own.
- **Verdict**: a stepping stone to U5, not a goal by itself.

#### U5 — FSR 2-style temporal upscaler

- **What**: render at `render_scale` with jitter, reproject history with motion
  vectors and depth, clamp/clip history, handle disocclusion with a reactive
  mask, sharpen with RCAS.
- **Complexity**: high. Needs everything in section 6 plus history management,
  reset policy, HDR-safe clamping, MSAA handling and a lot of tuning.
- **Quality**: near-native at 0.67x, good at 0.5x. Ghosts on fast animation
  without a good reactive mask.
- **Performance**: +0.5–2 ms at 1080p, while pixels drop by `1/s²`
  (4x at 0.5x, 2.25x at 0.67x). Net win in pixel-heavy frames.
- **Risks in phanim**: fast-moving animated objects (the main use case) are the
  worst case for temporal methods; history must reset on seek/slide/reload/
  resize/zone jumps; text and vector overlays shimmer unless drawn at native
  resolution after the upscale.
- **Verdict**: worth it only as a **preview-only** feature and only after the
  auxiliary buffers exist for the denoiser too.

#### U6 — TSR proper

- **What**: UE5's algorithm, part of the engine, source-available under Epic's
  license.
- **Complexity**: not a library; reimplementing its ideas is U5-scale work.
- **Verdict**: no direct path; U5 covers the same ground.

#### U7 — DLSS

- **What**: NVIDIA's temporal ML upscaler through NGX.
- **Why it does not fit**: proprietary license, NVIDIA RTX only, Windows/DX/
  Vulkan integration points that wgpu does not expose, Tensor-core dependency,
  and it *still* requires motion vectors, jitter, depth and exposure from us.
  In a cross-platform open-source animation tool it cannot ship. A hypothetical
  NVIDIA-only Windows plugin would contradict the project's portability for a
  preview-only gain.
- **Verdict**: **not viable**; same verdict for MetalFX (Apple-only).

#### U8 — XeSS

- **What**: Intel's SDK; the DP4a path runs on non-Intel GPUs.
- **Complexity**: high integration, same velocity/jitter/history needs, plus
  license and SDK distribution questions.
- **Verdict**: no advantage over U5 for this project.

#### U9 — Frame generation (FSR 3 / DLSS 3)

- **Verdict**: skip. Offline video can render the real frame; preview gains
  latency and artifacts.

### 4.4 Offline supersampling (the "anti-upscaler")

`render_scale` is capped at 1, so there is no supersampling today. For final
output the higher-quality move is the opposite direction: allow `render_scale`
above 1 (render 2x, Lanczos down), or adaptive per-region sampling. Trivial to
medium effort, best possible quality, 4x cost at 2x. For a teaching animation
tool this is better for final frames than any upscaler. Both writers already
resize with Lanczos, so the work is lifting the cap and `_scale_pixel_shape`,
rejecting sizes over the device texture limit, and checking effects whose look
depends on resolution (bloom, B-79). It also reduces RT noise in final frames,
since 4 pixels are averaged into each one.

### 4.5 Track U recommendation

EASU expects an anti-aliased, display-referred image. The presented frame is
already tone mapped, so it qualifies; check the result with `samples=0`, where
it does not have anti-aliasing to work from.

1. Keep bilinear as the default.
2. Implement **U2 (EASU + RCAS)** in the preview present path behind a
   setting; leave written frames on Lanczos.
3. Only consider **U5** after section 6 lands and only for preview.
4. Do not pursue U7/U8/U9.

---

## 5. Track D: denoising

### 5.1 What the current filter does

One bilateral iteration per pass, chained 1..4 times, radius 1..4 texels. Each
pass weighs neighbors by:

```
guide   = exp(-spatial² / 2σs² - plane / tol_plane - |Δdepth| / tol_depth)
color   = floor + (1 - floor) * exp(-|Δcolor|² / 2σc²)
weight  = guide * color
```

It is deterministic, masked to PBR pixels and guided by geometry reconstructed
from depth. It is a *filter*, not a *reconstruction*: it cannot invent detail
that was never sampled, and it has no idea how noisy a given pixel is.

### 5.2 Why it is limited

1. **No variance**: every pixel is blurred with the same strength, so clean
   areas lose detail while noisy areas stay noisy.
2. **Filters lit color**: texture and lighting gradients are treated as
   noise or as edges by color alone, instead of filtering irradiance and
   re-applying albedo.
3. **No specular/diffuse split**: glossy reflections need a much tighter
   filter than diffuse bounce light.
4. **Small support**: 5x5-ish kernels per pass cannot remove low-frequency
   noise without many passes and heavy blur.
5. **No material guide**: roughness, hit distance and sample count are known
   during tracing but not available to the post pass.
6. **No history**: the cheapest possible variance reduction (average over
   frames) is unused.
7. **No outlier handling**: fireflies from specular or glass paths survive and
   get smeared.

### 5.3 Tier 1: better spatial filtering (deterministic, no motion vectors)

#### D1a — Variance estimate

- **What**: the RT shader already loops over N samples. Also accumulate
  `mean²` so each pixel can carry variance.
- **Caveat**: the spiral samples are stratified, so their variance overstates
  the error, and shadow, AO and reflection noise would have to be combined.
- **Options**:
  - *RT output attachment*: add a second color target to RT surface pipelines
    (accurate; touches every RT pipeline and the postprocess bindings).
  - *Local estimate in the denoise pass*: derive variance from a 3x3 color
    neighborhood (zero pipeline changes, less accurate, biased at edges).
- **Complexity**: medium-low (attachment) / low (local estimate).
- **Value**: the missing signal for D1b, adaptive passes and adaptive sampling.

#### D1b — À-trous edge-avoiding wavelet (SVGF's spatial half)

- **What**: 4–5 iterations with step sizes 1, 2, 4, 8, 16 and edge-stopping
  weights on depth/normal/luminance/variance.
- **Complexity**: medium-low (one shader + per-level bind groups).
- **Quality**: removes wide, low-frequency noise that the current bilateral
  cannot, without over-blurring small features.
- **Performance**: ~1–2 ms at 1080p for 5 levels.
- **Note**: `PostProcessCache` caps the denoise chain at 4 passes today.
- **Verdict**: the single best spatial upgrade, especially with D1a.

#### D1c — Albedo demodulation

- **What**: filter `radiance / albedo`, then multiply the result by albedo.
- **Complexity**: low-medium, but needs per-pixel albedo in the post pass: a
  G-buffer or an extra RT output. Primary-surface albedo is in the material
  uniforms; hit albedo is in the hit scene. No albedo is available to a post
  pass today, so this belongs with the auxiliary buffers, not before them.
- **Quality**: large for textured surfaces; stops the filter from eating
  texture detail. It applies to diffuse light only; reflections and refraction
  must not be divided by the surface albedo.

#### D1d — Diffuse/specular split

- **What**: two color outputs (or a mask) denoised with different radii.
- **Complexity**: medium (RT shader writes two targets; two denoise chains).
- **Quality**: the biggest visible win for reflections and glass.

#### D1e — Firefly clamp and outlier rejection

- **What**: clamp a sample to a multiple of the local median/luminance before
  filtering.
- **Complexity**: low (denoise pass only).
- **Quality**: removes bright specks that otherwise smear into blobs.

#### D1f — Prefiltered guides

- **What**: median or weighted prefilter of depth and normals before computing
  weights, plus a tighter disocclusion test at silhouettes.
- **Complexity**: low.
- **Quality**: fewer halos around silhouettes.

#### D1g — Non-local means / guided filter

- Medium effort, modest gain over D1b, slower. Low priority.

**Expected Tier 1 outcome** (to be measured, not promised): a clearly cleaner
image at the same sample count, or roughly a 1.5–2x sample reduction at equal
quality. No history, fully deterministic.

### 5.4 Tier 2: temporal denoising

#### D2a — SVGF (temporal + variance + à-trous)

- **What**: accumulate the current frame into history using motion vectors,
  clamp the history to the current neighborhood (variance clipping), estimate
  variance, then run the à-trous spatial pass. This is the canonical real-time
  path-tracing denoiser and is feasible in WGSL.
- **Needs**: velocity buffer, history texture, disocclusion test, reactive
  mask, reset policy (section 6).
- **Complexity**: high.
- **Quality**: 4–10x effective sample gain in static shots, 2–4x with camera
  motion, for diffuse shadows and AO. On phanim's current defaults (16/16/16
  samples, capped at 4/8/8 in preview) it could allow roughly 2/2/4 samples at
  similar quality in preview.
- **Sampling must vary per frame** (preview only): rotate the spiral with a
  frame index. That needs a frame uniform field (`light_radii.w` is taken; see
  S-29). Recorded frames keep the current fixed pattern.
- **Reflections and glass**: the primary surface's motion vector does not track
  what is seen in or through it. Without a hit distance or virtual-point
  reprojection, history there must be rejected or ghosts, so the gain for
  mirror and glass scenes is far smaller than the numbers above.
- **Risks**: ghosting on animated geometry is exactly phanim's use case;
  history resets on seek/render-range changes make results depend on history.
- **Verdict**: preview-only recommendation. High effort, high payoff.

#### D2b — FidelityFX Denoiser / NVIDIA NRD ports

- **What**: production real-time denoisers for shadows/reflections, compute-based.
- **Complexity**: high; NRD is NVIDIA-licensed; both assume a G-buffer and
  motion vectors.
- **Verdict**: not obviously better than D2a for this renderer, and heavier to
  integrate.

#### D2c — ReSTIR (reservoir sampling for shadows/AO/reflections)

- **What**: reuse light samples across pixels and frames.
- **Complexity**: highest; bias and temporal stability pitfalls; research-grade.
- **Quality**: potentially 10–100x effective samples in the best case.
- **Verdict**: stretch goal, not part of this plan.

### 5.5 Tier 3: ML denoisers

#### D3a — Intel Open Image Denoise (OIDN) — the "Blender" answer

- **What**: Blender's default denoiser (OptiX is the optional NVIDIA one). A
  pre-trained neural denoiser, Apache-2.0, cross-platform, CPU always
  supported with GPU backends in recent versions, and it can use albedo/normal
  auxiliary buffers for better quality.
- **Where in this codebase**: an optional post-readback step for final frames
  (`--denoise oidn`), before the file writer, via the OIDN C API (a small Rust
  FFI wrapper or an existing binding crate) or a Python binding. Preview stays
  untouched.
- **Overlays**: a read-back frame already contains text, strokes and other
  vector content, which a denoiser would smear. Either read back the PBR mask
  and blend the denoised result into PBR pixels only, or denoise inside the
  renderer before overlays (better, and needs a mid-frame readback).
- **Video**: frames are denoised one by one, so check moving shots for flicker.
- **Complexity**: medium (dependency, model files, packaging per platform,
  CLI/API surface, tests).
- **Quality**: the best quality-per-effort for final renders; handles the
  residual noise that spatial filters smear.
- **Performance**: roughly 0.3–2 s per 1080p frame on CPU (irrelevant for
  video, unusable for preview); GPU backends are faster.
- **Verdict**: **recommended for final renders** if an optional dependency is
  acceptable.

#### D3b — NVIDIA OptiX AI Denoiser

- **What**: NVIDIA's fast, high-quality denoiser.
- **Cost**: NVIDIA-only, CUDA/OptiX, closed source. wgpu has no CUDA interop,
  so it means a GPU→CPU→CUDA→GPU round trip or a DX12 interop detour, plus
  shipping OptiX DLLs.
- **Quality**: excellent; **performance**: milliseconds.
- **Verdict**: only if NVIDIA-only offline rendering is acceptable. It is not
  the universal solution.

#### D3c — Learned denoiser trained on phanim frames

- **Verdict**: needs a dataset, training infrastructure and model maintenance;
  not realistic now.

### 5.6 Tier 4: reduce noise at the source

Often the best return on effort, and it helps every denoiser:

- **GGX VNDF** importance sampling for rough specular reflections instead of
  disk-averaging around the specular direction.
- **Low-discrepancy sequences** (Sobol, R2, blue noise) instead of the current
  hash rotation, plus per-pixel decorrelation.
- **Adaptive sampling**: trace a few samples spread over the whole light disk
  (not the first few of the spiral, which are all near its center) and stop when
  they agree. Deterministic and needs no buffers, but can miss thin occluders.
- **Light sampling** improvements for the area lights.
- **Reservoir reuse** (D2c) for shadows/AO/reflections.

These improve both preview and final output and are denoiser-agnostic.

### 5.7 Denoiser + upscaler synergy

Both tracks want the same buffers. If section 6 lands, the natural pipeline is:

```
trace at render_scale
  -> temporal accumulate / denoise at low resolution
  -> spatial or temporal upscale to output
  -> draw fixed-in-frame text/HUD at native resolution
```

Denoising before upscaling is cheaper (fewer pixels) and reduces the noise the
upscaler would otherwise amplify.

### 5.8 Track D recommendation

1. **First**: D-source sampling (5.6): early out, low-discrepancy sequences,
   VNDF. These change RT output, so they need re-recorded goldens.
2. **Spatial, deterministic**: D1e + D1f + D1b + D1a(local) behind the existing
   `RTDenoise` settings. No timeline implications.
3. **With the auxiliary buffers**: D1c, D1d.
4. **Preview performance**: D2a (SVGF) after section 6.
5. **Offline quality**: D3a (OIDN) as an optional final-render step.
6. **Later**: D2c.
7. **Skip**: D3b unless NVIDIA-only is acceptable; D3c.

---

## 6. Shared prerequisite: auxiliary buffers and history

This is the pivotal architectural choice. It unlocks D1c/D1d/D2a and U4/U5.

### 6.1 What to add

| Buffer | Format | Size at 1080p | Needed by |
| --- | --- | --- | --- |
| Velocity | RG16F | ~8.3 MB | U4, U5, D2a |
| Normal | RGB10A2 or octahedral RGBA8 | ~8.3 MB | D1b, D2a, U5 |
| Albedo (+roughness) | RGBA8 | ~8.3 MB | D1c, D1d, D2a |
| Variance | R16F or packed in alpha | ~4.1 MB | D1a, D1b, D2a |
| History color (×2 ping-pong) | RGBA16F | ~16.6 MB each | U5, D2a |
| Reactive mask | R8 | ~2 MB | U5, D2a |

At 4K these multiply by 4 (~66 MB per RGBA16F buffer), so a full temporal stack
can cost a few hundred MB. That is acceptable for an offline tool but worth
stating.

### 6.2 Two strategies

- **Full G-buffer (normal + albedo + roughness + velocity).** Best quality,
  highest cost: a second color attachment across every surface pipeline, new
  bindings in the denoise/upscale passes, MSAA interplay, snapshot/readback
  changes. Months-scale.
- **Minimal velocity + normal.** Velocity and normal only, albedo approximated
  from lit color (the current SSGI approach), roughness ignored. Lower cost,
  still unlocks temporal reprojection, and a normal guide for the denoiser.
  Recommended as the first step.

### 6.3 How motion vectors would be computed

- **Camera motion**: exact. Store the previous view-projection (and previous
  jitter) on `Camera`; the frame updater already moves the pose each frame.
- **Object motion**: mobjects bake transforms into points, so there is no
  persistent model matrix to reuse. Options:
  - Keep a per-mobject previous model matrix when the change between frames is
    a rigid transform, and project the *current* local position with it. Exact
    for rigid motion, approximate for morphs.
  - Double-buffer mobject data and read the previous positions. Exact but
    doubles geometry memory and upload cost for animated surfaces.
  - Compute velocity from current and previous clip positions in the vertex
    shader (two matrix multiplies), writing `current - previous`.
- **Morphs/deformations**: transform-based velocity is wrong; the reactive mask
  (color/depth difference) suppresses ghosting. Document the approximation.

### 6.4 History reset policy

History must be dropped on every timeline discontinuity: seek, slide show,
zone teleport, camera jump, resize, `render_scale` change, hot reload, and
scene change. `SceneTimeline` knows about seeks; a small `history_epoch`
counter on `Camera` or `Scene` incremented at those points is enough for the
renderer to reset. For preview-only techniques this is simple; for output it is
the reason temporal methods are not recommended for final renders: a video
rendered as a sub-range would differ from a full render.

---

## 7. Proposed phases

Each phase is a gate: no next phase until the previous one passes. Estimates
are rough effort classes, not promises.

### P0 — Measurement (S)

- Add GPU timestamp queries per pass (scene, shadow, denoise, present), used
  only when the adapter supports them.
- Add a heavy RT benchmark: soft shadows from three lights, AO, rough
  reflections, glass, and at least one moving object. Report CPU prepare, GPU
  and readback time separately, at 640×360 and 1080p and at `render_scale`
  1.0 / 0.75 / 0.67 / 0.5.
- Capture reference PNGs, including a high-sample reference image.
- **Gate**: a baseline table in this file or `benchmarks/` that says how much
  of the frame scales with pixels; no image changes.

#### P0 result

`uv run python benchmarks/bench_rt_heavy.py --write` records
`benchmarks/rt_baseline.json`; `--reference` renders
`benchmarks/reference/heavy_default.png` and `heavy_reference.png` (1280x720,
64 seeds of unfiltered 32-sample frames). RTX 4060 Laptop machine, 4x MSAA,
still scene, median of 8 frames, milliseconds:

| Output, mode | scale 1.0 | 0.75 | 0.67 | 0.5 |
| --- | --- | --- | --- | --- |
| 640x360 recorded, GPU | 8.9 | 5.0 | 4.4 | 3.1 |
| 640x360 preview, GPU | 2.9 | 2.0 | 1.7 | 1.2 |
| 1920x1080 recorded, GPU | 50.2 | 30.0 | 24.5 | 14.9 |
| 1920x1080 preview, GPU | 18.8 | 11.3 | 9.4 | 5.5 |

- At 1080p the scene pass is about 98% of GPU time, and 0.5x is 3.4x faster.
  Denoise (`post`) is 0.9 ms; CPU is about 1 ms; readback 3.7 ms (not paid by
  the preview).
- One moving sphere among six surfaces adds only about 0.17 ms (`accel`), so
  this scene does not show P-25. Gate P-25 on the 40-sphere case in `BUGS.md`,
  and leave P-26 alone for now.
- The GPU wins that matter here are in the scene pass: P-28, P3 and lower
  render scales.
- The present pass is not timed: it lives in the window presenter, which the
  headless benchmark cannot drive. Add its timer with P2, whose gate needs it.

### P1 — Cheaper frames, same image (S/M)

- P-29 (S), the material half of P-25 (S) and P-28 (M); then the per-mesh ranges
  of P-25 (M). P-26 (L) only if P0 still shows it.
- **Gate**: existing goldens unchanged; the heavy benchmark records each win.

#### P1 result

P-25, P-28 and P-29 are done; P-26 was left alone, as P0 advised. The heavy benchmark has too few
drawings and no material changes to show P-25 or P-29, so they were measured with 40
ray-traced spheres (320x180, one roughness changing) and 300 raster spheres
(HDR, so unbundled), median frame time:

| Case | Before | After |
| --- | --- | --- |
| P-25, 40 spheres, one material changing | 13-17 ms | 1.1 ms |
| P-25, 40 spheres, one moving | 14.4 ms | 1.6 ms |
| P-25, 40 spheres, one `set_color` | 14.8 ms | 1.5-2.0 ms |
| P-25, 40 spheres, all moving | 29 ms | 17-24 ms |
| P-29, 300 spheres, CPU capture | 5.0 ms | 2.5-2.8 ms |

P-28 is GPU time of the scene pass at 1080p, 4x MSAA, recorded / preview. The
images are bit-identical before and after in every case:

| Scene | Before | After |
| --- | --- | --- |
| Heavy benchmark (one glass sphere) | 47.7 / 17.3 ms | 42.7 / 15.1 ms |
| The same with the glass made opaque | 44.8 / 16.2 ms | 34.4 / 12.1 ms |
| Every surface at 60% opacity, recorded | 69 ms | 85 ms |

- The fix proposed in `BUGS.md`, a separate opaque cull mask traced first, made
  the heavy scene 7% slower: most rays hit nothing, so they paid for two
  traversals. Instead one traversal stops at the first opaque hit, and hands the
  ray to the old closest-hit walk at the first see-through one.
- The cost is the last row: a scene where nearly everything is see-through pays
  for the extra query. A base color texture counts as see-through only if it has
  a pixel below full alpha.
- `benchmarks/rt_baseline.json` now holds the numbers after P1; the P0 ones are
  in the table above.

### P2 — Preview upscaler and supersampling (S/M)

- EASU + RCAS in the preview present path, with a setting to choose bilinear or
  the new filter. Written frames stay on Lanczos.
- Allow `render_scale` > 1 (section 4.4).
- Tests: byte-identical written frames at scale <= 1; present smoke test; shader
  validation.
- **Gate**: at 0.67 the preview is visibly sharper than bilinear for <0.5 ms,
  and no golden changes.

#### P2 result

`window.upscaler: "fsr"` (bilinear stays the default) and
`window.upscale_sharpness` choose the preview filter. The port is
`phanimlib/shaders/upscale.wgsl`, run by `crates/phanim-window/src/scaler.rs`.
`renderer.preview_scaled(size, upscaler, sharpness)` draws and times the present
pass without a window. 1920x1080 window, 4x MSAA, error against a frame drawn at
full size (RMS out of 255):

| Scene, render scale | Bilinear | FSR, sharpness 0.5 |
| --- | --- | --- |
| Text and thin strokes, 0.67 | 5.66 | 4.21 |
| Text and thin strokes, 0.5 | 8.35 | 6.35 |
| Heavy RT benchmark, 0.67 | 2.10 | 2.24 |
| GPU time, 1080p / 4K window | 0.02 / 0.08 ms | 0.23 / 0.91 ms |

- Text without MSAA (`samples=0`) gains as much; strokes anti-alias themselves.
- In the RT scene the edges are sharper but so is the noise, hence the slightly
  larger error. At sharpness 0.8 it already looks noisier than a full-size frame,
  so the default is 0.5. Revisit it after P4.
- A 4K window misses the 0.5 ms target, but saves far more in the scene pass.
- `render_scale` above 1 supersamples written frames only; the preview stays at
  1. Bloom shrinks with it, see B-79. No golden changed.

### P3 — Better sampling (M)

- Early out for unanimous shadow/AO samples, low-discrepancy sequences, GGX
  VNDF. Comes before the denoiser so the denoiser is tuned against final noise.
- **Gate**: less noise against the reference at equal GPU time, or equal noise
  in less time. Changed RT goldens are inspected and re-recorded on purpose.

#### P3 result

All in `pbr_rt.wgsl`. Heavy benchmark scene; error is RMS out of 255 against a
64-seed, 32-sample reference (GGX reflections, no early out), at 1280x720 with
the default denoiser on. GPU time is the scene pass at 1080p:

| Frame | Error before | after | GPU before | after |
| --- | --- | --- | --- | --- |
| Recorded | 1.08 | 0.75 | 43.2 ms | 30.3 ms |
| Preview | 1.79 | 1.51 | 15.3 ms | 15.8 ms |

- **Early out**: a shadow pixel stops after 8 agreeing samples, traced from the
  light's rim inward. Shadows alone went from 15.7 to 8.5 ms at 720p with the
  same noise. Preview traces 4 samples, so it never stops early. Under thin rods
  and small spheres the mean error rose from 0.09 to 0.12 (3.6 at the worst
  pixel). AO keeps all its samples: stopping saved 7% and added error.
- **Sequence**: a jittered Fibonacci lattice, shifted per pixel by interleaved
  gradient noise in screen space. Raw noise is unchanged; the gain appears after
  the denoiser. The pattern now stays with the screen, not the surface.
- **GGX VNDF**: rough reflections are wider and softer than the old narrow cone.
  Part of the lower error is this change of look, since the reference uses it.
  It is also most of the 0.5 ms the preview gained.
- Leftover AO noise under the mirror sphere is as strong as before but shows as
  a regular pattern. The current denoiser hardly filters it there; P4 should.
- Every golden still passed within tolerance, so none was re-recorded.

### P4 — Denoiser v2, deterministic spatial (M)

- Firefly clamp, depth/normal prefilter, à-trous levels, local variance.
- Keep the current filter as the default until the new one is proven.
- Tests: determinism, no change when off, a rough-mirror golden, HDR and MSAA.
- **Gate**: closer to the reference at equal samples, or equal at half the
  samples.

#### P4 result

Later removed: the bilateral filter and `method`, see section 11 of `PLAN.md`.

`RTDenoise(method="atrous")` selects the new filter; `"bilateral"` stays the
default, and its code is untouched. The filter is
`postprocess/rt_atrous.wgsl`, run by `crates/phanim-render/src/rt_atrous.rs`.
RMS error out of 255 at 1280x720, 4x MSAA, against 64-seed references of each
scene. "Half" is a recorded frame with 8 samples instead of 16:

| Scene | Filter | Recorded | Half | Preview |
| --- | --- | --- | --- | --- |
| Heavy benchmark | none | 1.79 | 3.08 | 3.27 |
| | bilateral | 0.75 | 1.41 | 1.52 |
| | à-trous | 0.62 | 0.77 | 0.78 |
| The same, textured floor | bilateral | 0.92 | 1.71 | 1.80 |
| | à-trous | 0.66 | 0.84 | 0.86 |
| The same, HDR | bilateral | 0.75 | 0.90 | 0.94 |
| | à-trous | 0.62 | 0.74 | 0.74 |

- **Gate**: closer to the reference at equal samples in every case. À-trous at
  half the samples about equals bilateral at full samples (0.77 against 0.75 in
  the heavy scene, better in the other two).
- **Cost**: 2.75 ms at 1080p, against 0.9 ms for one bilateral pass and 2.6 ms
  for three. Each level is about 0.8 ms.
- **Levels**: 2 is the default. More levels blur more than they clean at these
  sample counts.
- **Variance**: from a second-difference kernel, which ignores gradients and
  axis-aligned edges. It was meant to keep texture apart from noise, but texture
  about a pixel wide is still mistaken for it, see P6b.
- **Prefiltered guides were dropped**: smoothing the normals cost 0.7 ms and
  raised the error slightly.
- **Firefly clamp**: limits a pixel to 4 deviations above its neighbors. With
  small bright lights in HDR it cuts visible specks to a sixth at 2 samples and
  about half at 16. Elsewhere it changes little, and can cost a few percent of
  error by darkening noise.
- The regular pattern P3 left under the mirror sphere is gone. Shadow edges
  still show a little noise.

### P5 — Auxiliary buffers and history (L)

- Velocity + normal targets (6.2), previous view-projection and per-mobject
  previous transforms, history textures, `history_epoch` resets, per-frame
  sample rotation in preview. Albedo (D1c/D1d) if P4 shows texture loss.
- **Gate**: velocity of a moving camera and a moving sphere matches a CPU
  reference; history resets on seek; recorded frames and non-RT scenes unchanged.

#### P5 result

`camera.temporal_history = True` turns it on, for ray-traced live preview frames
only. It was off by default until P6: before frames are averaged, varying the
samples only makes the preview's noise flicker. The buffers are filled by
`temporal_surface.wgsl`, run by `crates/phanim-render/src/temporal.rs`.
`renderer.temporal_buffer(name)` reads them back for tests.

| Buffer (one sample per pixel) | Format | Kept for the next frame |
| --- | --- | --- |
| World normal, clip w | RGBA16F | yes |
| Velocity in uv, previous clip w, known flag | RGBA16F | no |
| Scene color before post-processing | the scene's | yes |

- **A pass of its own** draws the surfaces again, instead of a second attachment
  on every pipeline (6.2). Existing pipelines are untouched and there is no MSAA
  to resolve. The cost at 1080p is 0.17 ms of GPU and about 0.1 ms of CPU, on a
  17 ms frame.
- **Previous points, not transforms** (6.3): the renderer keeps the last records
  of a surface that changed and uploads their points. This is exact for morphs
  too, and needs no rigid fit. With 40 moving spheres it cost 0.1 ms of 17.7.
- **Gate**: velocity is within 0.05 pixels of a NumPy reference for a moving
  camera, a moving sphere and a stretched one, also in timeline playback. Frames
  of the heavy benchmark are bit-identical to before with the feature off, in
  LDR and HDR, recorded and preview. Raster scenes are the same on or off.
- **Resets**: seeks, slides, loops, undo, instant camera moves and a reset view
  call `Camera.reset_history()`. The renderer itself drops history on a new size
  or format, a reload, and after any frame without it. Playback does not reset.
- **Samples**: `frame.sample_frame` picks one of 1024 patterns and restarts at a
  reset, so frames after a seek repeat exactly. Averaging 8 raw preview frames at
  least halves their error.
- **Unknown velocity** (flag 0): a surface's first frame, a changed point count
  or grid shape, and a vertex style that moved or reads the time. P6 must treat
  these pixels as new.
- **Limits**: a pixel cut away by a texture's alpha counts as solid, and vector
  fills are not in the buffers. P6 should compare depth or use the PBR mask.
- **Albedo was not added**: P4's textured floor showed no texture loss. A detailed
  glTF model does, see P6b.

### P6 — SVGF-style temporal denoise, preview only (L)

- Temporal accumulation with variance clipping + the P4 spatial pass; history
  rejected on reflective and transmissive pixels at first.
- **Gate**: cleaner than P4 at half the samples, no visible ghosting on an
  animated test scene, and a measured frame-time win.

#### P6 result

`camera.temporal_history` now averages ray-traced preview frames. The
step is `postprocess/rt_accumulate.wgsl`, run inside the à-trous denoiser after
its firefly clamp, so P4's filter then works on the average. Averaged pixels
trace 2 shadow and 4 AO samples instead of 4 and 8. It is **on by default**, as
decided after the gate, and such a preview always uses the à-trous filter.

RMS error out of 255 at 1280x720, 4x MSAA, after 30 preview frames, against
48-seed references of 32 samples. Only the averaged pixels count (88% of the
frame); all three columns use the à-trous filter:

| Heavy benchmark | P4, full samples | P4, half | P6, half |
| --- | --- | --- | --- |
| Still | 0.63 | 0.91 | 0.60 |
| Still, textured floor | 0.94 | 1.28 | 0.70 |
| Still, HDR | 0.59 | 0.78 | 0.50 |
| Orbiting camera | 0.64 | 0.91 | 0.81 |
| Panning camera, textured floor | 0.93 | 1.27 | 1.01 |
| Moving ball | 0.73 | 1.04 | 0.93 |
| Moving key light | 0.64 | 0.90 | 0.88 |
| 3 frames after the key light dims | 0.60 | 0.89 | 0.60 |

- **Gate, quality**: better than P4 at the same halved samples in every case. A
  still view also beats P4 at full samples; a moving one does not quite.
- **Gate, ghosting**: none visible behind a fast ball, its shadow or text moving
  over the floor. The largest remains are a few display steps.
- **Gate, time**: GPU time at 1080p fell from 18.8 to 15.8 ms in the heavy
  benchmark, and from 31.8 to 29.4 ms in `RayTracingShowcase`. The scene pass
  saves 4.0 ms in the benchmark; averaging costs 0.9 ms and motion data 0.14 ms.
- **Reflective and transmissive surfaces** are not averaged. They keep their full
  samples and the fixed pattern, so they look exactly as without a history.
  `pbr_can_average_frames` decides, from the uniforms alone.
- **Lag**: clipping to the neighborhood's variance was not enough, since a soft
  shadow is as noisy as it is wide. The shader also compares the old and new mean
  of a 5x5 area, moves the average by what noise cannot explain, and shortens it.
- **Averaging needs linear light and 32-bit floats.** Averaging tone-mapped colors
  darkened soft shadows, and half floats drifted by up to a display step. The two
  averages take 66 MB at 1080p.
- P5's scene color history is gone; the average takes its place.
- **Limits**: a see-through surface moves what is behind it with itself, which only
  the clipping holds back. A new surface starts at half samples, so it is noisier
  for a few frames. Only the first frame after a reset gets full samples.

#### P6 correction (2026-12-25)

Averaging blurred fine texture while the camera moved: fetching the average from between
pixels loses a little detail each frame, and it added up. The average now holds light
divided by P6b's unshadowed color, which has no texture. `fs_firefly` does that division,
so only shaders changed. RMS error out of 255 of averaged previews at 1920x1080:

| Scene | Before | After | Without averaging |
| --- | --- | --- | --- |
| Textured shadow, still | 0.41 | 0.36 | 0.41 |
| Textured shadow, slow pan | 3.40 | 0.43 | 0.41 |
| Textured shadow, light dims | 0.75 | 0.40 | 0.40 |
| Many lamps, slow pan | 1.31 | 0.68 | 0.83 |
| Heavy, slow pan | 0.65 | 0.65 | 0.61 |
| Heavy, moving ball | 0.73 | 0.74 | 0.62 |
| Heavy, light dims | 0.66 | 0.69 | 0.59 |

### P6b — Keep fine texture in the denoiser (M/L)

**Problem.** The à-trous filter guesses each pixel's noise from how much its
neighbors differ (`fs_detail`), so texture about a pixel wide counts as noise, and
`noise_sigma = 3` then averages it away. P4 and P5 missed this because it
did not show on their textured floor.

Measured with `bench_rt_heavy.py --quality`: 1280x720, 4x MSAA, against 32 seeds of
32 samples. Error is RMS out of 255. "Detail" is how much of the reference's
high-pass luminance the frame keeps. The helmet is `tests/assets/DamagedHelmet.glb`;
the textured shadow is pixel-wide grain and thin lines under wide shadows. Each cell
is recorded / preview, without averaged frames:

| Filter | Heavy: error | Helmet: error | Helmet: detail | Textured shadow: error | Its detail |
| --- | --- | --- | --- | --- | --- |
| none | 1.79 / 3.27 | 1.55 / 2.44 | 100 / 100% | 0.86 / 2.07 | 100 / 100% |
| bilateral | 0.75 / 1.52 | 3.33 / 3.44 | 88 / 88% | 5.89 / 5.90 | 54 / 54% |
| à-trous, `noise_sigma` 3 (default) | 0.62 / 0.79 | 5.54 / 5.66 | 67 / 66% | 6.73 / 6.85 | 51 / 50% |
| à-trous, `noise_sigma` 2 | 0.65 / 0.96 | 4.20 / 4.35 | 78 / 78% | 5.54 / 5.61 | 62 / 61% |
| à-trous, `noise_sigma` 1 | 1.05 / 2.08 | 2.50 / 2.88 | 93 / 92% | 2.66 / 2.93 | 83 / 83% |

- Filtering the helmet is worse than leaving it noisy, and no `noise_sigma` suits
  both scenes. The noise has to be measured, not guessed.
- Averaging frames does not help here: the helmet's material counts as reflective,
  so it is never averaged (error 5.66 after 30 frames). Such previews still always
  use this filter.

**Step 1: a repeatable test, and a check of the idea (S).**

- Add the helmet to `benchmarks/bench_rt_heavy.py`, with the error and detail
  measures above, and a floor with pixel-wide texture under a soft shadow. The
  second is the hard case: real noise and real texture in the same pixels.
- Before changing any pipeline, measure each pixel's true variance over many seeds,
  and run the filter's math on it offline. This is the best step 2 can do. **Stop and
  rethink if it does not clearly beat today's filter on the helmet.**

**Step 2: noise measured by the ray tracing shader (M).** This is D1a's attachment.

- `pbr_rt.wgsl` already loops over the shadow, AO and reflection samples. Keep the
  sum of squares too, and turn each spread into the variance of the final color:
  scale it by the light it affects, add the parts, and carry the sum through the
  tone map with its slope. HDR frames skip the tone map.
- Write it to a second color target, `R16Float`, at the scene's sample count and
  resolved with it. That is about 21 MB at 1080p with 4x MSAA. A separate pass, as
  in P5, would have to trace every ray again.
- Every pipeline in a render pass must declare the same targets. In these frames
  all other drawings need a pipeline variant with the second target, too. Opaque
  ones, and text over a surface, must lower the variance under them rather than
  leave it. Add the target to the pipeline cache key.
- Use the target only when the à-trous filter runs. Raster, bilateral and
  filter-off frames keep today's pipelines and stay byte-identical.
- In `rt_atrous.wgsl`, take the **smaller** of the shader's variance and today's
  estimate. Both tend to be too high: the first since the samples are stratified
  (5.3, D1a), the second because of texture. Divide the shader's by the number of
  averaged frames where there is a history.
- Watch for:
  - 2 to 4 preview samples can agree by chance and report no noise. Keep averaging
    the variance over neighbors, as `fs_variance` does.
  - One-ray mirrors and glass report none. That is right for a mirror. Check that
    dispersion and gratings, which jitter their bands, do not become noisier.
- Then retune `noise_sigma` and `levels` on all the scenes together.

**Step 3: separate texture from light (M, needed according to step 1).** Step 2
leaves clean texture alone, but where texture and noise meet the filter must still
choose between them.

- Write a third target: the color each pixel would have with nothing blocking its
  lights, which has no sampling noise. Before averaging a neighbor, scale its color
  by the ratio of the two pixels' values, in linear light. The filter then
  smooths the shadow, and not the texture under it.
- Prefer this to plain albedo (D1c). Metals have no diffuse light, so albedo alone
  would do little for the helmet, and this also covers normal maps and highlights.
- Emission and reflections do not scale this way. Leave emission out of the ratio,
  bound the ratio in dark pixels, and lean on step 2 where reflections dominate. A
  full diffuse/specular split (D1d) stays out of this phase.

**Tests.**

- A golden of the helmet with `method="atrous"`, and a test that it keeps its detail.
- The variance target against the spread over many seeds, for shadows, AO and rough
  reflections, in LDR and HDR, with and without MSAA.
- Text over a ray-traced surface; bilateral, filter-off and raster frames unchanged.
- The existing à-trous golden changes on purpose: inspect, then re-record.

**Gate.**

- Helmet: at least 95% of the detail, and no more error than the unfiltered frame,
  recorded and preview.
- Heavy benchmark and P4's textured floor: within 0.05 of today's error, with and
  without frame averaging. The new textured shadow: better than today.
- At most 1 ms more GPU time at 1080p in the heavy benchmark after step 2. Measure
  step 3 separately and keep it only if its gain is visible.
- If it passes, decide whether à-trous should replace bilateral as the default for
  recorded frames.

#### P6b step 1 result

**The idea holds, so step 2 can go ahead.** The filter was ported to NumPy and given
each pixel's variance over 24 seeds in place of today's guess. "Two seeds" takes it
from only two frames, to see whether a rough estimate is enough. All use
`noise_sigma` 3 and 2 levels; cells are recorded / preview:

| Noise from | Heavy: error | Helmet: error | Helmet: detail | Textured shadow: error | Its detail |
| --- | --- | --- | --- | --- | --- |
| today's guess (port) | 0.60 / 0.81 | 5.04 / 5.19 | 70 / 70% | 6.72 / 6.84 | 51 / 50% |
| 24 seeds | 0.52 / 0.73 | 1.47 / 2.03 | 99 / 97% | 0.89 / 2.13 | 98 / 93% |
| smaller of 24 seeds and the guess | 0.55 / 0.80 | 1.47 / 2.05 | 99 / 98% | 0.89 / 2.13 | 98 / 93% |
| smaller of two seeds and the guess | 0.58 / 0.85 | 1.48 / 2.08 | 99 / 98% | 0.93 / 2.16 | 98 / 94% |
| 24 seeds, with step 3's ratio | 0.58 / 0.83 | 1.34 / 1.81 | 99 / 98% | 0.51 / 0.61 | 98 / 97% |
| two seeds, with step 3's ratio | 0.60 / 0.88 | 1.37 / 1.88 | 99 / 98% | 0.52 / 0.62 | 98 / 97% |

- **Step 2** meets the helmet's gate, and the heavy scene gets slightly better too.
  A rough estimate costs little.
- **Taking the smaller value** does not help if the measured noise is right. Use the
  shader's alone, and keep this only if its estimate turns out much too high.
- **Step 3 is needed.** Step 2 alone still erases the grain in soft shadows, and is
  no better there than no filter. The ratio cuts the preview's error from 2.13 to
  0.61. In the heavy preview it ends 0.02 to 0.07 above today, around its gate, so bound
  it with care.
- `noise_sigma` 3 and 2 levels can stay. A third level changes nothing much, and 2
  deviations help texture but leave more noise in the heavy scene.
- **Not tested**: how well the spread *within* one frame's samples predicts this
  variance. That is step 2's main risk, since those samples are stratified. Averaged
  previews were not simulated. The port has no firefly clamp and blurs the helmet a
  little less than the GPU does (5.04 against 5.54).

#### P6b step 2 result

**The gate passes, with the default settings unchanged.** Same scenes and measures as
above; cells are recorded / preview, "averaged" is after 30 preview frames:

| Scene | Error before | Error now | Averaged: before, now | Detail before | Detail now |
| --- | --- | --- | --- | --- | --- |
| heavy | 0.62 / 0.79 | 0.59 / 0.81 | 0.77, 0.75 | 89 / 85% | 97 / 93% |
| heavy, checkered floor | 0.67 / 0.86 | 0.62 / 0.89 | 0.81, 0.82 | 92 / 89% | 99 / 97% |
| heavy, HDR | 0.63 / 0.74 | 0.58 / 0.74 | 0.69, 0.64 | 87 / 83% | 97 / 92% |
| helmet | 5.54 / 5.66 | 1.54 / 2.06 | 5.66, 2.06 | 67 / 66% | 98 / 97% |
| textured shadow | 6.73 / 6.85 | 0.91 / 2.05 | 6.71, 1.10 | 51 / 49% | 98 / 94% |

- **GPU time** in the heavy benchmark at 1080p, old and new build in turns: 18.7 to
  19.1 ms in a preview, 15.6 to 16.2 ms with averaged frames.
- **Dispersion and gratings** gained too, since their clean bands counted as noise:
  error 2.50 to 0.08 and 1.55 to 0.09, against 0.03 without a filter.
- **Calibration.** The spread within a frame overstates the noise of stratified
  samples. Shadows and AO also improve by the square root of their count, and
  reflections do not. Scaled that way (`pbr_rt_mean_variance`), shadows and AO are
  within about a third of the true variance from 4 to 16 samples, and reflections
  within a factor of two.
- **The image estimate stays as a limit** (the smaller of both). It makes little
  difference at normal sample counts, and one sample measures no spread at all.
- **The firefly clamp** also cut highlights in the texture. It now removes no more
  than the pixel's own noise explains.
- **Worse than before**: with 4 samples or fewer, noise in smooth scenes. The heavy
  scene's error goes from 1.26 to 1.37 with 4 samples, and from 2.66 to 3.24 with 2.
  `RTAtrousGolden` (4 samples) halves its error, 1.98 to 0.97, but shows more grain in
  the dark contact shadows (3.9 to 4.4 there).
- **Still open**: in the textured shadow the filter is no better than none (0.86 /
  2.07). That is what step 3 is for.
- Bilateral, filter-off and raster goldens are byte-identical to the build before.
  There is no golden of the helmet: its file is not in the repository and its license
  is non-commercial. A test on a generated texture holds the line instead.

#### P6b step 3 result

**Kept: it is better in every scene, most of all where texture lies in a soft shadow.**
Same measures as step 2; cells are recorded / preview:

| Scene | Error: no filter | Step 2 | Step 3 | Averaged: step 2, 3 | Detail now |
| --- | --- | --- | --- | --- | --- |
| heavy | 1.79 / 3.27 | 0.59 / 0.81 | 0.56 / 0.73 | 0.75, 0.67 | 98 / 97% |
| heavy, checkered floor | 1.83 / 3.32 | 0.62 / 0.89 | 0.59 / 0.77 | 0.82, 0.71 | 99 / 98% |
| heavy, HDR | 1.78 / 3.27 | 0.58 / 0.74 | 0.55 / 0.69 | 0.64, 0.59 | 97 / 96% |
| helmet | 1.55 / 2.44 | 1.54 / 2.06 | 1.41 / 1.89 | 2.06, 1.89 | 99 / 98% |
| textured shadow | 0.86 / 2.07 | 0.91 / 2.05 | 0.35 / 0.42 | 1.10, 0.34 | 100 / 100% |

- **Few samples** are better than before P6b too. The heavy scene with 4: 1.26 before,
  1.37 after step 2, now 1.01. With 2: 2.66, 3.24, now 1.96. Some grain is still left in
  the dark contact shadows of `RTAtrousGolden`, which was looked at and re-recorded.
- **GPU time** in the heavy benchmark at 1080p, step 2 and 3 in turns: 19.1 to 20.2 ms in
  a preview, 16.1 to 17.2 ms with averaged frames, 33.6 to 35.0 ms recorded.
- **The third target** has the scene's format. 10 bits per channel were no better than 8.
- **The ratio** is taken in linear light, through the inverse of the tone map, which
  the filter shares with the material (`pbr_tonemap.wgsl`). A simpler curve scored worse.
  Differences are compared with a square root in place of the gamma, which is faster
  and as good.
- **Rough reflections** use the environment in the unshadowed color, single-ray mirrors
  and glass what they really show.
- **Emission is part of the unshadowed color**, unlike planned. Leaving it out needs one
  more target. A floor with a strong glow in its texture is only as good as unfiltered
  when recorded (0.56), and better in a preview (0.81 against 1.13).
- **Edges**: an antialiased edge also holds the unshadowed color of the surface behind,
  and got light outlines over dark shadows. Next to another surface the filter averages
  plain colors, as in step 2.
- **The firefly clamp** also compares neighbors through the ratio.
- Also tried, all better than step 2 or equal: black and gray grain, textured metal,
  dim light, glass, glowing balls, and the helmet on a bright red floor.
- Bilateral, filter-off and raster goldens are byte-identical to the build before.

### P7 — Temporal upscale, preview only (L)

- FSR2-style reprojection, clipping, reactive mask, RCAS; reuse P5's buffers.
- **Gate**: at 0.67x, clearly better than P2 in a side-by-side; no text shimmer
  worse than bilinear. Skip if P2 already looks good enough.

### P8 — OIDN offline denoise for final renders (M)

- Optional `--denoise oidn`, applied to PBR pixels only (D3a); per-platform
  packaging; a clear message when unavailable. Needs nothing from P5–P7, so it
  can move earlier if final-render noise matters more than preview speed.
- **Gate**: closer to the reference than the P4 denoiser at the same samples,
  text and strokes untouched, default path unchanged.

### P9 (stretch) — ReSTIR

Only if P6–P7 leave headroom and the user wants research-grade work.

---

## 8. Performance estimates

All numbers below are **estimates** derived from pixel scaling and typical GPU
costs, not measurements from this machine. They must be replaced by benchmark
results in P0.

**Pixel-scaling formula.** If a fraction `f` of frame time scales with pixels
and the render scale is `s`, the expected speedup is
`1 / ((1 - f) + f * s²)`.

| Pixel-scaling share `f` | s = 0.75 | s = 0.67 | s = 0.5 |
| --- | --- | --- | --- |
| 0.5 | 1.28x | 1.38x | 1.60x |
| 0.7 | 1.44x | 1.63x | 2.11x |
| 0.9 | 1.65x | 1.98x | 3.08x |

A still scene with heavy rays has `f` near 1, so 0.5x approaches 4x fewer rays
and fragments. An animated scene can have a much lower `f` (P-25, P-27), which
is why P0 measures it before anything is promised.

Other estimates:

- FSR1/EASU+RCAS: ~0.1–0.3 ms at 1080p.
- Temporal upscaler overhead: ~0.5–2 ms at 1080p.
- SVGF: ~1–3 ms at 1080p.
- À-trous spatial denoise: ~1–2 ms at 1080p.
- OIDN CPU: ~0.3–2 s per 1080p frame; GPU faster.
- OptiX denoiser: ~2–10 ms on NVIDIA GPUs (plus interop cost).
- Temporal denoise effective sample gain: 4–10x static, 2–4x moving.
- Spatial denoiser v2: target 1.5–2x sample reduction at equal quality.

Memory: history/aux buffers at 1080p are tens of MB; at 4K a few hundred MB for
a full temporal stack.

---

## 9. Testing strategy

- **Determinism**: existing goldens must be byte-identical with new features
  off. Spatial upscaler and P4 denoiser must be deterministic; temporal
  features are preview-only and excluded from goldens. P3 is the one deliberate
  exception: it changes RT output, and its goldens are re-recorded after review.
- **Unit**: velocity math against a CPU reference; variance estimate;
  à-trous weights; history clipping; reset on seek.
- **GPU**: rough mirror, glass, textured hit, MSAA and HDR variants; generous
  tolerances for stochastic content.
- **Visual**: side-by-side PNGs at fixed sample counts for each gate.
- **Benchmarks**: `benchmarks/bench_ray_tracing.py` extended with a heavy scene
  and each `render_scale`; record before/after in `benchmarks/final_rust.json`.
- **Full gates**: `uv run python -m unittest discover -s tests`,
  `cargo test --workspace`, `cargo clippy --workspace --all-targets -- -D
  warnings`, `cargo fmt --check`.

---

## 10. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Temporal ghosting on fast animation | Preview-only; reactive mask; clamp history; document |
| Temporal gain absent because noise repeats | Per-frame sample rotation in preview (P5) |
| Ghosting in reflections and glass | Reject history there until hit-distance reprojection exists |
| Offline denoiser smears text and strokes | Blend into PBR pixels only |
| History breaks timeline reproducibility | Reset epoch on every discontinuity; never use temporal in final renders |
| G-buffer cost/complexity explodes | Start with velocity + normal only; add albedo later |
| Motion vectors wrong for morphs | Transform-based velocity + reactive mask; document the approximation |
| Upscaler sharpens RT noise | Denoise before upscale; CAS off while noisy |
| Text/vector overlays shimmer | Draw fixed-in-frame content at native resolution after upscale |
| OIDN dependency bloat | Optional extra, skip gracefully, ship models only when enabled |
| Vendor-locked path creeps in | Keep DLSS/OptiX out of the core; no NGX/CUDA in the main pipeline |
| Denoiser over-blur (seen on the helmet, P6b) | Noise measured by the ray tracing shader, then texture kept apart from light |
| HDR/MSAA regressions | Test both variants in every phase gate |
| Cost without measured benefit | P0 baselines; each phase must show a measured win |

---

## 11. Open decisions to confirm

1. **Preview-only temporal methods** (recommended) vs allowing them in final
   renders with a warm-up policy.
2. **Auxiliary buffer strategy**: velocity + normal first (recommended) vs a
   full G-buffer in one step.
3. **Spatial upscaler**: in-house WGSL port of EASU+RCAS (recommended) vs a
   community wgpu implementation.
4. **OIDN**: optional extra dependency (recommended) vs not adding it.
5. **Supersampling**: allow `render_scale` > 1 for final renders (recommended
   for quality) vs keeping the cap at 1.
6. **Preview history resets**: reset on seek and accept a noisy first frame
   (recommended) vs rendering warm-up frames.
7. **Native-resolution overlay split** for text/HUD after upscale
   (recommended) vs accepting soft text.
8. **Phase order**: cheaper frames and deterministic wins first (recommended)
   vs P5 first (unlocks the temporal work sooner), or P8 early if final renders
   matter most.
9. **RT output changes**: accept re-recorded RT goldens for P3 (recommended) vs
   keeping today's sampling pattern.
10. **P6b before P7** (recommended, since a sharper upscale of blurred texture
   gains little) vs P7 first.
