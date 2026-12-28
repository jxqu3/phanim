# Benchmarks

These scripts measure engine performance. They use warmup plus repeated
`time.perf_counter` runs and report the median time in milliseconds.
`benchmarks/baseline_python.json` records the pre-rewrite Python engine and
`benchmarks/final_rust.json` records the current Rust engine.

Run every benchmark and write `benchmarks/final_rust.json`:

```sh
uv run python benchmarks/run_benchmarks.py
```

This runs everything in one process and needs several GB of free memory. If that is short, run them one
by one: `--only NAME --out FILE`.

Run one benchmark directly:

```sh
uv run python benchmarks/bench_field_lines.py
uv run python benchmarks/bench_implicit_surface.py
uv run python benchmarks/bench_timeline.py
uv run python benchmarks/bench_reload.py
uv run python benchmarks/bench_renderer.py
uv run python benchmarks/bench_moving.py
uv run python benchmarks/bench_long.py
uv run python benchmarks/bench_pbr.py
uv run python benchmarks/bench_raster_pbr.py
uv run python benchmarks/bench_ray_tracing.py
uv run python benchmarks/bench_rt_heavy.py
uv run python benchmarks/bench_import.py
```

- `bench_field_lines.py`: dipole `FieldLines` fast/accurate trace, full build
  and `refresh()`.
- `bench_implicit_surface.py`: gyroid 32 rebuild, gyroid 96^3 sampling and
  marching-cubes kernel, trefoil resolution 44 rebuild.
- `bench_timeline.py`: `SceneState` recording and timeline seek restore on a
  busy scene with 60 shapes, plus static-heavy snapshot payload bytes per frame.
  `--scenes [NAME ...]` replays example scenes instead, each run in its own process: with
  and without recording, seeks, showing a recorded frame as the window does (up to where it is
  drawn), memory, the size on disk once all of it is packed, which share of the recorded points
  could be rebuilt from a blend or a matrix, a reload after an edit to the last play, and what
  a reload could gain by jumping plays and how far their ends then differ. `--write`
  saves this to `timeline_baseline.json` under `--label`. All scenes take about 5 minutes per `--repeats`.
- `bench_reload.py`: hot reload from a save to the first new picture, split into steps,
  and the longest time the window did not handle events meanwhile.
  Opens a preview window, so run it by hand. `--write` saves to the same file.
- `bench_renderer.py`: frame capture CPU time for a text-heavy scene and a
  moving object, and the CPU and GPU time at 1080p with 4x MSAA of twelve lines of text and of
  800 shapes. It records a `skipped` entry when no GPU adapter is available.
- `bench_moving.py`: `DamagedHelmet.glb` and 40 spheres, still and moving: the capture at
  1080p with ray tracing, raster only and raster shadows, and the time to blend, record,
  `shift` and `rotate` them. `--write` saves this to `moving_baseline.json` under `--label`.
- `bench_long.py`: the timeline of `PBRGallery` stretched to 10 minutes and of 20 moving
  squares, without drawing: memory in all and by cause, the time to record a frame and the
  longest pause, seeks, and the same with everything on disk. `--minutes 60` takes about ten
  minutes and is not part of `run_benchmarks.py`. `--write` saves this to
  `long_baseline.json` under `--label`.
- `bench_pbr.py`: at 1080p, legacy lighting against PBR and raster shadows; the
  acceleration structure build for a moving `Sphere(resolution=(101, 101))`; and
  ray-traced shadows, AO and reflections at 1 to 32 samples per pixel. Shadows
  trace up to that many rays for each of the three lights. `emissive` lights a room
  with one lamp at 0 to 32 samples and with 32 lamps, each time next to a glowing strip.
- `bench_raster_pbr.py`: PBR without ray tracing, plain and with each level of `pbr_quality`, in ten
  scenes: bounced light, how much of it leaks through two walls, glowing lamps, metals under a sky, soft shadows, mirrors, glass and
  a glTF model. Gives the GPU time at 1080p per section, still and moving, and the RMS error
  (out of 255) against the references in `reference/raster/`. `lamps_once` compares with only the light that comes
  from the lamps directly, for levels with one bounce. `street` times `CyberpunkStreet` at fixed moments, also on the
  CPU, and `lamp` compares a glowing sphere with the exact light. `--write [setting ...]` saves the
  results for this GPU and tier to `raster_pbr_baseline.json`, `--pictures` the frames. `--reference [scene ...]`
  renders the references again (about half an hour for all, needs ray tracing). Do so when
  the BRDF or the ray tracer changes; those of `cornell`, `lamps` and `metals` come from
  `path_tracer.py` and do not depend on the engine.
- `bench_ray_tracing.py`: recorded and live-preview frame time for a
  ray-traced PBR scene with a mirror, glass sphere, glass prism and stacked
  glass panes, so multi-interface refraction and the preview path caps are
  measured together.
- `bench_rt_heavy.py`: a heavy ray-traced scene split into CPU, per-pass GPU and
  readback time, still and moving, at two resolutions and four render scales.
  `--write` saves `rt_baseline.json`; `--reference` renders the PNGs in
  `reference/`; `--quality` compares the denoisers with a converged frame, also on
  a detailed glTF model, on fine texture in soft shadows and in rooms lit only by
  emissive surfaces (takes about 2 minutes). `reference_error` is how far the
  converged frame itself may be off; do not trust smaller differences.
  GPU times come from `camera.renderer.set_gpu_timing(True)`
  followed by `camera.renderer.gpu_timings()` after a capture (`accel`,
  `shadow`, `scene`, `post`).
- `bench_import.py`: Typst, LaTeX, SVG and glTF import, cold and cached,
  including glyph-heavy Typst and LaTeX inputs. glTF is timed for the parse alone
  and for the whole `GLTFModel`. Cold runs clear the import caches. Missing
  external tools and the untracked `DamagedHelmet.glb` are recorded as skipped.

Two environment variables choose the GPU, for benchmarks, tests and the preview alike:

- `PHANIM_GPU_TIER`: `full` (the default), `raster` (no ray tracing) or `minimum` (also no
  more than WebGPU's default limits).
- `PHANIM_GPU_ADAPTER`: a part of the GPU's name, for example `amd` for an integrated one.

The JSON file includes the machine description that was recorded for the
baseline. The machine block in this file is updated by `run_benchmarks.py`.

## Benchmark machine

<!-- machine:start -->
- Platform: Windows-11-10.0.26100-SP0
- Processor: AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD
- CPU count: 16
- Python: 3.12.14 (CPython)
<!-- machine:end -->
