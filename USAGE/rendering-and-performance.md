# Rendering a video and performance

## Render a video

Pass `-w` to write a movie instead of opening the preview. Quality flags such as `-l` (low) and `-m` (medium) can be added as needed.

```sh
uv run phanim -w path/to/scenes.py MyScene
```

Rendered files are written under the configured output directory (by default, `videos/`).

To find out what makes a scene slow, see [Finding slow parts](finding-slow-parts.md).

## Performance notes (phase 6 cleanup)

`benchmarks/final_rust.json` records the Rust engine on the reference machine;
`benchmarks/baseline_python.json` is the pre-rewrite Python baseline. Selected
median timings (milliseconds, lower is better):

| Benchmark | Python baseline | Rust engine | Speedup |
| --- | ---: | ---: | ---: |
| FieldLines trace fast | 20.71 | 0.52 | 39.70x |
| FieldLines build fast | 79.67 | 4.06 | 19.61x |
| FieldLines refresh fast | 28.65 | 0.75 | 37.97x |
| FieldLines trace accurate | 91.07 | 1.04 | 87.61x |
| FieldLines build accurate | 179.41 | 4.79 | 37.47x |
| FieldLines refresh accurate | 105.19 | 1.31 | 80.24x |
| ImplicitSurface gyroid 32 | 11.06 | 3.09 | 3.58x |
| ImplicitSurface gyroid 96 kernel | 177.88 | 36.25 | 4.91x |
| ImplicitSurface trefoil 44 | 96.97 | 22.49 | 4.31x |
| Timeline record state | 2.52 | 0.04 | 62x |
| Timeline seek restore | 4.04 | 0.07 | 61x |
| Timeline seek end | 4.40 | 0.06 | 74x |
| Renderer text-heavy frame | 1.30 | 1.01 | 1.28x |
| Renderer moving-object frame | 0.65 | 0.44 | 1.48x |
| Import Typst object cached | 4.82 | 3.44 | 1.40x |
| Import Typst math cold | 9.67 | 8.01 | 1.21x |
| Import SVG cached | 1.52 | 1.19 | 1.28x |
| Import LaTeX cold | 98.72 | 8.10 | 12.19x |
| Import LaTeX cached | 3.41 | 2.39 | 1.43x |

### What PBR and ray tracing cost

GPU time for the scene pass at 1920x1080 with 4x MSAA on an RTX 4060 Laptop GPU, from
`benchmarks/bench_pbr.py`. The first three rows are one small scene; the rest is a
heavier ray-traced one with a single effect on at a time, at the given samples per pixel:

| Setting | Time (ms) |
| --- | ---: |
| Legacy lighting | 0.28 |
| PBR | 0.66 |
| PBR with raster shadows | 1.3 |
| Ray tracing, no sampled effects | 2.5 |
| Ray-traced shadows, 4 / 16 / 32 samples | 9.6 / 18.7 / 21.4 |
| Ray-traced AO, 4 / 16 / 32 samples | 5.0 / 14.5 / 26.7 |
| Ray-traced reflections, 4 / 16 / 32 samples | 3.8 / 6.3 / 9.9 |

The denoiser adds about 4 ms to every ray-traced frame at this size. To speed up a
scene, lower `rt_ao_samples` first: its cost grows with every sample, while shadows
stop early where their samples agree. A ray-traced surface that changes its
shape or color rebuilds its acceleration structure, about 1 ms for 20,000 triangles;
one that stands still or only moves costs nothing extra.

### Import times

First-time Typst and SVG imports are slower than the old Python paths (12.66 vs
5.42 ms for Typst cold, 2.81 vs 1.57 ms for SVG cold) because the Rust importer
loads its embedded fonts and records on first use; cached imports are faster.
