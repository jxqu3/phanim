# Using this ManimGL fork

This repository is a local, editable installation of ManimGL. It requires
Python 3.12 or newer.

This folder is the fork's usage manual, split into one page per topic. Start
with [installation.md](installation.md) to build the environment, then open the
page for the feature you need:

| Page | What it covers |
| --- | --- |
| [installation.md](installation.md) | System requirements, `uv` setup, running scenes, Rust checks, engine and preview notes, `--render_scale` |
| [migration-notes.md](migration-notes.md) | Phase 6 breaking changes from the Rust engine migration |
| [text-and-fonts.md](text-and-fonts.md) | `Typst`, `MathTypst`, bundled fonts and Typst colors |
| [pbr-materials.md](pbr-materials.md) | Physically based shading, `PBRGroup`, `PBRMaterial`, glass |
| [ray-tracing.md](ray-tracing.md) | RT settings and samples, shadows, AO, reflections, glass, dispersion, gratings, thin films, `RTDenoise` |
| [wave-optics.md](wave-optics.md) | Illustrative interference and diffraction patterns: `SlitPattern`, `AiryPattern`, `WaveSources` |
| [gltf-models.md](gltf-models.md) | Loading glTF/GLB models |
| [transforms.md](transforms.md) | How 3D surfaces are moved: `get_points`, `get_transform`, custom shaders |
| [realistic-rendering.md](realistic-rendering.md) | `pbr_quality`: soft shadows, bounced light, reflections and ambient occlusion without ray tracing |
| [shadows-and-hdr.md](shadows-and-hdr.md) | Raster shadows, tone mapping and exposure |
| [skyboxes.md](skyboxes.md) | Image, `.hdr`, procedural, space and studio skyboxes, and the light they give |
| [planets-and-stars.md](planets-and-stars.md) | Procedural `Planet` and `Star` |
| [animation-and-slides.md](animation-and-slides.md) | Background animations and slides |
| [zones-and-camera.md](zones-and-camera.md) | Zones and subzones, camera keyframes, camera follow |
| [post-processing.md](post-processing.md) | Post-processing effects, `Bloom` |
| [styles-and-themes.md](styles-and-themes.md) | Style modifiers, themes, shader styles |
| [field-lines.md](field-lines.md) | `FieldLines`, point-charge/mass templates, live refresh |
| [physics-mobjects.md](physics-mobjects.md) | `Particle`, `ThreeDParticle`, `BohrAtom`, `ThreeDAtom` |
| [implicit-surfaces.md](implicit-surfaces.md) | `ImplicitSurface` and its mesh cache |
| [preview-and-hot-reload.md](preview-and-hot-reload.md) | Preview timeline controls, hot reload, the debug window, `--fast-reload` |
| [finding-slow-parts.md](finding-slow-parts.md) | The profiler and the other tabs of the debug window, `self.profile(...)`, and what makes a slow scene faster |
| [rendering-and-performance.md](rendering-and-performance.md) | Writing videos and benchmark notes |

Runnable examples live in `example_scenes/`, grouped by category. See
[installation.md](installation.md#example-scenes) for how to run one and for the
`--help` flag that lists every command-line option.
