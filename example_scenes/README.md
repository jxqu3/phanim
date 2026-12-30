# example_scenes
These are scenes designed for testing and showcasing of different features of Phanim.

# contents
Every scene class in this package, grouped by file. The `example_scenes.py`
shim at the repository root re-exports all of them, so either path works:

```sh
uv run phanim example_scenes/basics.py OpeningManimExample
uv run phanim example_scenes.py OpeningManimExample
```

## `animation.py` - animations and updaters

- `UpdatersExample`

## `basics.py` - a first tour of the library

- `OpeningManimExample`
- `AnimatingMethods`
- `InteractiveDevelopment`
- `ControlsExample`
- `Blank`

## `camera.py` - camera, slides and zones

- `CameraKeyframeExample`
- `SlidesExample`
- `ZonesAndSubzones`

## `math.py` - coordinate systems and surfaces

- `CoordinateSystemExample`
- `GraphExample`
- `ImplicitSurfaceExample`

## `pbr.py` - physically based rendering

- `PBRGallery`
- `OpticsShowcase`
- `WaveOpticsShowcase`
- `RayTracingShowcase`
- `EmissiveLightsShowcase`

## `pbr_showcases.py` - larger scenes, with and without ray tracing

- `CyberpunkStreet`
- `RT_CyberpunkStreet`

Their model, `CyberpunkStreetV2.glb` (227 MB), is not in the repository. The first run downloads
it from the `showcase-assets` release, unless a copy is beside `pbr_showcases.py`.

## `physics.py` - field lines and physics objects

- `FieldLinesExample`
- `PhysicsMobjectsShowcase`

## `styles.py` - shaders, styles and themes

- `PhanimLogo`
- `StylesExample`
- `FragmentShaderStyleExample`
- `VertexShaderStyleExample`

## `surfaces.py` - 3D surfaces and post-processing

- `SurfaceExample`
- `SpaceShowcase`
- `PosterizeExample`

## `text.py` - Text, Tex and Typst

- `TextExample`
- `TexTransformExample`
- `TexIndexing`
- `TexAndNumbersExample`
- `TypstStress`
