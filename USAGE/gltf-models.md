# glTF / GLB models

Load a glTF 2.0 `.gltf` or `.glb` model through `GLTFModel` or `ThreeDModel`.
`ThreeDModel` picks the glTF loader from the file suffix, so existing OBJ code
keeps working:

```python
model = GLTFModel("robot.glb", height=3)
self.add(model)
```

Each triangle primitive becomes a `TriangleMeshSurface` child shaded with the
PBR path. Nodes inherit their parents' transforms, glTF's Y-up frame is rotated
into Phanim's Z-up frame, then `height` and centering are applied like
`ThreeDModel` (pass `height=None` to keep the file's scale). Material factors map
to `pbr_params`/`pbr_emission` and the per-vertex `rgba` base color factor;
`double_sided` controls back-face drawing, `MASK` alpha cutoffs discard, and
base color, metallic-roughness, normal, emissive and occlusion textures are
supported. `COLOR_0` vertex colors multiply the base color, and a primitive's
UVs come from the `texCoord` set its material uses (a material mixing distinct
sets logs a warning and uses the first set). `KHR_texture_transform` (tiling,
offset and rotation of a texture) is applied to those UVs, so a material whose
slots ask for different transforms likewise uses the first. Missing textures use cached
neutral one-pixel images. Embedded
images are written to `<cache>/gltf_images/` and validated with PIL; external
URIs resolve relative to the model file. `material_override=PBRMaterial(...)`
forces one material over every primitive.

The model is a `Group`, so it can be copied, animated, snapshotted in the
timeline, and placed in a `PBRGroup` like any other surface. A `PBRGroup` is
only a shading scope for glTF surfaces: they keep their imported metallic,
roughness, base color, and emission, so wrapping the model does not flatten
its material. Use `material_override=PBRMaterial(...)` on `GLTFModel` or
`surface.set_pbr_material(...)` to replace the imported material. Parsed files
are cached by path, size and modification time. Editing only an external `.bin`
file is not noticed; save the `.gltf` again as well.

Texture wrap modes (`REPEAT`, `MIRRORED_REPEAT`, `CLAMP_TO_EDGE`) are applied
per material; all five slots share one sampler, so a material that mixes wrap
modes uses its first used texture's wrap and logs a warning. glTF sampler
min/magnification filters are not read; Phanim's linear filtering is used.
A `MASK` cutout shows through in shadows. `BLEND` surfaces cover what is behind them by their alpha. They are
sorted as whole surfaces, with [glass](pbr-materials.md#glass). Limitations in this version: normal mapping
derives its tangent frame from screen-space derivatives (glTF tangents are
ignored), and animation, skinning, morph targets and Draco compression are not
supported.
