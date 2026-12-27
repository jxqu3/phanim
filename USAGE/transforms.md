# Transforms of 3D surfaces

A 3D surface (`Surface` and every kind of it, glTF models included) holds its mesh in its own
coordinates, and a 3x4 matrix which places it in the world. `shift`, `rotate`, `scale`, `stretch`,
`apply_matrix`, `.animate`, `Rotating` and updaters which use them change only the matrix, so moving
a large mesh costs little, ray traced or not, and takes almost no room on the timeline. Scenes need
no change for this.

```python
model = GLTFModel("helmet.glb")
self.play(Rotating(model, angle=TAU, axis=UP))  # the mesh is stored once
```

## Points

- `get_points()` gives world points, for every kind of mobject. The array is read-only.
- `set_points(points)` takes world points and resets the matrix.
- `apply_function` and other changes which are no matrix apply the matrix to the mesh first.
- The raw mesh is `surface.data["mesh_point"]`, in the surface's own coordinates.

## The matrix

```python
matrix = surface.get_transform()      # 3x4: rows x, y, z, translation in the last column
surface.set_transform(matrix)         # 3x4, or an affine 4x4
```

A matrix may mirror (`stretch(-1, 0)`): the outside of a model stays its outside, and mirrored glass
stays solid. It may also press a surface flat, but then ray tracing rebuilds the surface whenever
it moves.

A group has no matrix of its own: each member has one. Vector shapes, images and dots apply every
transform to their points at once.

## Animations

An animation whose two ends have the same mesh blends their matrices. A morph between different
meshes applies both matrices when it begins, and blends points. So does a path which is not affine:
an arc with a range of angles, or a `path_func` of your own. Set `path_func.affine = True` if it
moves a whole mesh as one matrix would.

## Custom surfaces

Every subclass of `Surface` keeps a matrix, with nothing to set up. If yours needs its points in the
world, for example since it computes new ones from the old in every frame, switch it off:

```python
class Cloth(Surface):
    keeps_transform = False  # every transform changes the points at once
```

`get_points()` and `set_points()` mean the same either way.

## Custom surface shaders

A surface shader which reads vertices with `read_surface_vertex` (from `surface_mesh.wgsl`) gets
world points and normals. One which reads the data itself reads `DATA_OFFSET_mesh_point` and calls
`world_point` on it, and `world_normal` on a stored normal.
