# THE GREAT OPTIMIZATION

The helmet is the root of all evil. Moving it stores the WHOLE mesh data for every single frame. That turns 10 minutes of a simple scene with it moving into 84GB of geometry data, that when compressed results in 10GB of disk usage.
Given how that's absolutely ridiculous and makes making long videos almost impossible it needed an optimization, which I call...
"The Great Optimization" (because it's big)

**Status:** Phases 0 to IV are done, gate IV passed. Phase V is done and waits at its gate.

| Phase              | What it really is                     | Size | Status      |
| ------------------ | ------------------------------------- | ---- | ----------- |
| 0. The Reckoning   | Baseline and safety net               | S    | done        |
| I. The Forgetting  | Record blends as recipes, not results | M-L  | done        |
| II. The Severing   | Split the mesh from its placement     | L    | done        |
| III. The Summoning | Ray tracing moves instances           | L    | done        |
| IV. The Long Night | Videos of one hour and more           | M-L  | done        |
| V. The Aftermath   | Documentation and final checks        | S    | at the gate |

Phases land one at a time, and each is an improvement by itself. Work stops at every gate.

What needs what:

- I only needs 0. II needs the blend function of I. III needs II. IV needs I and is best measured after II.
- II and III edit the shaders that phases IV-C to VI of `PLAN.md` also edit. Do not run the two plans at the same time: finish a phase of one before starting a phase of the other.

This plan covers P-26, P-34, P-35 and B-104 of `BUGS.md`.

## The Manifesto

- A recorded frame holds what changed, and a mesh that only moves has not changed.
- One hour of video fits on an ordinary disk, and in the memory budget.
- Moving a large mesh costs about as much as leaving it alone.
- Whoever writes a scene notices nothing, except that the fans have gone quiet.

## The Evidence

Measured on 2026-12-27 on the development machine, without a window, at 60 fps.

**The crime.** `PBRGallery` records 882 MB in 6 seconds, and 870 MB of it is the helmet: 2.4 MB for each of 361 frames. That is about 84 GB for 10 minutes and 520 GB for an hour, before compression by a factor of 7.3.

**The confession.** Every one of those 360 later meshes is the first one times a single matrix, to within 0.0000005 units.

**What could be left unwritten.** Share of the recorded `data` bytes which can be rebuilt instead:

| Scene                     | Recorded | Recipe | Matrix, all kinds | Matrix, 3D surfaces | Recipe or matrix | This plan |
| ------------------------- | -------- | ------ | ----------------- | ------------------- | ---------------- | --------- |
| `PBRGallery`              | 882 MB   | 100%   | 100%              | 100%                | 100%             | 100%      |
| `OpeningManimExample`     | 237 MB   | 78%    | 75%               | 0%                  | 79%              | 78%       |
| `SurfaceExample`          | 305 MB   | 60%    | 40%               | 10%                 | 81%              | 70%       |
| `AnimatingMethods`        | 131 MB   | 100%   | 36%               | 0%                  | 100%             | 100%      |
| `CoordinateSystemExample` | 20 MB    | 62%    | 71%               | 0%                  | 71%              | 62%       |
| `StylesExample`           | 14 MB    | 12%    | 2%                | 0%                  | 13%              | 12%       |
| `GraphExample`            | 7 MB     | 30%    | 9%                | 0%                  | 39%              | 30%       |

- **Recipe:** the bytes equal the result of an animation's blend, exactly. The start and end states of all blends together take 0.1 to 4.9 MB per scene.
- **Matrix:** the points fit an earlier record of the same mobject times a matrix, and every other field is the same.
- **This plan:** recipes for everything, matrices for 3D surfaces only.

What this says:

1. **Recipes do the most for the least.** They work for 2D and 3D, for motion, morphs and fades, and are exact. So they come first.
2. **Matrices are still needed.** Updaters, `Rotating` and `play_bg` physics have no blend to repeat. Only a matrix saves the work of moving, uploading and tracing the mesh.
3. **A matrix for 2D shapes gains little on top of recipes:** 1 to 9 points in the scenes with vector shapes. See the decisions.

**What moving costs today**, for the helmet:

| What                                                     | Time per frame  |
| -------------------------------------------------------- | --------------- |
| `capture()` with ray tracing, on the CPU: still / moving | 1.5 / 10.8 ms   |
| Animation step: straight / along an arc                  | 3.5 / 7.6 ms    |
| `shift` / `rotate`                                       | 1.5 / 2.4 ms    |
| 40 ray-traced spheres: none / all moving (from P-26)     | 1 / 17 to 24 ms |

**What waits behind it.** Every recorded frame also costs about 0.8 KB of bookkeeping, plus 0.4 KB for each member that changed. The memory budget neither counts nor spills it. One hour with 20 moving squares is 1.8 GB of it, and that is what phase IV is for.

## The Pact

Chosen by the user:

| Topic                   | Decision                                                                    |
| ----------------------- | --------------------------------------------------------------------------- |
| Approach                | Real transforms on mobjects, not only a trick inside the timeline           |
| First kinds to get them | 3D surfaces                                                                 |
| Old code                | May be broken where the library gets better for it. No compatibility layers |

Proposed here, to be confirmed together with this plan:

| Topic                                    | Proposal                                       | Reason                                                                                                                                   |
| ---------------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Order                                    | Recipes before transforms                      | They solve most of the disk problem in all scenes, and change neither the picture nor the API                                            |
| Where the matrix lives                   | In the uniforms of each mobject, as`model`     | Uniforms are already copied, blended, recorded, restored, compared and sent to the GPU. A buffer of its own would need all of that again |
| World or parent-relative                 | World, one matrix per member. Groups have none | A mobject can have several parents here, so there is no single chain to multiply. Moving a group writes a few bytes per member           |
| Free matrix or position, rotation, scale | Any 3x4 matrix                                 | `stretch`, `apply_matrix` and straight blends of a rotation shear. Three separate values cannot hold that                                |
| 2D shapes, images and dots               | Keep baked points                              | Shapes are drawn in merged batches only if their uniforms are equal. A matrix each would split every batch, for little gain              |
| `get_points()`                           | World space, read-only, for every kind         | One meaning everywhere. A write into a computed array would be lost in silence                                                           |
| The mesh of a surface                    | The field`point` is renamed to `mesh_point`    | `data["point"]` would still run but mean something else. Renamed, old Python fails with a `KeyError` and old shaders fail to compile     |

### What shall be broken

- Writing into the result of `get_points()`. Use `set_points()`.
- `data["point"]` and `DATA_OFFSET_point` of surfaces.
- A `path_func` of one's own still works, but moves the points themselves unless it is marked as affine (II.C).
- Goldens may change by rounding. Those of rotated glTF models change visibly, because they are wrong today (B-104).

## Targets

Goals to check at the gates, not measurements.

| What                                              | Today                          | Target                                | Phase |
| ------------------------------------------------- | ------------------------------ | ------------------------------------- | ----- |
| Recorded buffers,`PBRGallery`                     | 882 MB                         | under 15 MB                           | I     |
| Recorded buffers,`OpeningManimExample`            | 237 MB                         | under 60 MB                           | I     |
| Recorded buffers,`AnimatingMethods`               | 131 MB                         | under 10 MB                           | I     |
| Recorded buffers,`SurfaceExample`                 | 305 MB                         | under 130 MB, then 100 MB             | I, II |
| Reading one helmet frame back from its recipe     | -                              | under 1 ms                            | I     |
| Animation step of the helmet                      | 3.5 to 7.6 ms                  | under 0.3 ms                          | II    |
| `capture()` of the moving helmet with ray tracing | 10.8 ms                        | under 3 ms                            | III   |
| 40 ray-traced spheres, all moving                 | 17 to 24 ms                    | under 3 ms                            | III   |
| One hour of`PBRGallery`                           | about 520 GB, 71 GB compressed | within the budget, under 1 GB on disk | IV    |

---

## Phase 0. The Reckoning

*Before the end, there is counting.*

**What:** baseline and safety net.

**Why:** the next phases change where points come from. A wrong frame has to be noticed by a test, not by an audience.

**How:** benchmarks (A), then tests (B).

**Why this way:** numbers and fixtures are taken from today's code, before it changes.

### A. Benchmarks

**What:** numbers for disk use and for the cost of moving meshes.

**Why:** without a baseline nobody can say whether a later phase paid off.

**How:**

1. Add to `benchmarks/bench_timeline.py`: bytes on disk after packing everything, and the shares of the evidence table (surface, matrix, recipe).
2. Add `benchmarks/bench_moving.py`: `capture()` and animation step for the helmet and for 40 spheres, still and moving, with ray tracing, raster only, and raster with shadows.
3. Save the results in `timeline_baseline.json` and a new `moving_baseline.json`.

**Why this way:** the raster cost of a moving mesh is the one number still missing. Without it nobody can say whether phase II paid off.

### B. Tests

**What:** a test scene, a fixture of world points and goldens.

**Why:** a wrong frame has to be noticed by a test.

**How:**

1. A test scene with every kind of motion on a surface: `shift`, `rotate`, uneven `stretch`, a mirroring `apply_matrix`, `.animate` straight and along an arc, `Rotating`, an updater, a morph between two surfaces, a fade during a move.
2. Record it with today's code. Store the world points and normals of a few frames as a fixture, along with a raster and a ray-traced golden.
3. Leave normals of rotated glTF models out of the fixture. Their expected values come from the rotation matrix, since today's are wrong.

**Why this way:** the world points are what must not change, however they are stored. Comparing them needs no GPU, so CI can hold it.

**Gate 0:** numbers saved, tests green on today's code, except the one for B-104, which is marked as an expected failure.

### What came of it

Benchmarks: `bench_timeline.py --scenes` (entry `optimization0` of `timeline_baseline.json`) and `bench_moving.py` (`moving_baseline.json`). Tests: `tests/test_moving_surfaces.py` and the goldens `MovingSurfacesGolden` and `MovingSurfacesRTGolden`. The test for B-104 compares pictures, so it does not care where normals are stored, but it needs a GPU.

- **The evidence holds.** The recipe shares come out the same to within half a point. Those of matrices are up to 5 points lower, probably because the new fit is stricter. `PBRGallery` takes 120 MB on disk once everything is packed.
- **The missing number.** CPU time of `capture()` at 1080p, still / moving:

| Scene            | Ray tracing    | Raster only  | Raster with shadows |
| ---------------- | -------------- | ------------ | ------------------- |
| The helmet       | 1.9 / 11.6 ms  | 1.4 / 3.6 ms | 9.9 / 12.8 ms       |
| 40 large spheres | 1.7 / 20.3 ms  | 0.8 / 3.5 ms | 6.7 / 20.7 ms       |

  In raster, phase II can save 2 to 3 ms per frame here, and more with shadows. The column with shadows varies by several ms between runs, and some of it is paid by still scenes as well (P-36).
- **The animation step of the helmet was not what it seemed.** A straight blend takes 0.12 ms, not 3.5 ms, plus 0.5 ms to record the frame. Why the first measurement was higher is not known. Along an arc it takes 6.0 ms, plus 0.8 ms. So the target of phase II is already met for straight motion, and the gain there is in arcs (6.0), `shift` (1.8) and `rotate` (2.9).

---

## Phase I. The Forgetting

*We do not need to remember the journey. Only where it began, where it ended, and how far along they were when we stopped watching.*

**What:** a frame of an animation is stored as `(start, end, alpha, path)` instead of the blended buffer.

**Why:** the result of a blend carries no information beyond its inputs. This removes 60 to 100% of the recorded data in five of the seven scenes.

**How:** one blend function (A), recipes in the blob store (B) and reading ahead (C).

**Why this way:** recipes solve most of the disk problem in all scenes, and change neither the picture nor the API.

### A. One blend function

**What:** a single function in Rust for every blend.

**Why:** recipes replay a blend, and the replay has to give the same bytes.

**How:**

1. Write one function in `phanim-core::geometry` which blends two buffers of the same dtype: a plain blend for most fields, `keep_larger` for structural ones, and a straight or arc path for pointlike ones.
2. Port `path_along_arc` to it, with one angle or a range of angles.
3. Leave fields alone which are equal at both ends. `prepare_interpolation` finds them once per animation. Today `a * (1 - t) + a * t` rounds, so even constant UVs change in every frame.
4. `StructuredArray.interpolate` calls this function. Remove the NumPy versions of these paths. A `path_func` of the user's own stays in Python.

**Why this way:** a recipe is only exact if the replay runs the very code which made the frame. With two implementations they would drift apart by a rounding step, and the check in I.B would refuse every recipe.

### B. Recipes in the blob store

**What:** blobs which hold how to compute their bytes instead of the bytes.

**Why:** the result of a blend carries no information beyond its inputs.

**How:**

1. `Blob` in `phanim-core/src/timeline.rs` gets a recipe as one more place its bytes can come from: two `Arc<Blob>` for the ends, alpha, path and field rules. `Blob::read` evaluates it.
2. The blend leaves a note on the live buffer saying which recipe it holds. The ends are stored as blobs once per animation.
3. At capture, evaluate the recipe and compare the bytes with the buffer. If they are equal, store the recipe without the bytes. If not, store the bytes as today, and stop trying for this buffer until the next animation after a few misses.
4. The ends are always plain blobs, never recipes.
5. Past the budget, a recipe blob is packed by dropping its bytes. No compression, no disk.
6. A recipe blob is not used as the base for the difference of another blob.

**Why this way:**

- An updater may write to a mobject after its blend, and writes through NumPy views are not counted. Comparing bytes is the only check that is always right. It costs one more blend per frame, which 0.A will show.
- Plain ends keep every read to one step. Chains would make a seek slower the longer the video is.
- To the rest of the timeline it is still a blob with an id and bytes, so drawing, seeking, undo and reloads need no change.

### C. Reading ahead

**What:** recipes evaluated ahead of the playhead.

**How:** `keep_memory_budget` already unpacks what is just ahead of the playhead. Let it evaluate recipes there too, on its thread.

**Why:** playback should not pay for the blend in the frame that needs it.

**Why this way:** the thread which already unpacks what is ahead does it, so nothing new is needed.

**Gate I:** targets of phase I reached. Every frame of all example scenes is equal byte for byte to a recording without recipes. Fast-forward (`tests/tools/check_fast_forward.py`) stays clean.

### What came of it

All targets are reached (entries `optimization1` of the two baselines):

| What                                       | Before           | Now             | Target       |
| ------------------------------------------ | ---------------- | --------------- | ------------ |
| `PBRGallery`                               | 882 MB           | 7.7 MB          | under 15 MB  |
| `OpeningManimExample`                      | 239 MB           | 59.3 MB         | under 60 MB  |
| `AnimatingMethods`                         | 136 MB           | 5.7 MB          | under 10 MB  |
| `SurfaceExample`                           | 306 MB           | 126 MB          | under 130 MB |
| Reading one helmet frame from its recipe   | -                | 0.9 ms          | under 1 ms   |
| Helmet along an arc, step / recording      | 6.0 / 0.8 ms     | 0.6 / 0.9 ms    | (phase II)   |
| `PBRGallery` on disk, once all is packed   | 120 MB           | 1.6 MB          | -            |

- **It is exact.** `tests/tools/check_recipes.py` compares every recorded buffer of all 31 example scenes with what the mobject held at that moment, after packing everything. None differs. Fast-forward is clean as well.
- **Recording did not get slower.** Checking a recipe costs about as much as storing the bytes did. Seeking the live scene to a helmet frame takes 1.8 ms where it took 0.65, since the blend is made again. Playback reads ahead and does not notice.
- **Different from the plan:** equal values are left alone one by one, not field by field. That needs no preparation, and also keeps still coordinates of moving points.
- **Different from the plan:** buffers under 1 KB are stored as bytes, as are the first and last frame of a blend. A recipe takes a few hundred bytes itself and cannot be shared between mobjects as equal bytes are.
- **What is left** is motion without a blend, partial shapes, and fades, which write over the opacity after the blend. `ImplicitSurfaceExample` holds most, about 810 MB: a knot turned by `Rotate`, which phase II solves, and a gyroid with another shape in every frame, which nothing in this plan does.
- **Found on the way:** an arc does not reach a target which lies along its axis (B-105). It is old, and left as it was.

---

## Phase II. The Severing

*The body and its place in the world were one. This was a mistake. We will correct it with a clean cut.*

**What:** a surface holds its mesh in its own coordinates, plus a matrix which places it in the world.

**Why:** recipes save memory but no work. The mesh is still blended, compared, uploaded and drawn as if new in every frame, and motion without a blend is still recorded in full.

**How:** a matrix per mobject (A), mobject methods (B), animations (C) and drawing (D).

**Why this way:** a real transform on the mobject saves the work of blending, comparing and uploading, not only memory.

### A. The matrix

**What:** a `model` matrix in the uniforms of each mobject.

**Why:** a moved mesh needs a place for its placement apart from its points.

**How:**

1. Add `model` to `COMMON_UNIFORMS`: three rows of four floats, the identity by default. It is 48 bytes per mobject.
2. Rename `point` to `mesh_point` in the dtypes of `Surface`, `TexturedSurface`, `TriangleMeshSurface` and the other surface kinds.
3. Add a class attribute `keeps_transform`, true for `Surface` and off for everything else. All other kinds apply a transform to their points at once, as today.
4. Update the layout test in `shader.rs`, and hold with a test that Python, WGSL and Rust read the matrix the same way round.

**Why this way:**

- All kinds have the uniform, so a new kind gets transforms by setting one attribute and calling `world_point` in its shader.
- 32-bit floats are enough. Points are stored in them now, and pick up the same rounding when they are turned a little in every frame.

### B. Mobject methods

**What:** mobject methods which change the matrix instead of the points.

**Why:** a matrix only saves work if the usual methods use it.

**How:**

1. `_apply_affine_points` multiplies `model` for members which keep a transform. `shift`, `scale`, `rotate`, `apply_matrix` and `stretch` all go through it, `stretch` newly so.
2. `get_points()` returns `mesh_point` times `model`, cached by the versions of both, read-only.
3. `set_points()` takes world points, writes them to the mesh and resets `model` to the identity.
4. Any other function (`apply_function`, `pointwise_become_partial`, ...) reads the world points and goes through `set_points()`.
5. `has_points()` and `get_num_points()` count rows and no longer call `get_points()`.
6. The bounding box comes from a Rust kernel over the mesh and the matrix, without an array in between, and only when someone asks.
7. When a transform is applied to a mesh with stored normals, they are transformed by the inverse transpose.
8. Add `get_transform()` and `set_transform()` for whoever wants the matrix itself.
9. Go through all readers of `data["point"]` in `phanimlib/`, `example_scenes/` and `tests/`.

**Why this way:** user code keeps thinking in world space, so the skill floor does not move. Only code which touches the raw buffer sees the difference, and that code fails loudly.

### C. Animations

**What:** animations which blend the matrix and leave the mesh alone.

**Why:** an animation which blends points would throw the gain away.

**How:**

1. If the ends of a blend have the same mesh, blend `model` and leave the mesh alone. Other fields, such as colors in a fade, blend on their own.
2. To send a matrix along a path, send the images of the origin and the three unit vectors along it and read the matrix off them. This is exact for `straight_path` and for arcs with one angle, which are marked `affine`.
3. If the meshes differ (a morph), or the path is not affine, apply both transforms to the points when the animation begins, and blend points as today. Phase I records these.
4. `Rotating` starts from the matrix of its start and no longer copies points.

**Why this way:** the picture stays as it is now, including the arc which `.animate.rotate` follows. Turning matrices into angles and back would look different for a stretched object.

### D. Drawing

**What:** shaders and renderer code which apply the matrix.

**Why:** the mesh is stored in its own coordinates, and the picture needs world ones.

**How:**

1. In `surface_mesh.wgsl`, `grid_point` and the triangle list branch return world points. Everything else, normals from neighbors and vertex styles included, already starts from these two.
2. Stored normals (`gltf_surface.wgsl`) use the inverse transpose of the matrix. This fixes B-104.
3. `temporal_surface.wgsl` gets the previous matrix beside the previous points. An object which only moved needs no copy of its last points.
4. The order of see-through triangles (`surface.rs`) is computed from world positions, and its cache key includes the matrix.
5. `_caster_corners` takes world bounding boxes in place of `mob.data["point"]`.
6. Shadow maps and voxels already watch the uniform version. Check it with a test and change nothing.

**Why this way:** with the matrix applied at the one place where points are read, all later shader code sees what it sees today. Applying it in each shader's `vs_main` would be a dozen places to forget one.

**Gate II:** the fixture of 0.B holds, B-104 is gone, and the targets of phase II are reached. The user compares `PBRGallery` before and after, and looks at the helmet, which will at last be lit from the right side.

### What came of it

The targets are reached (entries `optimization2` of the two baselines). The fixture holds, the test of B-104 passes, and a new one in `tests/test_moving_surfaces.py` compares a surface placed by a matrix with one built in its place, in raster with shadows and ray traced. The user's look at `PBRGallery` is what is left of the gate.

| What                                        | Phase I      | Now            | Target       |
| ------------------------------------------- | ------------ | -------------- | ------------ |
| Helmet step, straight / along an arc        | 0.21 / 0.60  | 0.04 / 0.08 ms | under 0.3 ms |
| Helmet `shift` / `rotate`                   | 1.57 / 2.46  | 0.05 / 0.25 ms | -            |
| Helmet `capture()`, raster moving / shadows | 2.5 / 8.1    | 1.3 / 5.4 ms   | -            |
| `SurfaceExample`                            | 126 MB       | 97 MB          | under 100 MB |
| `PBRGallery`                                | 7.7 MB       | 3.1 MB         | -            |
| `ImplicitSurfaceExample`                    | about 810 MB | 520 MB         | -            |

- **Different from the plan:** ray tracing still builds its BLAS from world points, so it places the records on the CPU (`placed_records`) until phase III.
- **Different from the plan:** `pointwise_become_partial` takes part of the mesh along with its matrix, which is the same surface, instead of going through `set_points()`.
- **Found on the way:** surfaces and plain mobjects shared a dtype by chance, which `become` relied on where an empty group pads itself. `_become_data` now handles the two names.
- **Found on the way:** comparing the two meshes in every frame of an animation took 0.3 ms for the helmet, so the answer is kept per data version.
- **What is left** is ray tracing of moving surfaces (helmet 9.6 ms, 40 spheres 16 ms), which is phase III.
- **Found in a review before phase III:** `FadeTransform` gave each ghost all uniforms of the other mobject, now with its matrix, so ghosts between surfaces stood in the wrong place. They keep their own matrix and grid.
- **Found in the same review:** a mirrored glTF model was drawn inside out in raster, since mirroring turned its triangles around but not its stored normals. Settled together with III.B.
- **Found in the same review:** `Rotating` put back a changed mesh without its normals.

---

## Phase III. The Summoning

*The rays ask where the object is. We used to rebuild the object to answer.*

**What:** a moved surface becomes a moved instance in the ray tracing structures.

**Why:** a moving mesh is expanded again, gets new normals, tangents and closed test, is uploaded, and has its BLAS rebuilt. None of that depends on where it stands.

**How:** instances with a transform (A), hits in world space (B) and lamps (C).

**Why this way:** ray tracing structures already have a transform per instance, so only that has to change.

### A. Instances with a transform

**What:** a BLAS per mesh, and the matrix on its instance.

**Why:** building the BLAS again for every move is the cost to remove.

**How:**

1. Build BLAS and hit vertices from the mesh in its own coordinates, keyed by the data version as now.
2. Pass `model` to `TlasInstance::new` in place of `IDENTITY_TRANSFORM`. A changed matrix rebuilds only the TLAS.
3. Leave out instances whose matrix cannot be inverted, as when something grows from a point.

**Why this way:** wgpu 31 cannot refit a BLAS, so not touching it is the only cheap way.

### B. Hits in world space

**What:** normals and tangents of hits in world space.

**Why:** the BLAS holds the mesh in its own coordinates, so hits come back in them.

**How:**

1. In `pbr_rt.wgsl`, bring normals and tangents of a hit to world space with the `world_to_object` and `object_to_world` matrices of the ray query.
2. Decide what a mirrored object does. The front of a triangle is judged in the coordinates of the mesh, so a mirrored glass body should keep its inside inside. Test it with a mirrored prism, against raster and against the unmirrored one.

**Why this way:** the ray query has both matrices already, so nothing has to be uploaded twice.

### C. Lamps

**What:** emissive surfaces which follow their matrix.

**How:**

1. Emitters (`emitters.rs`, `pbr_rt_emitter_point`) read triangles from the hit vertices, so they need the matrix too. Put it into `RtInstanceMaterial`, which they can already reach through their instance.
2. The table which picks triangles by area stays valid when an object is moved, turned or evenly scaled. Rebuild it only after an uneven stretch.
3. The total area and the center of a lamp follow the matrix.

**Why:** forgotten here, a moving lamp would shine from where it was created. Atmospheric, but wrong.

**Why this way:** only what depends on the matrix is computed again, so moving a lamp stays cheap.

**Gate III:** targets of phase III reached, all ray tracing tests and goldens green, and `EmissiveLightsShowcase` with a moving lamp looks right to the user.

### What came of it

The targets are reached (entry `optimization3` of `moving_baseline.json`). All tests and goldens are green, and no golden had to be recorded again. The user looked at a moving lamp and passed the gate.

| What                                          | Phase 0 | Phase II | Now    | Target     |
| --------------------------------------------- | ------- | -------- | ------ | ---------- |
| `capture()` of the moving helmet, ray traced  | 11.6 ms | 9.6 ms   | 2.0 ms | under 3 ms |
| `capture()` of 40 moving spheres, ray traced  | 20.3 ms | 15.6 ms  | 1.5 ms | under 3 ms |
| Building the structures for them, on the GPU  | 1.7 ms  | 1.6 ms   | 0.05 ms | -         |

Moving now costs what standing still does. Tracing the rays did not get slower.

- **What a mirrored object does:** the front of a triangle is judged in the coordinates of the mesh, in rays and in raster alike. Mirrored glass stays solid, and the outside of a mirrored model stays outside. In raster this takes swapping two corners of listed triangles. Before, only grids came out right.
- **Different from the plan:** surfaces whose matrix cannot be inverted are not left out. They are placed on the CPU as before, or one pressed flat for good would lose its shadow and its mirror image.
- **Different from the plan:** corners are welded, for the test whether a mesh is closed, by a share of its size instead of by a fixed length. The mesh is now looked at in its own units, which for a glTF file can be anything.

---

## Phase IV. The Long Night

*An hour has 216000 frames. Each of them wants something from you.*

**What:** make timelines of an hour and more work.

**Why:** once the meshes are gone, small things decide. The bookkeeping per frame is not in the budget and never leaves memory.

**How:** measure what is left (A), pack the bookkeeping (B), then add recipes where the measurement calls for them (C).

**Why this way:** measuring first decides how far the work has to go.

### A. Look again

**What:** long recordings, with what is left listed by cause.

**Why:** the next steps depend on what still takes space.

**How:** record `PBRGallery` stretched to 10 minutes and to an hour, and one hour of a 2D scene with 20 moving shapes. List what is left by cause: bookkeeping, uniforms, and buffers which neither recipe nor matrix explains.

**Why this way:** IV.B is certain, but how far to take IV.C depends on this list. Guessing now would be fortune telling, and the prophecy section is full.

### B. Pack the bookkeeping

**What:** node and state data of far frames packed into tables and spilled.

**Why:** the bookkeeping is neither counted toward the budget nor ever leaves memory.

**How:**

1. Count nodes and states toward the budget and show them in the `F12` panel.
2. Turn frames far from the playhead into chunks of 64: plain Rust tables of handles, blob ids, child lists and references to attribute records. Nodes shared between frames appear once.
3. Make the `TimelineNode` objects again when a chunk comes near the playhead, or when something asks for one of its states.
4. Spill the tables like buffers. Attribute records stay in memory as Python objects.

**Why this way:** nodes are Python objects because attributes lead back to the scene, and the garbage collector has to see that. The tables keep this true: attribute records stay visible to it, and everything else is plain numbers.

### C. More recipes, where 4.1 calls for them

**What:** further recipes and better packing.

**Why:** some buffers may be explained by neither recipe nor matrix.

**How:** likely candidates, each with the same check by bytes as in I.B:

1. **Partial shapes** (`ShowCreation`, `Write`): the full shape and two numbers. Needs `pointwise_become_partial` in Rust.
2. **A matrix for 2D shapes, in the timeline only.** The batches of the renderer stay whole.
3. **zstd in place of LZ4** for what goes to disk. Measured on the helmet: 11.9 against 7.3.

**Why this way:** motion which follows no rule at all, such as a simulated cloth, must still be stored in full. Every frame stays exact, so nothing is dropped or thinned out to make room.

**Gate IV:** one hour of `PBRGallery` stays within the budget and plays smoothly in a real window, seeks included. The user watches as much of it as they can bear.

### What came of it

The memory and disk targets are reached (`benchmarks/long_baseline.json`, from `bench_long.py`). All tests are green, and every example scene comes back bit for bit from its chunks (`check_recipes.py`, `check_fast_forward.py --packed`). The user looked at `tests/long_preview.py` in a real window and passed the gate.

Memory on top of the scene, at 60 fps. "All packed" has everything compressed and on disk:

| What                      | Before, 10 min | Now, 10 min | Now, 1 hour | 1 hour, all packed        |
| ------------------------- | -------------- | ----------- | ----------- | ------------------------- |
| `PBRGallery`, stretched   | 182 MB         | 121 MB      | 451 MB      | 150 MB, and 21 MB on disk |
| 20 moving squares         | 612 MB         | 394 MB      | 2.0 GB      | 195 MB, and 409 MB on disk |
| Longest pause             | 97 / 177 ms    | 31 / 47 ms  | 90 / 172 ms | -                         |

A jump to any frame of the hour takes 0.8 to 1.7 ms, and 3.3 ms at worst.

- **What was left (A):** of 17 KB per frame with 20 squares, 7 KB were the buffers. The other 10 KB were nodes, the Python objects of each state and, unexpectedly, the blobs themselves: each takes about 250 bytes beside its content.
- **Different from the plan (B):** so small buffers and recipes go into the tables too, and not only their ids. What stays the same through a chunk keeps its nodes, or a still scene would grow.
- **The attribute records** stay in memory as planned, and are not counted toward the budget.
- **A reload** takes frames over chunk by chunk, and both scenes share the tables. For one play of 40 seconds it needs 4 MB instead of 40.
- **C was not called for.** With everything packed, ordinary example scenes take 0.4 to 3 GB per hour. Only `ImplicitSurfaceExample`, whose mesh changes its shape, takes 15 GB. zstd would help there, but needs a C compiler to build, which nobody has asked for yet.
- **The longest pause** is about as long as one run of Python's garbage collector, which still looks at two objects per frame.
- **Found at the gate:** a scene built faster than it plays froze the window once its last frame was drawn, for as long as playing it would still have taken. This is older than the plan, but only long scenes show it. Held by a test in `tests/test_reload.py`.

---

## Phase V. The Aftermath

*It is quiet now. Someone must update the documentation.*

**What:** documentation and final checks.

**How:**

1. `USAGE/`: transforms and `keeps_transform` for custom surfaces, what `get_points()` promises, and the breaks in `migration-notes.md`.
2. Nested `AGENTS.md` files: recipes in `_engine/`, the matrix in `mobject/` and `phanim-render/`. The note that moving a surface rebuilds its BLAS goes.
3. `STRUCTURE.md` for new files. `BUGS.md`: move what is fixed to `archive/OLD_BUGS.md`.
4. Regenerate the public API fixture.
5. Run all benchmarks again and put the results into this file.

**Why:** an undocumented break is just a bug with a plan.

**Why this way:** the documents and numbers describe what was finally built, so they come last.

**Gate V:** a full run of `tests/tools/check_gpu.py`, and the user's blessing.

### What came of it

All 489 tests pass, none skipped. The public API fixture came out the same as before. Entries `optimization5` of `moving_baseline.json` and `timeline_baseline.json`, and a new `final_rust.json`:

| What                                              | Phase 0          | Now                       | Target       |
| ------------------------------------------------- | ---------------- | ------------------------- | ------------ |
| Recorded, `PBRGallery`                            | 882 MB           | 3 MB                      | under 15 MB  |
| Recorded, `OpeningManimExample`                   | 239 MB           | 59 MB                     | under 60 MB  |
| Recorded, `AnimatingMethods`                      | 136 MB           | 6 MB                      | under 10 MB  |
| Recorded, `SurfaceExample`                        | 306 MB           | 97 MB                     | under 100 MB |
| Animation step of the helmet, straight / arc      | 0.12 / 6.0 ms    | 0.04 / 0.07 ms            | under 0.3 ms |
| `capture()` of the moving helmet, ray traced      | 11.6 ms          | 1.8 ms                    | under 3 ms   |
| `capture()` of 40 moving spheres, ray traced      | 20.3 ms          | 1.3 ms                    | under 3 ms   |
| One hour of `PBRGallery`                          | 520 GB, computed | 451 MB, or 21 MB on disk  | under 1 GB   |

- **Recorded** leaves out bookkeeping, as in the evidence. For the last three scenes it is taken without chunks, since their tables hold bookkeeping as well: `snapshot_mb` says 68, 13 and 99 MB with them. In all, bookkeeping included, chunks take `OpeningManimExample` from 100 to 74 MB and `AnimatingMethods` from 51 to 27 MB. `bench_timeline.py` now reports this sum as `with_bookkeeping_mb`.
- **The price:** the matrices make the ray-traced pass 1 to 3% slower on the GPU, measured against the commit before this plan. PBR and ray tracing are slower than in the `final_rust.json` of 2026-12-24, by 0.3 to 2.5 ms, but the commit before this plan already was.
- **Found on the way:** `run_benchmarks.py` did not accept any of its own options.

---

## After each phase

1. The build and test steps of `AGENTS.md`, goldens included.
2. `tests/tools/check_gpu.py`, and `tests/tools/check_fast_forward.py` after I, II and IV.
3. The benchmarks of 0.A against the baseline.
4. Update the status at the top, and stop at the gate.

## Omens

What may go wrong, and how it would be noticed.

| Risk                                                              | Answer                                                                                                |
| ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| A recipe replays to something else                                | It is compared by bytes when recorded, so it is refused instead. The gate compares all example scenes |
| Checking recipes makes recording slower                           | Measured in 0.A. If it is too much, check in a thread and keep the bytes until then                   |
| Something reads world points in every frame, and the gain is gone | `get_points()` is cached and correct, only slow. `bench_moving.py` shows it                           |
| A matrix which changes splits draw batches                        | Only surfaces have one, and only vector shapes are drawn in merged batches (`renderer/drawing.py`)    |
| Raster and ray tracing disagree on a mirrored object              | The mirrored prism in III.B                                                                             |
| Python, WGSL and Rust disagree on rows and columns                | The test in II.A. It will happen at least once anyway                                                  |
| Styles assume points in world space                               | They still get them, see II.D.`StylesExample` and its goldens hold it                                  |

## Not part of this plan

- Meshes with an index list. The helmet has 14356 distinct vertices of 46356, but once a mesh is stored only once, this saves little.
- Sharing one mesh or BLAS between copies of an object. A natural next step after III.
- Keyframes, bones and morph targets of glTF files (B-97).
- Sending only changed draws to Rust (P-27).
- Mercy.
