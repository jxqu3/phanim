# Plan: faster and better realtime GI

Keeps the voxels of `RASTER_UPGRADE.md`, but changes how they are filled and how lamps light a scene. Also makes the scene pass cheaper, so that `high` runs in real time.

**Status:** waiting for the user to confirm the plan. Nothing is implemented.

| Phase                                              | Size | Status      |
| -------------------------------------------------- | ---- | ----------- |
| I. Benchmarks and lamp prototype: go or no-go      | M    | not started |
| II. Voxels that hold materials                     | L    | not started |
| III. Light directly from the strongest lamps       | L    | not started |
| IV. The screen pass and ambient light              | M    | not started |
| V. A cheaper scene pass                            | M    | not started |
| VI. Documentation and final checks                 | S    | not started |

Work stops at every gate for the user to look at the pictures. This plan takes over the open points of gate IV-C in `RASTER_UPGRADE.md` (budget, lamps, ambient light). Its phase V, reflections, should follow this plan, since it reads the same voxels.

## Problem

`CyberpunkStreet` runs at about 20 fps with GI and 60 without. Measured on 2026-12-28 on the RTX 4060 Laptop, 1080p, `high`, headless, as medians in ms of GPU time:

| Setting                         | Voxels | AO  | Cones | Scene | All sections |
| ------------------------------- | ------ | --- | ----- | ----- | ------------ |
| `high`                          | 24.2   | 1.5 | 7.1   | 11.0  | 44.9         |
| `high`, one bounce              | 4.2    | 1.5 | 6.8   | 10.7  | 24.3         |
| `high`, screen passes at half   | 24.3   | 0.4 | 1.9   | 10.8  | 38.6         |
| `high`, both of these           | 4.4    | 0.4 | 1.9   | 10.6  | 18.2         |
| `medium`                        | 3.1    | 0.3 | 1.6   | 8.6   | 14.6         |
| `high`, `gi=False`              |        | 1.9 |       | 10.8  | 13.8         |

| What is slow or wrong                                       | Cause                                                                                                                                               |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| The second bounce costs 20 ms                               | Every surface is drawn into the voxels again, and every fragment traces 4 cones                                                                     |
| 8 moving objects cost as much as 116                        | One signature covers the whole scene, so anything that moves fills all cubes again                                                                  |
| Cones at full size cost 5 ms more                           | They look no better: errors are 8.0 at half size and 8.4 at full size in `cornell`, 60.7 and 59.9 in `lamps`                                        |
| Lamps are 3 to 7 times too bright                           | See the next table. More voxels do not solve it                                                                                                     |
| The scene pass costs 11 ms, but 1.5 without shadows and AO  | About 6.5 ms are soft shadows and 2.5 are reading the AO. Hidden surfaces are probably shaded too, which is not measured yet                        |
| Things in ambient light seem to float                       | Only short-range AO darkens `ambient_intensity`                                                                                                     |

A glowing sphere above a floor, against the exact result, with voxels 0.066 wide:

| Radius in voxels                        | 0.5        | 0.9        | 1.8        | 3.8        | 6.8        |
| --------------------------------------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| Too bright by                           | 4.3 to 7.0 | 4.2 to 4.6 | 3.7 to 4.3 | 3.1 to 3.4 | 2.9 to 3.1 |
| The same without `VOXEL_WALL_BLOCKS`    | 4.3 to 6.9 | 4.0 to 4.4 | 3.2 to 3.8 | 2.6 to 2.8 | 2.4 to 2.6 |

Cones add up what blocks them, so that thin walls do not leak. A lamp's light goes through the same sum, which counts it more than once. Walls need this rule and lamps must not have it, so the two have to be kept apart.

## Goal

- `CyberpunkStreet` on `high` takes at most 16.7 ms of GPU time at 1080p on the RTX 4060 Laptop, with everything moving.
- `medium` keeps the target of `RASTER_UPGRADE.md`: 60 fps at 1080p on a GTX 1060 / RX 580. `low` keeps 60 fps on the integrated GPU.
- Lamps of any size have the right brightness, without blotches.
- Still no noise, and no dependence on earlier frames. A frame rendered alone equals the same frame of a full render, byte for byte.
- No new call or setting is needed.

Budget for the street on `high`, in ms:

| Shadow maps | Voxels | Prepass, AO | Cones and blurs | Lamps | Scene | Post | All  |
| ----------- | ------ | ----------- | --------------- | ----- | ----- | ---- | ---- |
| 0.6         | 3.0    | 1.8         | 2.0             | 1.5   | 6.5   | 0.3  | 15.7 |

The parts for voxels, lamps and scene are estimates. Each gate replaces them with measurements.

## Decisions

Chosen by the user:

| Topic         | Decision                                                                                                       |
| ------------- | -------------------------------------------------------------------------------------------------------------- |
| Method        | Keep the voxels                                                                                                |
| Direct lamps  | Automatic on `medium` and `high`, with a limit for each. `low` lights from voxels alone                        |
| Target        | `high` at 60 fps in the street on the RTX 4060. `medium` as before                                             |
| Scene pass    | Part of this plan, as its own phase                                                                            |
| Ambient light | Blocked by the cones, like the light of the sky. Closed rooms get none of it                                   |

Defaults proposed here, to be confirmed with the plan:

| Topic                    | Proposal                                                   | Reason                                                                                    |
| ------------------------ | ---------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| Most direct lamps        | 8 on `medium`, 16 on `high`                                | Fits a uniform buffer. All others still light through the voxels                          |
| What counts as a lamp    | PBR surfaces with `emission` and no emissive texture       | The same rule as for ray tracing (`material_emission`). The rest stays in the voxels      |
| Second bounce            | Stays on `high` only                                       | `medium` has older GPUs to serve. Decide again at gate II if it turns out cheap enough    |
| Ambient light with `gi=False` | As today                                              | No cones are traced then                                                                  |

Not chosen:

| Alternative            | Why not                                                                                                                     |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| ReSTIR, path tracing   | Noise and history, and needs ray tracing hardware, which the target GPUs lack                                               |
| Light probes (DDGI)    | Usually need history to be affordable, and leak through thin walls                                                          |
| Radiance cascades      | No noise or history, but replace the cones, which cost 1.9 ms at half size. The slow part is filling the voxels             |
| Screen-space GI        | Was removed in phase IV-C. It misses lamps outside the picture                                                              |
| More or finer voxels   | Lamps stay 3 times too bright even at 7 voxels of radius                                                                    |

## Phase I. Benchmarks and lamp prototype: go or no-go

**What:** measurements to judge this plan by, and a prototype of lamps that are kept apart from walls.

**Why first:** the lamps are the least proven part, and phase II lays out the voxels around them. A no-go changes that layout.

**How:** the benchmarks (A), then the prototype (B).

**Why this way:** the prototype needs only one more volume and a changed cone. It is judged before the large work starts.

### A. Benchmarks

**What:** the street and the exact lamp as repeatable measurements.

**Why:** the nine scenes of `bench_raster_pbr.py` are small. None has shown how much the second bounce costs with a whole city.

**How**

1. Add the street to `bench_raster_pbr.py`: GPU times only, at 0.5 s and 7 s, each frame at a fixed scene time. It needs no path-traced reference.
2. Add the glowing sphere over a floor, for the five radii above and three places within a voxel each. Record the brightness as a share of the exact value, and how much this share varies over the floor.
3. Also record CPU time for each frame of the street. It is about 12 ms headless, which is close to the limit for 60 fps by itself.
4. Write the baseline before anything changes.

**Why this way:** fixed times make runs comparable, since cars move with every frame. The exact value of a sphere is a formula, so this test depends on no other renderer.

### B. Lamps as emitted light

**What:** a second set of voxel levels which holds only the light that surfaces send out by themselves.

**Why:** what blocks a cone and what shines into it follow different rules, see "Problem".

**How**

1. `voxel_store` gets emission apart from the reflected light. For each of the six directions, add `emission * area * max(-dot(normal, direction), 0)`, where the area is that of the fragment on the surface, in units of a voxel's side. Count only the covered samples (`sample_mask`), so that tubes thinner than a pixel have the right area. Keep one color for each voxel and only the amount for each direction, which is 9 words in place of 18.
2. Coarser levels add up the 8 finer voxels and divide by 4, the growth of a voxel's face. Nothing blocks anything here, so no light is lost or counted twice.
3. A cone adds this light at each step, reduced by what it has met before, but without `VOXEL_WALL_BLOCKS`. Large glowing walls must still come out right, so test how the light and the blocking of the same sample are combined.
4. Emitting voxels still block the light behind them, but not their own.
5. Colors of surfaces without PBR count as emission, since they are not lit.

**Why this way:** adding up emitted light over a surface gives its real power at every size of voxel. The levels stay linear, so blurring a lamp spreads its light without changing the amount.

**Watch for:** a cone direction between two axes mixes their values, which is only approximate for slanted surfaces. Judge it with a glowing box and a slanted glowing wall.

**Gate I: go or no-go.** Decided by the user, with pictures and numbers.

- The sphere has 0.8 to 1.25 times the exact light at all five radii.
- Inside a glowing box, the light stays between 0.8 and 1.05 (`test_inside_a_glowing_box_light_comes_from_everywhere`).
- The error of `lamps` on `medium` is below 30 (41.3 today).
- Leaks in `wall` and `turned_wall` are not larger than today.
- **If it fails:** keep emission in the present voxels, and let phase III handle more lamps. Phases II, IV and V do not depend on this.

## Phase II. Voxels that hold materials

**What:** voxels which store what surfaces are made of, and are lit afterwards in a compute pass.

**Why:** the second bounce and the full refill together cost most of the frame.

**How:** split materials from light (A), light the voxels in compute (B), and keep what does not move (C).

**Why this way:** surfaces are then drawn once however often light bounces. What is stored no longer depends on lights or shadows, so it can be kept while they change.

### A. Split materials from light

**What:** albedo, normal and emission for each voxel.

**Why:** a voxel can only be lit later if it knows its material.

**How**

1. `pbr_voxel_lighting` stores albedo in place of a lit color. `voxel_variant` in `shader.rs` keeps running each material's own code, so textures and styles still count.
2. Pack the sums. Two albedo channels share one `u32`, as do the two fragment counts. With 3 words for the normal and the 9 for emission from I.B, that makes 16 words for each voxel (11 today). For 128 voxels a side this is exactly 128 MiB, the default binding limit of WebGPU, so nothing more fits.
3. Extend the cargo test for the range of the sums to the packed values.

**Why this way:** drawing with integer sums stays independent of the order. Two sides are enough, since a voxel already keeps one normal.

### B. Light the voxels in compute

**What:** a compute pass which lights every filled voxel, once for each bounce.

**Why:** one voxel is lit once, where today every fragment of all three views is.

**How**

1. While averaging, append filled voxels to a list, and dispatch over it indirectly.
2. For each voxel and side, read the shadow maps and light it with the three lights, as `pbr_voxel_lighting` does now. Offset the point along the normal by up to a voxel, or voxels shadow themselves.
3. Filter the levels.
4. On `high`, trace 4 cones from each listed side, multiply by the albedo, add the first bounce and filter again. Read from `first_levels` and write to `levels`, as today.
5. Give cones the same spread of directions over neighboring voxels as `voxel_bounce` has.

**Why this way:** only a small share of the voxels is filled, so a list avoids work on empty ones. How small is to be measured in step 1.

**Watch for:** a voxel's center is not on its surface, so shadow edges may move by up to a voxel. If that shows, store a finer place along the normal.

### C. Keep what does not move

**What:** surfaces which stay the same are not drawn into the voxels again.

**Why:** in the street, 8 of 116 objects move. With only those, one bounce takes 1.9 ms instead of 4.2, filters included.

**How**

1. Give each draw its own signature, from what `voxel_signature` already hashes for it, without lights and shadows.
2. Draws which are unchanged since the last frame form the kept part. Copy their sums into a compact list of filled voxels for each cube.
3. In each frame, add the kept list to empty sums, draw the others on top, then average and light everything.
4. When a kept draw changes, or a cube moves by a step, fill the kept part again.
5. Add an option for tests which turns this off.

**Why this way:** integer sums are the same whether surfaces are added in one part or two. So a frame does not depend on which draws were kept, although the choice itself looks at the frame before. Keeping finished colors instead would break this wherever a moving surface shares a voxel with a still one.

**Watch for:** the limit of fragments for each voxel drops whichever come last, which would depend on the parts. Choose the packed ranges so that it is not reached in the benchmark scenes, and count how often it is.

**Gate II**

- Voxels take at most 3.0 ms on `high` and 1.5 on `medium` in the street, and at most 1.0 on `medium` in the nine small scenes.
- `cornell` on `high` has an error of at most 8.4. Leaks are not larger than today.
- A frame with the kept part equals one without it, and one rendered alone, byte for byte.
- When a cube moves by a step, the frame takes at most 3 ms longer.
- At most 450 MiB of voxels on `high` and 320 on `medium` (290 and 200 today). Albedo, lamp levels and larger sums add an estimated 130 MiB on `high`.
- First frame and reload of `helmet` are not slower than today.

## Phase III. Light directly from the strongest lamps

**What:** the strongest lamps light surfaces by formula, with a cone for their shadow.

**Why:** phase I makes their amount of light right, but a few narrow cones still find small lamps unevenly. Lamps also give no highlights today.

**How:** list the lamps (A), light with them on the screen (B), and add highlights (C).

**Why this way:** the prototype in phase IV-B of `RASTER_UPGRADE.md` removed all blotches (`phase4b_direct_lamps.png`), but took 1 to 1.7 ms for three lamps. The cost must not grow with their number.

### A. List the lamps

**What:** up to 8 or 16 lamps for each frame, with a simple shape each.

**Why:** the street has a handful of surfaces which hold hundreds of lamps each.

**How**

1. Move the parts of `emitters.rs` which measure a mesh to a module that does not need ray tracing, and use them for both.
2. Split a mesh into connected pieces, joining vertices at the same place. Keep the result until the mesh changes.
3. Describe each piece as a sphere, a tube or a rectangle with its normal.
4. Rank pieces by power divided by the squared distance to what the camera looks at, with a lower limit on the distance from the frame's height.
5. A lamp near the end of the list fades out by how close it is to the first one left out. The voxels get the rest of its light, so the sum stays the same.
6. Lamps in the list do not shine from the voxels into the screen's cones, but do light the voxels in II.B, so that their light bounces.

**Why this way:** the rank depends on the present frame alone, and fading keeps lamps from popping while the camera moves.

**Watch for:** a lamp's share changes its voxels, so a fading lamp counts as moving in II.C. Pieces of one mesh need their own share, for example from a small table by triangle.

### B. Light on the screen

**What:** the diffuse light of listed lamps, next to that of the cones.

**Why:** it is smooth enough for half size, and gets the same blurs.

**How**

1. For each texel, work out the unblocked light of all listed lamps: exact for spheres, by its edges for rectangles, approximate for tubes.
2. Trace shadow cones to 2 lamps on `medium` and 4 on `high`, as wide as the lamp is seen from there. Each cone ends before the lamp's own voxels.
3. Which lamps a texel traces depends on its place in the 8x8 pattern, in proportion to their light there. Each result counts by its chance to be picked.
4. The three blurs average over the pattern, as they do for the other cones.
5. Try 2 cones in place of 3 for bounced light, since they no longer have to find these lamps.

**Why this way:** the number of shadow cones is fixed, so 16 lamps cost nearly the same as 4. The pattern repeats and is averaged over whole periods, so there is no noise and no history.

**Watch for:** a grid where many lamps are equally strong. Voxels also blur the shadows of thin things, and small ones cast none.

### C. Highlights

**What:** listed lamps shine on glossy surfaces.

**Why:** signs should show on wet asphalt, and this is the part of it that needs no reflections.

**How**

1. In the scene pass, add the specular part of each listed lamp, taking the point of the lamp nearest to the mirrored view direction.
2. Scale it by the share of lamp light that is not blocked, kept as a second channel beside the AO, which already is bound.
3. Compile this code only while lamps are listed.

**Why this way:** it needs no lookup tables and no further texture, and texture slots are scarce. Real reflections of signs come with phase V of `RASTER_UPGRADE.md`, which must then leave out these highlights where it finds the lamp itself.

**Gate III**

- Lamps take at most 1.5 ms on `high` and 0.8 on `medium` in the street, cones not included.
- The error of `lamps` is below 20 on `medium` and on `high`.
- `test_a_small_lamp_lights_a_floor_without_a_pattern` passes with a limit of 0.03 (0.06 today).
- No popping while the camera moves through the street, and frames alone are the same byte for byte.
- A scene without lamps is not slower than after phase II.

## Phase IV. The screen pass and ambient light

**What:** cones at half size on `high`, and ambient light which nearby things block.

**Why:** full size costs 5 ms and shows no gain. Contact shadows are missing since phase IV-C.

**How:** the size (A), then the ambient light (B).

**Why this way:** both are small changes to the same passes, and are only judged once the light in them is right.

### A. Cones at half size

**What:** separate sizes for AO and for bounced light.

**Why:** AO shows fine detail, bounced light does not.

**How**

1. Replace `PBRQuality.full_size` with one value for AO and one for cones.
2. On `high`, take normals and depths for the cones from every second texel of the full prepass.
3. Widen the result to full size once after the blurs, using the full normals and depths, so that the scene pass still reads one size.
4. Compare with everything at half size, which also saves 1.1 ms of AO. Keep the full AO only if the pictures show the difference.

**Why this way:** reading two sizes in the scene pass would add to the 2.5 ms that it already spends on this.

### B. Ambient light

**What:** `ambient_intensity` reaches a place only as far as it is open.

**Why:** a ball on a floor seems to float (`phase4c_ambient.png`).

**How**

1. Multiply the ambient light by the open share that the cones already find, as for the sky.
2. Do the same for see-through surfaces, which trace their own cones.
3. Do not multiply it by AO at the same radius again, or corners darken twice.

**Why this way:** it needs no time. In a trial it brought `helmet` from 10.0 to 8.0.

**Watch for:** closed rooms which are lit by `ambient_intensity` alone turn black. List that in `USAGE/migration-notes.md`.

**Gate IV**

- Cones and blurs take at most 2.0 ms on `high` in the street.
- `cornell` and `lamps` are not worse than after phase III, and `helmet` has an error of at most 8.5.
- No halos or steps at edges in the street at 1080p.

## Phase V. A cheaper scene pass

**What:** the scene pass of the street on `high` in 6.5 ms instead of 11.

**Why:** without this, the budget cannot be met whatever GI costs. Scenes without GI gain as well.

**How:** hidden surfaces (A), then shadows (B).

**Why this way:** if hidden surfaces are the cause, A speeds up shadows, AO and materials alike, and B may not be needed.

### A. Do not shade what is hidden

**What:** a depth pass before the scene pass.

**Why:** a whole district is one mesh whose boxes are drawn in no order, so many may be shaded and then covered. This is a guess until step 1.

**How**

1. Measure it first: count shaded fragments for each pixel in the street and in the nine small scenes. **Without a clear excess, skip the rest of A.**
2. Draw the depth of opaque PBR surfaces at the scene's MSAA, then shade with `LessEqual`.
3. Mark positions as `@invariant` in both shaders, or surfaces flicker against themselves.
4. Use it only for PBR surfaces while a quality is on. Leave out surfaces with a vertex style if their compile time shows in reloads.

**Why this way:** the prepass for AO has no MSAA and may have half the size, so its depth cannot be used.

### B. Read soft shadows for less

**What:** fewer taps where they make no difference.

**Why:** with 32 taps in place of 128, the scene pass of the street takes 7.4 ms instead of 10.6.

**How**

1. Skip lights which face away or add nothing to a pixel before looking at their shadow.
2. Stop after the search where the area is lit or dark throughout, if it does not already.
3. Choose the taps by the width of the shadow in pixels, not only in texels of the map.
4. If the target is still missed, try soft shadows in the screen pass at the size of the AO.

**Why this way:** the steps go from no visible change to some. Fewer taps for all pixels are the last resort, since they showed bands in phase III of `RASTER_UPGRADE.md`.

**Gate V**

- The street takes at most 16.7 ms on `high` in all, at 0.5 s and at 7 s.
- `shadows` keeps its error on the setting without GI (1.35).
- Goldens without PBR are unchanged. Reload times are not longer than before this phase.

## Phase VI. Documentation and final checks

**What:** documentation, tests and final numbers.

**Why:** the usage page still warns of lamps that are up to three times too bright.

**How**

1. Update `USAGE/shadows-and-hdr.md` (levels, lamps, memory, times) and `USAGE/migration-notes.md`.
2. Update `STRUCTURE.md` for new modules, and the voxel notes in `crates/phanim-render/AGENTS.md`. Delete notes which tests cover now.
3. Record goldens which changed on purpose, after looking at each.
4. Measure all levels on the RTX 4060 and `low` on the integrated GPU, and write `raster_pbr_baseline.json`.
5. Measure the frame rate of the street in the preview window. If the CPU is what holds it back, add the cause to `BUGS.md`.

**Why this way:** numbers and documentation describe the finished state, so they come last.

**Gate VI:** all checks in `AGENTS.md` pass, `check_gpu.py` skips nothing on the RTX 4060, `test_voxel_gi.py` passes on the integrated GPU, and all targets under "Goal" are met or the user accepts what is missed. No GTX 1060 is at hand, so its target is only estimated.

## Tests

- **cargo:** range of the packed sums, layout of the voxel and lamp buffers, WGSL validation of every new module, pieces and shapes of lamp meshes, and that lamp shares add up to 1.
- **Python:** the exact sphere at several radii, a kept part against a full fill, a frame alone against the same in a sequence with lamps fading, and ambient light under a ball. Extend the cases in `test_voxel_gi.py` where possible.
- **Goldens:** `BouncedLightGolden` and `PBRQualityGolden` will change. One new golden with several lamps.

## Risks

| Risk                                              | Handling                                                                                            |
| ------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Emitted light in voxels is not exact enough       | Judged at gate I, before the large work                                                             |
| Lighting voxels in compute is slower than hoped   | Trace the second bounce for blocks of 2x2x2 voxels                                                  |
| Lamps of several colors share a voxel               | They mix to one color for all directions, which is acceptable at the size of a voxel                 |
| Packed sums overflow or drop fragments            | Cargo test for the range, a counter in the benchmarks                                               |
| Light flickers when draws join or leave the kept part | Not possible while sums are exact. Held by a test for equal bytes                               |
| Shadow cones to lamps leave a grid                | More of them on `high`, or choose lamps by tile                                                     |
| The first frame gets slower with more shaders     | New modules are only built when used, and measured at each gate                                     |
| 60 fps is missed because of the CPU               | Measured from phase I on, but not solved here                                                       |

## Out of scope

- Reflections and glass, see phases V and VI of `RASTER_UPGRADE.md`. The street will not mirror its signs until then.
- CPU time for each frame.
- GI for ray-traced surfaces.
- Text and other 2D mobjects as lamps, such as the letters on the signs.
