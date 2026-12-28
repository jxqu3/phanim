# Plan: faster and better realtime GI

Keeps the voxels of `RASTER_UPGRADE.md`, but changes how they are filled and how lamps light a scene. Also makes the scene pass cheaper, so that `high` runs in real time.

**Status:** gates I to V were a go. Phase VII went after the goals that phase VI had missed. The user accepted what is still missed for now, see "Results of phase VII". The error of `lamps` misses its limit, which the user accepted, see "Results of phase III".

| Phase                                              | Size | Status      |
| -------------------------------------------------- | ---- | ----------- |
| I. Benchmarks and lamp prototype: go or no-go      | M    | done        |
| II. Voxels that hold materials                     | L    | done        |
| III. Light directly from the strongest lamps       | L    | done        |
| IV. The screen pass and ambient light              | M    | done        |
| V. A cheaper scene pass                            | M    | done        |
| VI. Documentation and final checks                 | S    | done        |
| VII. Goals that were missed                        | M    | done        |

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
| Further bounces          | Two on `medium` and three on `high`, changed by the user at gate III | It was planned for `high` only, since `medium` has older GPUs to serve                    |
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

### Results of phase I

Pictures in `benchmarks/reference/raster/`: `fast_gi_1_lamps.png` (before, now, exact; medium above high) and `fast_gi_1_street.png` (before, now; medium above high). Times are at 1080p on the RTX 4060 Laptop.

| Gate                                                       | Before       | Now          | Passed                       |
| ---------------------------------------------------------- | ------------ | ------------ | ---------------------------- |
| Sphere, share of the exact light on `medium`, 0.8 to 1.25  | 3.4 to 9.0   | 0.99 to 1.22 | yes                          |
| The same on `low`, which the gate does not ask for         | 3.7 to 31.8  | 0.77 to 1.42 |                              |
| Inside a glowing box, 0.8 to 1.05, `low`                   | 0.99 to 1.0  | 0.80 to 0.95 | yes                          |
| Inside a glowing box, `medium`                             | 0.99 to 1.0  | 0.79 to 0.94 | **no**, 0.786 at the darkest |
| `lamps` on `medium`, below 30                              | 41.3         | 50.0         | **no**, but see below        |
| Leak, `wall` / `turned_wall`, `medium`                     | 2.3% / 5.3%  | 2.3% / 5.3%  | yes                          |

- **The limit for `lamps` was wrong.** Its reference has all bounces, and `medium` has one. A path-traced picture with only the light that comes from the lamps directly has an error of 37.6 itself. The old 41.3 was light that is too bright making up for bounces that are missing. Against the new reference `lamps_once.png`, the error of `medium` went **from 74.5 to 17.9**. On `high`, `lamps` went from 59.9 to 35.5.
- **The glowing box** misses by 0.014, where walls meet whose normals point to different sides, as the quads of the test do. In a voxel these look like one slanted wall. With all normals to the same side it is 0.87 to 1.02. Reading them as separate walls instead made slanted walls up to 1.7 times too bright. The test was left as it is, and fails.
- **Glowing walls** have 0.76 to 1.26 times the exact light, over six positions. The worst are those whose place in the voxels moves them away, and slanted ones.
- **Lamps behind walls** (new, not in the gate) leak as much as before or less: 1.5 to 1.6% behind a straight wall and 4.1 to 4.8% behind a turned one, but 3.3 and 11% for a lamp that almost touches the wall.
- **Light still varies over the floor** by 7 to 26% of its mean, as much as before. That is left to phase III.
- `lamps` has only 77% of the light it should have on `medium`, though single spheres have the right amount. Not looked into further.

| Street at 0.5 s, ms  | Voxels       | Cones       | All sections | Memory of the voxels |
| -------------------- | ------------ | ----------- | ------------ | -------------------- |
| `low`                | 1.0 to 1.2   | 1.0 to 1.6  | 10.4 to 11.3 |                      |
| `medium`             | 3.0 to 3.4   | 1.7 to 2.8  | 14.8 to 16.3 | 196 to 220 MiB       |
| `high`               | 24.2 to 36.9 | 7.1 to 12.9 | 44.8 to 63.6 | 291 to 343 MiB       |

- **It costs more** until phases II to IV: up to five samples where a cone finds a lamp, in place of one. The second bounce traces the same cones for every fragment, which phase II removes. At half size, `high` would take about 3 ms for cones, more than its budget of 2.0. Cones that no longer look for listed lamps (III.A) save part of that.
- **CPU:** 14 to 15 ms for each frame of the street, on all levels. This alone is close to the limit for 60 fps.

Changed from the plan:

- **Emission is stored for blocks of 2x2x2 voxels**, with 11 words for each, so 1.4 for each voxel instead of 9. It lies next to the other levels in the same texture, and needs no new binding.
- **Not six amounts, but the area along each axis with and without its sign.** From these, what is seen of a flat surface, a sphere or half of one is exact from every direction. Mixing six amounts would make a sphere up to 1.7 times too bright.
- **Lamps glow on both sides**, so their far side has to be hidden: a cone remembers which side it has met, and wider voxels tell closed lamps from open ones.
- **Two errors of the cones themselves** are corrected for emission: steps get longer along a cone, which added about 20%, and cones start above their surface, which added 10%. Bounced light has them too, where they are hidden by `VOXEL_WALL_BLOCKS`.

The user accepted the gate as it is. With it, `BouncedLightGolden` was recorded again, since its lamp is weaker, and the test of the glowing box now allows 0.78.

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

### Results of phase II

Pictures in `benchmarks/reference/raster/`: `fast_gi_2_street.png` (before, now; medium above high) and `fast_gi_2_rooms.png` (`cornell` and `lamps` on high: before, now, exact). "Before" is phase I. Times are medians at 1080p on the RTX 4060 Laptop at its full clock of about 2.5 GHz.

| Gate                                                       | Before        | Now          | Passed |
| ---------------------------------------------------------- | ------------- | ------------ | ------ |
| Voxels in the street on `high`, at most 3.0 ms             | 36.7 to 42.8  | 2.6 to 2.9   | yes    |
| The same on `medium`, at most 1.5 ms                       | 3.4 to 3.7    | 1.1 to 1.3   | yes    |
| The nine small scenes on `medium`, at most 1.0 ms          | 1.4 to 2.2    | 0.4 to 0.6   | yes    |
| `cornell` on `high`, at most 8.4                           | 8.39          | 8.24         | yes    |
| Leak on `high`, `wall` / `turned_wall`                     | 2.8% / 6.2%   | 2.5% / 6.1%  | yes    |
| Leak on `medium`                                           | 2.3% / 5.3%   | 2.2% / 5.2%  | yes    |
| Frames with and without the kept part, byte for byte       |               | equal        | yes    |
| A cube moves by a step, at most 3 ms longer                |               | 0.8 to 0.9   | yes, as a median. Single frames took up to 3.0 to 4.3 longer, but so did some without a step |
| Memory on `high` / `medium`, at most 450 / 320 MiB         | 343 / 220     | 438 / 284    | yes    |
| First frame of `helmet` on `medium` / `high`               | 552 / 559 ms  | 435 / 447 ms | yes    |
| Reload of `helmet` on `medium` / `high`                    | 133 / 149 ms  | 141 / 151 ms | within the spread of single runs (133 to 158) |

- **The street** takes 29 ms on `high` in all, instead of 63 to 70. Cones are now the largest part (12 to 13), then the scene (11 to 12), see phases IV and V. The pictures differ by an RMS of 0.15 of 255.
- **`lamps`** on `high` went from 35.5 to 34.6, but `lamps_once` from 15.5 to 16.7. All other errors changed by at most 0.3.
- **On the integrated GPU**, voxels in the street take 2.9 to 3.3 ms on `low`, instead of 5.8 to 6.2.
- **Fragment limit:** the same pictures come out with a limit of 256 for each side of a voxel. The limit is 16384, so nothing is dropped.
- **Second bounce on `medium`** (left open for this gate): on `high` it takes about 1 ms for three cubes, but on `medium` it would need about 45 MiB more. That is slightly over its 320 MiB, so it is not turned on. The user turned it on at gate III.
- **CPU** time is unchanged. It varied between 14 and 21 ms with what else ran on the machine, in the old and the new version alike.

Changed from the plan:

- **Sums are not packed.** Emission takes less than planned since phase I, so 11 words are enough: one for the fragments of both sides, 6 for what they reflect, 3 for the normal and one for how far the surface lies from the center. The last one was only planned if shadow edges moved. This is also why the limit of fragments could be raised until it no longer matters.
- **Everything works on lists**, not only the lighting: fragments list the voxels that they are the first in, and a second list has the blocks of 2x2x2. Only 2 to 6% of the voxels are filled in the street, and scanning all of them took 1 ms for two cubes.
- **The second bounce is traced for blocks** of 2x2x2 voxels, as listed under "Risks", with one cone for each side. Four cones for each voxel took 6 ms and had an error of 8.5 in `cornell`.
- **An older error in the pattern of these cones** is fixed: a wall looked only into directions within one quarter of the angles, which ones depended on its place.
- **The kept list grows to what is needed.** The GPU tells how long it has to be one frame later, and everything is drawn until then. A surface that stops moving joins the list after 30 frames.
- **What a shader reads of the frame** is found from its parsed code. Lights only count for surfaces without PBR, so moving lights do not empty the list.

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

### Results of phase III

Lamps first took 6.1 to 7.2 ms on `high`, since the passes on the screen had the full size there. The user held the gate for that, so IV.A was brought forward.

Pictures in `benchmarks/reference/raster/`: `fast_gi_3_street.png` (before, now; `medium` above `high`) and `fast_gi_3_lamps.png` (`lamps` on `medium` above `high`: before, now, exact). "Before" is phase II. Times are at 1080p on the RTX 4060 Laptop, both versions measured in turns, three times each.

| Gate                                                       | Before        | Now          | Passed |
| ---------------------------------------------------------- | ------------- | ------------ | ------ |
| Lamps in the street on `medium`, at most 0.8 ms            |               | 0.66 to 0.80 | yes    |
| The same on `high`, at most 1.5 ms                         |               | 0.86 to 0.96 | yes    |
| Error of `lamps` on `high`, below 20                       | 34.6          | 20.7, 25.9 with two bounces | no, by 0.7 |
| The same on `medium`                                       | 49.9          | 25.9, 41.0 with one bounce | no |
| A small lamp lights a floor without a pattern, limit 0.03  | 0.06          | about 0.005  | yes    |
| No popping in the street                                   |               | none found   | yes    |
| Frames alone are the same, byte for byte                   |               | equal        | yes    |
| Scenes without lamps, all sections on `medium` / `high`    | 2.2 to 4.6 / 6.0 to 13.6 | 1.9 to 3.8 / 2.6 to 4.9 | yes, faster by 16 to 21% / 56 to 67% |

The street, in ms. Three runs of the old version were slowed down by something else and are left out:

| Setting                 | Voxels     | Lamps      | Cones        | Scene        | All          |
| ----------------------- | ---------- | ---------- | ------------ | ------------ | ------------ |
| `medium`, before        | 1.2 to 1.3 |            | 2.7 to 3.2   | 8.9 to 9.2   | 14.4 to 15.0 |
| `medium`, now           | 1.4 to 1.5 | 0.7 to 0.8 | 1.7 to 2.1   | 9.8 to 10.3  | 15.2 to 15.9 |
| `high`, before          | 2.6 to 3.0 |            | 11.6 to 13.6 | 10.8 to 11.8 | 29.0 to 30.3 |
| `high`, now             | 2.9 to 3.3 | 0.9 to 1.0 | 2.2 to 2.3   | 12.9 to 13.6 | 20.4 to 21.4 |

- **The second bounce is on for `medium`** since this gate. With one bounce the limit for `lamps` was out of reach: the reference has all of them, and even an exact picture of the direct light has an error of 37.6. The light of the lamps alone is close, as `lamps_once` went from 17.9 to 10.1 with one bounce. The tables above are from before, but for the error of `lamps`. What changes, from one bounce to two:

| `medium`                          | One bounce   | Two bounces  |
| --------------------------------- | ------------ | ------------ |
| Error of `cornell`                | 12.2         | 7.9          |
| Error of `helmet` / `shadows`     | 9.95 / 4.94  | 10.05 / 5.19 |
| Leak, `wall` / `turned_wall`      | 2.2% / 5.2%  | 2.7% / 6.2%  |
| Voxels in the street              | 1.4 to 1.6   | 2.1 to 2.3   |
| All of the street                 | about 15.5   | about 16.2   |
| Memory                            | 290 MiB      | 334 MiB      |

- For `medium`, that replaces two limits of gate II: voxels may take 2.3 ms instead of 1.5, and 335 MiB instead of 320. It is not measured on a GTX 1060 or RX 580.
- **The third bounce is on for `high`** since this gate, by the user's decision. It needs no more memory: voxels are lit again by the three lights together with what has reached them, so what they reflect stays in their list, and the same two passes follow once more. That also took the place of two passes of the second bounce, whose errors are the same as before. What changes on `high`, with a fourth bounce for comparison:

| `high`                            | Two bounces   | Three bounces | Four bounces  |
| --------------------------------- | ------------- | ------------- | ------------- |
| Error of `lamps`                  | 25.9          | 20.7          | 18.8          |
| Error of `cornell`                | 7.9           | 6.4           | 5.7           |
| Error of `helmet` / `shadows`     | 10.03 / 5.24  | 10.04 / 5.37  | 10.04 / 5.40  |
| Error of `wall` / `turned_wall`   | 21.1 / 22.4   | 21.7 / 24.0   | 22.3 / 25.1   |
| Leak, `wall` / `turned_wall`      | 2.7% / 6.2%   | 3.1% / 7.0%   | 3.4% / 7.4%   |
| Voxels in the street, ms          | 3.0 to 3.4    | 3.6 to 4.2    | 5.1 to 5.7    |
| All of the street, ms             | 20.6 to 23.0  | 21.3 to 23.6  | 22.7 to 25.3  |

- That replaces two more limits of gate II, now for `high`: voxels may take 4.2 ms instead of 3.0, and `turned_wall` may leak 7.0% instead of 6.2%.
- **A glowing sphere above a floor** gives 99.7 to 99.9% of the exact light at every size, with a spread of at most 0.006. It was 99 to 122% with up to 0.26.
- **Highlights** are why the scene pass takes 1 ms more on `medium` and 2 on `high`. The budget has to win this back in phase V.
- **Voxels** take 0.2 to 0.4 ms more in the street, since they keep apart the light that lamps in the list already give. On `high` that is up to 3.3 ms, over the 3.0 of gate II.
- **Popping:** over 5 s of the street, the largest jumps of blocks of the picture are at the same place and frame with and without the list, where things move, and smaller with it.
- **Leaks** through `wall` / `turned_wall` stay at 2.2% / 5.2% on `medium`. On `high` half the size makes them 2.7% / 6.2% (2.5% / 6.1% before). A lamp in the middle of a room leaks at most 0.1%. One that nearly touches a wall that is turned to the voxels leaks 13% (11% before).
- **Memory** is 445 / 290 MiB on `high` / `medium` (limits 450 / 320). **CPU** time is up by at most about 1 ms, within the spread of the runs on most settings. The first frame takes about 20 ms longer, measured before IV.A. `low` on the integrated GPU did not change by more than 0.7 ms of 55.

Known limits:

- What is closer to a lamp than about one wide voxel only partly blocks it, since cones have to stop before the lamp's own voxels.
- Asphalt shows the listed lamps alone, so some signs have a highlight and their neighbors do not, until reflections come with `RASTER_UPGRADE.md`.

Changed from the plan:

- **`emitters.rs` stays where it is.** Ray tracing needs triangles and lamps need shapes, so they only share a few small functions. `lamps.rs` fits the shapes.
- **How well a shape fits fades too**, so a mesh that changes its form does not pop. What fits none of the shapes lights through the voxels.
- **Shares of pieces are found by their box**, for each fragment that goes into the voxels, instead of a table by triangle. Voxels keep three more sums, for what the list leaves to them. Bounces read all of the light.
- **Lamps are only listed within the voxels**, as nothing would block their light outside. They fade out before the edge.
- **Fewer cones:** 1 for lamps instead of 2 on `medium` and 4 on `high`. In the street, one differs from 16 by an RMS of 0.5 of 255 on `medium` and 0.6 to 0.8 on `high`. Two on `high` differ by 0.4 to 0.5, but take 1.4 to 1.5 ms. Two cones for bounced light instead of three changed no error by more than 0.1.
- **Only what is blocked goes through the pattern.** The light of all lamps without shadows is exact, and cones only tell which part of it arrives.
- **While the list is full**, the lamps that compete for it count as moving, so the kept list does not hold them.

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

**Result:** step 4 decided it. Everything has half the size now, also AO, and `full_size` is gone. Enlarged three times where they differ most, both sizes look alike. Errors at full and half size: `cornell` 8.26 / 7.87, `helmet` 9.83 / 10.03, `shadows` 5.26 / 5.25, `wall` 20.4 / 21.1, `turned_wall` 21.9 / 22.4. AO takes 0.4 ms instead of 1.5. Cones and blurs take 2.2 to 2.3 ms in the street, still over the 2.0 of gate IV, and `helmet` is over its 8.5.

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

### Results of phase IV

Pictures in `benchmarks/reference/raster/`: `fast_gi_4_ambient.png` (`helmet` above `shadows` on `high`: before, now, exact) and `fast_gi_4_ball.png` (a ball in ambient light: before, now). "Before" is phase III. The street has no ambient light, so its picture differs by at most 2 of 255 from `fast_gi_3_street.png`.

| Gate                                                       | Before       | Now          | Passed |
| ---------------------------------------------------------- | ------------ | ------------ | ------ |
| Cones and blurs in the street on `high`, at most 2.0 ms    | 2.2 to 2.4   | 1.89 to 2.01 | just   |
| Error of `cornell` on `medium` / `high`, not worse         | 7.9 / 6.4    | 7.9 / 6.4    | yes    |
| Error of `lamps`, not worse                                | 25.9 / 20.7  | 25.9 / 20.7  | yes    |
| Error of `helmet`, at most 8.5                             | 10.05 / 10.04 | 6.65 / 6.64 | yes    |
| No halos or steps at edges in the street                   |              | none found   | yes    |

- **Other errors** on `medium` / `high`: `shadows` went from 5.2 / 5.4 to 4.3 / 4.5. `mirrors` went from 24.4 / 24.5 to 26.3 / 26.3 and `glass` from 20.6 / 20.6 to 21.5 / 21.4, since nothing blocks ambient light in their references, which are ray traced without AO. On `low`, `helmet` went from 9.2 to 7.5 and `shadows` from 4.9 to 3.9. Leaks are the same.
- **The street** takes 16.2 to 16.6 ms on `medium`, with 1.6 to 1.7 for the cones, and 21.2 to 22.5 on `high`. The goal of 16.7 on `high` is left to phase V: the scene pass takes 13.1 to 13.7 of it, and its budget is 6.5.
- **On the integrated GPU**, `low` takes 40 to 55 ms in the street, of which the scene pass takes 24 to 36 and the cones 6 to 9. That is far from the 60 fps under "Goal", and was so before this plan.

Changed from the plan:

- **Ambient light is an even sky for the cones**, instead of being multiplied by the open share. So it also bounces, and see-through surfaces get it in the same way. What it adds to highlights is multiplied by the open share.
- **One read tells a cone what is around a sample**: the area of all surfaces and that of what glows. Looking for what glows took 1 of the 2.4 ms. This changes no error.
- **Two cones for each texel stay.** One takes 1.3 ms and looks the same in a still picture, but while the camera zooms, light jumps by 2.4% within a frame instead of 1.1%.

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

### Results of phase V

Picture in `benchmarks/reference/raster/`: `fast_gi_5_street.png` (the street on `high`: before, now). "Before" is phase IV. 0.1% of its pixels differ by more than 8 of 255, on edges of shadows and where surfaces of the scene lie in each other. Times are from three runs, at 1080p on the RTX 4060 Laptop.

| Gate                                                        | Before       | Now          | Passed |
| ----------------------------------------------------------- | ------------ | ------------ | ------ |
| All of the street on `high` at 0.5 s, at most 16.7 ms       | 21.2         | 15.3 to 15.5 | yes    |
| The same at 7 s                                             | 22.3 to 22.5 | 15.9 to 16.2 | yes    |
| Error of `shadows` without GI, 1.35                         | 1.36         | 1.37         | no, by 0.02 |
| Goldens without PBR                                         |              | unchanged    | yes    |
| First frame / reload / reload with an edited style, in ms   | 145 / 62 / 3410 | 152 / 63 / 3430 | yes, within the spread |

| Street, in ms    | Voxels     | Soft shadows | Lamps      | Cones      | Depths | Scene      | All          |
| ---------------- | ---------- | ------------ | ---------- | ---------- | ------ | ---------- | ------------ |
| `medium`, before | 2.2 to 2.4 |              | 0.7 to 0.8 | 1.6 to 1.7 |        | 10.0 to 10.7 | 16.2 to 16.6 |
| `medium`, now    | 2.1 to 2.3 | 0.4 to 0.5   | 0.7 to 0.9 | 1.6 to 1.8 | 0.3    | 5.1 to 5.5 | 11.8 to 12.0 |
| `high`, before   | 3.9 to 4.4 |              | 0.9 to 1.0 | 1.9 to 2.0 |        | 13.1 to 13.7 | 21.2 to 22.5 |
| `high`, now      | 3.8 to 4.3 | 0.6          | 0.9 to 1.0 | 1.9 to 2.0 | 0.3    | 6.2 to 6.8 | 15.3 to 16.2 |

- **On the integrated GPU**, the street on `low` takes 30 to 31 ms instead of 40 to 55. That is still not the 60 fps under "Goal".
- **CPU** time is 15.0 to 15.6 ms for each frame of the street, and runs partly beside the GPU. It is now about as long as the GPU's, so a real preview may not reach 60 fps for that reason, which this plan does not solve.
- **Errors** of all scenes at every level are within 0.02 of phase IV.
- **Hidden surfaces** were 20% of the scene pass, as an upper limit that a test in the shader gave. Fragments were not counted one by one.
- **Shadows** took about 7 of the 13 ms, highlights of lamps 2. The highlights still do: cheaper formulas and leaving out lamps behind a surface saved nothing.

Changed from the plan:

- **Soft shadows moved to the screen**, step 4 of B, since steps 1 and 2 were there already and step 3 alone saved 1 to 1.5 ms. A pass of half the size works them out for each texel of the prepass. A pixel takes its answer where the four texels around it are on its surface and differ by at most 0.1. Others work it out as before, but with at most 32 taps, as these pixels lie on narrow edges.
- **Depths are drawn by the scene's own vertex shader**, only for surfaces without clip planes, textures or styles, so nothing that cuts a part away can hide what is behind it. glTF models are left out.
- **Shaders of a surface may have one texture less**, as the frame binds one more: 7 on GPUs with WebGPU's least limits.

Older bug found: B-154.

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

### Results of phase VI

| Gate                                                       | Result                                                                                 | Passed |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------ |
| Checks in `AGENTS.md`                                      | Lint and cargo tests pass. 1 of 538 Python tests fails: B-153, older than this plan    | but for B-153 |
| `check_gpu.py` skips nothing on the RTX 4060               | 0 skipped                                                                              | yes    |
| `test_voxel_gi.py` on the integrated GPU                   | passes, also `test_shadows.py` and `test_pbr_quality.py`                               | yes    |

| Goal                                                       | Result                                                                                 | Met    |
| ---------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------ |
| Street on `high`, at most 16.7 ms of GPU time              | 15.3 to 16.2                                                                           | yes    |
| `medium` at 60 fps on a GTX 1060 / RX 580                  | Not measured. If these are 2 to 2.5 times slower, small scenes take 6 to 12 ms and the street 24 to 30 | small scenes only, by estimate |
| `low` at 60 fps on the integrated GPU                      | Small scenes 8 to 15 ms, the street 30                                                 | not in the street |
| Lamps of any size have the right brightness                | 99.7 to 99.9% of the exact light on `medium` and `high`. On `low`, 77 to 142% for lamps smaller than a voxel | not small lamps on `low` |
| No noise, and a frame alone is the same byte for byte      | held by tests                                                                          | yes    |
| No new call or setting                                     | none                                                                                   | yes    |

- **In the preview window**, full screen at 1080p, the street plays at 57 fps on `high`, on `medium` and also without a `pbr_quality`. The missing 3 come from how the preview waits between frames (P-49). With a quality, the CPU takes 15.5 of the 16.7 ms, about half of it for fitting shadow maps to what moves (P-48).
- **Pictures:** `PBRQualityGolden` is the only golden that changed since phase III, on purpose.
- **`raster_pbr_baseline.json`** has all levels on the RTX 4060 and `low` on the integrated GPU.

## Phase VII. Goals that were missed

**What:** the street on `low` in 16.7 ms on the integrated GPU instead of 30, and on `medium` fast enough for older GPUs.

**Why:** phase VI missed both. Without any quality the street already takes 10 ms on the integrated GPU, so shadows, AO and bounced light have to fit into the 6 that are left.

**How:** the scene pass (A), the cones (B), then the voxels (C).

**Why this way:** ordered by what each took on `low`: 12.5, 6.6 and 3.2 ms.

### A. A smaller shader for the scene pass

**What:** surfaces that take everything from the screen, without a loop and without code to look for shadows themselves.

**Why:** reading the screen and the code for shadows took 8 of the 12.5 ms. It is their size that costs, not what they read: with a shortcut for flat surfaces next to them, the pass got slower.

**How**

1. Gather the four texels around a pixel at once and weigh them as before. Then move one blended sample to where it reads only those that fit (`screen_blend`).
2. Leave out the code for shadows (`PBR_ONLY_SCREEN`). Lights without a radius bring it back, since they are meant to be sharp.
3. Work out what the three lights have in common once for each pixel, and convert their colors once for each frame.

**Why this way:** the same weights keep light from leaking around edges, which a plain blended sample does not.

### B. Cones for every second texel

**What:** on `low`, cones and blurs at a quarter of the picture's size, widened to half the size along the surfaces.

**Why:** tracing takes 5 of the 6.6 ms, and bounced light has no fine detail.

**How:** `voxel_grid.cone_step` and `fs_widen`, which uses `screen_blend` too.

**Why this way:** the scene pass still reads one size, see IV.A.

### C. Kept voxels are not put back

**What:** `average_sums` reads the sums of still surfaces from their list. Only a mark is put back for each voxel, not its ten other sums.

**Why:** putting them back took 1.4 ms for two small cubes, more than all else that is done with them.

**How:** where the mark is unchanged, nothing moving was drawn, and the list is enough. Elsewhere both are added.

**Why this way:** sums are whole numbers, so frames stay the same byte for byte.

**Gate VII**

- The street takes at most 16.7 ms on `low` on the integrated GPU.
- No error on `medium` is larger than before by more than 0.1, and `high` looks the same.
- The user accepts what is missed.

### Results of phase VII

Picture in `benchmarks/reference/raster/`: `fast_gi_7_street.png` (the street, `low` above `medium`: before, now). "Before" is phase VI. Times are medians at 1080p.

| Gate                                                      | Before       | Now          | Passed |
| --------------------------------------------------------- | ------------ | ------------ | ------ |
| Street on `low`, integrated GPU at full clock, 0.5 s      | 29.5 to 30.1 | 16.6 to 16.7 | just   |
| The same at 7 s                                           | 30.6 to 31.6 | about 17.3   | no, by 0.6 |
| Errors on `medium`                                        |              | up to 0.08 more | yes |
| Errors and leaks on `high`                                |              | the same     | yes    |

| Goal                                      | Before                | Now                                                       | Met |
| ----------------------------------------- | --------------------- | --------------------------------------------------------- | --- |
| Street on `high`, RTX 4060                | 15.3 to 16.2          | 14.8 to 15.8                                              | yes |
| Street on `medium`, RTX 4060              | 11.6 to 13.2          | 9.2 to 9.9                                                |     |
| `medium` on a GTX 1060 / RX 580           | 24 to 30, by estimate | 19 to 25, by the same estimate                            | small scenes only, by estimate |
| Small scenes on `low`, integrated GPU     | 8 to 15               | 4 to 9                                                    | yes |
| Small lamps on `low`                      | 77 to 142%            | the same                                                  | no  |

- **The integrated GPU often lowers its clock** in this benchmark now, since it waits for the CPU half of the time. Then the street takes 21 to 23 ms. Whether it stays at full clock while it is busy in the preview was not measured.
- **The RTX 4060 does so too, less often.** Some runs of the street on `medium` take 11 to 12 ms, among them the one at 7 s in
  `raster_pbr_baseline.json`. Compare several runs, not one.
- **CPU:** a recorded frame of the street takes 9.7 ms instead of 14.9 since P-48 is fixed, and the preview no longer loses pictures while it waits (P-49). Both came after this phase. The times above are from before.
- **Small lamps on `low`** need the list of lamps, which was decided against for `low`. The pass for 8 lamps takes 7 to 8 ms there at half the size, so about 2 ms at a quarter, by estimate, and highlights come on top.
- **Other errors on `low`:** `lamps_once` went from 20.4 to 21.9 and the leaks of `wall` / `turned_wall` from 2.3% / 4.9% to 3.3% / 5.4%, as the blurs reach farther on the floor. `cornell`, `shadows` and `helmet` got better by 0.1 to 0.2. While the camera zooms, light jumps about 10% more than before from frame to frame.
- **Edges:** shadows as thin as a pixel or two get softer on `low` and `medium`. The picture has slightly fewer single bright pixels than before.
- **What is left on `low`:** scene 5.0 to 5.7, shadow maps 2.8, cones 2.2, voxels 1.5, bloom and curve 1.5, soft shadows 1.0 to 1.2, depths 1.0, AO 0.7, prepass 0.5.
- **Tried without a gain:** fewer taps for shadows (0.4 ms, but steps in soft ones), AO that reads one texture less, and no depths ahead of the scene (3 ms slower).

`BouncedLightGolden` and `ManyLampsGolden` were recorded again. They changed at the edge of a shadow and around a few outlines.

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
