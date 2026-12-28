# Plan: split `render_frame` into stages

Fixes S-26 in `BUGS.md`.

**Status:** done. All four gates have passed.

| Phase | Size | Status |
| --- | --- | --- |
| I. Safety net and module | S | done |
| II. Stages that decide about the render bundle | L | done |
| III. Stages after the bundle | M | done |
| IV. Cleanup and final checks | S | done |

## Results

- The code of phases I to III was moved in one go, not one stage at a time. The checks of their gates ran once, on the result.
- **The dead `moved` check cannot be reached from Python.** A merged run only moves if an earlier one in the same buffer changes its record count, and that makes the bundle stale already. A cargo test in `frame/upload.rs` covers it.
- **The table of changes found a new bug, B-151:** a filled shape that was fixed in frame kept its old bundle, and still wrote depth. It is fixed in `frame/sync.rs`, so this picture is different on purpose.
- **The table was tested as well:** with each reported change left out in turn, the row for it fails. A changed order, changed run lengths and GI on or off have no row that fails alone, since another change is always reported with them.
- **Speed:** old and new builds were measured in turn, six times each. GPU times are the same. Single CPU times vary by up to 10% between runs, so the slowest case (`text_1080p_msaa`) and `shapes_1080p_msaa` were measured again over 1,400 frames per run: 1.45 and 1.47 ms for text, 6.96 and 7.00 ms for shapes (new and old).

## Problem

`Renderer::render_frame` in `crates/phanim-render/src/renderer.rs` is about 1,220 lines long (924 when S-26 was reported). Four flags tell its parts what changed:

| Flag | Set by | Read by |
| --- | --- | --- |
| `DrawState.invalidated` | syncing, settling, eviction, record upload, bind groups | the end of the settling loop only |
| `any_invalidated` | the same places, by hand beside the one above | grouping, and again after the bind groups |
| `regroup` | a changed uniform version | grouping |
| `bundling.stale` | twelve calls of `invalidate()`, some outside the frame | grouping, and the choice of the bundle |

- A part which sets one of them too late is ignored without an error. B-73 and B-74 came from this.
- An error in the middle of a frame loses changes: versions are marked as seen, but the bundle is not yet stale.
- For a merged run, `moved` compares the leader's offset after the loop has already written it, so only a changed record count is noticed.
- Whether a draw is fixed in frame is read from the raw uniforms in three more places, next to `DrawState::is_fixed_in_frame`.

## Goal

- `render_frame` is a short list of stages, in the order they run.
- What a stage changed is its return value. No later stage can miss it, and the compiler warns when it is dropped.
- The same pictures, at the same speed.

Not part of this plan: the Python side, the FFI tuples (S-28), copies of vertex data (P-32), and any change to shaders.

## Decisions

Chosen by the user:

| Topic | Decision |
| --- | --- |
| Layout | New modules in `crates/phanim-render/src/frame/`, one for each stage |
| The dead `moved` check | Fixed: a merged run which moves makes the bundle stale, as a single draw does |
| Delivery | Phase by phase. Work goes on after a gate if its checks pass |

## Design

```rust
/// What a stage changed for the stages after it.
#[must_use]
#[derive(Clone, Copy, Default)]
struct Changes {
    /// Neighbours may merge differently now.
    grouping: bool,
    /// Recorded commands no longer fit.
    commands: bool,
}
```

`render_frame` merges the changes of each stage. `grouping` implies nothing about `commands`: a color which changes in every frame must not throw the bundle away, or animations lose what bundles save.

| Module | Stage | Returns |
| --- | --- | --- |
| `frame/effects.rs` | Order the effects, find the tone curve and whether noise is kept | `EffectPlan` |
| `frame/sync.rs` | Copy inputs into `DrawState`, sort by z, claim uniforms, order triangles | order and `Changes` |
| `frame/textures.rs` | Upload textures and the sky, evict unused ones, make bind groups | `Changes` |
| `frame/group.rs` | Compare neighbours and build the runs | `Changes` |
| `frame/upload.rs` | Claim and write the records of each run, upload the buffers | `Changes` |
| `frame/bundle.rs` | Decide about the bundle, build the batches, record the bundle | batches |
| `frame/ahead.rs` | Prepare shadow maps, the prepass and voxels | what each has to draw |
| `frame/ray_tracing.rs` | Pick surfaces, fill the atlas, update the structures, make the bind group | bind group |
| `frame/record.rs` | Encode every pass and submit | |

- Stages are `impl Renderer` blocks. Separate structs would need most of its fields, so they would only add borrowing problems.
- `bundling.stale` stays, for changes between frames (`new_generation`, `register_material`) and for `rebind_frame`. Only `frame/bundle.rs` clears it.
- `DrawState.invalidated` goes away, since it is only ever read to work out `any_invalidated`.

## Phase I: Safety net and module

**Why:** the refactor must not change a picture, and most of the danger is in frames which follow another one. Goldens draw one frame each, so they cannot see a stale bundle.

### A. Tests

1. Add a test to `tests/test_renderer_rust.py` which draws a scene until its bundle is recorded, changes one thing, and compares the frame with one from a renderer that never bundles. **Why:** every flag exists for this case. **How:** one table of changes: depth test, stroke order, fill group, fill on and off, uniform value, record count, texture, texture filter, z order, GI on and off, sample count, material. Existing tests for B-73 and B-74 move into it if it covers them.
2. Add a case where a merged run moves in its buffer but keeps its record count. **Why:** this is the dead check. **How:** try to reach it from Python first. If an earlier draw always makes the bundle stale as well, say so here and cover it with a cargo test of the offset comparison.
3. Write down the times of `benchmarks/bench_renderer.py`, `bench_moving.py` and `bench_ray_tracing.py`. **Why:** they are what the last phase is compared with.

### B. Module

1. Create `frame/mod.rs` with `Changes`, and move the types only a frame uses (`DrawState`, `BundlingState`, `DrawBatch`, `PassDraw`, `SurfaceDraw`). **Why:** the stages need a place first. **How:** move the code without editing it, so that the diff can be read.

**Gate I:** the new tests pass on the old `render_frame`, apart from the dead check if it can be reached. Cargo tests, clippy and goldens pass.

## Phase II: Stages that decide about the render bundle

**Why:** these hold the flags, so this is where S-26 is fixed. They go one at a time in the order they run, with the rest of the function still in place, so a failed test points at one stage.

### A. Effects and sync

1. Move the effect order into `frame/effects.rs`. **Why:** it depends on nothing else. **How:** as a function without `self`, with a cargo test for the order.
2. Move syncing and settling into `frame/sync.rs`, returning `Changes`. **Why:** it is the source of most flags. **How:** a changed uniform version sets `grouping`. A changed material, depth test, stroke order, fill group, fill, offset or triangle order sets both.

### B. Textures and grouping

1. Move uploads and eviction into `frame/textures.rs`. **Why:** eviction has to be known before grouping. **How:** an evicted texture sets both flags.
2. Move `update_repeats`, `group_draws` and `can_follow` into `frame/group.rs`. **Why:** they are one decision. **How:** the stage takes the merged `Changes` and rebuilds the runs if `grouping` is set or the bundle is stale. Changed run lengths set `commands`.

### C. Records and bind groups

1. Move the records into `frame/upload.rs`, with one path for single and merged runs if it is not slower. **Why:** the two differ only in the padding between members. **How:** keep the leader's old offset and record count before the loop and compare with those, which fixes the dead check.
2. Return a rebind from the claim and the upload, in place of comparing `self.rebinds`. **Why:** it is a fifth flag in the form of a counter.
3. Move the texture bind groups into `frame/textures.rs`. **Why:** they need the final buffers, so they run after the upload.

### D. Bundle

1. Move the choice of the bundle, `build_draw_batches` and `record_bundle` into `frame/bundle.rs`. **Why:** this is the only reader of `commands`.
2. Remove `invalidated`, `any_invalidated` and `regroup`. **Why:** nothing sets them any more.
3. Make the bundle stale if a stage returns an error. **Why:** otherwise the next frame does not know what the failed one had changed. **How:** `render_frame` wraps the stages, and also makes the runs be built again.

**Gate II:** all checks of gate I, now with the dead check fixed. `bench_renderer.py` and `bench_moving.py` are within 3% of phase I.

## Phase III: Stages after the bundle

**Why:** they do not touch the flags, but are more than half of the function. They come second because they are safe to move and do not fix a bug.

### A. Work ahead of the scene

1. Move shadow maps, the prepass and voxels into `frame/ahead.rs`. **Why:** all three list surfaces with `build_surface_draws`. **How:** return the lists in one struct for `frame/record.rs`.
2. Move ray tracing into `frame/ray_tracing.rs`: picking surfaces, atlas entries, sources and the bind group, each as a function. **Why:** it is the longest single part.
3. Use `DrawState::is_fixed_in_frame` in all places. **Why:** one reading of the uniform cannot drift from another.

### B. Recording

1. Move the encoder into `frame/record.rs`, one function for each pass. **Why:** the order of the passes is then readable at a glance. **How:** keep the order and the names of the timer sections, which benchmarks read.

**Gate III:** all checks of gate II, plus `uv run python tests/tools/check_gpu.py`, and `bench_ray_tracing.py` within 3% of phase I.

## Phase IV: Cleanup and final checks

1. Run the full list of checks in `AGENTS.md`, and the shadow tests with `PHANIM_GPU_ADAPTER=amd`. **Why:** the integrated GPU has shown bugs of its own.
2. Update `STRUCTURE.md`, and the note on regrouping in `crates/phanim-render/AGENTS.md`. **Why:** both name what has moved. Delete the note if the test of phase I covers it.
3. Move S-26 to `archive/OLD_BUGS.md`, and correct the files named by P-32 and P-41 in `BUGS.md`. **Why:** they point into the old function.

**Gate IV:** `render_frame` is under 100 lines, no module in `frame/` is over 500, and everything passes.

## Risks

| Risk | Answer |
| --- | --- |
| A stage returns too little, and an old picture stays | The table of changes in phase I |
| A stage returns too much, and animations get slower | `bench_moving.py` at each gate |
| Conflicts with `RASTER_UPGRADE.md`, whose next phases add passes | Do this plan first, or between two of its phases. Not at the same time |
