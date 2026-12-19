# Plan: Rewrite the Phanim engine in Rust

Status: **approved; phase 0 complete; phase 1 complete; phase 2
complete; phase 3 complete; phase 4 complete; phase 5 complete; phase 6
complete.**

Phase 0-6 have been completed. This means the engine is officially rust now. Phase 7 is just to implement what is now possible or facilitated thanks to the rewrite.
Stay tuned ;)

### Phase 7 — Roadmap follow-ups enabled by this rewrite (separate plans)

Do not implement as part of parity unless the user asks. The architecture from
phases 0-6 must make these straightforward:

- **Deterministic physics layer**: new `crates/phanim-physics` +
  `phanimlib/physics/`; semi-implicit Euler at fixed 1/240 s inside an
  accumulator decoupled from render `dt`; bodies, gravity, springs (coiled
  mobject geometry from Rust), plane/sphere collisions; expression-compiled
  force functions or Python callbacks; deterministic seeds and snapshot/replay
  integrated with the Rust timeline store (phase 4) so seeking is deterministic
  across preview and `-w` renders.
- **GPU-accelerated mobjects / FieldLines**: lower the `phanim-expr` IR to
  WGSL compute shaders or add GPU path-line tracing; keep CPU path as fallback.
  This is why the expression IR is simple and side-effect-free.
- **Physics-based lighting / PBR**: extend the renderer's generic material
  system with new WGSL shaders/layouts; glTF model import uses core geometry
  and material descriptors.
- **Better interactivity API**: built on the Rust window event host;
- **Optics / chemistry / astronomy mobjects**: geometry built with core
  kernels, shaders through the existing material system.

---

## 8. Testing, parity and benchmarking summary

- **Unit tests**: existing `tests/` suite must keep passing with the Rust
  backend default. New CPU tests: core math, expression compiler, field lines
  differential, implicit surface differential, import differential (Typst,
  LaTeX, SVG), snapshot differential, public API fixture, event mapping.
- **Rust tests**: `cargo test --workspace` for core/expr/render logic without
  Python; `naga` shader validation tests; panic/error mapping tests.
- **GPU golden tests**: skipped when no GPU/optional toolchain; compare frame
  mean/max difference and bad-pixel fraction against PNG goldens generated
  before each phase flips; per-feature scene list from phase 0.
- **Differential tests while migrating**: run both `PHANIM_ENGINE=python` and
  `PHANIM_ENGINE=rust` on random inputs/scenes and compare with documented
  tolerances (floating math ~1e-9; rendered images via golden metrics).
- **Benchmarks**: `benchmarks/` scripts print JSON; keep
  `benchmarks/baseline_python.json` and update after each phase. Required
  command for manual checks:
  `uv run python -m unittest discover -s tests`
  plus `PHANIM_ENGINE=rust uv run python -m unittest discover -s tests`
  during migration.
- **Manual checks** (do not run window scripts in automated chat tests):
  `tests/preview_window.py`, `tests/render_compare.py`, `tests/readback.py`,
  `tests/bounding_box.py`, `tests/surface_order.py`, `test.py` showcase scenes.
- Never modify/delete `test.py`, `test.wav`, `skybox.png` (untracked local
  scene assets per AGENTS.md).

Performance targets checklist:

| Area | Baseline | Target |
| --- | --- | --- |
| FieldLines fast (dipole) | ~21 ms | 1-3 ms |
| FieldLines accurate (dipole) | ~89 ms | 5-10 ms |
| Moving dipole preview | far below realtime | >= 30 fps end-to-end |
| ImplicitSurface (compiled expr) | current Python marching cubes | >= 5x extraction/rebuild |
| Typst/LaTeX/SVG import | Python compile + XML/SVG parsing | compiled in Rust, cached re-import near zero, realtime glyph-heavy scenes |
| Renderer per-frame Python work | resolve/group/upload in Python | major reduction, P-03/P-04/P-06 fixed |
| Timeline snapshot record/seek | full Python copies every frame | large CPU and memory reduction; exact seek parity |
| FieldLines/Physics determinism | deterministic | bit-identical across preview/headless/final renders for same seed/input |

---

## 9. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| FFI/copy overhead cancels Rust gains | Zero-copy buffer protocol, batch calls, version-based uploads, measure crossing cost in benchmarks every phase; avoid per-point Python callbacks via expression compiler + batched fallback |
| Expression compiler misses real user code | Keep transparent fallback to Python callback; test with example scenes including closure/`ValueTracker` and loop-heavy functions; optionally let users pass precompiled functions later if needed |
| wgpu-py vs wgpu-rs rendering differences | Same WGSL sources/passes/states; generic material descriptors; golden-image gate per phase; keep old backend behind flag until matched; `naga` validation tests |
| Custom mobjects/styles break | Dtype/shader descriptors are data-driven, not hardcoded; explicit tests for custom dtype/shader and `ShaderStyle` snippets; grow `data_dtype`/`uniform_dtype` support generically |
| Typst/LaTeX/SVG import differs from Python | Differential curve/tree/style tests against the old path; pin Typst crate version and fonts; keep simplified-SVG fallback tests; missing LaTeX/dvisvgm skips cleanly as today |
| Window event-loop/platform issues (winit vs manual GLFW pump, DPI, hot reload) | Keep manual pump facade and old window fallback until manual checklist passes; factor pure event/geometry logic for tests; Windows first (dev machine), then CI/Linux/macOS checks |
| Timeline restore misses Python-only state | Generic Python attribute hook for custom state; differential tests with subclasses/updaters/effects; keep `SceneState` semantics and reference tests |
| Build complexity / Rust toolchain friction | Binary wheels for all supported platforms/Python versions; document Rust only for source installs; keep pure-python fallback during migration; simple `uv sync` workflow via maturin |
| GIL deadlocks / panics crossing FFI | Single bridge crate, strict lock-before-callback rules, `allow_threads` only around pure Rust, `catch_unwind` at every entry, tests for error paths |
| Performance regressions in unprofiled areas | Record baseline benchmarks before changes; phase gates compare numbers; keep old path toggle until gate passes |
| Scope creep into roadmap features | Parity gate excludes physics/PBR/GPU/optics; phase 7 lists them separately; do not add new visual features during rewrite |

---

## 10. Decisions to confirm with the user

Recommended defaults are marked. Confirm or change before implementation
starts:

1. **Wheel strategy**: per-interpreter wheels for CPython 3.12-3.14 on
   Windows/Linux/macOS (recommended) vs trying abi3. Source installs require
   Rust stable; binary wheels do not.
2. **Window rewrite scope**: include phase 5 (Rust winit window/present/input
   host) in this rewrite (recommended; keeps the whole engine in Rust,
   eliminates glfw/rendercanvas), or defer it until after renderer/timeline.
3. **Old Python engine after completion**: remove fallback code in phase 6
   (recommended; tests keep golden/differential fixtures), or keep a
   `PHANIM_ENGINE=python` escape hatch.
4. **Timeline storage**: keep exact per-frame snapshots with shared/deduped
   buffers (recommended; no visible behaviour change), rather than reducing
   recorded frames or interpolating on seek.
5. **Physics roadmap implementation**: keep as a separate plan after parity
   (recommended), with phase 2/4 work only exposing the hooks it needs.

---

## 11. Execution rules for whoever implements this

- Start only after user approval of this plan; implement phase by phase, one
  gate at a time. Do not start phase N+1 by default while phase N's gate is
  unmet.
- Do not commit/tag/push/publish unless the user asks. When updating
  `pyproject.toml`, update `uv.lock` too once commits/changes are requested.
- Keep changes beside the closest existing feature and preserve naming/style.
- After each phase: update docs as required by AGENTS.md, run the tests and
  benchmarks for that gate, and report results and any user-visible changes.
- If implementation reveals a needed breaking change, stop and ask; add it to
  an explicit breaking-changes list with migration notes.

# Plan: Finally Achieve realtime FieldLines

Status: **approved (Phase C batched single-`VMobject` default); Phases A, B and C complete; Phase D partial (P-10, P-11 and P-14 caching done; shared preview instance evaluation deferred); Phase E optional.**

## Current status (2026-12-19)

- **Phase A: complete.** `refresh_compiled` / `refresh_callback` and their batched variants fuse field scaling, tracing, bidirectional merge, smoothing, decimation, coloring, arrow sampling and `MobjectStore` writes into one FFI call. Python still sets the lazy `refresh_unit_normal` flag; actual normal refresh remains in the existing lazy path. Gate: full suite passes and `refresh_fast_ms = 0.75 ms` (`< 3.0 ms`).
- **Phase B: complete.** Compiled fields parallelize independent trajectories with `rayon`; tracing reuses `TraceWorkspace` buffers and output buffers; the compiled expression evaluator uses flat bytecode with reusable scratch and specialized vector operations (including constant-cube and fast normal-range hypot); compiled bidirectional tracing runs in one Rust call. Parallel output against sequential tracing is asserted bit-identical by a Rust test. Gate: `trace_fast_ms = 0.52 ms` (`< 0.6 ms`), `trace_accurate_ms = 1.04 ms` (`< 2.0 ms`), and `cargo test --workspace` + `tests/test_field_lines.py` pass.
- **Phase C: complete.** `batched=True` is the default: all traced curves live in one `VMobject` using null-curve subpath separators, and all arrowheads live in one `VMobject`. `batched=False` keeps the former per-slot mobjects. `lines`, `arrows`, arrow spacing, taper widths and magnitude colors behave as before. Gate: full suite (177 tests) passes including golden renders and public API fixture; a new test asserts `FieldLines` has at most two active drawing mobjects/DrawInputs.
- **Phase D: partial.** P-10 (`can_follow`/leader indexed lookups) and P-11 (`matching_claims` only when regrouping/created draw, per-buffer generation in texture signature) are fixed. P-14's small fixes (cached readback staging buffer and cached presenter frame `BindGroup`) are done. Evaluating a shared `wgpu::Instance`/surface between `phanim-render` and `phanim-window` was deferred to avoid a larger present-path redesign; the end-to-end moving-dipole preview 60 fps gate has **not** been measured.

Updated `field_lines` benchmark results are in `benchmarks/final_rust.json` and the `USAGE.md` table:

| Metric | Before | After |
| --- | ---: | ---: |
| `trace_fast_ms` | 2.29 | 0.52 |
| `build_fast_ms` | 50.20 | 4.06 |
| `refresh_fast_ms` | 7.87 | 0.75 |
| `trace_accurate_ms` | 8.58 | 1.04 |
| `build_accurate_ms` | 57.08 | 4.79 |
| `refresh_accurate_ms` | 15.65 | 1.31 |

## Diagnosis: why Rust `FieldLines` is not yet 60 fps

Measured numbers in `benchmarks/final_rust.json` (54-seed dipole) show that **tracing is not the main bottleneck**:

| Metric | Fast (`54` seeds) | Accurate (`54` seeds) |
| --- | --- | --- |
| `trace_*_ms` (Rust RK4) | `2.29 ms` | `8.58 ms` |
| `refresh_*_ms` (full `FieldLines.refresh()`) | `7.87 ms` | `15.65 ms` |
| `build_*_ms` (initial construction) | `50.20 ms` | `57.08 ms` |

`refresh_fast` spends **~5.6 ms outside tracing**, and a live moving-dipole preview misses 60 fps (`16.67 ms` total frame budget) for four compounding reasons:

1. **Python↔Rust marshaling & intermediate allocations (`~5.6 ms`):** `FieldLines.refresh()` makes separate FFI calls for `_update_field_scale()`, `trace_compiled()` (which allocates `2 * N` = 108 `PyArray1` objects, converts them in Python, `np.vstack`s/`np.concatenate`s them, then concatenates them *again* in `_update_rust()`), `field_lines_update()`, and then runs a 54-iteration Python `refresh_unit_normal()` loop.
2. **Single-threaded CPU tracing (`2.29 ms` fast / `8.58 ms` accurate):** `trace_field_lines` in `crates/phanim-core/src/field_lines.rs` steps all trajectories sequentially on 1 thread, allocating staging `Vec`s per step.
3. **200–350 separate `VMobject`s per `FieldLines`:** 54 line slots + ~150–300 pooled `Arrow` `VMobject`s each have their own `MobjectStore` buffer, `DrawInput`, `SharedBuffer` claim, `can_follow` O(N²) check (`P-10`), and `SceneState` timeline snapshot.
4. **Preview readback stall (`P-14`):** Every preview frame blocks on `read_output_rgba` (`device.poll(wait_indefinitely)`) and re-uploads RGBA bytes to a second `wgpu::Device` in `phanim-window`.

**Answer on algorithm vs. GPU:** We do **not** need a full algorithm redesign or GPU compute to hit 60+ fps for typical scenes (50–300 lines). Fusing the Python↔Rust boundary, parallelizing CPU RK4 with `rayon`, and collapsing the 200–350 `VMobject`s into batched geometry will put `FieldLines` well under `3–4 ms` total while keeping 100% support for Python callbacks and deterministic timeline snapshots. GPU compute (`phanim-expr` → WGSL) is only needed later if scaling to **thousands** of lines simultaneously.

---

## Step-by-step plan

### Phase A — Fused single-call Rust `refresh` (zero intermediate NumPy marshaling)
- **Goal:** Cut `refresh_fast` from `7.87 ms` to `< 3 ms` with no visual or API change.
- **Work:**
  1. Add `FieldLinesState::refresh_compiled(...)` (and `refresh_callback(...)` fallback) in `crates/phanim-python/src/field_lines.rs` that executes `_update_field_scale` + `trace_field_lines` + bidirectional merge + decimation/smoothing/coloring + arrow sampling + `MobjectStore` writes in **one FFI call** without building intermediate `PyArray1`s or concatenating in Python.
  2. Update `unit_normal` directly in Rust during `field_lines_update` / `refresh_compiled` so Python does not loop over `slot.refresh_unit_normal()`.
  3. Keep `line_paths()` using the existing `trace_rows_rust` path for callers that explicitly request path arrays.
- **Gate:** `tests/test_field_lines.py` passes; `benchmarks/run_benchmarks.py` shows `refresh_fast_ms < 3.0`.

### Phase B — Multi-threaded CPU tracing & scratch-buffer reuse (note from jxqu3: this is what I meant with "the rewrite will allow for new improvements after the fact")
- **Goal:** Cut `trace_fast` from `2.29 ms` to `< 0.6 ms` and `trace_accurate` from `8.58 ms` to `< 2.0 ms`.
- **Work:**
  1. Add `rayon` to `phanim-core` (`unsafe_code = "forbid"` compatible) and parallelize independent seed trajectories in `trace_field_lines` when the evaluator is `Sync` (compiled `phanim-expr` programs). Keep the sequential path for Python callbacks.
  2. Reuse per-worker scratch buffers across RK4 stages instead of allocating new `Vec`s in `rk4_body` / `field_at_points` on every step.
  3. Pre-allocate / reuse `MobjectStore` buffer writes in `field_lines_update` where sizes are unchanged.
- **Gate:** `cargo test --workspace` and `tests/test_field_lines.py` pass; deterministic output bit-identical to single-threaded trace; `trace_fast_ms < 0.6`, `trace_accurate_ms < 2.0`.

### Phase C — Batch lines and arrows into 1–2 GPU draws
- **Goal:** Eliminate the 200–350 separate `VMobject` / `DrawInput` / `SceneState` overhead per frame.
- **Work:**
  1. Pack all traced field lines into a single batched `VMobject` (using null-curve subpath separators, which `stroke.wgsl` already supports) — or a dedicated batched stroke buffer — instead of 54+ separate `VMobject` slots.
  2. Pack all arrowheads into a single batched `VMobject` (or instanced arrow draw) instead of 150–300 separate `Arrow` `VMobject`s, eliminating per-arrow `uniforms.note_change()` and `DrawInput`s.
  3. Preserve `self.lines` / `self.arrows` public attributes and `taper_stroke_width` / `color_by_magnitude` / `arrow_spacing` behavior.
- **Gate:** `tests/test_field_lines.py` and `tests/test_golden_renders.py` pass; `FieldLines` emits `<= 2` `DrawInput`s per frame.

### Phase D — End-to-end 60+ fps frame pipeline fixes
- **Goal:** Remove the remaining renderer and preview-window stalls so end-to-end moving-dipole preview sustains `>= 60 fps` (`<= 16.6 ms`/frame).
- **Work:**
  1. Fix `P-10` in `crates/phanim-render/src/renderer.rs` (`can_follow` and run-leader O(N²) `frame.draws.iter().find(...)` scans).
  2. Fix `P-11` (`matching_claims()` only on `regroup`, per-buffer rebind generation).
  3. Address `P-14` in `readback.rs` / `presenter.rs` (reuse staging buffer + cached `BindGroup`, and evaluate shared `wgpu::Instance`/surface presentation to avoid blocking `device.poll(wait_indefinitely)` + CPU roundtrip in preview).
- **Gate:** End-to-end moving-dipole preview benchmark sustains `>= 60 fps` (`<= 16.6 ms` frame time).

### Phase E (Optional / Future) — GPU Compute `FieldLines` (`phanim-expr` → WGSL)
- **When to do this:** Only if targeting **1,000–5,000+ simultaneous field lines** (e.g. dense 3D vector fields) after Phases A–D are complete.
- **Design:** Lower `phanim-expr` IR to a WGSL compute shader that runs RK4 integration on GPU directly into a storage buffer read by `stroke.wgsl`, avoiding all GPU↔CPU transfers for compiled fields while keeping Phases A–C as the fallback for Python callbacks and exact timeline snapshots.

---

## Questions to confirm before starting
1. Resolved: batched single-`VMobject` mode is the default (`batched=True`); `batched=False` keeps the old individual-slot layout inside the same `lines` / `arrows` `VGroup`s.
2. Resolved: implementation ran Phase A through Phase D, with Phase D's shared preview-instance part left as a follow-up.

---

# Plan: Move the preview HUD into the Rust engine (egui)

Status: **complete.** The Python HUD mobjects are removed and the egui
`InteractiveOverlay` is in `phanim-window`. Gates: `cargo test --workspace`,
`cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --check`
and the Python suite pass (the golden-render background-color mismatches are
pre-existing and unrelated).

This fixes `BUGS.md` P-07 by deleting the Python HUD mobjects instead of
optimizing them. The transport bar, FPS counter and debug panel become an
`InteractiveOverlay` drawn by egui inside `phanim-window`.

## Design

- New module tree `crates/phanim-window/src/overlay/`:
  - `mod.rs`: `InteractiveOverlay`, `OverlayState`, `OverlayAction`, egui input
    plumbing and the FPS window.
  - `ui.rs`: the transport bar, FPS counter and debug panel widgets.
  - `renderer.rs`: a small egui mesh renderer (font atlas, vertex/index
    buffers, scissor rectangles) on the same wgpu device as the present pass.
- Python pushes `OverlayState` (visible, playing, current/total time, progress,
  segment and slide marks, frame index/count, scene title) to the window. Rust
  returns `OverlayAction`s (toggle play, rewind, seek, seek release) as window
  events, so the timeline keeps owning playback.
- Pointer events are consumed by egui while the HUD wants them, so the scene no
  longer receives HUD clicks.
- `F11` toggles the FPS counter and `F12` the debug panel, handled in the window
  host. `Tab` still toggles the transport bar through the timeline.
- `TimelineOverlay` and the `_preview_fps_overlay` mobjects are removed from
  `timeline.py` / `scene.py`; their tests become overlay-state and
  overlay-action tests.

## Steps

1. Add `egui` and `egui-winit` to `phanim-window` and implement the overlay
   module.
2. Wire the host commands/events and the presenter (draw the overlay after the
   frame in the present pass).
3. Expose the state/actions through `phanim-python` and `phanimlib/window.py`.
4. Replace the Python HUD in `timeline.py` / `scene.py`; update tests.
5. Run `cargo fmt`, `cargo clippy`, `cargo test` and the Python suite.
6. Update `STRUCTURE.md`, `USAGE.md`, `AGENTS.md` and the `BUGS.md` entry.
