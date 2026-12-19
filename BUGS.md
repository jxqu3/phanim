# Code review: bugs, bottlenecks and structure

A pass over the fork's own code: the wgpu renderer (`phanimlib/renderer/`), the new
shaders, shader styles, fractals, Typst, video, the preview timeline and the window.
Upstream ManimGL code was only read where the fork changes it.

The correctness bugs small enough to be a few lines are fixed, and are no longer listed.
Each entry which is left says what is wrong, what the fix looks like, roughly how big
it is (S = a few lines, M = a function or a file, L = a design change), and its
severity (0–10, where 0 = resolved/stale or trivial, 10 = critical).

Effort is not the same as importance: the first section has the bugs that produce wrong
output or crash, the second the ones that cost time.

---

## 1. Correctness bugs

None open.

---

## 2. Performance bottlenecks

### P-01 — Colored pencil hatching is a Python loop of point-in-path tests
**File:** `phanimlib/mobject/style.py`, `ColoredPencilStyle._make_hatches`
**Problem:** for every hatch line it samples the span at `min(spacing * 0.45, 0.025)`
units and calls `SkiaPath.contains` for each sample from a Python generator. For a shape a
few units wide that is thousands of calls per path, and a text object has tens of paths,
so applying the theme to text can take seconds. It is also the slowest part of
`StyleShowcase`.
**Fix:** build one coarse coverage mask with a few vectorized scanlines, or compute the
inside intervals with the Bezier curves directly, instead of one Python call per sample.
Also raise the sample step to about `spacing * 0.5` (the noise hides the coarseness).
**Size:** M. | **Severity:** 6/10.

### P-02 — Every frame is compared against a full copy of the previous frame
**File:** `phanimlib/scene/scene.py`, `SceneState.__init__` with
`Mobject.looks_identical`; `phanimlib/scene/timeline.py`, `record_frame`
**Problem:** each recorded frame compares every point and uniform of every changed mobject
(`np.array_equal` twice per family member) and then copies every mobject that differs. For
a preview of a long, busy scene that is both the main per-frame CPU cost and the largest
memory use: the timeline holds a copy of the scene per frame.
**Fix:** record snapshots per segment or at a fixed stride (say every third frame) and
interpolate on playback; or store only the mobjects that an animation touched. Either is
a change to how `record_frame` is called, not to `SceneState` itself.
**Size:** L. | **Severity:** 6/10.

---

## 3. Structure and design debt

None open.

---

## 4. Portability and fragile assumptions

### R-03 — Texture kinds are string tags shared by name
**Files:** `phanimlib/renderer/shader_source.py` (`TEXTURE_KINDS`),
`phanimlib/renderer/texture.py` (`kind`)
**Problem:** the kind is a bare string on both sides ("2d", "2d-array"), mapped to WGSL and
wgpu values in two places by hand. A new kind means editing both, and a typo is a compile
error from a generated shader with no line number to point at.
**Fix:** one enum with the type name and the wgpu dimension on it.
**Size:** S. | **Severity:** 3/10.

---

## Suggested order

1. The frame-time work, measured first: P-03, P-04, P-05, P-06.
2. P-01 and P-02 last: both are real, both are larger, and both change behaviour a user
   can see (hatch density, snapshot granularity).

---

## 6. Post-Rust-rewrite audit findings

A pass over the Rust crates (`crates/phanim-*`), the Python engine bridge
(`phanimlib/_engine/`), `phanimlib/renderer/rust_backend.py`, and
`phanimlib/window.py` after the Phase 1–6 Rust rewrite.

### 6.1 Correctness bugs
---

### 6.2 Performance bottlenecks

#### P-14 — Preview presentation performs a full GPU→CPU→GPU roundtrip across two `wgpu::Device`s
**Files:** `crates/phanim-render/src/readback.rs` (`read_output_rgba`); `crates/phanim-window/src/presenter.rs` (`WgpuPresenter`); `phanimlib/camera/camera.py` (`_present_rust_frame`)
**Problem:** `phanim-render` and `phanim-window` each create their own `wgpu::Instance`/`Adapter`/`Device`. Every preview frame blocks on `read_output_rgba` (`device.poll(wait_indefinitely)` with a freshly allocated staging buffer), copies RGBA bytes to Python, copies them again over an `mpsc::channel` to the window thread, and re-uploads them to the window's separate GPU device (`queue.write_texture` + new `BindGroup` per frame).
**Fix:** Cache the staging buffer in `read_output_rgba` and cache `BindGroup` on `WgpuPresenter.frame_texture` (S); longer term, share a single `wgpu::Instance`/`Device` or surface target between `phanim-render` and `phanim-window` when previewing (L).
**Complexity:** L (S for staging buffer + bind group caching). | **Severity:** 6/10. **Status:** staging buffer and presenter bind-group caching fixed in FieldLines plan Phase D; shared preview `wgpu::Instance`/surface deferred.

---

### 6.3 Structure and design debt
---
