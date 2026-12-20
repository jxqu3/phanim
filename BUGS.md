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

### P-02 — Every recorded frame collects and re-interns the whole scene's buffers
**File:** `phanimlib/scene/scene.py`, `SceneState`; `phanimlib/scene/timeline.py`,
`record_frame`; `phanimlib/_engine/snapshot.py`, `init_state`
**Problem:** each recorded frame walks every root's family, collects each member's data and
uniform buffers and sends them through `snapshot_create`, which interns them by content; a
moving scene creates new unique buffers every frame. Unchanged subtrees are already reused
through `_subtree_can_reuse` (blob-id equality), so a frame is not a full copy of the scene,
but memory still grows with the number of distinct frame states and the per-frame
collection is the main CPU cost. (`np.array_equal` remains only in `looks_identical`, used
by `n_changes`/undo, not by `record_frame`.)
**Fix:** keep snapshots exact: skip re-capturing family members whose data/uniform version
did not change (Rust already reuses equal blobs), and measure the frame cost first.
Recording at a stride and interpolating, or storing only the mobjects an animation touched,
changes exact seeking/playback and misses updaters, which may change anything.
**Size:** L. | **Severity:** 6/10.

---

## 3. Structure and design debt

None open.

---

## 4. Portability and fragile assumptions

None open.

---

## Suggested order

1. The frame-time work, measured first: P-14's shared preview device.
2. P-02 last: it is real, it is larger, and it changes behaviour a user can see
   (snapshot granularity).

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

## 7. Whole-codebase audit (B/P/S)

A pass over every tracked source file: the Python engine (`phanimlib/`), all WGSL
shaders, and the Rust crates (`crates/phanim-*`). Each entry was checked against
the code it cites. IDs continue the historical numbering (B-19+, P-17+, S-15+).

### 7.1 Correctness bugs

None open.

### 7.2 Performance bottlenecks

None open.

### 7.3 Structure and design debt

None open.


