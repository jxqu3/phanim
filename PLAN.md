# Plan: expand the preview's view to fill the window

**Status:** All phases are implemented and the automated checks pass. Only the checks in a real window, listed under gates 2 and 3, are still to do.

| Phase | Status |
| --- | --- |
| 1. Camera frame aspect at creation | done |
| 2. Expanded preview view | implemented, real window check pending |
| 3. Video outline in the HUD | implemented, real window check pending |
| 4. Documentation and final checks | done |

## Problem

The preview starts to stretch after a window resize.

- `Scene.on_resize` writes the window's aspect into `scene.frame`, the camera frame that belongs to the scene.
- Timeline snapshots, `save_state()` and `to_default_state()` hold or produce another frame width. Restoring one brings that width back, and nothing corrects it until the next resize.

In a simulated 1000x800 window, a square is drawn with a width / height of 1.000 after the resize and 0.703 after restoring an older snapshot.

Two related bugs:

- A window narrower than the video crops the sides of the scene.
- A scene which sets its own `resolution` in `camera_config` keeps a frame of the global aspect. At 800x1000 a square is drawn at 0.45, in written files too.

## Goal

- The preview fills the window. A window wider than the video shows more scene at the sides; a taller one shows more above and below. Nothing in the video is ever cropped.
- The area inside the video outline is exactly the picture that gets written.
- The window never changes scene state.
- At a render scale of 100%, one rendered pixel is one window pixel, with no resampling.

## Decisions

Chosen by the user:

| Topic | Decision |
| --- | --- |
| Window of another aspect | Expand the view; no bars and no fitting |
| Resampling | Only when the render scale is not 100% |
| Video outline | A thin line, shown under the same boolean as the render toggle buttons |
| Custom `resolution` | Fixed here: the frame takes the output's aspect once, at creation |

Defaults proposed here, to be confirmed with the plan:

| Topic | Proposal | Reason |
| --- | --- | --- |
| Switching the outline | `tab`, together with the toggle buttons. No button of its own | "The same boolean" is `toggles_visible`, which `tab` controls |
| Window with the video's aspect | No outline | It would only trace the window's border |
| Outline color | Translucent mid gray, 1 physical pixel wide | Visible on black and on white scenes |
| `Scene.on_resize` | Kept as an empty hook, like `on_show` | Scenes may override it |
| `Camera.resize_frame_shape` | Kept, but no longer called by the engine | It is public API |
| Explicit `frame_shape` in `frame_config` | Wins over the output's aspect | The user asked for it; the preview shows it the way it is written |

## Phase 1: Camera frame aspect at creation

### 1.1 Frame shape

**How**
1. In `Camera.__init__`, if `frame_config` has no `frame_shape` and the aspect of `resolution` differs from `ASPECT_RATIO`, pass `(FRAME_HEIGHT * width / height, FRAME_HEIGHT)` to `init_frame`.
2. Let `CameraFrame` remember the shape it was created with, and use that in `to_default_state()` instead of `FRAME_SHAPE`. Check that `copy()` keeps it.
3. Extend `CameraAspectTests` with a custom resolution, an explicit `frame_shape`, and `to_default_state()`.

**Why:** Phase 2 measures the expansion from the output's aspect, so the frame has to have that aspect to begin with. Without this step such scenes would be squashed in the preview as they are in the file.

**Why this way:** the shape is set before any snapshot exists, so every snapshot agrees with it. Skipping the default aspect leaves existing 16:9 renders bit for bit the same.

**Watch for:** many renderer tests use square or 3:2 resolutions, so their pictures change shape. Correct an expectation only where the new shape explains the difference; do not loosen a tolerance. The goldens are 480x270 and must not change.

**Gate 1:** steps 5 and 6 of the checks in `AGENTS.md` pass, with no golden re-recorded.

## Phase 2: Expanded preview view

No Rust code changes outside of a test. The subphases land together, since the pointer has to match what is drawn.

### 2.1 View expansion in the camera

**How**
1. Add a `Camera` method which returns the view expansion `(x, y)`, both at least 1, from `pixel_shape` and `default_pixel_shape`:
   - drawn aspect wider than the output's: `(drawn / output, 1)`
   - drawn aspect taller: `(1, output / drawn)`
   - no window, or inside `at_output_resolution()`: `(1, 1)`
2. In `refresh_uniforms`, divide the x and y of `frame_rescale_factors` by the expansion. The z factor stays.
3. In `get_pixel_size`, multiply the frame width by the x expansion.
4. Send `fovy` as `2 * atan(tan(fovy / 2) * y)` when y is above 1, and unchanged otherwise.
5. Remove the `resize_frame_shape` call from `Camera.__init__`, and make `Scene.on_resize` an empty hook. `Window.on_resize` still marks the window as undrawn, so a paused scene is drawn again.

**Why:** this is the actual fix. The window's shape is applied to each drawn frame and stored nowhere, so restoring a snapshot cannot undo it.

**Why this way**
- Reapplying the aspect to `scene.frame` after each restore would need a correction in every path that touches the frame.
- Every projection, including ray tracing and temporal reprojection, already goes through `frame_rescale_factors`, so changing the uniform reaches all of them. Only the two skybox shaders read `fovy`.
- The expansion compares with the output's aspect, not the frame's own. An animation that deliberately stretches the frame then previews exactly as it is written.
- Frames drawn for a file have an expansion of 1, so a file written while a window is open no longer takes on the window's aspect.

6. In `skybox.wgsl` and `procedural_skybox.wgsl`, place the quad over the whole view instead of at its points. Found during the work: the quad has the size of the global frame, so it left bars in the expanded area and its view rays did not match the window.

### 2.2 Pointer mapping

**How**
1. In `Window.pixel_coords_to_space_coords`, make the visible size `frame width / frame scale * x expansion` by `FRAME_HEIGHT * y expansion`. This is the exact inverse of the projection.
2. Use the same scale for relative movements.
3. Extend `tests/test_window_rust.py`: the window's corners map to the expanded view's corners, for a wide and a tall window and with a zoomed frame.

**Why:** in a tall window the visible height is no longer `FRAME_HEIGHT`, so clicks would miss.

**Why this way:** asking the camera for the expansion keeps one owner of the formula.

### 2.3 Regression tests

**How**
1. Replace `test_scene_resize_updates_the_frame_aspect` with a test that a resize leaves `scene.frame` as it was.
2. With a stand-in window, wide and tall: a square is drawn square before and after restoring a snapshot from before the resize, and the video's whole frame is inside the view.
3. Check that `at_output_resolution()` gives the same uniforms as a camera without a window.
4. Extend the scaler's GPU test in `crates/phanim-window/src/scaler.rs`: a frame of the window's size comes out byte for byte the same, with FSR on and off.

**Why this way:** these hold the rules themselves, need no real window, and cover pixel-perfect output, which nothing tests today.

**Gate 2:** checks 2 to 6 in `AGENTS.md` pass, with no golden re-recorded. Then the user checks a real window:
- wide, tall, maximized and full screen
- seeking, stepping and playing after a resize
- resizing while an animation plays, and while paused
- a skybox scene and a ray-traced scene in a tall window
- clicking and dragging near the window's edges
- minimizing and restoring

## Phase 3: Video outline in the HUD

### 3.1 Send the outline's size

**How**
1. In `SceneTimeline.overlay_state`, add `video_extent`: 1 divided by the view expansion on each axis. This is the part of the window which the video covers.
2. Pass it through `Window.set_overlay_state` and `RustWindow.set_overlay_state` into `OverlayState`, with a default of `(1, 1)`.
3. In `Scene.draw_frame`, call `camera.resize_target()` before the overlay state is taken.

**Why:** Python knows the expansion, and the HUD draws the line.

**Why this way:** fractions need no display scale and stay right for any window size. Without step 3 the outline would be one frame late after a resize, because the camera's size is updated only in `capture`.

### 3.2 Draw the outline

**How**
1. In `overlay/ui.rs`, draw the outline inside the existing `if state.toggles_visible` block, centered in the window.
2. Paint it below the HUD panels, and draw only the two edges that lie inside the window. Draw nothing if they are less than a pixel from the border.
3. Snap the lines to physical pixels, and set the width to one physical pixel.
4. Do not report it as a panel rectangle.
5. Extend the overlay tests: the lines are where they should be for a wide and a tall window, and absent when the toggles are hidden or the aspects match. They must not claim clicks or ask for more frames.

**Why:** the preview now shows more than the video does, so its edges have to be visible while working.

**Why this way**
- Sharing the block with the toggle buttons makes it impossible for the two to disagree.
- The HUD is drawn after the frame, at the window's full resolution. The line stays sharp at any render scale and can never end up in a written file, unlike a mobject.
- A panel rectangle would capture clicks meant for the scene.

**Gate 3:** all checks in `AGENTS.md` pass, including the extension rebuild. The user checks the outline with `tab`, on dark and light backgrounds, and compares it with a written frame.

## Phase 4: Documentation and final checks

**How**
1. In `USAGE/preview-and-hot-reload.md`, describe the expanded view, the outline and `tab`.
2. In `phanimlib/camera/AGENTS.md`, replace the note that the frame follows the window's aspect. The new rule: the window expands the view of a drawn frame, and never changes the camera frame.
3. Regenerate the public API fixture only if its test reports a deliberate change.

**Why:** the present camera note asks for the behaviour which causes the bug.

**Why this way:** tests hold the rules in detail, so the notes only need the intent.

**Gate 4:** the full CPU suite passes and the status table above is up to date.

## Risks

| Risk | Handling |
| --- | --- |
| Tests with a non-16:9 resolution change shape in Phase 1 | Review each difference by itself, before the window work starts |
| Large windows of another aspect draw more scene | Same pixel count as today, since the preview already fills the window |
| Ray-tracing history after a resize | The render size still changes with the window; check that the existing reset still happens |

## Known limits

- Objects waiting outside the video's frame are visible in the expanded area.
- Full-frame mobjects, such as a background image, end at the video's edge. Skyboxes fill the window.
- `FRAME_WIDTH`, `to_edge()` and other helpers built on the module constants still use the global aspect. For a vertical video, `-r 1080x1920` or the config file remains the right way, since those set the constants too.

## Out of scope

- While the window's border is being dragged, a frame drawn for the old size can be stretched until the next one arrives, even at 100%. Showing it unscaled instead needs a small change in the presenter.
- The window still opens at 16:9 for every resolution.
