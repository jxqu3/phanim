# Plan: an instant timeline and hot reload

**Status:** Confirmed on 2026-12-26. Phases 0 to III are done, and gate III is passed, although the target for the whole replay was missed in five of the seven example scenes measured. Phase IV is done and the user passed gate IV. Phase V is done and the user passed gate V; the previous capture path and the check mode are removed. Phase VI is done and the user passed gate VI. Phase VII is done and the user passed gate VII. Phase VIII is done and the user passed gate VIII.

| Phase | Size | Status |
| --- | --- | --- |
| 0. Baseline and safety net | S | done |
| I. A preview that shows the right scene | S-M | done |
| II. Reloads that keep the old preview | M | done |
| III. Nearly free recording | L | done |
| IV. Fast-forward unchanged plays | M-L | done |
| V. Scrubbing without touching the scene | L | done |
| VI. Building ahead | M | done |
| VII. Faster replays | M | done |
| VIII. Memory budget | M | done |
| IX. Resume at the edit (optional) | L | parked |

Phases land one at a time and each is an improvement by itself. Work stops at every gate for the user. The plan is complete without phase IX, which is only taken up if gate VIII shows that phase IV is not enough.

What needs what:

- Phase II needs phase I. Phase IV needs phases II and III. Phase VI needs phase V. Phase VIII needs phase III.
- Phase V needs phase III, and waits for a gap in `PLAN.md` (see there).
- Phase VII only needs phase 0. Its two small fixes (VII.A) can land at any time.

The order puts what is felt at every save first: no freeze (2), then a short wait (3 and 4). The large change to the renderer (5) comes after.

## Goal

- Saving a file updates the preview as close to instantly as the scene allows, and the preview never goes blank or freezes meanwhile.
- Scrubbing and playback cost almost no CPU time, however many mobjects there are.
- A frame in the preview holds the same scene as the same frame of the video. Only the known quality shortcuts of the preview (render scale, ray-tracing samples and so on) may differ.

## Where the time goes

Measured on 2026-12-25 on the development machine, without a window and with drawing off, as during a hot reload. Re-measured on 2026-12-26 for five scenes, with the same picture. "No recording" is the same replay with the timeline disabled.

| Scene | Frames | Replay today | No recording | Recording, per frame | One seek | Snapshots |
| --- | --- | --- | --- | --- | --- | --- |
| `OpeningManimExample` | 1321 | 20.0 s | 5.5 s | 11.0 ms | 13 ms | 238 MB |
| `AnimatingMethods` | 1141 | 12.2 s | 2.4 s | 8.6 ms | 7 ms | 136 MB |
| `GraphExample` | 1081 | 3.9 s | 0.5 s | 3.2 ms | 4 ms | 8 MB |
| `SurfaceExample` | 1447 | 7.2 s | 1.9 s | 3.6 ms | 4 ms | 306 MB |
| `CoordinateSystemExample` | 841 | 27.2 s | 20.1 s | 8.4 ms | 29 ms | 20 MB |
| `StylesExample` | 691 | 21.5 s | 18.1 s | 5.0 ms | 6 ms | 14 MB |
| `PBRGallery` | 361 | 4.3 s | 2.3 s | 5.5 ms | 2 ms | 882 MB |

What this says:

1. **Recording is most of the replay in most scenes, and it is Python, not copying.** In a profile of `OpeningManimExample`, `init_state` takes 33 of 45 s. `_subtree_can_reuse` and the attribute comparison under it take 20 s. The Rust call that stores the bytes takes 1.4 s.
   - Every frame walks every member of the scene to find out that most did not change.
   - `_build_shell_tree` calls `_subtree_can_reuse` again at every level, so a deep tree with one moving leaf is compared many times. Remembering the answers within a frame is not enough, though: tried on `OpeningManimExample` and `GraphExample`, it saved about 15%. Switching off Python's garbage collector saved 4 to 9%.
2. **A seek writes into every live mobject.** `restore_scene` runs `become` over the whole scene, once per playback frame. At 60 fps a frame has 16.7 ms, and `CoordinateSystemExample` needs 29 ms before anything is drawn.
3. **Some scenes are slow without recording.** This is the floor of any full replay. Phase IV avoids most full replays, phase VII lowers the floor.
4. **The window is not the problem.** A new `Camera` takes 0.65 s without a window, but the preview reuses the window's renderer and pipelines, so this should not apply to reloads. Phase 0 checks it.

## Where the preview is wrong

| Problem | Evidence |
| --- | --- |
| **Scrubbing shows a state the scene never had.** `seek_frame` restores the frame and then calls `update_mobjects(0)`, which runs the updaters again with today's Python values rather than those of that frame | Measured: a dot whose updater reads `self.x` is up to 3.0 units off, because every frame shows the last value |
| **An updater without `dt` that moves things steps once more at every seek** | Measured: off by one step |
| **Pausing changes the scene.** While `construct()` runs, a pause draws idle frames that also call `update_mobjects(0)`, on the live scene | Measured in phase 0: off by one step |
| **The preview always simulates at 60 fps** (`Scene.__init__`), whatever fps the video has | Measured: an updater that steps per frame ends at 0.62 units at 60 fps and 0.32 at 30 fps. An integrator ends at -0.922 and -0.933 |
| **Changes between two plays show one frame early.** `begin_segment` and `end_segment` record again at the time of the last frame and overwrite it, so it no longer holds what the video got | Measured: 9 frames differ in `GraphExample`, 6 in `SurfaceExample`, 4 in `OpeningManimExample`, 0 in `AnimatingMethods`, all of them at the end of a play |
| **Changing `depth_test` is lost when seeking.** The comparison ignores it, so the old snapshot is used again. `textures`, `texture_filter` and shader replacements are ignored in the same way | Measured for `depth_test` in phase 0. Phase III mends it, see III.D |
| **Saving an imported file does nothing.** Only the scene file is watched | Measured in phase 0 |

`skip_animations` is no shortcut for reloading, although it is far faster than a replay without recording (5 times in `OpeningManimExample`, 23 times in `CoordinateSystemExample`): an updater that integrates an animated `ValueTracker` ends at 2.0 instead of 1.008. Skipping only the plays where it is safe does work, see below.

## What a reload can skip

A play can be jumped straight to its end if nothing in it depends on the frames between. Measured on 2026-12-26 without recording, comparing the points and uniforms of every mobject at the end of every play with a full run:

| Scene | Full | Jump plays without updaters | Also jump plays whose updaters take no `dt` |
| --- | --- | --- | --- |
| `OpeningManimExample` | 5.4 s | 1.1 s | 1.1 s |
| `AnimatingMethods` | 2.3 s | 0.6 s | 0.6 s |
| `CoordinateSystemExample` | 19.5 s | no gain | 0.8 s, 2 of 13 ends differ |
| `StylesExample` | 17.3 s | no gain | 0.4 s |
| `GraphExample` | 0.5 s | 0.3 s | 0.2 s, 3 of 13 ends differ |
| `SurfaceExample` | 1.8 s | 1.1 s | 1.1 s |
| `PBRGallery` | 2.1 s | no gain | no gain |

- Medians of three runs, each in a process of its own, from `benchmarks/bench_timeline.py --scenes`. Simple Python attributes (numbers, strings, arrays) are compared too, but not lists or other objects.
- Without updaters, all 65 ends are equal byte by byte.
- The five ends that differ are rounding: a `Dot` off by at most 0.0000015 units, and the `end` attribute of a `DashedLine` by 1e-15. The tolerance in IV.C therefore has to cover array attributes as well.
- The state of `random` and NumPy was equal everywhere. The scene time differed by at most 1e-12 s.

## Decisions

Chosen by the user:

| Topic | Decision |
| --- | --- |
| Resume at the edit | A separate, optional last phase |
| Order and fast-forward | The order above, with phase IV as the main way to a fast reload |

Proposed, and confirmed together with this plan:

| Topic | Proposal | Reason |
| --- | --- | --- |
| Which plays to jump | Those without updaters, and those whose updaters take no `dt`. A setting limits it to the first kind | The second kind is what makes `CoordinateSystemExample` and `StylesExample` fast. It can miss an updater that counts its own calls in a Python variable, see IV.C |
| First launch | Play at once at normal speed, and build the rest ahead in the spare time | You can scrub ahead, and a slow stretch no longer stutters if it was built in time |
| Preview fps | The fps of the video | The preview then simulates the very frames the video has |
| Memory | Every frame stays exact. Past 2 GB (configurable), compress frames far from the playhead, then move them to a temporary file | Dropping frames would need a replay to get them back |

## Targets

Goals to check at the gates, not measurements.

| What | Today | Target | Phase |
| --- | --- | --- | --- |
| Save to the first sign of the reload | at least 200 ms | under 80 ms | II |
| Longest freeze during a reload | the whole replay | one frame of the scene, or one slow statement in `construct()` | II |
| Recording a frame, about 400 members, few moving | 11 ms | 0.3 ms | III |
| Replay compared with no recording | 3.6 times as long in `OpeningManimExample`, 8.4 times in `GraphExample` | at most 15% longer | III |
| Save to the new picture, with an edit in the last play | the whole replay, 4 to 27 s | under 2 s in the scenes above, except where `dt` updaters or `play_bg` run throughout | IV |
| CPU time of a scrub or playback frame, before drawing | 1 to 29 ms (0.1 to 1.8 ms after phase III) | under 1 ms | V |

---

## Phase 0. Baseline and safety net

**What:** a benchmark and correctness tests.

**Why:** the later phases replace code that decides what the user sees. Speed and correctness both need a check that runs in a minute, before anything changes.

**How:** a benchmark (A), then correctness tests (B).

**Why this way:** both measure today's code, so that later phases have something to be compared with.

### A. Benchmark

**What:** numbers for replay, recording, seeking, memory and reloading.

**Why:** speed needs a check before anything changes.

**How:**
1. Extend `benchmarks/bench_timeline.py` with the table above: replay with and without recording, cost per frame, seek time and memory, for a fixed list of example scenes plus one synthetic scene of 2000 static and 10 moving members.
2. Add a reload benchmark with a real window: from the save to the first new picture, split into detection, import, `Scene` creation, replay and restore. Run it by hand, since it opens a window.
3. Add the fast-forward measurement above, with each run in a process of its own and Python attributes compared too.
4. Save today's numbers as `benchmarks/timeline_baseline.json`.

**Why this way:** the existing benchmark uses 60 squares at 10 fps, which hides the costs found here. The window path is the one part not measured yet.

### B. Correctness tests

**What:** tests which compare every recorded frame with what the video got.

**Why:** correctness needs a check before anything changes.

**How:**
1. Add a helper to `tests/parity.py` that records a scene and keeps, for every frame, a plain copy of points, uniforms, camera pose and render state at the moment it would be written to the video.
2. Add a test that compares every recorded frame with that truth after seeking in a mixed order. Scenes: an updater that reads Python state, one that steps per call, one with random numbers, an integrator, `TracedPath`, `play_bg`, zones, reordered children, and mobjects added and removed between two plays.
3. Mark the cases that fail today as expected failures. Phase I removes the marks, except those of `depth_test` (phase III) and of saving an imported file (phase II).

**Why this way:** it compares scene state rather than pixels, so it runs without a GPU-dependent tolerance and points at the wrong mobject directly.

**Gate 0:** baseline recorded; the failures listed under "Where the preview is wrong" are reproduced by tests.

**Result:** `tests/test_timeline_frames.py` has 13 tests: five pass, eight are expected failures. The baseline agrees with the table under "Where the time goes". The synthetic scene of 2010 members takes 28 ms to record a frame and 58 ms to seek. In a real window nearly all of a reload is the replay:

| Scene | Detection | Import | Creation | Replay | Restore and first picture | Total |
| --- | --- | --- | --- | --- | --- | --- |
| `GraphExample` | 211 ms | 72 ms | 3 ms | 3.9 s | 28 ms | 4.2 s |
| `OpeningManimExample` | 218 ms | 80 ms | 3 ms | 17.9 s | 39 ms | 18.3 s |
| `CoordinateSystemExample` | 216 ms | 70 ms | 3 ms | 24.9 s | 4 ms | 25.2 s |

---

## Phase I. A preview that shows the right scene

**What:** a preview which shows the scene that the video shows.

**Why:** small changes, independent of the rest, and they define what "correct" means for the faster code.

**How:** no updaters on recorded frames (A), the video's fps (B) and one frame per video frame (C).

**Why this way:** the changes are small and independent of the rest.

### A. No updaters on recorded frames

**What:** seeking and pausing which run no updaters.

**Why:** running them again shows a state the scene never had.

**How:**
1. Remove `update_mobjects(0)` from `seek_frame` and `show_slide`. A frame of a play or wait is recorded after its updaters ran, so it already holds their result. A state recorded between plays (I.C) may be one updater step behind. Show it as it is: an extra step on the live scene would make the preview differ from the video. The camera keyframe track is covered too, since the camera frame is part of the snapshot.
2. In `_draw_idle_frame`, stop updating mobjects while a recorded frame is shown or the live run is paused.
3. Keep updating where the user interacts with a live scene: `embed()`, scenes of at most one frame (controls, `always_update_mobjects`), `hold_loop`.

**Why this way:** saving the Python values that updaters read would also work, but they can be anything. Not running the updater needs no knowledge of them.

### B. The video's fps

**What:** a preview which simulates at the video's fps.

**Why:** at another fps, updaters and integrators end elsewhere.

**How:**
1. Stop forcing `camera_config["fps"] = 60` when there is a window.
2. Separate the two meanings of fps: scene time steps use the video's fps, the window loop keeps its own rate, so mouse navigation and the HUD stay at 60 Hz with a 24 fps video. This touches `_frame_dt`, `_pace_frame`, `hold_loop` and the embed loop.

**Why this way:** a preview at 60 fps that skips to the nearest video frame would be smoother, but it simulates something else than the video. The default stays 60 fps, so most users see no change.

### C. One frame per video frame

**What:** recorded frames which hold exactly what the video got.

**Why:** changes between two plays show one frame early.

**How:**
1. Stop overwriting the last frame of a play when the next one begins. The state after `add`, `remove` or `Animation.begin()` is kept on the segment as its `start_state`.
2. Playback and scrubbing show frames only. Jumping to a segment or slide shows its `start_state`, so a `ShowCreation` still starts empty instead of flashing the finished object.
3. The last state of the scene gets a frame of its own only if it differs from the last video frame, so changes after the last play stay visible.
4. Going back in time during a live run (`record_frame` with an earlier time) cuts frames, segments and slides as today.

**Why this way:** two different states exist at that moment, and both are needed: the video shows the first, a jump to the next play wants the second. Recording only one always gets the other wrong.

**Gate I:** all tests of 0.B pass, and only the two marks for phases II and III are left. The user scrubs a scene of their own and compares it with a render.

**Result:** the tests pass with only those two marks left. Up to 80 frames of each example scene that plays anything were compared with the video at 10 fps. All agree except in `TexAndNumbersExample`, where the drawn data is right but sits in the wrong objects, see III.C. Running updaters at every seek had hidden two bugs, which are fixed:

- `camera_follow` with a `distance` never quite got there, in videos too (4.33 instead of 4.0 at 10 fps, less than 0.1% off at 60 fps). A copy of the camera frame marked the pose as reached before the frame itself had it.
- Seeking to `FieldLines` recomputed `subpath_range` instead of restoring it. `VMobject` now takes it over in `become`.

Updaters still run at rest in a scene of at most one frame, for the tools of `InteractiveScene`, and on the last frame of a scene that responds to input (`Scene._responds_to_input`).

---

## Phase II. Reloads that keep the old preview

**What:** a reload which keeps the old preview on screen.

**Why:** a blank or frozen window is what makes a reload feel slow, and a mistake in the code should not cost you the working preview. A reload builds a new `Scene` with mobjects of its own, so the old scene can stay alive and draw itself meanwhile. This needs neither faster recording nor a new way to draw.

**How:** reload beside the old scene (A), and notice changes sooner (B).

**Why this way:** it needs neither faster recording nor a new way to draw.

### A. Reload beside the old scene

**What:** the new scene built while the old one stays usable.

**Why:** a blank or frozen window is what makes a reload feel slow.

**How:**
1. On a save, stop the old `construct()` as today, but keep the old scene with its timeline, camera and audio. Split `tear_down` so that this does not release them.
2. Import the new code and build the new scene. While it builds, `draw_frame` already returns early. There, call one function, `pump()`: it handles window events and, if something changed on screen, draws the old scene. You can scrub it meanwhile.
3. Switch when the whole new scene is built, and restore the playhead, or the new end if the scene became shorter. Switching as soon as the playhead is reached would freeze the preview while the rest is built. Phase VI makes that possible.
4. If the new code fails, on import or while running, keep the old scene fully usable, show the error in the title and the terminal, and wait for the next save. This replaces `wait_for_source_change` whenever there is an old scene.
5. If another save arrives, drop the unfinished build and start again.
6. If the old and new timeline together exceed 2 GB, drop the old one and leave its last picture on screen. Phase VIII replaces this rule.

**Shared state to separate.** These assume that only one scene exists:

| What | Change |
| --- | --- |
| `Window.init_for_scene`, called in `Scene.__init__`, sends window events to the new scene at once | Call it at the switch |
| A new `Camera` calls `new_generation()` on the renderer it shares with the old one | Do it at the switch. If `construct()` needs an image before that, switch early |
| Drawing ids are numbered per camera, so two cameras would use the same ids | Only the camera that is on screen may draw |
| `run()` calls `finish_recording()` when a reload stops the scene. It records at the time of the playhead, and so cuts off every frame after it | Do not record again once the timeline is finished |
| `manim_config.run.current_scene`, `reload_state` | Set at the switch, or passed to the new scene directly |
| Mobjects created in a module that was not reloaded belong to both scenes. Restoring a frame of the old one would change the new one | Notice it when the new scene adds a mobject the old timeline knows. Then freeze the old picture instead of scrubbing it |

**Why this way:** waiting for display lists (phase V) would give a cleaner split, but would hold back the most visible improvement behind the two largest phases. It relies on phase I: if a seek still ran updaters, scrubbing the old scene would draw random numbers and change variables that the new scene uses.

### B. Notice changes sooner

**What:** faster and wider detection of saved changes.

**Why:** detection adds at least 200 ms, and imported files are not watched.

**How:**
1. Watch every user module the scene imported, using the list `ModuleLoader` already makes.
2. Shorten the fixed 200 ms wait: reload once the file has not changed between two checks 30 ms apart and it compiles.
3. Do nothing if the syntax tree is the same as before, as after editing a comment. `F5` still forces a reload.

**Why this way:** polling a few files is cheap and needs no new dependency. The compile check catches files that are only partly written.

**Gate II:** in a real window: no freeze while a long scene reloads, a failing edit (syntax, import, and an error in the middle of `construct()`) keeps the old preview, and slides, sound, `embed()` and presenter mode still work.

**Result:** `phanimlib/scene/reload.py` holds the watcher and the old preview. `tests/test_reload.py` runs the real reload loop on a window without a surface: scrubbing and playing during a build, all the failing edits, saves during a build, slides, presenter mode and `embed()` with a stand-in for the shell. **Not tested yet:** a real window, sound, and a real `embed()` shell.

Measured on 2026-12-26 on that same window, so without presenting, with the preview paused at the end. The window handled no events for at most the time under "Longest freeze":

| Scene | Detection | Replay | Restore and first picture | Longest freeze | Total |
| --- | --- | --- | --- | --- | --- |
| `GraphExample` | 47 ms | 4.1 s | 28 ms | 0.18 s | 4.2 s |
| `OpeningManimExample` | 47 ms | 19.8 s | 42 ms | 0.66 s | 19.9 s |
| `CoordinateSystemExample` | 47 ms | 24.8 s | 5 ms | 0.41 s | 24.9 s |

The freezes left are single statements of `construct()`, the start of a play, and garbage collection of the new timeline, which phase III makes smaller. Found on the way, beyond the table in II.A:

- Event listeners and random numbers are shared by all scenes too. Listeners of earlier scenes used to stay after every reload.
- Python's garbage collector walked the old timeline as well and stopped the window for up to a second. It leaves it alone during a build now.
- A mobject in both scenes is noticed only when the new one adds it. If the old scene may have written into it by then, the build starts again with the old picture frozen.
- In presenter mode nobody can press a key for a scene that is not on screen, so a reload runs to the hold the presenter was at and goes live there.
- Saving a module and the scene file together failed if the scene asked for a name that was new in the module. Known imports are now reloaded first.

---

## Phase III. Nearly free recording

**What:** recording which costs what changed.

**Why:** this is the largest cost of a replay. A frame should cost what changed, not what exists.

**How:** one Rust capture (A), attributes by revision (B), a `SceneState` which keeps working (C) and a check mode (D).

**Why this way:** the cost is Python walking and comparing, so that is what moves to Rust or goes away.

### A. One Rust call captures the frame

**What:** a single call which stores the buffers of a frame.

**Why:** walking the scene in Python is the largest cost of recording.

**How:**
1. Add `timeline_capture(roots)` to `phanim-python`, on top of `MobjectStore` and a new `phanim-core::timeline`. The live buffers and the tree already belong to Rust, so nothing has to be collected in Python.
2. For every member, compare each live buffer with the blob of the previous frame, byte by byte. If equal, reuse the blob. If not, store a new one.
3. Store a frame as a list of member records in a tree with structural sharing: an unchanged subtree is one shared pointer.
4. Give blobs ids that only ever count up. Today freed ids are reused, and phase V uses the id as a version number.
5. Keep content hashing only for a changed buffer, and only if phase 0's scenes show it saves memory, for example in looping motion. Replace the byte-wise FNV with a faster hash.

**Why this way:**
- The version counters would be cheaper still, but a write through a view (`mob.data["point"][::2] = ...`) is not counted. Comparing bytes is always right, and comparing a few MB in Rust should take well under a millisecond.
- A list per frame without sharing would be simpler, but costs memory and time for every static member.

### B. Python attributes by revision

**What:** attribute records made only for mobjects which changed.

**Why:** comparing attributes is the most expensive part today.

**How:**
1. `Mobject.__setattr__` already sees every assignment. Let it add the mobject to a set of changed mobjects, except for bookkeeping that animations write at every frame (`_is_animating`, `_needs_new_bounding_box`, `skip_box_interpolation` and the like). Split `_SNAPSHOT_SKIP_ATTRS` into bookkeeping and attributes that affect drawing; only the first kind is left out.
2. At capture, build a new immutable attribute record only for mobjects in that set. All others share their previous record.
3. ndarray attributes can change in place, so list them per mobject and compare them at every capture. The bounding box is left out and marked for recomputing on restore.
4. Other values that change in place (textures, `updaters`, style slots, `shader_code_replacements`) get the same treatment as today, but only for mobjects that have any.
5. Code that writes to `__dict__` or uses `object.__setattr__` must mark the mobject. Search for all of them.

**Why this way:** comparing attributes is the most expensive part today. Assignments go through one method, so tracking them is exact except for changes in place, which are listed.

### C. Keep `SceneState` working

**What:** the old interface on top of the new records.

**Why:** undo, slides and checkpoints all use `SceneState`.

**How:**
1. `SceneState` holds the frame record. `mobjects_to_copies` becomes a property that builds the snapshot shells from the record when someone asks: undo, checkpoints, `n_changes`, tests.
2. Restore works from the record directly and only touches members whose blob or attribute record differs from what they hold.
3. Types with a copy hook of their own (`_node_native` returns False) keep the generic copy path. List them in a test, so that a new one is noticed.
4. Restore children by identity also when one was replaced. Today a seek back in `TexAndNumbersExample` writes the points of the old child into the `DecimalNumber` that took its place, and the old child stays out of the tree.
5. Keep the rules in `phanimlib/scene/AGENTS.md` and `_engine/AGENTS.md`: identity of children, zones, effects, render state.

**Why this way:** undo, slides and checkpoints all use `SceneState`. Keeping its interface means they need no change.

### D. Check mode

**What:** the old capture run beside the new one, and compared.

**Why:** a missed change is silent.

**How:** an environment variable runs the old capture beside the new one and raises on the first difference. The tests of 0.B and all example scenes run with it once per gate. Remove the old path after gate V.

The old comparison ignores everything in `_SNAPSHOT_SKIP_ATTRS`, also attributes that change the picture, such as `depth_test`, `textures` and `texture_filter`. There the new capture is right and the old one wrong. List these cases in the check instead of copying the mistake.

**Why this way:** a missed change is silent. Comparing with the old code on real scenes finds it at the frame where it happens.

**Gate III:** recording targets reached; check mode is clean on every example scene.

**Result:** measured on 2026-12-26, one run per scene, "before" from phase 0:

| Scene | Replay before | Replay now | No recording | Longer by | Per frame before | Per frame now | Playback seek before | Playback seek now |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `OpeningManimExample` | 19.7 s | 6.5 s | 5.5 s | 18% | 10.8 ms | 0.76 ms | 20.5 ms | 0.7 ms |
| `AnimatingMethods` | 12.1 s | 2.9 s | 2.3 s | 26% | 8.6 ms | 0.53 ms | 7.1 ms | 0.5 ms |
| `GraphExample` | 4.2 s | 0.7 s | 0.5 s | 35% | 3.5 ms | 0.16 ms | 4.0 ms | 0.1 ms |
| `SurfaceExample` | 6.2 s | 2.1 s | 1.7 s | 22% | 3.1 ms | 0.26 ms | 3.2 ms | 0.2 ms |
| `CoordinateSystemExample` | 27.5 s | 19.8 s | 17.8 s | 11% | 9.5 ms | 2.32 ms | 36.5 ms | 0.3 ms |
| `StylesExample` | 20.8 s | 18.8 s | 17.4 s | 8% | 5.0 ms | 1.94 ms | 14.7 ms | 1.3 ms |
| `PBRGallery` | 4.0 s | 2.5 s | 2.2 s | 18% | 5.3 ms | 1.04 ms | 1.5 ms | 0.6 ms |
| `ManyMembersScene` | 4.8 s | 1.6 s | 1.4 s | 11% | 28.4 ms | 1.32 ms | 58.3 ms | 0.5 ms |

- **Reached:** 400 lines of which 10 move take 0.23 ms per frame, 400 squares 0.12 ms.
- **Missed:** "at most 15% longer" in the five scenes above it. They either move most of their members at once or do little besides, so new bytes have to be stored at every frame. What is left is mostly copying into fresh memory and garbage collection.
- Memory did not change. Content hashing saves 1 to 20% of it and costs under 10% of the recording, so it stayed, with a faster hash.
- Check mode is clean on all 31 example scenes at 15 fps (5961 states). Every fifth video frame of each was also compared with what a seek shows, in random order: no differences, now in `TexAndNumbersExample` too.
- Seeks became 3 to over 100 times faster on the way, since only what differs is written. Phase V is less urgent than it was.

What differs from the text above:

- Nodes are Python objects made in Rust rather than plain Rust structures in `phanim-core`, which only holds the buffers. Attributes often lead back to the scene, and Python's garbage collector has to see that, or no reloaded scene would ever be freed.
- Each member is compared with its own last record, whichever state that was in, not with the previous frame.
- A child which was replaced and is gone gets a stand-in when its frame is shown.
- A type with a `become` of its own is copied in full too. In the library that is only `FieldLines`, because of its `copy`.

---

## Phase IV. Fast-forward unchanged plays

**What:** unchanged plays jumped to their end, with their old frames reused.

**Why:** after phase III a reload still runs everything the scene does, 5 to 20 s in the slower examples. Most edits are near the playhead, and everything before them gives the same frames as last time. Those frames are already recorded.

**The idea:** `construct()` always runs from the top, so all Python state is built by the user's own code. Only the frames inside an unchanged play are left out: the play jumps to its end, its old frames are reused, and its end is compared with the recording.

**How:** find the first play which may differ (A), jump the plays before it (B), check their ends (C), reuse the frames (D) and keep it easy to rule out (E).

**Why this way:** Python state is still built by the user's own code, and only frames are left out.

### A. Find the first play that may differ

**What:** the first statement of `construct()` which an edit can affect.

**Why:** only plays before it may be jumped.

**How:**
1. Compare the old and new syntax trees, without comments and line numbers. In `construct()`, take the first top-level statement that differs.
2. For changes elsewhere, list the changed functions, classes and constants, in imported user modules too. A statement is affected if it can reach one of those names through the functions it uses. Attributes are matched by name alone, which errs on the side of running in full.
3. A change in a class body affects the first statement that can create one.
4. Run everything in full if anything is in doubt: `getattr` with a computed name, `eval`, `exec` or `globals()` in reach, a changed `setup()`, scene class attributes or base class, or changed module-level code that is not a definition.
5. When a play starts, find the line `construct()` is at from the call stack. From the first affected statement on, nothing is jumped any more.

**Why this way:** comparing states alone is not enough. A new `rate_func` changes the middle of a play and leaves both ends the same. Watching at run time which functions a statement calls would be more precise, but slows every replay.

### B. Jump a play

**What:** a play which goes to its end in one step.

**Why:** the frames between are already recorded.

**How:**
1. A `play` or `wait` before the first affected statement is jumped if the old timeline has it complete at the same position, with the same kind and run time, and its start state is equal.
2. It is run in full if there are updaters that take `dt`, background animations, a `stop_condition`, `embed()`, presenter mode, or an animation class that overrides the frame loop or keeps state between frames (a class attribute says so; check the classes in `phanimlib/animation/`).
3. Jumping calls `begin()`, one step at the end time, and `finish()`, so everything around it (adding, removing, slides, sound) happens as usual.
4. Set the scene time to the recorded one. Adding the run time in one step rounds differently than adding it frame by frame.
5. Do not jump on the first launch: there is nothing to compare with and there are no frames to reuse.

**Why this way:** the play methods already have a path that steps once, used by `skip_animations`. Its error is that it is used where frames matter. Here it is used only where they do not.

### C. Check the end

**What:** a comparison of the jumped scene with the recorded end of the play.

**Why:** a jump may end elsewhere than a full run.

**How:**
1. After the jump, compare the live scene with the recorded end of the play: tree, points, uniforms, attributes, camera, render state and effects, and the state of `random` and NumPy, which is stored with every segment for this.
2. Equal byte by byte: go on.
3. Points, uniforms and float attributes within a small tolerance, everything else equal: write the recorded values into the live mobjects, then go on. Start with one part in a million of the scene's size and confirm it on the example scenes. Rounding then cannot add up from play to play.
4. Anything else: start the build again and run this play in full. Remember it for the session, so the next save does not try it again. The old preview stays on screen meanwhile, thanks to phase II.

**Why this way:** an updater without `dt` can still depend on how often it was called. That cannot be read from its code, but it nearly always shows in the result. What this check cannot see is an updater that changes only a Python variable, such as a counter read in a later play. The setting in "Decisions" and `F5` are for that.

### D. Reuse the old frames

**What:** old frame records taken into the new timeline.

**Why:** a jumped play still has to be scrubbable.

**How:**
1. The new timeline takes over the frame records of a jumped play. They are shared, not copied.
2. The records belong to the old mobjects. At both ends of the play, pair old and new mobjects by their place in the tree, which IV.C found to be equal, and keep the pairs with the segment. A restore translates through them, so `seek()`, `embed()` and undo reach the new mobjects. The camera frame and the effects are paired as well.
3. If a mobject in one of the play's frames has no partner, because it existed only during the play, run the play in full.
4. Pairs go from the oldest recording straight to the newest scene, so ten reloads do not make a chain of ten.

**Why this way:** recording the frames again would mean running them again. Translating at restore costs nothing until someone seeks.

### E. Trust

**What:** ways to turn the feature off, see what it did and test it.

**Why:** a preview may not be wrong without any sign of it.

**How:**
1. `F5` always runs in full. The setting `timeline.fast_forward` is `all`, `no_updaters` or `off`.
2. The log says in one line what happened: `Reused 11 of 13 plays, from line 84 on in full` or `Full replay: getattr with a computed name (line 31)`.
3. A test mode makes a series of edits to every example scene (change a number, insert, delete and move a statement, change a helper, change a `rate_func`), reloads, and compares every frame with a full run.
4. Any error while jumping or pairing leads to a full run.
5. `--fast-reload` keeps working, but is documented as no longer needed. It exists because recording was expensive, and it gives up scrubbing before the playhead. Remove it only if the user asks.

**Why this way:** the danger is a preview that is subtly wrong with no sign of it. It must be easy to rule out for the user and tested on all scenes, not on a few made for it.

**What it does not help with:** an edit to the first lines, scenes where a `dt` updater or `play_bg` runs throughout, and `construct()` itself, which still creates every mobject. With the jumps included, that took 0.2 to 1.3 s in the scenes where every play could be jumped.

**Gate IV:** the edit tests are clean on every example scene, and the reload target is reached. The user edits a scene of their own and decides whether `all` stays the default.

**Result:** measured on 2026-12-26 at 60 fps with an edit in the last play. "Replay" is the whole scene after phase III. "Build" is the reload without a window, median of three. "Save to new scene" is the real reload loop on a window without a surface, so detection and import count but drawing does not. The machine became slower during the day: a plain replay without a timeline took 40 to 50% longer in the later runs. Both are given.

| Scene | Replay | Build, earlier | Build, later | Save to new scene, later | Plays skipped |
| --- | --- | --- | --- | --- | --- |
| `OpeningManimExample` | 6.5 s | 1.5 s | 2.0 s | 1.8 s | 10 of 11 |
| `AnimatingMethods` | 2.9 s | 0.9 s | 1.2 s | 1.1 s | 11 of 12 |
| `GraphExample` | 0.7 s | 0.3 s | 0.4 s | 0.5 s | 13 of 14 |
| `SurfaceExample` | 2.1 s | 1.3 s | 1.7 s | 1.8 s | 5 of 11 |
| `CoordinateSystemExample` | 19.8 s | 1.9 s | 2.3 s | 2.2 s | 13 of 14 |
| `StylesExample` | 18.8 s | 2.0 s | 2.2 s | 1.6 to 2.5 s | 7 of 8 |
| `PBRGallery` | 2.5 s | 3.1 s | 3.4 s | 3.6 s | 0 of 2 |
| `ManyMembersScene` | 1.6 s | 2.1 s | 2.3 s | not measured | 1 of 2 |

- `tests/tools/check_fast_forward.py` makes up to seven edits to each of the 31 example scenes and compares every frame with a run in full, at 10 fps: 207 edits, 26919 frames, no differences. One edit needed a second build.
- `PBRGallery` has background animations throughout. `ManyMembersScene` spends its time on creating 2000 squares. Neither gains anything, and both reload more slowly than they first ran. Why was not looked into; the old scene is in memory as well.
- What is left of a reload is mostly `construct()` itself, which phases VII and IX are about.
- **Not tested yet:** a real window.

What differs from the text above:

- Old frames are carried over at once into frames of the new scene, which share the buffers (`_engine/carry.py`), instead of being translated at every restore. Nothing leads back to the old scene, and seeking, undo and `embed()` need no path of their own.
- The last two frames of a jumped play are computed rather than one, since some updaters lag a frame behind.
- A mobject which is there only within a play does not stop the jump unless it is at the top level of the scene. A seek shows a stand-in for it.
- If a play starts in another way than recorded although the code before it is the same, a skipped updater left something behind. The build then starts again with all skipped plays that had updaters in full. This finds most of what IV.C says the check cannot see. What it misses is a variable first read after the edit.
- Doubtful code (IV.A, step 4) stops the jumps from the statement which reaches it, not everywhere, and only if a name outside `construct()` changed.
- These run in full as well: plays which use random numbers or last at most two frames, `Succession`, `PhaseFlow`, `FieldLines`, own animation classes which override an `interpolate` method (unless they set `needs_every_frame = False`), and everything after a fourth restart.

---

## Phase V. Scrubbing without touching the scene

**What:** recorded frames drawn without restoring the scene.

**Why:** showing a recorded frame today means writing it into the live Python scene and reading it out again. If the renderer can draw the record itself, a seek costs almost nothing, and the timeline can show one moment while `construct()` works on another. Phase VI needs exactly that.

**Order:** `PLAN.md` phases IV-C to VI change the same files (`rust_backend.py`, `renderer.rs`). Start this phase between two phases of that plan, not during one.

**How:** split drawing in two (A), record display lists (B) and use them for playback (C).

**Why this way:** live drawing, written frames and playback then share one path.

### A. Split drawing in two

**What:** drawing split into `collect` and `submit`.

**Why:** a display list from anywhere can then be sent to the renderer.

**How:**
1. Split `RustEngineRenderer.draw` into `collect`, which turns mobjects into a display list, and `submit`, which sends a display list to Rust. No change in behavior.
2. The list holds what `draw` reads from mobjects now: uid, material, flags, z order, textures, sky, voxel volume, whether screen GI and ray tracing are wanted.
3. Whatever depends on the preview's switches (ray tracing, effects, tone curve, quality) is decided in `submit`, so toggling them works on a recorded frame.

**Why this way:** live drawing, written frames and playback then share one path, so a new renderer feature cannot work in one and be missing in the other.

### B. Record display lists

**What:** a display list stored with every frame.

**Why:** drawing a record needs everything which `draw` reads from mobjects.

**How:**
1. Capture stores the display list with the frame. It is built again only when the tree, an attribute record or a texture changed (including `depth_test`, `texture_filter` and shader replacements, see III.B); otherwise the previous one is shared.
2. Each entry refers to its blobs, and the blob id is the version. Rust uploads only blobs the GPU does not hold yet.
3. Store the camera pose, render state, effect settings and scene time with it.
4. Drawing computes the frame uniforms from that pose plus the mouse-navigation offset, so moving the view on a paused frame still works.
5. Textures that change over time (`VideoFrames`) store which image they show. If that is not possible, the frame is marked as needing the live scene.

6. Frames reused by phase IV keep their display lists, since these no longer refer to mobjects.
7. Drawing ids must be unique in the whole process, not per camera, so that lists from before a reload can still be drawn.

**Why this way:** resolving colors, points and materials ahead would make bigger records. Blobs are already in the layout the shaders read.

### C. Playback and scrubbing use them

**What:** playback and scrubbing which leave the scene alone.

**Why:** restoring the scene for every frame is the cost to remove.

**How:**
1. The timeline gets a playhead of its own. Playback, scrubbing and stepping draw records and leave the scene alone.
2. Whoever needs the live scene asks for it, and only then is the frame restored: the public `Scene.seek()`, `embed()`, undo, and selecting mobjects in `InteractiveScene`.
3. `reset_history()` is still called on jumps and not during playback.

**Why this way:** always restoring in the background would be simpler to reason about, but costs what this phase removes.

**Gate V:** scrub target reached. Drawing a record gives the same pixels as drawing the restored scene, on all golden scenes. The user scrubs in a real window, including ray-traced and voxel scenes.

**Result:** measured on 2026-12-26 at 60 fps, median of 30 frames. "Seek" restores the scene, as every playback frame did before. "Show" finds the recorded frame and lists what to draw, up to where the renderer takes over.

| Scene | Members | Seek, playing | Show, playing | Seek, jumping | Show, jumping |
| --- | --- | --- | --- | --- | --- |
| `OpeningManimExample` | 596 | 0.72 ms | 0.19 ms | 0.48 ms | 0.14 ms |
| `AnimatingMethods` | 202 | 0.46 ms | 0.20 ms | 0.47 ms | 0.20 ms |
| `GraphExample` | 122 | 0.09 ms | 0.03 ms | 0.16 ms | 0.06 ms |
| `SurfaceExample` | 137 | 0.19 ms | 0.34 ms | 0.32 ms | 0.42 ms |
| `CoordinateSystemExample` | 253 | 0.28 ms | 0.07 ms | 1.45 ms | 0.22 ms |
| `StylesExample` | 178 | 1.68 ms | 0.46 ms | 2.68 ms | 0.13 ms |
| `PBRGallery` | 29 | 0.54 ms | 0.08 ms | 0.52 ms | 0.08 ms |
| `ManyMembersScene` | 2013 | 0.51 ms | 0.42 ms | 0.52 ms | 0.42 ms |

- "Show" also covers listing the mobjects, which came on top of a seek before, so the two columns do not measure quite the same. `SurfaceExample` is the one scene where "show" is the larger number.
- Pixels of recorded and restored states are equal on all 24 golden scenes with an animation added, on a voxel scene and on one which changes lights, exposure, sky and effects (`tests/test_golden_renders.py`). By hand: the 31 example scenes at up to eight frames each, and frames taken over by a reload in six scenes.
- This comparison found an older bug, fixed since: restoring a state brought back the settings of effects but not which effects there were, so in `PosterizeExample` five frames showed an effect before it was added. States now record every effect, also those without settings.
- Live drawing did not get slower: 1.8 to 1.2 ms of CPU for much text, 7.6 to 6.0 ms for 800 shapes.
- **Not tested yet:** a real window.

What differs from the text above:

- Display lists are not stored with the frame. The records of phase III already hold everything, so the list is made from them when a frame is drawn. Recording costs nothing more, and frames taken over by a reload work without a path of their own.
- The last frame is always the scene itself, not a record. The live run goes on from there, and a finished scene can be changed there.
- Records are only drawn from the loops of the window. Without one, and in `embed()`, seeking restores the scene as before.
- The scene is still restored at every frame if something could react to the user there: mouse or key listeners, own `on_mouse_*` or `on_key_*` methods, `always_update_mobjects`, or a selection. Those scenes gain nothing.
- Types which are recorded as copies, such as `FieldLines`, are drawn from the copy.

---

## Phase VI. Building ahead

**What:** a preview which plays while the scene is still being built.

**Why:** after phase V the picture no longer depends on where `construct()` is. The preview can show one moment while the scene is being built at another.

**How:** build ahead on first launch (A), then treat the rest of a reload the same way (B).

**Why this way:** recorded frames can be drawn from the same thread which builds them.

### A. Build ahead on first launch

**What:** playback and scrubbing during the first build.

**Why:** nothing has to wait for the whole scene to be built.

**How:**
1. The frame loops in `progress_through_animations` and `wait` record a frame, then call `pump()` from phase II. If the next picture is due, it handles window events and draws the frame at the playhead. Otherwise it returns at once.
2. Playback starts with the first frame. If it reaches the end of what is built, it waits there and continues by itself.
3. The transport bar shows how much is built. Scrubbing works anywhere in it.
4. Sound added later joins the running audio player.
5. Some calls need the user at that very moment: `embed()`, `presenter_mode`, and `wait` with a `stop_condition`. There, building stops until playback has caught up, then runs live as today.
6. Scenes that react to the mouse in `construct()` can opt out with a class attribute.

**Why this way:** a second thread would keep the window smooth during slow statements, but Python scene code is not thread-safe and the GIL limits the gain. One slow statement still blocks the window, as it does now.

### B. The rest of a reload

**What:** a reload which switches as soon as the playhead is reached.

**Why:** the part behind the playhead can be built as on a first launch.

**How:** switch as soon as the new timeline reaches the playhead, instead of at the end as in II.A. The part behind it is built as on a first launch. The old preview during a reload is drawn from its records too, and the old scene can be released at once. This removes the case of mobjects shared by two scenes.

**Why this way:** one loop then serves the first launch and the reload.

**Gate VI:** in a real window: scrubbing and playback stay smooth while a long scene is being built, and slides, sound, `embed()` and presenter mode still work.

**Result:** `SceneTimeline.detached` marks a playhead which moves apart from the scene, and `SceneTimeline.pump` serves it from the frame loops. `tests/test_reload.py` covers building ahead, the early switch, `wait_until` and errors on both sides of the playhead. **Not tested yet:** a real window, sound, a real `embed()` shell, and how smooth it stays; nothing was measured.

What differs from the text above:

- Slides mode is not built ahead: it presents a slide once the whole scene is there, as before. Neither are `-n`, `-e`, `-w`, presenter mode and skipped scenes.
- `self.pause()`, `self.seek(...)` and the like in `construct()` also wait for playback, and the scene stays live from there on.
- A window event cannot change mobjects while the scene is built ahead: undo and the tools of `InteractiveScene` wait. Mouse and key listeners still act, on the scene at the end of the build, which is what `build_ahead = False` is for.
- The old scene is not released at once. Its window and sound are, but its timeline is kept until the build ends, for phase IV to take plays from. A build which is interrupted passes it on.
- The transport bar shows a `+` after the total time until the scene is built.
- An error after the switch leaves what was built of the new scene on screen, not the old preview, which is gone by then. The same holds on a first launch.

---

## Phase VII. Faster replays

**What:** less Python time in the scenes themselves.

**Why:** with recording nearly free, the scene's own Python time is what is left. It also decides how fast videos render and how far ahead phase VI can build.

**How:** fix the known hot spots (A), then profile again (B).

**Why this way:** measured hot spots come first, and a second look decides when to stop.

### A. Known hot spots

**What:** fixes for the hot spots which profiles showed.

**Why:** they take much of the replay in the slowest scenes.

**How:** fix these, measured with a profiler, which inflates the times:

| Where | Found in | Fix |
| --- | --- | --- |
| Hatching of `ColoredPencilStyle`, `_make_hatches` | 18 of 32 s in `StylesExample` | Rebuild only when the outline or the style changed. Look at a Rust version if that is not enough |
| `Mobject.become` and `copy` | 21 and 16 of 38 s in `CoordinateSystemExample` (they overlap) | Skip members that are already equal; keep the submobjects instead of replacing them |
| `_descriptor(dtype)` in `_engine/storage.py`, which builds JSON for every attached array | About 3 of 38 s in `CoordinateSystemExample` | Cache it by dtype |
| `refresh_links` | About 2 of 38 s in `CoordinateSystemExample` | Update only the links that changed |

The `_descriptor` cache and the hatching fix are small and independent of everything else. They can land right after phase 0.

**Why this way:** each is a fix inside one function, measured with a profiler.

### B. Look again

**What:** another round of profiling.

**Why:** fixing the largest hot spots shows what is behind them.

**How:** profile the five slowest scenes after VII.A and fix what stands out. Stop when no single function takes more than about 10%.

**Why this way:** these are improvements inside existing functions. Moving animations to Rust would go further, but is a project of its own and would limit what Python scenes can do.

**Gate VII:** the numbers with and without the changes, for every example scene. Goldens unchanged.

**Result:** a replay without recording and with drawing off, in seconds, on the development machine. One run each, so differences of a few tenths are noise. Every play of all 31 scenes ends in the same state as before the changes.

| Scene | Before | After |
| --- | --- | --- |
| `CoordinateSystemExample` | 17.3 | 13.7 |
| `StylesExample` | 17.3 | 9.2 |
| `TypstStress` | 8.3 | 7.0 |
| `OpeningManimExample` | 5.5 | 5.3 |
| `UpdatersExample` | 5.5 | 5.1 |
| `ImplicitSurfaceExample` | 2.4 | 2.4 |
| `AnimatingMethods` | 2.3 | 2.0 |
| `PBRGallery` | 2.2 | 2.2 |
| `TexTransformExample` | 1.8 | 1.7 |
| `SurfaceExample` | 1.8 | 1.7 |
| `TextExample` | 1.3 | 1.2 |
| `FieldLinesExample` | 1.1 | 1.1 |

The other 19 scenes take under 1 s and did not change. With recording, `StylesExample` went from 18.6 to 10.1 s and `CoordinateSystemExample` from 20.6 to 16.1 s (`phase7` in `benchmarks/timeline_baseline.json`).

What was done:

- The dtype descriptor of `_engine/storage.py` is cached. It was also a large part of what `copy` cost.
- `ColoredPencilStyle` finds and builds all strokes of a hatch direction at once, with the random numbers drawn in the same order.
- `Mobject.become` no longer assigns a plain attribute which already holds the very same object.

What differs from the text above:

- Hatching is still rebuilt when only the outline changes. What is left is mostly making the hatch mobjects, so reusing the points would save under 1 s of `StylesExample`, and reusing the mobjects means tracking every change made to them.
- `become` still pads the shorter family with copies, and `refresh_links` still syncs every link. In `CoordinateSystemExample` the cost is `always_redraw` making a new `DashedLine` every frame, about 35 dashes each. Going further changes what `become` does to the family of its argument.
- In the five slowest scenes no single function takes more than about 10% of its own time, which is where VII.B stops.

---

## Phase VIII. Memory budget

**What:** a limit on the memory the recorded frames take.

**Why:** `PBRGallery` uses 882 MB for 6 seconds, because moving surfaces give new points for every frame. A minute of that does not fit in memory. Two timelines during a reload double it.

**How:** measure and compress (A), then spill to disk (B).

**Why this way:** every frame stays exact, and scenes below the budget pay nothing.

### A. Measure and compress

**What:** counted and compressed blobs.

**Why:** moving surfaces record far more than fits in memory.

**How:**
1. Count the bytes of live blobs, and show them in the `F12` panel.
2. Try LZ4 on the blobs of three heavy scenes, plain and as the difference from the previous frame. Record size and speed, then choose.
3. Past the budget, a Rust thread compresses blobs, farthest from the playhead first. It works on Rust memory only and never needs the GIL.
4. Both timelines count toward the budget during a reload. This replaces rule 6 of II.A.
5. Decompress ahead of the playhead during playback.

**Why this way:** the codec is chosen from measurements, and the work stays off the GIL.

### B. Spill to disk

**What:** a temporary file for what is still past the budget.

**Why:** compression alone may not be enough.

**How:** if compressed blobs still exceed the budget, write them to one temporary file, deleted at exit. The budget is `timeline.memory_budget_mb` in the configuration.

**Why this way:** every frame stays exact, and scenes below the budget pay nothing. Storing transforms instead of points would shrink `PBRGallery` much more, but needs a change in how mobjects move. It is worth its own plan if compression turns out poor.

**Gate VIII:** `PBRGallery` stretched to 60 s stays within the budget and still plays smoothly. **The user decides whether phase IX is still worth doing**, looking at how fast reloads are by then.

**Result:** the codec was chosen on 2026-12-27 with the recorded buffers of three scenes, LZ4 on up to about 1500 buffers of each:

| Ratio | `PBRGallery` | `SurfaceExample` | `OpeningManimExample` |
| --- | --- | --- | --- |
| Plain | 4.8 | 2.1 | 2.5 |
| Bytes grouped by position in each word | 3.1 | 1.8 | 2.5 |
| XOR with the record before | 7.8 | 4.5 | 5.5 |
| XOR with a keyframe, every 16 records | 7.3 | 4.0 | 4.9 |

The keyframe variant is in use: a record before would have to be unpacked through the whole chain, a keyframe is one step. LZ4 did 1 to 3 GB/s either way.

`PBRGallery` stretched to 60 s (3601 frames, 8390 MB recorded), without a window. "Playback" reads every buffer of each frame at 60 fps, as the renderer does, but draws nothing:

| Budget | Peak in memory | On disk | Recorded in | Playback per frame, median / 99% / max | Jump, median |
| --- | --- | --- | --- | --- | --- |
| 2048 MB | 2126 MB | none | 33 s | 0.7 / 9.3 / 17.9 ms | 3.8 ms |
| 512 MB | 604 MB | 677 MB | 35 s | 0.7 / 9.2 / 15.0 ms | 4.0 ms |

The peak is above the budget since the thread which packs runs beside the recording. **Not tested yet:** a real window.

What differs from the text above:

- "Farthest from the playhead" is found by listing the recorded states in order of distance from it (`SceneTimeline.keep_memory_budget`), at most every quarter second and only past the budget.
- The budget counts the recorded buffers, not the Python objects beside them.
- Buffers below 256 bytes, and those which LZ4 shrinks by less than a tenth, are not compressed.

---

## Phase IX. Resume at the edit (optional, parked)

**What:** a `construct()` which continues from a saved state at the edit.

**Why:** phase IV leaves two costs: `construct()` still creates every mobject before the edit, and plays with `dt` updaters or `play_bg` still run in full. Continuing from a saved state avoids both.

**Why it is parked:** it rewrites `construct()`, saves everything reachable from the scene and patches live classes, to win what is probably a second or less in most scenes. Take it up only if scenes with `dt` updaters stay too slow after phase VII.

**Size:** an estimated 1000 to 1500 lines of Python in a module of its own, `phanimlib/scene/resume.py`, plus tests. Little or no Rust.

**What it does not help with:** an edit to the first lines reruns everything, and an edit inside a loop restarts at the top of that loop.

**How:** a `construct()` that can continue (A), checkpoints (B), finding the first affected statement (C) and trust (D).

**Why this way:** saving state between statements leaves the user's scene code as it is written.

### A. A `construct()` that can continue

**What:** a compiled `construct()` which can start at any top-level statement.

**Why:** resuming has to begin in the middle of `construct()`.

**How:**
1. Compile `construct()` from its syntax tree with a guard around each top-level statement, so that it can start at statement `k`.
2. Declare its local variables as `nonlocal` in an outer function, so they live in cells that belong to us. New code gets the old cells.
3. A call to a helper method such as `self.part_two()` is one statement at first. Resuming inside helper methods can be added later.

**Why this way:** lambdas and updaters made before the edit hold references to those cells, so they see new values as if nothing had happened. A prototype confirmed this with a lambda, a nested function that uses `nonlocal`, a list comprehension and `super()`. Running each statement with `exec` in a dict is simpler but breaks `nonlocal` and `super()`.

### B. Checkpoints

**What:** saved states between statements.

**Why:** resuming needs the state as it was at that statement.

**How:**
1. Between two statements, walk everything reachable from the scene, the locals, closures and the globals of user modules, and note the content of every object that can change: `__dict__`, lists, dicts, sets, cells, arrays. Arrays go to the blob store, so unchanged ones are shared.
2. Include the state of `random` and NumPy, event listeners, sound and running background animations.
3. Restoring writes the content back into the same objects. Mobject links and versions go through the Rust store, so the renderer notices.
4. If the walk meets an object it does not know (an open file, a running generator, a library object without a readable state), there is no checkpoint here. Reloads use an earlier one.
5. Take a checkpoint only if at least 250 ms of replay passed since the last.

**Why this way:** copying the state would give new objects, and closures would still point at the old ones. Writing back in place keeps every reference valid. The walk took 1 to 41 ms in eight example scenes (770 to 27,760 objects), and saving the contents will add to that, hence the 250 ms. Forking the process is not available on Windows.

### C. Find the first affected statement

**What:** the statement from which the replay resumes.

**Why:** everything before it can be kept.

**How:**
1. Use the comparison of IV.A, and its rules for when to run in full.
2. Replace only the changed definitions inside the existing modules, so that old objects keep matching their classes.
3. Resume from the last checkpoint before the affected statement. Cut the timeline, slides and sound there. Frames before it are kept as they are.

**Why this way:** both phases ask the same question, so there should be one answer in the code.

### D. Trust

**What:** ways to turn resuming off, see what it did and test it.

**Why:** a resumed preview can be wrong without any sign of it.

**How:**
1. `F5` always replays in full. A setting turns resuming off.
2. The log says in one line what happened: `Resumed at line 84` or `Full replay: getattr with a computed name (line 31)`.
3. The edit tests of IV.E run with resuming on.
4. If restoring or patching raises an error, replay in full.

**Why this way:** the danger of this phase is a preview that is subtly wrong with no sign of it. It must be easy to rule out for the user and tested on all scenes, not on a few made for it.

**Gate IX:** the edit tests are clean on every example scene, and saving to the new picture takes 0.3 s plus the statements that must run again. If the comparison keeps finding differences, leave the phase off by default or drop it. Nothing else depends on it.

---

## After each phase

1. Run the checks in the root `AGENTS.md`. Phases III, V and VIII touch Rust, and phase IV may for the comparison; phase V also needs the goldens.
2. Update the status table and write the new benchmark numbers beside the old ones.
3. Update what changed for users in `USAGE/preview-and-hot-reload.md`, and `STRUCTURE.md` for new files.
4. Move rules that a test cannot hold into the nested `AGENTS.md` files. Remove those that no longer apply, such as the shell rules after phase III.
5. After phase III, remove P-02 from `BUGS.md`.

## Risks

| Risk | Phase | Answer |
| --- | --- | --- |
| A change to a mobject is missed and an old value is shown | III | Buffers are compared byte by byte; attributes run in check mode against the old code |
| A scene relied on updaters running during a seek | I | Live and interactive scenes still update. Listed in the release notes |
| New renderer features read mobjects and are missing in playback | V | One path for live drawing and playback, compared on the goldens |
| Building ahead breaks scenes that expect real time | VI | Automatic for `embed()`, presenter mode and `stop_condition`; an opt-out for the rest |
| The old scene and the one being built disturb each other | II | The table in II.A, only one camera draws, and seeking runs no updaters since phase I |
| Old and new timeline together use too much memory | II, VIII | Drop the old one past 2 GB until phase VIII, then both count toward the budget |
| A jumped play leaves a wrong state | IV | Every end is compared with the recording, `F5`, a setting, and frame-by-frame tests |
| Resuming gives a wrong preview | IX | Full replay when in doubt, `F5`, and frame-by-frame tests. The phase is optional |

## Not part of this plan

- Quality differences between the preview and the video.
- Running `construct()` in another thread or process.
- Reloading by itself when an image, sound or model file changes without a code change. `F5` covers it.
- Moving animations or updaters to the GPU.
