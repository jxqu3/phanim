# AGENTS.md

Scene and timeline invariants. Read before changing `phanimlib/scene/` or any
code that snapshots and restores scene state. Snapshot shell mechanics live in
`phanimlib/_engine/AGENTS.md`.

- State outside mobjects needs its own snapshot: effects implement
  `_timeline_state()`/`_restore_timeline_state()`. Which effects there are, and their
  order, is part of every state too. A camera setting that
  changes how a frame looks (lights, ambient, shadows, tone curve, exposure,
  background) belongs
  in `RenderState` (`camera/render_state.py`), whose fields are all restored.
- Zone state outside `submobjects` (e.g. `subzones`) must be handled in
  timeline restore, `Zone.become` and `Zone._snapshot_extra_equal`;
  `Zone.copy` shallow-copies `subzones`. Subzone scales multiply through
  parents.
- `play_bg` animations advance only via `_progress_background_animations(dt)`
  (any new frame loop must call it) and jump to their end when `construct` ends.
- `camera_follow` is one frame updater (so seeking restores it) that eases pose
  and tracks the target; a new follow stops the previous one.
- `CameraFrame.interpolate` slerps the sign-aligned orientation quaternion;
  a plain lerp can hit the zero quaternion.
- A timeline frame with `in_video` is what the video got and is never replaced
  by the state between two plays; that one is the segment's or slide's
  `start_state`. Never run scene updaters on a restored frame.
  `tests/test_timeline_frames.py` holds both.
- Playback and scrubbing in the window draw recorded states (`SceneTimeline.shown_state`)
  and leave the scene at its last frame, `scene.time` included. Code which can run
  meanwhile (window events, anything called from `draw_frame`) and wants the mobjects as
  they are on screen calls `timeline.give_shown_state()` first. Whatever lets a scene
  react to the user in a frame of the past belongs in `Scene._needs_shown_state`.
- A preview builds ahead of its playhead (`SceneTimeline.detached`): the scene is the
  frontier of the build, not what is on screen. Nothing the user does may write into it
  then, or the frames after would hold it; window handlers which change mobjects return
  while `timeline.detached`. Code of `construct()` which needs the user calls
  `timeline.live()` or `stop_building_ahead()` first. A new frame loop draws through
  `Scene.draw_frame`, which pumps the window.
- `camera.fps` is the video's and sets how the scene steps. The preview window
  loops at `timeline.WINDOW_FPS`; use `SceneTimeline._frame_dt()` for pacing.
- An updater also runs on the copies an animation makes of its mobject, before
  the mobject itself. State kept in a closure must allow for that.
- Slides store their own `end_state`. In slides mode, `draw_frame` skips
  drawing while `timeline.is_live`.
- During a reload two scenes exist (`reload.py`). The old one, the window's
  `KeptPreview`, keeps drawing its records while the new one is built up to the
  playhead, and only one of them may draw. Its mobjects may be the new scene's too.
  After the switch `FastForward` still holds it, or an older one, for its timeline only. State which assumes a single scene (window, renderer generation,
  event listeners, random numbers, `run.current_scene`) changes hands in
  `KeptPreview.hand_over` or `_in_charge`; add new shared state there. While
  `Scene._reload_state` is set nobody can see or answer the scene, so nothing may
  wait for input: call `Scene._go_live()` first. `tests/test_reload.py` drives
  the whole loop without a window.
- A reload takes the frames of plays an edit cannot affect from the old timeline
  (`fast_forward.py`). It computes only their last two frames, so what changes from
  frame to frame in a new way (another frame loop, state outside mobjects) needs a
  reason in `FastForward._why_not`, or a comparison in `_engine/carry.py`. Frames
  taken over must not lead back to the old scene, or it is never freed. After a
  change here or there, run `tests/tools/check_fast_forward.py`.
- An animation of the library which builds on its own last frame sets
  `needs_every_frame = True`.
- `code_changes.py` matches names only. When unsure it must say "affected".
- Hot reload reloads only modules whose source signature changed, from source
  rather than `.pyc`. `--fast-reload` still replays `construct()` but records
  only from the old playhead (`SceneTimeline.record_from`), always keeping the
  final frame.
- The profiler (`profiler.py`) splits the time between two pictures into playback, building and
  waiting. A new loop has to say which it is: `profiler.playing()` around breaks of a build,
  `profiler.waiting()` around a sleep, `end_loop()` once a round, and `stop_building()` where the
  scene goes live. Per-frame work without a section only shows up in what its parent has left over.
- The inspector (`inspector.py`) only reads, and only for the tab on screen. It must not call
  `give_shown_state()` or anything else that changes the scene, and does work for closed rows only
  while searching.
