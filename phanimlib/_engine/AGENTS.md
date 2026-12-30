# AGENTS.md

Engine wrappers and snapshot storage. Read before changing
`phanimlib/_engine/`. Timeline state restore lives in
`phanimlib/scene/AGENTS.md`.

- `frames.py` records a scene state as one Rust `TimelineNode` per root. A member
  whose buffers and attributes did not change shares its node with the last frame.
  Buffers and ndarray attributes are always compared by content. Other attributes
  are only looked at after `Mobject.__setattr__`, so code which writes into
  `__dict__` or changes a list or dict in place has to call
  `_note_changed_attributes()`. The renderer relies on this for live mobjects too.
- An attribute animations write at every frame belongs in `_UNTRACKED_ATTRS`, if
  it neither changes the picture nor has to be restored.
- State beyond buffers and plain attributes goes through the `_timeline_extra`
  methods. Where it names other mobjects, `_timeline_extra_for` has to translate it
  for a reload. A type which overrides `copy`, `become` or `looks_identical` is copied in
  full at every frame, along with the root which holds it.
- Nodes are found by engine handle, which is never given out twice. They hold other
  mobjects weakly, so a child can be gone when its frame is restored: a stand-in
  then takes its place, never a child which belongs to another frame.
- Nodes are Python objects for the garbage collector. Holding attributes in plain
  Rust structures instead would leak whole scenes. Do not call into Python or drop
  a Python reference while a lock of `timeline.rs` is held.
- The renderer draws these nodes without the mobjects (`renderer/display_list.py`). What it
  reads of the attributes is kept on their record (`AttributeRecord.look`), so it may not
  depend on buffers, on other mobjects or on the preview's switches.
- Past `timeline.memory_budget_mb`, a Rust thread packs buffers and moves them to a file.
  It only sees blobs and never takes the GIL. `SceneTimeline.keep_memory_budget` tells it
  what is needed soonest, so a new holder of states which are shown often belongs there.
- Frames far from the playhead are packed into a `TimelineChunk`: one table for up to 64 of
  them, with the attributes and what never changes beside it. `SceneState._entries` unpacks
  the whole chunk, and `keep_memory_budget` closes it again. So do not read the records of
  all frames in a loop, and do not expect a node to be the same object the next time: only
  `same()`, handles and blob ids hold. Code which has to go through
  a whole timeline uses `SceneTimeline._records_by_distance`.
- A blended buffer is recorded as a recipe: its two ends, how far along, and the
  `BlendRules` it was made by. What a blend leaves is only a hint, and its bytes are
  compared at capture, so code may write over a blend. A few misses in a row end the
  recipes of that animation. This only works while `BlendRules` in `phanim-core` is the
  one implementation: do not blend whole arrays elsewhere. After a change here, run
  `tests/tools/check_recipes.py`.
- `_engine/geometry.py` fast paths return `None` to fall back to Python; keep
  input dtype behaviour.
- `try_lower_function` probes programs and returns `None` to keep the Python
  callback. The evaluators live in `crates/phanim-expr`; read
  `crates/AGENTS.md` before changing either side.
