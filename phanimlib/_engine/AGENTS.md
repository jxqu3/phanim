# AGENTS.md

Engine wrappers and snapshot storage. Read before changing
`phanimlib/_engine/`. Timeline state restore lives in
`phanimlib/scene/AGENTS.md`.

- Snapshots intern buffers by content (`phanim-core::snapshot`), and
  `_engine/snapshot.py` builds shells that reuse unchanged subtrees. Types
  customise via `_snapshot_native_shell`, `_snapshot_extra_equal`,
  `_snapshot_finish_shell`; subclasses overriding `copy`/`looks_identical` use
  the generic copy path. Extra ndarray/scalar attributes are compared and
  restored; updater/animation flags are excluded.
- Shells hold a weak `_snapshot_source` so reordered trees (`sort`, `shuffle`)
  seek back to the right child. Do not replace it with a handle or index.
- Snapshot lifetime is owned by `_SnapshotLease`; never run its finalizer by
  hand while arrays can still read the blobs.
- `Matrix`'s parallel containers (`rows`, `brackets`, etc.) are remapped in
  both `copy` and `_snapshot_finish_shell`; do the same for new containers.
- `_engine/geometry.py` fast paths return `None` to fall back to Python; keep
  input dtype behaviour.
- `try_lower_function` probes programs and returns `None` to keep the Python
  callback. The evaluators live in `crates/phanim-expr`; read
  `crates/AGENTS.md` before changing either side.
