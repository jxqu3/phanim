# AGENTS.md

Shared Rust-tree invariants. Read before changing `crates/phanim-expr` or
`crates/phanim-import`. `crates/phanim-render/AGENTS.md` covers rendering and
`crates/phanim-window/AGENTS.md` covers the window host.

- `phanim-expr` keeps NumPy semantics (floored `%`, operand-returning
  `and`/`or`, NaN-propagating min/max), implemented separately in the general
  and flat evaluators: change both. Python lowers into it from
  `phanimlib/_engine/expr.py`.
- The Rust importer rounds path points through float32, except for Typst.
  `Typst` scales stroke widths with its points, and its `color=None` keeps
  Typst fills. Keep `_document` (`phanimlib/mobject/typst_mobject.py`) and
  `typst_document_source` (Rust) in step; keep bundled fonts unmodified (OFL).
