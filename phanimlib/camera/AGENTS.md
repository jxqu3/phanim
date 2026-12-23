# AGENTS.md

Camera invariants. Read before changing `phanimlib/camera/`.

- The camera frame follows the window aspect; pixel mapping uses
  `FRAME_HEIGHT * window aspect`, never a fixed `FRAME_WIDTH`.
- Camera code depends on the `Presenter` protocol (`_presenter.py`), not
  `Window`. With a window, the renderer shares its GPU device and presents the
  texture directly; RGBA readback is the headless/video/test path.
