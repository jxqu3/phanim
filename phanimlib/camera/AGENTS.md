# AGENTS.md

Camera invariants. Read before changing `phanimlib/camera/`.

- The camera frame is scene state and has the output's aspect. The window must
  never change it: timeline snapshots would bring the old shape back. A window of
  another aspect only expands the view of the frame being drawn
  (`Camera._get_view_expansion`), so anything that maps window pixels to the scene
  has to include that expansion.
- `capture_state` lends the camera the settings and effects of a recorded state only while
  the picture is drawn. Presenting comes after, since it handles events. Code for the
  picture on screen starts from `_get_shown_frame()`, not from `frame`.
- Camera code depends on the `Presenter` protocol (`_presenter.py`), not
  `Window`. With a window, the renderer shares its GPU device and presents the
  texture directly; RGBA readback is the headless/video/test path.
