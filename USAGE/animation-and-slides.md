# Background animations and slides

## Background animations

`self.play_bg(...)` starts an animation and returns at once. Later `play` and
`wait` calls move the background animation forward at the same time as the
foreground animation. It takes the same arguments as `self.play(...)`,
including `run_time`, `rate_func`, and `lag_ratio`:

```python
square = Square()
circle = Circle().shift(UP * 2)
self.add(square, circle)

self.play_bg(square.animate.shift(RIGHT * 4), run_time=4)
self.play(circle.animate.shift(DOWN * 2), run_time=1)
self.wait(3)
```

Each timeline frame records the current state of the background animation, so
seeking shows the same in-between states as a render. If `construct` ends while
an animation is still running, the animation jumps to its final state.

## Slides

Mark each slide with `self.add_slide()`. Pass a zone name to move the camera to
that zone at the start of the slide, without a separate `go_to_zone` call:

```python
class Lesson(Scene):
    def construct(self):
        first = self.add_zone("first", move_camera=False)
        first.add(Text("First slide"))
        second = self.add_zone("second", move_camera=False)
        second.add(Text("Second slide"))

        self.add_slide("first")
        self.wait(1)
        self.add_slide("second", camera_direction=OUT, run_time=1.0)
        self.wait(1)
```

`self.add_slide(zone=None, camera_direction=None, run_time=1.0, animate=True, label=None)`
records a slide boundary at the current scene time. If `zone` is given, the
camera moves to that zone with the same options as `go_to_zone`, and
`camera_direction` sets the viewing direction (`OUT` by default). `direction`
is an alias for `camera_direction`. Content before the first `self.add_slide()`
call is kept as an implicit first slide.

Preview the scene as a slide deck with `--slides`:

```sh
uv run phanim --slides path/to/scenes.py Lesson
```

In slides mode the scene builds its timeline off-screen, then the preview starts
with the first slide and pauses at the end of each slide. It does not play the
whole scene before you can navigate. `right` or `space` advances to the next
slide, `left` goes to the previous slide, `home` and `end` go to the first and
last slide, and `[` and `]` also step between slides. A slide with no animation
is shown as a still.

You can also call `self.next_slide()` and `self.previous_slide()` from code.
