# Zones and camera control

## Zones and subzones

A zone is a named region of the scene. `self.add_zone(name)` creates one beside
the previous zone and moves the camera to it. The camera views the zone from
`OUT` by default. Add objects with `zone.add(...)` or animate them with
`zone.play(...)`. `self.go_to_zone(name)` moves the camera back to a zone.

A subzone is a smaller region inside a zone. Call `zone.add_subzone(scale, offset)`
with the apparent zoom factor and an offset from the zone origin:

```python
zone = self.add_zone("lesson")
zone.add(Circle(radius=3, color=BLUE))

detail = zone.add_subzone(2.0, RIGHT * 1.5)
detail.add(Dot(color=YELLOW))

self.go_to_subzone(detail)
self.go_to_subzone(zone, "lesson.subzone0")
self.go_to_subzone("lesson", "lesson.subzone0", camera_direction=OUT)
```

`add_subzone(scale=1.0, offset=ORIGIN, name=None, move_camera=True, run_time=1.0, camera_direction=None, direction=None, animate=True)`
creates a `Subzone` group. `scale=2` makes the subzone look twice as large and
moves the camera closer. The camera views the subzone from `OUT` by default.
Pass `camera_direction` (or `direction`) to view it from another direction, like
zones do.

The subzone scales each object you add with `subzone.add(...)` or
`subzone.play(...)` by `1 / scale`. For `scale=2`, the object becomes half its
size. The camera zoom makes it look like the size you wrote. A subzone can
contain more subzones, and their scales multiply. A child of a nested subzone is
scaled by the product of all the scales above it.

`self.go_to_subzone(...)` takes a subzone object or unique name, or a zone name
and a subzone name. It also accepts `camera_direction` (default `OUT`),
`direction`, `run_time` and `animate`. `zone.go_to_subzone(...)` moves to a
subzone of that zone.
Going back to a zone with `go_to_zone` restores the zoom level that zone had
when it was created.

## Camera keyframes

`camera_keyframe` sets the camera pose at a time on the scene clock. The camera
moves between the poses on a smooth curve. You do not need a `play` call: the
camera moves during any `wait` or animation that covers that time.

```python
class OrbitScene(ThreeDScene):
    def construct(self):
        self.add(SpaceSkybox())
        self.add(Sphere(radius=1.5, color=BLUE))

        height = self.frame.get_height()
        self.camera_keyframe(0.0, theta=-30, phi=70, height=height)
        self.camera_keyframe(3.0, theta=90, phi=45, height=height * 0.7)
        self.camera_keyframe(6.0, theta=210, phi=75, height=height)
        self.wait(6)
```

The arguments:

- `time` is a time in seconds on the scene clock. `None` means the current time.
- `theta`, `phi` and `gamma` are the Euler angles in degrees, as in
  `frame.reorient`. `phi` is the polar angle.
- `center` moves the point the camera looks at. `height` changes the zoom.
- Give only the parts that this keyframe must hold. A part that is not given
  keeps the value of the keyframes around it. A part that no keyframe gives is
  never touched by the track.

How it behaves:

- The pose depends on the scene time alone. A seek in the timeline shows the
  same camera as a render, and a hot reload keeps the same camera.
- Each part is held at its first keyframe value before that time, and at its
  last value after it. The camera does not move before the first keyframe.
- Turns take the shorter way around. To turn a full circle, add a keyframe at
  the half turn, for example 0, 180 and 360 degrees.
- Keyframes can be given in any order. Two keyframes cannot share a time.
- The track moves the camera on every frame, so do not move the frame by hand
  or with `add_ambient_rotation` in the same stretch of time. Use
  `clear_camera_keyframes()` to stop the track.

## Camera follow

`camera_follow` moves the camera to a mobject and keeps it centered on that
mobject while the mobject moves. It returns a handle. Call `stop()` on the
handle, or `stop_camera_follow()`, to stop following:

```python
planet = Planet(radius=1.0)
self.add(SpaceSkybox(), planet)
follow = self.camera_follow(planet, distance=4.0, run_time=1.5)
self.play(planet.animate.shift(RIGHT * 3), run_time=3)
follow.stop()
self.play(planet.animate.shift(LEFT * 3), run_time=2)
```

The arguments:

- `target` is the mobject to follow.
- `distance` is the distance from the target to the camera. The zoom is set to
  match it. When None, the current zoom is kept.
- `run_time` is the time of the move toward the target. `animate=False` snaps
  the camera there at once.
- `direction` points from the target toward the camera, as in `camera_face`.
  None keeps the current viewing direction.

The approach tracks the target even if the target moves, so the camera does not
snap onto it at the end. Starting a new follow stops the previous one. The
follow is an updater on the camera frame, so timeline snapshots restore it and
seeking keeps the camera on the target.
