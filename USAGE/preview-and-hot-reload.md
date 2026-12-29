# Preview and hot reload

Start a scene without `-w` to open the interactive preview:

```sh
uv run phanim path/to/scenes.py MyScene
```

The scene is built as fast as it can be while the preview plays it from the start. You can scrub and pause in everything built so far; the time at the right of the transport bar ends in `+` until the whole scene is built. Playback that catches up with the build waits and goes on by itself.

Saving the scene file, or a module of yours that it imports, reloads the preview. The old preview stays on screen until the new one has got as far as the time you are at, and you can go on playing and scrubbing it. The window's title says `reloading` meanwhile. The new preview then takes over at that time and builds the rest.

If the new code fails, whether it does not compile, cannot be imported or stops in `construct()` before the time you are at, the old preview stays and remains usable. If it stops later than that, what was built of the new scene stays instead. Either way the title says so and the terminal shows the error. Save again to retry.

Edits that only change comments or layout do not reload. Press `F5` to reload anyway, for example after changing an image or a sound file.

A scene that asks for its own image (`self.get_image()`) or calls `self.embed()` takes the window over at that point.

In presenter mode, a reload returns to the pause you were at. In slides mode, it returns to the same slide.

### When the scene waits for you

Some calls need you at that very moment. `self.embed()`, `self.wait_until(...)` (or `self.wait` with a `stop_condition`), and `self.pause()`, `self.seek(...)` and the like inside `construct()` stop the build until playback has caught up, then run at the speed you see them.

In presenter mode and slides mode, with `-n`, `-e` or `-w`, the scene is not built ahead. Turn building ahead off for a scene whose `construct()` reacts to the mouse or keys while it runs, reads the real time, or draws in a frame loop of its own with `self.update_frame(...)`:

```python
class Follow(Scene):
    build_ahead = False
```

Such a scene plays at normal speed while it is built.

### Plays which did not change

`construct()` always runs from the top, but a reload skips every `play` and `wait` that your edit cannot affect, and takes its frames from the last run. So an edit near the end of a long scene shows up much sooner. The terminal says what happened, for example `Reused 11 of 13 plays, from line 84 on in full: the code changed`.

- Everything from the first changed statement of `construct()` on runs in full. A changed function, class or constant counts as a change to each statement that uses it.
- The whole scene runs in full after a change to its class attributes, its base class, `setup()`, or code at the top of a module that is not a definition.
- A play also runs in full if it has an updater that takes a `dt`, a `play_bg` animation, a `Succession`, random numbers or field lines.
- Both ends of a skipped play are compared with the last run. If they differ, the scene is built again with that play in full.

One thing can go unnoticed: an updater without `dt` that only changes a Python variable, such as a counter, which is first read after the line you edited. Press `F5` to run everything in full, or change the setting in `custom_config.yml`:

```yaml
timeline:
  fast_forward: "no_updaters"  # skip only plays without updaters; "all" is the default, "off" skips none
```

An animation class of your own that overrides an `interpolate` method always runs in full. If each of its frames depends only on `alpha`, set `needs_every_frame = False` in the class to let reloads skip it.

### Recording less

This is rarely needed any more, since unchanged plays are skipped. Pass `--fast-reload` to record less of long or complex scenes when they reload:

```sh
uv run phanim --fast-reload path/to/scenes.py MyScene
```

The scene then replays from the start without skipping any play, and the timeline is not recorded for the part before the old playhead. Recording resumes at the playhead and covers the rest of the scene. Recording usually adds 10 to 35% to the time of a replay, so this rarely saves much, but it does save the memory of those frames. The trade-off: the timeline starts at the playhead, so you cannot seek back before it after the reload.

## Memory

Every recorded frame stays exact, however long the scene. The frames may take up 2 GB of memory, counting the old and the new preview during a reload. Past that, frames far from the time you are at are compressed, and if that is not enough, moved to a temporary file which is gone when the preview closes. They are read back as you get to them. A long video is no problem: ten minutes of 20 moving shapes at 60 fps take about 70 MB on disk, and a large model which only moves takes less. Change the budget in `custom_config.yml`:

```yaml
timeline:
  memory_budget_mb: 4096
```

The debug window (`F12`) shows what the frames take up in memory and on disk.

## Preview controls

The preview timeline supports:

- play/pause: `space` or `p`
- rewind: `0` or `home`
- seek: left/right
- frame step: `,` and `.`
- segment navigation: `[` and `]`

The transport bar at the bottom of the window is clickable and scrubbable; `tab` shows or hides it, `F11` toggles the FPS counter, and `F12` opens or closes the [debug window](#the-debug-window). It shows whether the current scene frame uses ray tracing (`ray tracing  on/off`), which confirms when `PBRGroup(ray_tracing="auto")` is active. Audio added with `self.add_sound(...)` follows timeline playback and seeking.

The preview steps the scene at the fps of the video (60 by default, `--fps` or `fps` under `camera` in the configuration), so every preview frame is a frame of the video. Moving the view stays smooth at any fps.

A recorded frame is shown as it was: updaters do not run while you scrub, play back or pause. Scenes with controls (sliders, checkboxes and other mobjects that listen to the mouse) and scenes with `always_update_mobjects=True` keep updating while they rest on their last frame.

Scrubbing and playback draw the recorded frames directly, so they stay fast with thousands of mobjects. The mobjects themselves only move to the frame on screen when something needs them there: `self.seek(...)`, `self.embed()`, undo, or selecting in an `InteractiveScene`. Scenes with controls, with `always_update_mobjects=True`, or with a mouse or key handler of their own, such as `on_mouse_press`, always have their mobjects at the frame on screen.

At the moment one animation ends and the next begins, the timeline shows the end of the first, as the video does. Jumping with `[` and `]` shows what the next animation starts from.

### Window size and the video's edges

You can give the window any shape. The preview fills it without stretching or cropping: a window wider than the video shows more of the scene at the sides, and a taller one shows more above and below. At a render scale of 100%, every rendered pixel is one pixel of the window.

A thin gray outline marks the video's edges, and only what is inside it is written to a file. `tab` shows or hides it together with the render toggles. There is no outline when the window has the same shape as the video.

Objects that wait outside the video's frame are visible beyond the outline. A background made to fill the frame, such as an image, ends at the outline, while [skyboxes](skyboxes.md) fill the window.

### The debug window

`F12` opens a second window beside the preview, and closes it again. It works in either window. The overview tab lists the frame rate, the place in the timeline, memory and the size of the preview. Keys other than `F12` that you press in the debug window do not reach the scene.

The window stays open across hot reloads. Closing it leaves the preview running, and closing the preview closes both. If you open it again during the same preview, it is where you left it.

#### The profiler

The profiler tab shows what a frame spends its time on, on the CPU and on the GPU. It only measures while it is shown. The line at the top says which of the two limits the frame rate.

The graph has a bar for each of the last 600 frames. Click on one to see its times in the tables, or drag across them. That pauses the graph, not the preview. The left and right arrow keys go to the frames beside it, and another click on it or `Live` goes back to the latest frames. A white tip marks a bar that is too long for the graph.

- Click on a row with an arrow to see its parts, and on a column to sort by it. Hover over a row to read what it does and which setting makes it cheaper.
- `average` covers the last second, and `worst` all frames of the graph. `other` is what the parts of a row do not cover.
- `playback` is the work for the picture on screen, and `waiting` the time left over. While the preview still builds the scene ahead, `building ahead` is the work of `construct()` between two pictures.
- Under `updaters` and `animations`, each updater and animation has a row by its name. Rows of the same name are added up, with the number of calls.
- A preview draws only when something changes, so press play to get new frames.
- A GPU with little to do slows its clock down, and then every section takes longer. Compare GPU times only between scenes that keep it busy.

To see a part of your own code as a row, put it into `self.profile(...)`:

```python
def step(mob, dt):
    with self.profile("forces"):
        forces = compute_forces(mob)
    with self.profile("integration"):
        integrate(mob, forces, dt)

particles.add_updater(step)
```

This does nothing while the profiler is closed or a video is written, so it can stay in your code.

#### Renderer, scene and memory

These tabs help to explain the times, and update up to four times a second.

- **Renderer** shows what the last frame was drawn with: the GPU, size, antialiasing, quality, lights and effects, and how many triangles each step drew.
- **Scene** lists the mobjects of the frame on screen, also while you scrub. Click on a row to see its parts, or search by type or name. A mobject that you keep as `self.ball` is found as `self.ball`. It is a good place to look for mobjects you forgot to remove.
- **Memory** shows the recorded frames against their limit, and what the memory of the GPU is used for.

### Comparing tone curves

The `tone curve` list in the debug window (`F12`) shows the preview through another [tone curve](shadows-and-hdr.md) straight away. The choice stays across hot reloads until you close the window, and never changes written frames. The first entry, `Scene (...)`, goes back to the scene's own curve. To keep a curve you like, set it in the scene with `self.set_tone_mapping("agx")`.

### Render toggles

The icon buttons in the top right corner switch costly features off while you work. An icon is blue while its feature is on and white while it is off; hover over it for its name. They keep their setting across hot reloads, and never change written frames.

| Icon | Switches | Greyed out when |
| --- | --- | --- |
| Bouncing ray | Ray tracing: ray-traced `PBRGroup`s, which fall back to ordinary PBR shading | nothing in the scene is ray traced, or the GPU cannot do it |
| Sparkles | Effects: the scene's post-processing effects, such as bloom, and its [PBR quality](shadows-and-hdr.md#pbr-quality). The ray-tracing denoiser stays on | the scene has no effects and its PBR quality is `off` |
| Growing frame | FSR: the [sharper upscaler](installation.md#sharper-preview), instead of a bilinear stretch | the preview is drawn at full size, so lower the render scale |

Hover over the FSR icon for a render scale slider, from 25% to 100%. A lower scale draws fewer pixels, so the preview runs faster but looks softer. It replaces the [`--render_scale`](installation.md#render-scale) setting for the preview until you close the window; written frames still use the setting.

The slider below it sets how much FSR sharpens, and works while FSR is on. It starts at `upscale_sharpness` from your config; lower it if ray-tracing noise stands out.

`tab` hides them together with the transport bar and the outline of the video.
