# Finding slow parts of a scene

If the preview stutters, press `F12` and open the **Profiler** tab of the [debug window](preview-and-hot-reload.md#the-debug-window). It shows what each frame spends its time on. It needs a GPU with timestamps for the GPU side, and measures only while it is shown.

1. Play the part of the scene that is slow. The preview draws only when something changes, so a paused scene adds no frames.
2. Read the line at the top. It says whether the CPU or the GPU limits the frame rate. At 60 fps, both together have 16.7 ms for a frame.
3. Sort that table with a click on `average`, and open the largest rows with a click on them.
4. Hover over a row to read what it does and which setting makes it cheaper.

## Common causes

On the CPU:

| Large row | What helps |
| --- | --- |
| One of the `updaters` | [Split it up](#timing-your-own-code) to see which part is slow. NumPy is much faster than a loop over points in Python |
| `animations` | Animate mobjects with fewer points |
| `comparing with the last frame` | Move and rotate a mobject instead of making it anew in each frame, for example with `always_redraw` |
| `describing mobjects`, `uploading mobjects` | Use fewer mobjects. The Scene tab shows which there are |
| `building ahead` | Nothing to do. It ends once the scene is built |

On the GPU:

| Large row | What helps |
| --- | --- |
| `scene` | A lower [render scale](preview-and-hot-reload.md#render-toggles), or fewer `samples` of the scene. With ray tracing, lower `rt_ao_samples` first, then `rt_shadow_samples` and `rt_reflection_samples` |
| `shadow maps`, `light grid`, `bounced light`, `lamps` | A lower [`pbr_quality`](realistic-rendering.md#levels) |
| `glass` | Less of the picture covered by [glass](pbr-materials.md#glass), or a lower `pbr_quality` |
| `effects` | A lower render scale. Open the row to see which effect it is |
| `ray tracing structures` | Keep ray-traced surfaces from changing their shape or color. Moving them costs nothing |

The [render toggles](preview-and-hot-reload.md#render-toggles) over the preview switch ray tracing and effects off while you work, without a change to the scene or the video.

## The graph

It has a bar for each of the last 600 frames, for the CPU above and for the GPU below. A white tip marks a bar that is too long for the graph.

To look at a single slow frame, click on its bar, or drag across the bars. That pauses the graph, not the preview, and the tables show the times of that frame. The left and right arrow keys go to the frames beside it. Another click on the bar, or `Live`, goes back to the latest frames.

## The tables

- `average` covers the last second, and `worst` all frames of the graph.
- `other` is what the parts of a row do not cover.
- `playback` is the work for the picture on screen, and `waiting` the time left over. While the preview still builds the scene ahead, `building ahead` is the work of `construct()` between two pictures.
- Under `updaters` and `animations`, each has a row by its name. Rows of the same name are added up, with the number of calls.
- A GPU with little to do slows its clock down, and then every section takes longer. Compare GPU times only between scenes that keep it busy.

## Timing your own code

To see a part of your own code as a row, put it into `self.profile(...)`:

```python
def step(mob, dt):
    with self.profile("forces"):
        forces = compute_forces(mob)
    with self.profile("integration"):
        integrate(mob, forces, dt)

particles.add_updater(step)
```

The rows appear below the updater that runs the code. This does nothing while the profiler is closed or a video is written, so it can stay in your code. Code in other threads is not timed.

## Renderer, scene and memory

These tabs help to explain the times, and update up to four times a second.

- **Renderer** shows what the last frame was drawn with: the GPU, size, antialiasing, quality, lights and effects, and how many triangles each step drew.
- **Scene** lists the mobjects of the frame on screen, also while you scrub. Click on a row to see its parts, or search by type or name. A mobject that you keep as `self.ball` is found as `self.ball`. It is a good place to look for mobjects you forgot to remove.
- **Memory** shows the recorded frames against [their limit](preview-and-hot-reload.md#memory), and what the memory of the GPU is used for.
