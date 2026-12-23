# Preview and hot reload

Start a scene without `-w` to open the interactive preview:

```sh
uv run phanim path/to/scenes.py MyScene
```

Saving the scene file restarts the preview. The saved code must compile; if it has a syntax error, the current preview stays open until you save a valid edit.

Pass `--fast-reload` to speed up preview reloads on long or complex scenes:

```sh
uv run phanim --fast-reload path/to/scenes.py MyScene
```

The scene still replays from the start, so your edits apply, but the timeline is not recorded (snapshotted) for the part before the old playhead. Recording resumes at the playhead and covers the rest of the scene. Since timeline snapshots are the most expensive part of the replay, this saves most of the reload time when you are deep into a scene. The trade-off: the timeline starts at the playhead, so you cannot seek back before it after the reload.

## Preview controls

The preview timeline supports:

- play/pause: `space` or `p`
- rewind: `0` or `home`
- seek: left/right
- frame step: `,` and `.`
- segment navigation: `[` and `]`

The transport bar at the bottom of the window is clickable and scrubbable; `tab` shows or hides it, `F11` toggles the FPS counter, and `F12` opens the debug panel. The debug panel shows whether the current scene frame uses ray tracing (`ray tracing  on/off`), which confirms when `PBRGroup(ray_tracing="auto")` is active. Audio added with `self.add_sound(...)` follows timeline playback and seeking.
