#!/usr/bin/env python
import traceback

from addict import Dict

from phanimlib import __version__
from phanimlib.config import manim_config
from phanimlib.config import parse_cli
import phanimlib.extract_scene
from phanimlib.scene.reload import get_source_watcher
from phanimlib.scene.reload import wait_for_source_change
from phanimlib.utils.cache import clear_cache
from phanimlib.window import Window


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argparse import Namespace


def is_embed_reload(err: BaseException) -> bool:
    """
    Whether this is the way an embedded IPython session asks for the scene to be loaded
    again. IPython is imported here rather than with the module, so that starting a preview
    does not load it.
    """
    try:
        from IPython.terminal.embed import KillEmbedded
    except ImportError:
        return False
    return isinstance(err, KillEmbedded)


def wait_after_error(window) -> bool:
    """
    Wait for a save which may mend the scene, showing the last one that worked if there is
    one. Returns False once the window is closed.
    """
    try:
        # The import may have failed before the asynchronous window
        # setup was joined; show the error window once it is ready.
        window.wait_ready()
    except Exception:
        pass
    if window.kept_preview is not None:
        try:
            return window.kept_preview.wait_for_save()
        except Exception:
            traceback.print_exc()
            window.kept_preview = None
    return wait_for_source_change(window)


def run_scenes():
    """
    Runs the scenes in a loop and detects when a scene reload is requested.
    """
    # Create a new dict to be able to upate without
    # altering global configuration
    scene_config = Dict(manim_config.scene)
    run_config = manim_config.run
    window = None
    run_config.reload_state = None

    while True:
        if run_config.show_in_window and (window is None or window.is_closing):
            # Keep the preview surface and GPU device across scene reloads.
            # Start the window and GPU setup now, without waiting: the scene
            # file is imported while it runs and the wait happens right before
            # the first Scene is built.
            window = Window(**manim_config.window, wait_ready=False)
            scene_config.update(window=window)
        # Made before the file is read, so that no save after that is missed
        watcher = get_source_watcher()
        if window is not None and window.kept_preview is not None:
            window.kept_preview.begin_build()
        scenes = scene = None
        try:
            # Blocking call since a scene may init an IPython shell()
            scenes = phanimlib.extract_scene.main(
                scene_config,
                run_config,
                before_scenes=window.wait_ready if window is not None else None,
            )
            # Keep is_reload set while loading so ModuleLoader refreshes user imports, then
            # clear it before the newly loaded scene starts watching for another save.
            run_config.is_reload = False
            for scene in scenes:
                scene.run()
                if run_config.is_reload:
                    break
            if run_config.is_reload:
                continue
            return
        except KeyboardInterrupt:
            break
        except Exception as err:
            # Requested via the `exit_raise` IPython runline magic
            # by means of the reload_scene() command
            if is_embed_reload(err):
                continue
            if not run_config.show_in_window:
                raise
            traceback.print_exc()
            print("Preview is waiting for a source file change before retrying.")
            if watcher is not None:
                watcher.loading_failed(err)
            if scene is not None:
                try:
                    scene.timeline.close_audio()
                except Exception:
                    pass
        # Outside of the handler, so that the failed scene is not kept alive meanwhile
        scenes = scene = None
        if not wait_after_error(window):
            break
        # Rebuild imported user modules on the next attempt. reload_state is
        # deliberately retained so a successful retry can restore the playhead.
        run_config.is_reload = True


def main():
    """
    Main entry point for Phanim.
    """
    from phanimlib import _engine

    print(f"Phanim \033[32mv{__version__}\033[0m")
    info = _engine.engine_info()
    engines = ", ".join(
        f"{name}={engine}" for name, engine in info["engines"].items()
    )
    extension = info["extension_version"] or "unavailable"
    print(f"Engine: {info['requested']} (extension {extension}); {engines}")
    print(f"Renderer: {info['engines']['renderer']}")
    print(f"Shoutout to ManimGL and its creator \033[31m@3b1b\033[0m")

    args = parse_cli()
    if args.version and args.file is None:
        return
    if args.clear_cache:
        clear_cache()

    run_scenes()


if __name__ == "__main__":
    main()
