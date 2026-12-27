"""Records every example scene, and checks that each buffer comes back as it was.

A frame of an animation is stored as a recipe for its blend, see
``crates/phanim-core/src/timeline.rs``. Here the bytes of every mobject are noted when a
state is recorded. At the end everything is packed, and what is read back has to be the
same to the last bit, also once the frames themselves are packed into chunks. This takes a
few minutes.

    uv run python tests/tools/check_recipes.py [SCENE ...] [--fps 60]
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    # phanimlib parses sys.argv on import
    del sys.argv[1:]
    sys.path.insert(0, str(ROOT))

from phanimlib import _phanim  # noqa: E402
from phanimlib._engine.frames import close_chunks, pack_states  # noqa: E402
from tests.parity import shared_renderer  # noqa: E402


def _digest(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=16).digest()


class _Truth:
    """Notes what the live buffers held whenever a state was recorded."""

    def __init__(self):
        # Nodes are kept, so that their addresses stay theirs
        self.nodes: dict[int, tuple] = {}
        self.wrong_when_recorded = 0

    def capture(self, roots, *args):
        nodes = self._capture(roots, *args)
        stack = [node for node in nodes if node is not None]
        # A node which was there before holds what it held then, but the live buffer has
        # to agree with it now as well
        while stack:
            node = stack.pop()
            stack.extend(node.children)
            live = tuple(
                _digest(_phanim.storage_field_bytes(node.handle, field) or b"")
                for field in (0, 1)
            )
            known = self.nodes.setdefault(id(node), (node, live))
            self.wrong_when_recorded += known[1] != live
        return nodes

    def __enter__(self):
        self._capture = _phanim.timeline_capture
        _phanim.timeline_capture = self.capture
        return self

    def __exit__(self, *_):
        _phanim.timeline_capture = self._capture

    def wrong(self) -> int:
        nodes = [node for node, _ in self.nodes.values()]
        _phanim.timeline_keep(nodes, 0, 0, True)
        return self.wrong_when_recorded + sum(
            tuple(_digest(node.blob_bytes(field)) for field in (0, 1)) != live
            for node, live in self.nodes.values()
        )


def _wrong_in_chunks(timeline, known: dict[int, tuple]) -> int:
    """How many states name another member or other bytes after they were packed."""
    states = [frame.state for frame in timeline.frames]

    def members(state, digests):
        return [
            (node.handle, len(node.children), id(node.attributes), digests(node))
            for node in _phanim.timeline_family(state._recorded_nodes())
        ]

    before = [members(state, lambda node: known[id(node)][1]) for state in states]
    start = 0
    while start < len(states):
        start += pack_states(states[start:start + 64])
    chunks = list({id(state._chunk): state._chunk for state in states}.values())
    _phanim.timeline_keep(chunks, 0, 0, True)
    wrong = 0
    for state, expected in zip(states, before):
        wrong += expected != members(state, lambda node: tuple(
            _digest(node.blob_bytes(field)) for field in (0, 1)
        ))
        close_chunks({state._chunk})
    return wrong


def check(scene_class: type, fps: int) -> bool:
    class Recorded(scene_class):
        def draw_frame(self, *args, **kwargs):
            pass

        def embed(self, *args, **kwargs):
            pass

    Recorded.__name__ = scene_class.__name__
    with _Truth() as truth:
        scene = Recorded(
            camera_config={"fps": fps},
            file_writer_config={"write_to_movie": False, "quiet": True},
        )
        # Packed at the end, where the nodes are known
        scene.timeline.keep_memory_budget = lambda: None
        scene.setup()
        scene.timeline.begin_recording()
        scene.construct()
        scene._finish_background_animations()
        scene.timeline.finish_recording()
    stats = _phanim.timeline_stats()
    wrong = truth.wrong()
    print(
        f"{scene_class.__name__}: {len(scene.timeline.frames)} frames,"
        f" {stats['live_recipes']} recipes, {stats['live_bytes'] / 1e6:.1f} MB of bytes,"
        f" {wrong} of {len(truth.nodes)} members differ,"
        f" {(packed := _wrong_in_chunks(scene.timeline, truth.nodes))} states in chunks",
        flush=True,
    )
    return not wrong and not packed


def main() -> int:
    import example_scenes
    from phanimlib.scene.scene import Scene

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args(ARGUMENTS)
    classes = {
        name: value for name, value in vars(example_scenes).items()
        if inspect.isclass(value) and issubclass(value, Scene)
        and value.__module__.startswith("example_scenes")
    }
    failures = 0
    for name in args.scenes or classes:
        with shared_renderer():
            try:
                failures += not check(classes[name], args.fps)
            except Exception:
                print(name)
                traceback.print_exc()
                failures += 1
    print(f"{failures} scenes went wrong")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
