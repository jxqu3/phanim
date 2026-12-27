"""Edits every example scene in several ways, and checks what a reload makes of it.

A reload takes the frames of unchanged plays from the last run, see
``phanimlib/scene/fast_forward.py``. Here each edited scene is built that way and also in
full, and every frame of the two is compared. This takes several minutes.

    uv run python tests/tools/check_fast_forward.py [SCENE ...] [--fps 10] [--edits NAME ...]
"""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import inspect
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARGUMENTS = sys.argv[1:] if __name__ == "__main__" else []
if __name__ == "__main__":
    # phanimlib parses sys.argv on import
    del sys.argv[1:]
    sys.path.insert(0, str(ROOT))

from tests.parity import (  # noqa: E402
    frame_differences, load_scene, packed_frames, record_code, record_with_truth, reload_code,
    shared_renderer,
)

TOLERANCE = 5e-5
HELPER = ast.parse("def pause_length(self):\n    return 0.3").body[0]


def _statement(code: str) -> ast.stmt:
    return ast.parse(code).body[0]


def _is_play(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr in ("play", "wait")
    )


def _find(module: ast.Module, name: str) -> tuple[ast.ClassDef, ast.FunctionDef]:
    scene = next(n for n in module.body if isinstance(n, ast.ClassDef) and n.name == name)
    construct = next(
        n for n in scene.body if isinstance(n, ast.FunctionDef) and n.name == "construct"
    )
    return scene, construct


def make_edits(code: str, name: str) -> tuple[str, dict[str, str]]:
    """The code to start from, with a helper for the edits to change, and the edited ones."""
    base = ast.parse(code)
    scene, construct = _find(base, name)
    scene.body.append(copy.deepcopy(HELPER))
    plays = [index for index, node in enumerate(construct.body) if _is_play(node)]
    place = plays[(2 * len(plays)) // 3] if plays else len(construct.body)
    construct.body.insert(place, _statement("self.wait(self.pause_length())"))
    place += 1
    edits = {}

    def edited(key):
        module = copy.deepcopy(base)
        edits[key] = module
        return _find(module, name)

    edited("nothing")
    edited("insert")[1].body.insert(place, _statement("self.wait(0.4)"))
    del edited("delete")[1].body[place - 1]
    scene, _ = edited("helper")
    scene.body[-1] = ast.parse("def pause_length(self):\n    return 0.5").body[0]
    body = edited("move")[1].body
    if place < len(body):
        body[place - 1], body[place] = body[place], body[place - 1]
    _, construct = edited("number")
    construct.body[-1:] = [construct.body[-1], _statement("self.wait(0.25)")]
    last = [node for node in construct.body if _is_play(node)][-1]
    last.value.args[0] = ast.Constant(0.45)
    _, construct = edited("rate_func")
    animated = [node for node in construct.body if _is_play(node) and node.value.func.attr == "play"]
    if animated:
        call = animated[len(animated) // 2].value
        call.keywords = [word for word in call.keywords if word.arg != "rate_func"]
        call.keywords.append(ast.keyword("rate_func", _statement("lambda t: t * t").value))
    else:
        del edits["rate_func"]
    return ast.unparse(base), {key: ast.unparse(module) for key, module in edits.items()}


def check(name: str, scene_class: type, fps: int, wanted: list[str] | None) -> int:
    code = Path(inspect.getsourcefile(scene_class)).read_text(encoding="utf-8")
    # There is no shell to embed here
    code = code.replace("self.embed()", "pass")
    base, edits = make_edits(code, name)
    failures = 0
    for key, new in edits.items():
        if wanted and key not in wanted:
            continue
        # A new one each time, as the old scene is let go of
        old, _ = record_code(base, name, fps=fps)
        try:
            full, truth = record_with_truth(load_scene(new, name), fps=fps)
        except Exception as error:
            print(f"  {key}: the edited scene does not run: {error!r}")
            continue
        del full
        start = time.perf_counter()
        scene = reload_code(old, new, name, fps=fps)
        spent = time.perf_counter() - start
        used = scene.used
        del old
        gc.collect()
        wrong = frame_differences(scene, truth, TOLERANCE)
        why = used.obstacle or used.changes.reason
        print(
            f"  {key}: reused {used.num_jumped} of {used.num_plays}, line {used.changes.line}"
            f" ({why}), {scene_restarts(scene)} restarts, {spent:.1f} s,"
            f" {len(wrong)} of {len(truth)} frames differ", flush=True,
        )
        for at, lines in list(wrong.items())[:3]:
            print(f"    t={at}: {'; '.join(lines[:4])}")
        failures += bool(wrong)
    return failures


def scene_restarts(scene) -> int:
    return scene._reload_state.get("restarts", 0)


def main() -> int:
    import example_scenes
    from phanimlib.scene.scene import Scene

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--edits", nargs="*")
    parser.add_argument("--packed", action="store_true", help="pack all frames into chunks")
    args = parser.parse_args(ARGUMENTS)
    classes = {
        name: value for name, value in vars(example_scenes).items()
        if inspect.isclass(value) and issubclass(value, Scene)
        and value.__module__.startswith("example_scenes")
    }
    failures = 0
    for name in args.scenes or classes:
        print(name, flush=True)
        with shared_renderer(), packed_frames() if args.packed else nullcontext():
            try:
                failures += check(name, classes[name], args.fps, args.edits)
            except Exception:
                traceback.print_exc()
                failures += 1
    print(f"{failures} edits went wrong")
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
