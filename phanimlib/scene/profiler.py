"""Where the CPU time of each preview frame goes, for the profiler tab of the debug window.

Sections nest, and their times add up over a frame, which ends when its picture is on
screen. While ``active`` is None nothing is measured, and a section costs next to nothing.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from threading import get_ident
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Callable, Iterable, Iterator, TypeVar
    from phanimlib.mobject.mobject import Mobject

    F = TypeVar("F", bound=Callable)

# The profiler which is measuring now, if any
active: Profiler | None = None


class _Nothing:
    """Stands in for a section while nothing is measured."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *_) -> None:
        return None


_NOTHING = _Nothing()


class _Node:
    """A section at one place in the tree. It is kept, and its times start again each frame."""

    __slots__ = ("index", "name", "parts", "seconds", "calls")

    def __init__(self, index: int, name: str):
        self.index = index
        self.name = name
        self.parts: dict[str, _Node] = {}
        self.seconds = 0.0
        self.calls = 0


class _Section:
    __slots__ = ("profiler", "name", "depth", "run")

    def __init__(self, profiler: Profiler, name: str):
        self.profiler = profiler
        self.name = name

    def __enter__(self) -> None:
        self.run, self.depth = self.profiler._run, self.profiler._open(self.name)

    def __exit__(self, *_) -> None:
        self.profiler._close(self.run, self.depth)


class _Waiting:
    __slots__ = ("profiler", "start")

    def __init__(self, profiler: Profiler):
        self.profiler = profiler

    def __enter__(self) -> None:
        self.start = perf_counter()

    def __exit__(self, *_) -> None:
        self.profiler.add_waiting(perf_counter() - self.start)


class _Playing:
    __slots__ = ("profiler", "run", "paused")

    def __enter__(self) -> None:
        profiler = self.profiler = active
        if profiler is None:
            return
        self.run = profiler._run
        profiler._change_root(profiler.building)
        self.paused = profiler._stack
        profiler._stack, profiler._starts = [profiler.playback], [perf_counter()]

    def __exit__(self, *_) -> None:
        profiler = active
        if profiler is None:
            return
        if profiler is not self.profiler or profiler._run != self.run:
            # Measuring began in between, so what was open before is not known
            profiler._change_root(profiler.building)
            return
        now = perf_counter()
        profiler._add_open_times(now)
        profiler._stack, profiler._starts = self.paused, [now] * len(self.paused)


class Profiler:
    """Adds up the time of nested sections, frame by frame.

    Three roots share the time from one picture to the next: ``playback`` is the work for
    the picture, ``building`` that of construct() while it runs ahead of the playhead, and
    ``waiting`` what is left.
    """

    def __init__(self):
        self.frame = 0
        self._nodes: list[_Node] = []
        # The parent and name of nodes the window does not know yet
        self._news: list[tuple[int | None, str]] = []
        self.playback = self._make_node(None, "playback")
        self.building = self._make_node(None, "building")
        self.waiting = self._make_node(None, "waiting")
        self._stack = [self.playback]
        self._starts = [0.0]
        # Counts how often measuring began, to tell sections which were opened before
        self._run = 0
        self._thread = 0
        self._drew = False

    def start(self) -> None:
        global active
        if active is self:
            return
        self._run += 1
        self._thread = get_ident()
        self._stack, self._starts = [self.playback], [perf_counter()]
        self._forget_times()
        active = self

    def stop(self) -> None:
        global active
        if active is self:
            active = None
            self._run += 1

    # Sections

    def _make_node(self, parent: _Node | None, name: str) -> _Node:
        node = _Node(len(self._nodes), name)
        self._nodes.append(node)
        self._news.append((None if parent is None else parent.index, name))
        return node

    def _part(self, node: _Node, name: str) -> _Node:
        part = node.parts.get(name)
        if part is None:
            part = node.parts[name] = self._make_node(node, name)
        return part

    def _open(self, name: str) -> int:
        """Open a section. Returns how deep it is, which closes it again."""
        self._stack.append(self._part(self._stack[-1], name))
        self._starts.append(perf_counter())
        return len(self._stack) - 1

    def _close(self, run: int, depth: int) -> None:
        if run != self._run:
            return
        now = perf_counter()
        while len(self._stack) > depth:
            node = self._stack.pop()
            node.seconds += now - self._starts.pop()
            node.calls += 1

    def add_parts(self, times: Iterable[tuple[str, float]]) -> None:
        """Add parts of the open section which were measured elsewhere, in milliseconds."""
        for name, milliseconds in times:
            node = self._part(self._stack[-1], name)
            node.seconds += milliseconds / 1000
            node.calls += 1

    def add_waiting(self, seconds: float) -> None:
        """Count time which has just passed as waiting, and not for any open section."""
        self.waiting.seconds += seconds
        self.waiting.calls += 1
        self._starts = [start + seconds for start in self._starts]

    # What the time is for

    def _add_open_times(self, now: float) -> None:
        for node, start in zip(self._stack, self._starts):
            node.seconds += now - start
        self._starts = [now] * len(self._stack)

    def _change_root(self, root: _Node) -> None:
        """Count what is open as part of another root from now on."""
        self._add_open_times(perf_counter())
        if self._stack[0] is not root:
            stack = [root]
            for node in self._stack[1:]:
                stack.append(self._part(stack[-1], node.name))
            self._stack = stack

    # Frames

    def end_frame(self) -> tuple[int, list[tuple[int | None, str]], list[tuple[int, float, int]]]:
        """
        End the frame, as its picture is on screen. Open sections go on in the next one.
        Returns its number, the parent and name of each new section, and the index,
        milliseconds and calls of those which took time.
        """
        self._add_open_times(perf_counter())
        times = [
            (node.index, node.seconds * 1000, node.calls)
            for node in self._nodes if node.calls or node.seconds
        ]
        number, news = self.frame, self._news
        self.frame, self._news = number + 1, []
        self._forget_times()
        self._drew = True
        return number, news, times

    def end_loop(self) -> None:
        """
        Called once for each round of a loop which waits for the user. A round that drew
        nothing is part of no frame.
        """
        if not self._drew:
            self._forget_times()
            self._starts = [perf_counter()] * len(self._stack)
        self._drew = False

    def _forget_times(self) -> None:
        for node in self._nodes:
            node.seconds, node.calls = 0.0, 0


def section(name: str) -> Any:
    """Time the block of a ``with`` statement as a part of the section around it."""
    if active is None or get_ident() != active._thread:
        return _NOTHING
    return _Section(active, name)


def timed(name: str) -> Callable[[F], F]:
    """Time each call of a function, see ``section``."""
    def decorate(function: F) -> F:
        @wraps(function)
        def wrapper(*args, **kwargs):
            if active is None:
                return function(*args, **kwargs)
            with section(name):
                return function(*args, **kwargs)
        return wrapper
    return decorate


def waiting() -> Any:
    """Count the block of a ``with`` statement as waiting."""
    return _NOTHING if active is None else _Waiting(active)


@contextmanager
def presenting(rust_window: Any) -> Iterator[None]:
    """Time a present of the window host, which waits for the screen meanwhile."""
    if active is None:
        yield
        return
    profiler = active
    rust_window.time_present(profiler.frame)
    with section("presenting"):
        yield
        interface, encoding, waited = rust_window.present_times()
        profiler.add_parts((("interface", interface), ("encoding", encoding)))
        profiler.add_waiting(waited / 1000)


def playing() -> Any:
    """
    For a break of a build in which the window is served: count the block of a ``with``
    statement as playback, and what is around it as building.
    """
    return _Playing()


def stop_building() -> None:
    """The scene runs together with the user from here."""
    if active is not None:
        active._change_root(active.playback)


# Updaters by name


def _name_of(function: Callable) -> str:
    code = getattr(function, "__code__", None)
    name = getattr(function, "__qualname__", None) or type(function).__name__
    outer, _, name = name.rpartition(".<locals>.")
    if code is None or name != "<lambda>":
        return name
    # Helpers such as always_redraw(func) wrap a function in a lambda. That one says more.
    if "func" in code.co_freevars and function.__closure__ is not None:
        try:
            wrapped = function.__closure__[code.co_freevars.index("func")].cell_contents
        except ValueError:
            wrapped = None
        if callable(wrapped):
            return f"{outer.rpartition('.')[2]}({_name_of(wrapped)})"
    file = code.co_filename.replace("\\", "/").rpartition("/")[2]
    return f"lambda in {file}:{code.co_firstlineno}"


def run_updaters(
    profiler: Profiler, mobject: Mobject, dt: float, frame_rate: float | None
) -> None:
    """Call the updaters of a mobject, each as a section of its own."""
    # Written out, as there can be thousands
    run = profiler._run
    for updater in mobject.updaters:
        name = updater.label
        if name is None:
            name = updater.label = f"{_name_of(updater.func)} on {type(mobject).__name__}"
        depth = profiler._open(name)
        try:
            updater(mobject, dt, frame_rate)
        finally:
            profiler._close(run, depth)
