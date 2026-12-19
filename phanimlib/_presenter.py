"""The small interface between a camera and whatever shows its finished frames."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class FrameView:
    """One finished RGBA frame, ready to be shown."""

    width: int
    height: int
    rgba: bytes


class Presenter(Protocol):
    """Where finished frames go, implemented by the preview window.

    A camera needs only this much of a window: a drawable size to render for,
    and somewhere to hand each finished frame. Keeping it this small lets the
    camera be tested with a stand-in, and the window with plain bytes.
    """

    def show(self, frame_view: FrameView) -> None:
        """Show one finished frame."""
        ...

    def get_size(self) -> tuple[int, int]:
        """The drawable size in pixels, or a zero dimension while minimized."""
        ...
