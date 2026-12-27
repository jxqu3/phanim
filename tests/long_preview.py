"""Scenes of any length, to see how the preview copes. Not a test: this opens a window.

    uv run phanim tests/long_preview.py LongGallery

The length is 60 minutes, or as many as ``PHANIM_MINUTES`` says. ``F12`` shows what the
frames take up. ``benchmarks/bench_long.py`` measures the same scenes.
"""

import os

from example_scenes.pbr import PBRGallery
from phanimlib import *

MINUTES = float(os.environ.get("PHANIM_MINUTES", 60))


class LongGallery(PBRGallery):
    """``PBRGallery`` in slow motion."""

    stretch = MINUTES * 60 / 6

    def play_bg(self, *animations, run_time=1.0, **kwargs):
        return super().play_bg(*animations, run_time=run_time * self.stretch, **kwargs)

    def wait(self, duration=1.0, **kwargs):
        return super().wait(duration * self.stretch, **kwargs)


class LongShapes(Scene):
    """20 squares, of which ten are moved by animations and ten by updaters."""

    def construct(self):
        animated = VGroup(*(Square(0.4) for _ in range(10))).arrange(RIGHT).shift(UP)
        updated = VGroup(*(Square(0.4) for _ in range(10))).arrange(RIGHT).shift(DOWN)
        for square in updated:
            square.add_updater(lambda mob, dt: mob.rotate(dt))
        self.add(animated, updated)
        for index in range(round(MINUTES * 60 / 5)):
            side = LEFT if index % 2 else RIGHT
            self.play(animated.animate.shift(side).rotate(PI / 7), run_time=5)
